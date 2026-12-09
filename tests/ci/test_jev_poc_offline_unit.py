from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest

from browser_use import ActionResult, Agent
from browser_use.agent.jev import rules, state
from browser_use.agent.jev.service import JevExecutor
from browser_use.agent.jev.views import Candidate, DelegateSubgoalParams, JevChecks, JevSettings, Observation, SubgoalRun
from browser_use.benchmark import engine
from browser_use.benchmark.chrome_attachment import ChromeAttachment, ChromeScopeViolation, _AttachedBrowser, _OwnedClient
from browser_use.browser.session import BrowserSession
from browser_use.browser.watchdogs.default_action_watchdog import DefaultActionWatchdog
from tests.ci.conftest import create_mock_llm
from tests.ci.test_jev_alignment import native_summary, viewport
from tests.ci.test_jev_helpers import helpers


@pytest.mark.parametrize('mode', ['record', 'off'])
async def test_alignment_keeps_selectors_for_link_churn(monkeypatch, mode):
	before = viewport()
	after = {**before, 'links': [{'url': 'https://example.org/rotating'}]}
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[before, after]))
	browser = Mock()
	summary = native_summary()
	browser.get_browser_state_summary = AsyncMock(return_value=summary)
	result = await state.capture_aligned_state(
		browser, include_recent_events=False, alignment_mode=mode, include_screenshot=False
	)
	assert result is summary and result.jev_viewport == after
	browser.update_cached_selector_map.assert_not_called()
	browser.get_browser_state_summary.assert_awaited_once_with(include_screenshot=False, include_recent_events=False)


@pytest.mark.parametrize(('added_lines', 'accepted'), [(10, True), (11, False)])
def test_soft_alignment_text_change_limit(added_lines, accepted):
	before = {**viewport(), 'text': 'Original line'}
	added = '\n'.join(f'Added line {number}' for number in range(added_lines))
	after = {**before, 'text': before['text'] + '\n' + added}
	comparison = state._alignment_attempt(1, before, after, after['url'])
	assert state._minor_alignment_drift(before, after, comparison) is accepted


@pytest.mark.parametrize('change', [{'document': 8}, {'target_id': 'another-tab'}, {'scroll': [0, 125]}])
async def test_alignment_rejects_hard_mismatches_even_with_checks_off(monkeypatch, change):
	before = viewport()
	after = {**before, **change}
	same_doc = 'scroll' in change
	read = AsyncMock(side_effect=[before, after, before, after] if same_doc else [before, after, before])
	sleep = AsyncMock()
	monkeypatch.setattr(state, 'read_visible_text', read)
	monkeypatch.setattr(state.asyncio, 'sleep', sleep)
	browser = Mock()
	browser.get_browser_state_summary = AsyncMock(side_effect=[native_summary(), native_summary()])
	result = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='off')
	assert isinstance(result, state.UnalignedState) and result.state_error
	assert read.await_count == (4 if same_doc else 3)
	assert sleep.await_count == (1 if same_doc else 0)
	browser.update_cached_selector_map.assert_called_once_with({})


@pytest.mark.parametrize(
	('reply', 'mode', 'value', 'expected'),
	[
		('{"text":""}', 'replace', 'Existing', ''),
		('{"text":"  "}', 'replace', 'Existing', ''),
		('{"text":""}', 'append', 'Existing', None),
		('{"text":"  "}', 'append', 'Existing', None),
		('{"text":""}', 'replace', '', None),
		('{"text":" updated "}', 'replace', 'Existing', 'updated'),
		('{}', 'replace', 'Existing', None),
	],
)
async def test_text_helper_empty_reply_only_clears_existing_value(reply, mode, value, expected):
	helper, _ = helpers([reply])
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective='Edit', completion='Ready', reason='Edit', text_mode=mode),
		identity='edit',
		started_step=1,
		start_url='https://example.org/',
		start_site='example.org',
		max_actions=3,
	)
	obs = Mock(url='https://example.org/', title='Form', visible_text='', candidates={})
	field = Candidate(key='e1', kind='element', role='textbox', name='Title', value=value)
	assert await helper.text('Edit the field', run, obs, field, []) == expected


async def test_owned_desktop_tabs_activate_with_native_device_scale(monkeypatch):
	client = _OwnedClient('ws://127.0.0.1', 'http://127.0.0.1:8824')
	client.new_page = AsyncMock(return_value='case')
	client.send_raw = AsyncMock()
	client._request = AsyncMock()
	attachment = object.__new__(ChromeAttachment)
	attachment._client = client
	attachment._browser = Mock(get_or_create_cdp_session=AsyncMock(), event_bus=Mock(dispatch=AsyncMock()))
	attachment.check_connection = Mock()
	await attachment.begin_case()
	client.pages.add('popup')
	await client.attach_popup({'targetId': 'popup', 'url': 'https://example.org/'})
	assert [call.args for call in client.send_raw.await_args_list] == [
		('Target.activateTarget', {'targetId': 'case'}),
		('Target.activateTarget', {'targetId': 'popup'}),
	]
	cdp = Mock(session_id='tab')
	cdp.cdp_client.send.Emulation.setDeviceMetricsOverride = AsyncMock()
	monkeypatch.setattr(BrowserSession, 'get_or_create_cdp_session', AsyncMock(return_value=cdp))
	await _AttachedBrowser()._cdp_set_viewport(1366, 780, target_id='case')
	cdp.cdp_client.send.Emulation.setDeviceMetricsOverride.assert_awaited_once_with(
		params={'width': 1366, 'height': 780, 'deviceScaleFactor': 0, 'mobile': False}, session_id='tab'
	)


@pytest.mark.parametrize(('scale', 'x', 'y'), [(1.0, 110, 78), (1.725, 110, 78), (1.725, 907, 137), (None, 110, 78)])
async def test_attached_click_calibration_uses_only_measured_browser_coordinates(scale, x, y):
	cdp = Mock(session_id='tab')
	send = cdp.cdp_client.send
	width, height = 1366, 780
	send.Runtime.evaluate = AsyncMock(return_value={'result': {'objectId': 'listener'} if scale is not None else {}})
	send.Input.dispatchMouseEvent = AsyncMock()
	send.Runtime.releaseObject = AsyncMock()

	async def read(*, params, session_id):
		if 'dispose' in params['functionDeclaration']:
			return {}
		point = send.Input.dispatchMouseEvent.await_args.kwargs['params']
		dom_x, dom_y = point['x'] * scale, point['y'] * scale
		return {'result': {'value': [dom_x, dom_y] if dom_x < width and dom_y < height else None}}

	send.Runtime.callFunctionOn = AsyncMock(side_effect=read)
	browser = BrowserSession()
	watchdog = DefaultActionWatchdog(browser_session=browser, event_bus=browser.event_bus)
	actual_x, actual_y, moved = await watchdog._calibrate_main_frame_mouse_point(cdp, x, y, width, height)
	if scale is None:
		assert (actual_x, actual_y, moved) == (x, y, False)
		assert send.Input.dispatchMouseEvent.await_count == 0
	else:
		assert (actual_x, actual_y, moved) == (round(x / scale, 2), round(y / scale, 2), True)
		assert send.Input.dispatchMouseEvent.await_count == (1 if scale == 1 else 4)


async def test_deferred_screenshot_requires_the_aligned_document(monkeypatch):
	view = viewport()
	summary = native_summary()
	summary.jev_viewport = view
	browser = Mock(agent_focus_target_id='tab', take_screenshot=AsyncMock(return_value=b'img'))
	read = AsyncMock(side_effect=[view, view, view, {**view, 'document': 8}])
	monkeypatch.setattr(state, 'read_visible_text', read)
	assert await state.capture_deferred_screenshot(browser, summary, include_regions=True) == 'aW1n'
	assert await state.capture_deferred_screenshot(browser, summary, include_regions=True) is None
	assert browser.take_screenshot.await_count == 2


@pytest.mark.parametrize(('status', 'disabled'), [(413, False), (400, True), (415, True)])
def test_missing_reason_and_later_image_rejection(status, disabled):
	assert DelegateSubgoalParams.model_validate({'objective': 'Read', 'completion': 'Visible'}).reason == 'Read'
	executor = SimpleNamespace(trace=Mock(), usage=Mock(), step=2, _vision_disabled=None)
	JevExecutor._disable_vision(cast(Any, executor), cast(Any, SimpleNamespace(id='sg1')), status)
	assert (executor._vision_disabled is not None) is disabled


def test_progress_fingerprint_preserves_control_values_while_ignoring_counters():
	field = Candidate(key='12', kind='element', role='textbox', name='Name', value='A')
	obs = Observation(
		step=1,
		url='https://example.org/',
		title='Page',
		scroll={'y': 0},
		visible_text='Time 12:01\nOnline 102',
		links=[],
		candidates={'TYPE_TEXT': [field]},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='',
	)
	later = obs.model_copy(update={'visible_text': 'Time 12:02\nOnline 105'})
	assert state.fingerprint(obs) != state.fingerprint(later)
	assert state.meaningful_fingerprint(obs) == state.meaningful_fingerprint(later)
	changed_field = field.model_copy(update={'value': 'B'})
	assert state.meaningful_fingerprint(later.model_copy(update={'candidates': {'TYPE_TEXT': [changed_field]}})) != (
		state.meaningful_fingerprint(later)
	)


def test_default_checks_and_domain_family_matching():
	settings = JevSettings(checks=JevChecks(submit='enforce'))
	assert settings.checks.mode('confidence') == 'record'
	assert settings.checks.mode('snapshot_alignment') == 'record'
	assert settings.checks.mode('submit') == 'enforce'
	assert rules.same_site_family('taobao.com', 'tmall.com')
	assert not rules.same_site_family('taobao.com', 'taobao.com.example.org')
	assert rules.same_site_family('qq.com', 'weixin.qq.com')


@pytest.mark.parametrize(
	('completion_mode', 'unverified', 'success'),
	[('enforce', None, False), ('record', None, True), ('record', ['Missing'], False)],
)
async def test_finish_distinguishes_omitted_review_from_unverified_requirements(tmp_path, completion_mode, unverified, success):
	agent = Agent(
		task='Read items',
		llm=create_mock_llm(),
		use_judge=False,
		jev=JevSettings(
			checks=JevChecks(completion=completion_mode), jev_api_key='local-test', trace_path=tmp_path / 'trace.jsonl'
		),
	)
	executor = agent._jev
	assert executor is not None
	try:
		executor.captures.records.append(Mock())
		result = await agent.tools.registry.execute_action(
			'finish',
			{
				'success': True,
				'reason': 'Reviewed items',
				'unverified_requirements': unverified,
			},
		)
		assert result.is_done and result.success is success
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await executor.aclose()


async def test_attached_upload_is_limited_to_resolved_fixture_files(tmp_path):
	client = _OwnedClient('ws://127.0.0.1', 'http://127.0.0.1:8824')
	client.check_connection = Mock()
	client.sessions['session'] = 'target'
	client.page_info = AsyncMock(return_value={'url': 'https://example.org/'})
	client._request = AsyncMock()
	allowed = tmp_path / 'fixtures'
	allowed.mkdir()
	inside, outside = allowed / 'test.txt', tmp_path / 'outside.txt'
	inside.write_text('fixture', encoding='utf-8')
	outside.write_text('other', encoding='utf-8')
	params = {'files': [str(inside)], 'backendNodeId': 15}
	with pytest.raises(ChromeScopeViolation):
		await client.send_raw('DOM.setFileInputFiles', params, 'session')
	client.fixture_upload_dir = allowed.resolve()
	await client.send_raw('DOM.setFileInputFiles', params, 'session')
	with pytest.raises(ChromeScopeViolation):
		await client.send_raw('DOM.setFileInputFiles', {**params, 'files': [str(allowed / '..' / outside.name)]}, 'session')
	client._request.assert_awaited_once_with('DOM.setFileInputFiles', params, 'session')


async def test_attached_case_uses_declared_file_then_restores_configured_directory(tmp_path, monkeypatch):
	client = _OwnedClient('ws://127.0.0.1', 'http://127.0.0.1:8824')
	client.check_connection = Mock()
	client.new_page = AsyncMock(return_value='target')
	client.close_case = AsyncMock()
	client.page_info = AsyncMock(return_value={'url': 'https://example.org/'})
	client._request = AsyncMock()
	attachment = object.__new__(ChromeAttachment)
	attachment._client = client
	attachment._browser = Mock(get_or_create_cdp_session=AsyncMock(), event_bus=Mock(dispatch=AsyncMock()), session_manager=None)
	attachment.check_connection = Mock()
	declared = tmp_path / 'eval.txt'
	sibling = tmp_path / 'other.txt'
	declared.write_text('fixture', encoding='utf-8')
	sibling.touch()
	monkeypatch.setenv('BROWSER_USE_POC_ALLOW_UPLOAD_DIR', str(tmp_path))
	await attachment.begin_case(allow_fixture_upload=True, fixture_files=[str(declared)])
	assert 'upload_file' not in attachment.excluded_tools
	assert attachment.upload_fixtures() == [str(declared)]
	client.sessions['session'] = 'target'
	await client.send_raw('DOM.setFileInputFiles', {'files': [str(declared)]}, 'session')
	with pytest.raises(ChromeScopeViolation):
		await client.send_raw('DOM.setFileInputFiles', {'files': [str(sibling)]}, 'session')
	await attachment.finish_case()
	assert 'upload_file' in attachment.excluded_tools and not attachment.upload_fixtures()
	await attachment.begin_case(allow_fixture_upload=True)
	assert set(attachment.upload_fixtures()) == {str(declared), str(sibling)}
	await attachment.finish_case()


async def test_poc_preserves_planner_result_if_answer_helper_fails(tmp_path):
	reason = 'The saved evidence meets the requirements.'
	result = ActionResult(is_done=True, success=True, extracted_content=reason)
	agent = Agent(
		task='Review results',
		llm=create_mock_llm(),
		use_judge=False,
		jev=JevSettings(jev_api_key='local-test', trace_path=tmp_path / 'trace.jsonl'),
	)
	executor = agent._jev
	assert executor is not None
	item = SimpleNamespace(
		result=[result],
		metadata=SimpleNamespace(step_number=1),
		model_output=SimpleNamespace(action=[Mock(model_dump=Mock(return_value={'finish': {}}))]),
		state=SimpleNamespace(url='https://example.org/', title='Results', dom_text=''),
	)
	executor._read_viewport_text = AsyncMock(return_value={})
	executor.helpers.answer = AsyncMock(side_effect=RuntimeError('test gateway failure'))
	try:
		await executor._finalize_current(
			cast(
				Any,
				SimpleNamespace(
					history=SimpleNamespace(history=[item]),
					task=agent.task,
					browser_session=Mock(agent_focus_target_id='tab'),
					state=SimpleNamespace(last_result=[result]),
				),
			)
		)
		executor.helpers.answer.assert_awaited_once()
		assert result.success is True and result.extracted_content == reason
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await executor.aclose()


async def test_transient_navigation_retries_the_same_bound_document(monkeypatch):
	monkeypatch.setattr(engine, 'DOCUMENT_READY_POLL', 0)
	page = {'url': 'https://example.org/', 'title': 'Loaded'}
	browser = engine._BoundBrowser(Mock())
	browser.send = AsyncMock(
		side_effect=[
			RuntimeError('Inspected target navigated or closed'),
			{'result': {'value': page}},
		]
	)
	assert await browser._read_page('current-tab') == page
	assert browser.send.await_count == 2


def test_final_observation_starts_a_fresh_recovery_window(monkeypatch):
	monkeypatch.setattr(engine.time, 'monotonic', lambda: 100.0)
	page = {'url': 'https://example.org/'}
	browser = Mock(observe=Mock(return_value=page))
	run = object.__new__(engine.BrowserUseRun)
	run._observe_failed_since = 1.0
	run._observe_failures = engine.OBSERVATION_FAILURE_LIMIT
	run._browser = browser
	run._on_event = None
	assert run._sample_with_retries('final', None) == (page, {})
	browser.observe.assert_called_once_with(cancel=None, timeout=engine.OBSERVATION_RECOVERY_TIMEOUT)
	assert browser.observe.call_args.kwargs['timeout'] >= 15
