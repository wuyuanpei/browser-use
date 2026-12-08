import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from browser_use import Agent
from browser_use.agent.jev import state
from browser_use.agent.jev.views import DelegateSubgoalParams, JevChecks, JevSettings, Observation, ScrollRegion, SubgoalRun
from browser_use.browser.views import BrowserStateSummary
from browser_use.dom.views import SerializedDOMState
from tests.ci.conftest import create_mock_llm


def viewport(text='A\nB', **changes):
	region = {'backendNodeId': 9, 'name': 'Panel', 'scrollTop': 0, 'scrollHeight': 600, 'clientHeight': 120, **changes}
	return {
		'url': 'https://example.org/',
		'title': 'Items',
		'document': 7,
		'target_id': 'tab',
		'text': text,
		'links': [],
		'scroll': [0, 0],
		'viewport': {'width': 800, 'height': 600},
		'regions': [region],
	}


def native_summary():
	return BrowserStateSummary(
		url='https://example.org/', title='Items', tabs=[], dom_state=SerializedDOMState(None, {}), screenshot='png'
	)


@pytest.mark.parametrize('mode', ['enforce', 'record'])
async def test_center_size_growth_preserves_capture_and_deferred_screenshot(monkeypatch, mode):
	views: list[dict[str, Any]] = [
		dict(viewport(), centerBackendNodeId=42, centerScroll=[0, below]) for below in (3000, 4800, 5200, 6100)
	]
	changed: dict[str, Any] = dict(views[1], text='New line')
	comparison = state._alignment_attempt(1, views[0], changed, str(changed['url']))
	assert comparison['components'] == ['text']
	assert comparison['ignored_components'] == ['centerScroll.size']
	assert comparison['center_scroll'] == {'before': [0, 3000], 'after': [0, 4800]}
	assert state._alignment(views[0]) == state._alignment(views[1])
	read = AsyncMock(side_effect=views)
	monkeypatch.setattr(state, 'read_visible_text', read)
	browser = Mock(agent_focus_target_id='tab')
	browser.get_browser_state_summary = AsyncMock(return_value=native_summary())
	browser.take_screenshot = AsyncMock(return_value=b'png')
	result = await state.capture_aligned_state(
		browser, include_recent_events=False, include_screenshot=False, alignment_mode=mode
	)
	assert result.jev_viewport == views[1] and read.await_count == 2
	assert await state.capture_deferred_screenshot(browser, result, include_regions=True) == 'cG5n'


@pytest.mark.parametrize('mode', ['enforce', 'record'])
@pytest.mark.parametrize('change', ['minor', 'large', 'nan', 'container', 'presence', 'title'])
async def test_center_position_and_document_drift(monkeypatch, mode, change):
	views: list[dict[str, Any]] = [dict(viewport(), centerBackendNodeId=42, centerScroll=[0, 3000]) for _ in range(4)]
	for n, view in enumerate(views):
		if change in ('minor', 'large'):
			top = n * (40 if change == 'minor' else 150)
			view['centerScroll'] = [top, 3000 - top]
		elif change == 'nan' and n in (1, 3):
			view['centerScroll'] = [float('nan'), 3000]
		elif change == 'container':
			view.update(centerBackendNodeId=42 + n, centerScroll=[0, 3000 + n * 1800])
		elif change == 'presence' and n in (0, 2):
			view['centerScroll'] = None
		elif change == 'title':
			view['title'] = f'{view["title"]}{n}'
	read = AsyncMock(side_effect=views)
	monkeypatch.setattr(state, 'read_visible_text', read)
	monkeypatch.setattr(state.asyncio, 'sleep', AsyncMock())
	browser = Mock()
	browser.get_browser_state_summary = AsyncMock(side_effect=[native_summary(), native_summary()])
	result = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode=mode)
	if change == 'minor' and mode == 'record':
		assert result.jev_viewport == views[1] and read.await_count == 2
		assert result.jev_alignment_drift is not None
		attempts: list[dict[str, Any]] = [result.jev_alignment_drift]
	else:
		assert isinstance(result, state.UnalignedState) and read.await_count == 4
		attempts = result.alignment_attempts
	component = {'container': 'centerBackendNodeId', 'title': 'title'}.get(change, 'centerScroll')
	for n, attempt in enumerate(attempts):
		assert attempt['components'] == [component]
		assert not attempt['ignored_components']
		if component == 'centerScroll':
			assert attempt['center_scroll'] == {
				'before': views[2 * n]['centerScroll'],
				'after': views[2 * n + 1]['centerScroll'],
			}
		else:
			assert 'center_scroll' not in attempt


@pytest.mark.parametrize('fields', [{}, {'centerScroll': None}])
async def test_links_only_drift_without_center_scroll(monkeypatch, fields):
	before = {**viewport(), **fields}
	after = {**before, 'links': [{'url': 'https://example.org/new'}]}
	assert ('centerScroll' in state._alignment(before)) == ('centerScroll' in before)
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[before, after]))
	browser = Mock()
	browser.get_browser_state_summary = AsyncMock(return_value=native_summary())
	result = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='record')
	drift = result.jev_alignment_drift
	assert result.jev_viewport == after and drift is not None and drift['components'] == ['links']
	assert 'center_scroll' not in drift


def test_region_size_remains_in_no_effect_fingerprint_but_diagnostics_do_not_change_alignment():
	before = viewport()
	after = {**viewport(scrollHeight=800, clientHeight=130), 'scrollDiagnostics': {'centerY': 90}}
	assert state._alignment(before) == state._alignment(after)
	assert state._alignment(before) != state._alignment({**after, 'links': [{'url': 'https://example.org/changed'}]})
	region = ScrollRegion(
		key='region:9', backend_node_id=9, target_id='tab', document=7, scroll_top=0, scroll_height=600, client_height=120
	)
	obs = Observation(
		step=1,
		url=before['url'],
		title='Items',
		scroll={'y': 0},
		visible_text='A\nB',
		links=[],
		candidates={},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		scroll_regions=[region],
		fingerprint='',
	)
	for change in ({'scroll_height': 800}, {'client_height': 130}):
		updated = obs.model_copy(update={'scroll_regions': [region.model_copy(update=change)]})
		assert state.fingerprint(obs) != state.fingerprint(updated)


@pytest.mark.parametrize(
	('field', 'values', 'reject'),
	[
		('name', ['Panel', 'Offers', 'Recent'], False),
		('scrollHeight', [600, 900, 1200], False),
		('clientHeight', [120, 140, 150], False),
		('backendNodeId', [9, 10, 10, 11], True),
		('scrollTop', [0, 20, 20, 40], True),
	],
)
async def test_capture_compares_region_identity_and_position(monkeypatch, field, values, reject):
	views = [viewport(**{field: v}) for v in values]
	read = AsyncMock(side_effect=views)
	monkeypatch.setattr(state, 'read_visible_text', read)
	monkeypatch.setattr(state.asyncio, 'sleep', AsyncMock())
	browser = Mock()
	browser.get_browser_state_summary = AsyncMock(side_effect=[native_summary(), native_summary()])
	result = await state.capture_aligned_state(browser, include_recent_events=False)
	if reject:
		assert isinstance(result, state.UnalignedState) and result.screenshot is None
		part = 'regions.identity' if field == 'backendNodeId' else 'regions.scroll'
		assert [a['components'] for a in result.alignment_attempts] == [[part], [part]]
		assert read.await_count == 4
	else:
		assert not result.state_error and result.screenshot == 'png' and result.jev_viewport == views[1]
		assert read.await_count == 2


async def test_explicit_pr5_capture_reads_only_the_original_text_view(tmp_path, monkeypatch):
	agent = Agent(
		task='Read items',
		llm=create_mock_llm(),
		use_judge=False,
		jev=JevSettings(
			jev_api_key='test', candidate_pipeline='pr5', screenshot_policy='always', trace_path=tmp_path / 'trace.jsonl'
		),
	)
	e = agent._jev
	assert e is not None
	browser = agent.browser_session
	session = Mock()
	session.target_id = 'tab'
	legacy = {'url': 'https://example.org/', 'text': 'Items', 'links': [], 'title': 'Items', 'centerScroll': [0, 120]}
	session.cdp_client.send.Runtime.evaluate = AsyncMock(return_value={'result': {'value': legacy}})
	monkeypatch.setattr(type(browser), 'get_or_create_cdp_session', AsyncMock(return_value=session))
	monkeypatch.setattr(type(browser), 'get_browser_state_summary', AsyncMock(return_value=native_summary()))
	try:
		summary = await e.capture_browser_state(include_recent_events=False)
		assert summary.jev_viewport == {**legacy, 'target_id': 'tab'}
		reads = session.cdp_client.send.Runtime.evaluate.await_args_list
		assert len(reads) == 2 and all(
			c.kwargs['params'] == {'expression': state.VISIBLE_TEXT_SCRIPT, 'returnByValue': True} for c in reads
		)
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await e.aclose()


async def test_failed_capture_check_and_handback_have_the_same_two_attempts(tmp_path, monkeypatch):
	trace = tmp_path / 'trace.jsonl'
	agent = Agent(
		task='Read items',
		llm=create_mock_llm(),
		use_judge=False,
		jev=JevSettings(jev_api_key='test', screenshot_policy='always', trace_path=trace, checks=JevChecks(default='enforce')),
	)
	e = agent._jev
	assert e is not None
	e.runs.append(
		SubgoalRun(
			id='sg1',
			params=DelegateSubgoalParams(objective='Read', completion='Visible', reason='Read items'),
			identity='read',
			started_step=1,
			start_url='https://example.org/',
			start_site='example.org',
			max_actions=3,
		)
	)
	browser = agent.browser_session
	monkeypatch.setattr(type(browser), 'get_browser_state_summary', AsyncMock(side_effect=[native_summary(), native_summary()]))
	monkeypatch.setattr(type(browser), 'get_or_create_cdp_session', AsyncMock(side_effect=RuntimeError('No history in fixture')))
	monkeypatch.setattr(
		state,
		'read_visible_text',
		AsyncMock(
			side_effect=[
				viewport(),
				viewport('A\nC', name='Offers', scrollHeight=700),
				viewport('A\nC', name='Offers', scrollHeight=700),
				viewport('A\nC', backendNodeId=10),
			]
		),
	)
	monkeypatch.setattr(state.asyncio, 'sleep', AsyncMock())
	try:
		summary = await e.capture_browser_state(include_recent_events=False)
		assert isinstance(summary, state.UnalignedState)
		await e.route(agent, summary)
		events = [json.loads(line) for line in trace.read_text('utf8').splitlines()]
		check = next(r for r in events if r['event'] == 'check' and r['name'] == 'snapshot_alignment')
		back = next(r for r in events if r['event'] == 'handback')
		assert back['reason'] == 'unsupported_page'
		assert (
			back['alignment_attempts']
			== check['alignment_attempts']
			== [
				{
					'attempt': 1,
					'components': ['text'],
					'ignored_components': ['regions.name', 'regions.size'],
					'text': {'before_changed_lines': 1, 'after_changed_lines': 1},
				},
				{
					'attempt': 2,
					'components': ['regions.identity'],
					'ignored_components': [],
					'text': {'before_changed_lines': 0, 'after_changed_lines': 0},
				},
			]
		)
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await e.aclose()


@pytest.mark.parametrize('deferred', [False, True])
async def test_screenshot_internal_type_error_is_propagated_once(monkeypatch, deferred):
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(return_value=viewport()))
	capture = AsyncMock(side_effect=TypeError('internal screenshot error'))
	browser = Mock(agent_focus_target_id='tab', take_screenshot=capture, get_browser_state_summary=capture)
	with pytest.raises(TypeError, match='internal screenshot error'):
		if deferred:
			summary = native_summary()
			summary.jev_viewport = viewport()
			await state.capture_deferred_screenshot(browser, summary, include_regions=True, screenshot_format='jpeg')
		else:
			await state.capture_aligned_state(browser, include_recent_events=False, screenshot_format='jpeg')
	capture.assert_awaited_once()
