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
from tests.ci.jev_support import browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _server  # noqa: F401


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


def _detail_view(**changes) -> dict[str, Any]:
	return {
		**viewport(),
		'foregroundDiagnostics': {
			'rootBackendNodeId': 71,
			'objectIdentity': 'id:123',
			'body': 'Title\nThe full post',
			'closeBackendNodeId': 72,
			**changes,
		},
	}


@pytest.mark.parametrize(
	'change',
	[
		{'rootBackendNodeId': 111},
		{'body': 'changed'},
		{'objectIdentity': 'id:333'},
		{'closeBackendNodeId': 73},
		{'gallerySize': 6},
		{'box': [0, 0, 123, 456]},
	],
)
async def test_foreground_drift_only_discards_the_projection(monkeypatch, change):
	before, after = _detail_view(), _detail_view(**change)
	assert state.viewport_aligned(before, after)
	assert not state.viewport_aligned(before, {**after, 'url': 'https://example.org/another'})
	assert not state._foreground_stable(before, {**before, 'document': 8})
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[before, after]))
	browser = Mock(agent_focus_target_id='tab', get_browser_state_summary=AsyncMock(return_value=native_summary()))
	got = await state.capture_aligned_state(browser, include_recent_events=False, include_foreground=True)
	assert got.jev_viewport is not None and got.jev_alignment_drift is None and not got.state_error
	assert ('foregroundDiagnostics' in got.jev_viewport) is ('box' in change)
	assert 'foregroundDiagnostics' in after


@pytest.mark.parametrize('changed', [False, True])
async def test_reusing_a_delegate_rechecks_foreground_without_changing_cached_dom(monkeypatch, tmp_path, changed):
	settings = JevSettings(context_mode='aligned', jev_api_key='offline', trace_path=tmp_path / 'trace.jsonl')
	agent = Agent(task='Read an item', llm=create_mock_llm([]), use_judge=False, jev=settings)
	executor = agent._jev
	assert executor is not None
	try:
		cached = native_summary()
		cached.jev_viewport = _detail_view()
		live = _detail_view(objectIdentity='id:456') if changed else _detail_view()
		browser = Mock(agent_focus_target_id='tab')
		agent.browser_session = browser
		monkeypatch.setattr(executor, '_read_viewport_text', AsyncMock(return_value=live))
		reused = await executor._try_reuse_delegate_state(cached, include_screenshot=False)
		assert reused and reused.jev_viewport is not None and reused.dom_state is cached.dom_state
		assert ('foregroundDiagnostics' in reused.jev_viewport) is not changed
		assert 'foregroundDiagnostics' in cached.jev_viewport
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await executor.aclose()


_OVERLAY = '<section role="dialog" data-item-id="abc" style="position:fixed;inset:10%;background:white;z-index:10;padding:10px">'
_DETAIL = '<h2>Topic #1</h2><p>Confirmed details and substantive body text.</p>'


async def test_foreground_current_click_and_media_are_scoped_to_the_detail(jev_browser, httpserver):
	images = ''.join(
		f'<img style="width:210px;height:210px" src="data:image/svg+xml,%3Csvg%20xmlns=%22http://www.w3.org/2000/svg%22%3E%3C/svg%3E#{i}">'
		for i in range(6)
	)
	url = serve_page(
		httpserver,
		'/overlay',
		f"""
		<nav>Background recommendations</nav><video width="320" height="240"></video>
		<button>关闭</button>
		{_OVERLAY}
			<button>关闭</button><button>关闭自动连播 K</button>
			{_DETAIL}<div>1/6</div>
			<div style="overflow:hidden;width:210px;white-space:nowrap">{images}</div>
			<p style="display:none">Hidden text</p><aside>Unrelated recommendation<video width="180" height="130"></video></aside>
		</section>
	""",
	)
	await jev_browser.navigate_to(url)
	normal = await state.read_visible_text(jev_browser)
	assert 'foregroundDiagnostics' not in normal
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False, include_foreground=True)
	assert summary.jev_viewport is not None
	assert state.viewport_aligned(normal, summary.jev_viewport)
	assert 'Background recommendations' in summary.jev_viewport['text']
	settings = JevSettings(jev_api_key='offline', candidate_pipeline='extended')
	obs = await state.observe(jev_browser, summary, settings, 1)
	clicks = obs.candidates['CLICK']
	detail = state.foreground_state(summary, clicks)
	assert detail and detail.object_identity == 'id:abc'
	assert 'Confirmed details' in detail.body and 'Background' not in detail.body and 'Hidden text' not in detail.body
	assert 'Unrelated' not in detail.body and detail.gallery_size == 6 and not detail.has_video and detail.large_images == 1
	player = next(c for c in clicks if '关闭自动连播 K' in c.name)
	assert detail.close_control_key and detail.close_control_key != player.key
	without_close = state.foreground_state(summary, [c for c in clicks if c.key != detail.close_control_key])
	assert without_close and without_close.close_control_key is None
	await browser_eval(jev_browser, "document.querySelector('section button').remove()")
	updated = await state.capture_aligned_state(jev_browser, include_recent_events=False, include_foreground=True)
	next_obs = await state.observe(jev_browser, updated, settings, 2)
	without_button = state.foreground_state(updated, next_obs.candidates['CLICK'])
	assert without_button and without_button.close_control_key is None


async def test_foreground_ignores_ordinary_pages_and_blocking_layers(jev_browser, httpserver):
	url = serve_page(httpserver, '/gated', _DETAIL)
	await jev_browser.navigate_to(url)
	plain = await state.read_visible_text(jev_browser)
	assert await state.read_visible_text(jev_browser, include_foreground=True) == plain
	for fragment in [
		'',
		'<h2>扫码登录</h2>',
		'<p>Cookie consent</p>',
		'<h1>确认删除</h1>',
		'<input type=password>',
		'<iframe sandbox srcdoc="<p>Other origin</p>"></iframe>',
		'<section role="dialog">Another modal</section>',
	]:
		html = _OVERLAY + (fragment + _DETAIL if fragment else '') + '<button>关闭</button></section>'
		await browser_eval(jev_browser, 'document.body.innerHTML = ' + json.dumps(html))
		view = await state.read_visible_text(jev_browser, include_foreground=True)
		assert view['url'] == url and 'foregroundDiagnostics' not in view, fragment


async def test_scrollable_overlay_sharing_the_center_node_preserves_scope(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/self-scroll',
		"""
		<section role="dialog" style="position:fixed;inset:10%;overflow:auto;background:white">
			<button>关闭</button><a rel="bookmark" href="/items/345">Topic details</a>
			<p>First paragraph in the current viewport.</p>
			<video width="320" height="240"></video><div style="height:3000px">Scrollable text</div>
			<p>Unseen footer</p>
		</section>
	""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False, include_foreground=True)
	view = summary.jev_viewport
	assert view is not None
	detail = state.foreground_state(summary, [])
	assert detail is not None and detail.root_backend_id == view['centerBackendNodeId']
	assert detail.object_identity == 'path:/items/345' and detail.has_video
	assert 'First paragraph' in detail.body and 'Unseen footer' not in detail.body


async def test_foreground_never_replaces_normal_read_on_failure_or_background_shell(jev_browser, httpserver):
	url = serve_page(httpserver, '/plain-shell', f'<main style="position:fixed;inset:0">{_DETAIL}</main>')
	await jev_browser.navigate_to(url)
	plain = await state.read_visible_text(jev_browser)
	assert plain['url'] == url and 'Confirmed details' in plain['text']
	assert await state.read_visible_text(jev_browser, include_foreground=True) == plain
	await browser_eval(jev_browser, """document.querySelector('main').setAttribute('data-object-id', '289'); true""")
	with_detail = await state.read_visible_text(jev_browser, include_foreground=True)
	assert with_detail['foregroundDiagnostics']['objectIdentity'] == 'id:289'
	await browser_eval(jev_browser, """document.querySelector('main').setAttribute('data-item-id', 'other'); true""")
	assert await state.read_visible_text(jev_browser, include_foreground=True) == plain
	await browser_eval(
		jev_browser, """document.querySelector('main').querySelectorAll = () => {throw new Error('no access')}; true"""
	)
	assert await state.read_visible_text(jev_browser, include_foreground=True) == plain


async def test_foreground_identity_comes_from_the_layer_not_the_location(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/identity',
		f'<section role="dialog" style="position:fixed;inset:10%"><button>关闭</button>{_DETAIL}</section>',
	)
	await jev_browser.navigate_to(url)
	await browser_eval(
		jev_browser, """history.replaceState(null, '', '?' + new URLSearchParams({modal_id: 'untrusted'})); true"""
	)
	anonymous = await state.read_visible_text(jev_browser, include_foreground=True)
	assert anonymous['foregroundDiagnostics']['objectIdentity'] is None
	await browser_eval(
		jev_browser,
		"""document.querySelector('section').insertAdjacentHTML('beforeend', '<a rel="canonical" href="/record/72">Details</a>'); true""",
	)
	linked = await state.read_visible_text(jev_browser, include_foreground=True)
	assert linked['foregroundDiagnostics']['objectIdentity'] == 'path:/record/72'
	await browser_eval(jev_browser, """document.querySelector('a').href = 'https://elsewhere.test/record/72'; true""")
	foreign = await state.read_visible_text(jev_browser, include_foreground=True)
	assert foreign['foregroundDiagnostics']['objectIdentity'] is None


async def test_incomplete_cdp_overlay_nodes_leave_viewport_and_regions_intact():
	browser = Mock()
	session = Mock(target_id='tab')
	browser.get_or_create_cdp_session = AsyncMock(return_value=session)
	payload = _detail_view()
	payload['regions'][0].pop('backendNodeId')
	items = [{'value': json.dumps(payload)}, {'value': None}, {'value': {'backendNodeId': 9}}]
	session.cdp_client.send.Runtime.evaluate = AsyncMock(return_value={'result': {'deepSerializedValue': {'value': items}}})
	got = await state.read_visible_text(browser, include_foreground=True)
	assert got == {**viewport(), 'centerBackendNodeId': None}
