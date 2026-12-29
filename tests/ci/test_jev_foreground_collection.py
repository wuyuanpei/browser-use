"""Trace a detail from an actual click to the next System1 request and the original capture."""

import json
from unittest.mock import AsyncMock

import pytest

from browser_use.agent.jev import decision, state
from browser_use.agent.jev.views import DelegateSubgoalParams, JevSettings, SubgoalRun
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_browser as _browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _server  # noqa: F401
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_executor import close_driver, routed
from tests.ci.test_jev_finish_evidence import events, offline_agent
from tests.ci.test_jev_latency_phase1 import _make_node, _make_summary
from tests.ci.test_jev_research import mail_click, observation


async def test_same_url_detail_open_collect_and_next_request(jev_browser, httpserver, tmp_path):
	images = ''.join(
		f'<img width="225" height="220" src="data:image/svg+xml,%3Csvg%20xmlns=%22http://www.w3.org/2000/svg%22%3E%3C/svg%3E#{i}">'
		for i in range(6)
	)
	url = serve_page(
		httpserver,
		'/posts',
		f"""
		<nav>Background recommendations</nav><video width="320" height="240"></video>
		<button onclick="document.querySelector('section').hidden=false">Read details</button>
		<section hidden role="dialog" data-item-id="item7" style="position:fixed;inset:10%;background:white;z-index:10">
			<button aria-label="关闭">关闭</button><button>关闭自动连播 K</button>
			<h2>Trip journal</h2><p>Rain delayed the last train by twenty minutes.</p><div>1/6</div>
			<div style="overflow:hidden;width:225px;white-space:nowrap">{images}</div>
		</section>""",
	)
	await jev_browser.navigate_to(url)
	fake = FakeJev(
		httpserver, [{'operation': 'CLICK', 'target': 'Read details'}, {'operation': 'COLLECT'}, {'operation': 'STEP_DONE'}]
	)
	agent = make_agent(
		'Open the journal and collect the delay.',
		[],
		JevSettings(
			jev_api_key='test',
			jev_base_url=httpserver.url_for('/'),
			context_mode='aligned',
			screenshot_policy='off',
			candidate_pipeline='extended',
			trace_path=tmp_path / 'trace.jsonl',
			capture_dir=tmp_path,
		),
		browser_session=jev_browser,
	)
	ex = agent._jev
	assert ex is not None
	try:
		delegated = await ex.delegate(
			DelegateSubgoalParams(objective='Read the journal', completion='Saved the time delay', reason='Open the detail'),
			jev_browser,
		)
		assert not delegated.error
		for _ in range(3):
			await routed(agent)
		assert not fake.errors and len(fake.requests) == 3
		(record,) = ex.captures.records
		projection = record.foreground_projection
		assert projection is not None and projection.close_control_key
		assert 'Background' in record.text and 'Background' not in projection.body
		assert projection.media_note == 'carousel 1/6'
		disk = json.loads(ex.captures.path(record).read_text(encoding='utf8'))
		assert 'foreground_projection' not in disk and disk['text'] == record.text
		sent = fake.requests[-1]['state']
		assert sent['research']['collected_pages'][0]['summary'] == projection.summary
		assert 'twenty minutes' in projection.summary and 'Background' not in projection.summary
		assert sent['segment_actions'][0]['collected_capture'] == record.id
		assert sent['segment_actions'][0]['collected_object'] == 'o1'
		assert events(tmp_path, 'capture')[0]['media_stub']['carousel_indicator'] == '1/6'
		assert events(tmp_path, 'foreground_observed')[0]['close_control_key'] == projection.close_control_key
	finally:
		await close_driver(agent)


@pytest.mark.parametrize('mismatch', ['stale', 'target', 'document', 'url', 'drift', 'text', 'links', 'object', 'disabled'])
async def test_collect_rejects_mixed_observations(tmp_path, monkeypatch, mismatch):
	if mismatch == 'disabled':
		monkeypatch.setenv('JEV_WAVE4_COLLECTION', '0')
	agent = offline_agent(tmp_path, monkeypatch)
	ex = agent._jev
	assert ex is not None
	try:
		summary = _make_summary(text='Background and original detail')
		view = summary.jev_viewport
		assert view is not None
		view['foregroundDiagnostics'] = {
			'body': 'A separate detail with substantial text',
			'objectIdentity': 'id:x',
			'rootBackendNodeId': 15,
		}
		obs = observation(summary.url, view['text'])
		obs.step = ex.step
		obs.foreground_state = state.foreground_state(summary, [])
		assert obs.foreground_state is not None
		ex.last_observation = obs
		ex._routed_observation = summary
		ex._routed_target = (obs.step, view['target_id'])
		if mismatch == 'stale':
			obs.step -= 1
		elif mismatch == 'target':
			ex._routed_target = (obs.step, 'another-tab')
		elif mismatch == 'document':
			view['document'] += 1
		elif mismatch == 'url':
			summary.url += '#another'
		elif mismatch == 'drift':
			summary.jev_alignment_drift = {'components': ['links']}
		elif mismatch == 'text':
			view['text'] = 'Updated'
		elif mismatch == 'object':
			view['foregroundDiagnostics']['objectIdentity'] = 'id:y'
		elif mismatch == 'links':
			view['links'] = [{'text': 'Another item', 'url': 'https://example.org/'}]
		fresh = AsyncMock(return_value={'url': summary.url, 'title': 'Fresh', 'text': 'Newly observed text', 'links': []})
		monkeypatch.setattr(ex, '_read_viewport_text', fresh)
		monkeypatch.setattr(ex.helpers, 'summary', AsyncMock(return_value='Summary'))
		await ex.collect(agent.browser_session)
		(record,) = ex.captures.records
		assert record.foreground_projection is None
		assert record.text == ('Newly observed text' if mismatch == 'stale' else obs.visible_text)
		assert fresh.await_count == int(mismatch == 'stale')
	finally:
		await close_driver(agent)


@pytest.mark.parametrize('registered', [True, False])
async def test_planner_only_keeps_registered_live_skill_indices(tmp_path, monkeypatch, registered):
	agent = offline_agent(tmp_path, monkeypatch)
	ex = agent._jev
	assert ex and ex.skills and ex.planner_context
	try:
		summary = _make_summary()
		summary.dom_state.selector_map = {
			0: _make_node(node_id=1, tag_name='textarea'),
			7: _make_node(node_id=7, tag_name='div'),
		}
		assert summary.jev_viewport
		ex._routed_observation = summary
		ex.planner_context.page = (summary.url, summary.jev_viewport['text'])
		if not registered:
			monkeypatch.delitem(agent.tools.registry.registry.actions, 'skill_element')
		raw = 'Current tab: T1\nInteractive elements:\n[0]<textarea>Editor\n[7]<div>Other\n[42]<table>Stale'
		prompt = ex.render_planner_state('Inspect', '', raw)
		assert ('[0]' in prompt) is registered
		assert '[7]' not in prompt and '[42]' not in prompt
	finally:
		await close_driver(agent)


async def test_same_url_openings_need_the_same_confirmed_object_not_a_later_detail(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch)
	ex = agent._jev
	assert ex is not None
	try:
		summary = _make_summary(text='Shared shell and identical visible text')
		view = summary.jev_viewport
		assert view is not None
		run = SubgoalRun(
			id='sg1',
			params=DelegateSubgoalParams(objective='Open', completion='Saved', reason='Read'),
			identity='open',
			max_actions=12,
			started_step=1,
			start_url=summary.url,
			start_site='example.com',
		)
		ex.runs.append(run)
		prior = observation(summary.url, 'List')
		prior.scroll = {'y': 0}
		monkeypatch.setattr(ex, '_read_viewport_text', AsyncMock(return_value=view))
		for step, opened, saved in [(2, 'a', 'a'), (4, 'b', 'b'), (6, 'c', 'd'), (8, 'd', 'd')]:
			agent.state.n_steps = step
			click = mail_click(1, step - 1, n=step // 2)
			click.url_before = summary.url
			click.url_after = None
			run.actions.append(click)
			ex.task_actions.append(click)
			ex.pending_record = click
			prior.step = step - 1
			obs = observation(summary.url, view['text'])
			obs.step = step
			obs.fingerprint = f'item-{step}'
			obs.scroll = {'y': 0}
			view['foregroundDiagnostics'] = {
				'rootBackendNodeId': 50,
				'body': 'Identical detail with comparable text',
				'objectIdentity': opened,
			}
			obs.foreground_state = state.foreground_state(summary, [])
			await ex._complete_record(run, obs, summary, prior)
			view['foregroundDiagnostics']['objectIdentity'] = saved
			obs.foreground_state = state.foreground_state(summary, [])
			ex._routed_target = (step, view['target_id'])
			ex._routed_observation = summary
			ex.last_observation = obs
			await ex.collect(agent.browser_session)
			prior = obs
		receipts = ex._build_action_receipts()
		rows = [decision.action_state(a, receipts=receipts) for a in run.actions]
		assert [row.get('collected_capture') for row in rows] == ['p1', 'p2', None, None]
		assert [row.get('collected_object') for row in rows] == ['o1', 'o2', None, None]
		assert len(ex.captures.records) == 3
	finally:
		await close_driver(agent)
