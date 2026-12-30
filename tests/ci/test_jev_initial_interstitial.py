"""Exercise the real step entry and bracketed capture with a clock and a local tab."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from browser_use.agent.jev import service, state
from browser_use.agent.jev.views import JevSettings
from browser_use.agent.views import AgentStepInfo
from browser_use.dom.views import SerializedDOMState
from tests.ci.jev_support import browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _server  # noqa: F401
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_alignment import native_summary, viewport
from tests.ci.test_jev_execution_guardrails import _make_node
from tests.ci.test_jev_executor import close_driver

JUMP = 'https://start.example.test/empty'
HOME = 'https://app.example.test/dashboard'


@pytest.fixture
async def transition(tmp_path, monkeypatch, request):
	wave4, skills = getattr(request, 'param', ('1', '1'))
	monkeypatch.setenv('JEV_SKILLS', skills)
	monkeypatch.setenv('JEV_WAVE4_COLLECTION', wave4)
	clock = SimpleNamespace(elapsed=0.0, waits=[], after_sleep=None)
	monkeypatch.setattr(service, 'monotonic', lambda: clock.elapsed)
	settings = JevSettings(context_mode='aligned', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl', capture_dir=tmp_path)
	agent = make_agent('Read inbox', [], settings)
	browser = agent.browser_session
	browser.agent_focus_target_id = 'tab'
	page: dict[str, Any] = dict(viewport(''), url=JUMP, title='Workspace')
	summaries = []

	async def sleep(seconds):
		clock.waits.append(seconds)
		clock.elapsed += seconds
		if clock.after_sleep:
			clock.after_sleep()

	async def native(_session, **kwargs):
		summary = native_summary()
		summary.url = page['url']
		summary.title = page['title']
		summary.screenshot = f'image-{len(summaries)}'
		summary.state_error = page.get('error')
		summary.is_pdf_viewer = page.get('pdf', False)
		if page.get('controls'):
			summary.dom_state = SerializedDOMState(None, {1: _make_node('button', node_id=1)})
		summaries.append(summary)
		return summary

	monkeypatch.setattr(service, 'asyncio', SimpleNamespace(sleep=sleep, timeout=asyncio.timeout))
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=lambda *_a, **_kw: page.copy()))
	monkeypatch.setattr(type(browser), 'get_browser_state_summary', native)
	cdp = Mock()
	probe = AsyncMock(side_effect=lambda **_: {'result': {'value': page.copy()}})
	cdp.cdp_client.send.Runtime.evaluate = probe
	monkeypatch.setattr(type(browser), 'get_or_create_cdp_session', AsyncMock(return_value=cdp))
	try:
		yield SimpleNamespace(agent=agent, ex=agent._jev, clock=clock, page=page, summaries=summaries, probe=probe)
	finally:
		await close_driver(agent)


@pytest.mark.parametrize(
	('delay', 'url'), [(0, 'http://localhost:8080/'), (4.2, JUMP), (0, 'https://another.test/arbitrary?tab=1#page')]
)
async def test_recover_before_first_skill_action_models_and_planner(transition, monkeypatch, delay, url):
	t = transition
	t.page['url'] = url

	async def probe(**kwargs):
		if t.clock.elapsed >= delay:
			t.page.update(url=HOME, document=9, title='Inbox', text='收件箱 3', controls=True)
		return {'result': {'value': t.page.copy()}}

	t.probe.side_effect = probe
	update = AsyncMock(wraps=t.agent._update_action_models_for_page)
	monkeypatch.setattr(t.agent, '_update_action_models_for_page', update)
	opening = AsyncMock()
	monkeypatch.setattr(t.ex.skills, 'start', opening)
	summary = await t.agent._prepare_context(AgentStepInfo(0, 8))
	assert len(t.summaries) == 2 and summary is t.summaries[1]
	assert summary.dom_state is not t.summaries[0].dom_state and summary.screenshot == 'image-1'
	assert summary.url == HOME and summary.jev_viewport['text'] == '收件箱 3'
	assert t.clock.waits == ([1.5, 1.5, 1.5] if delay else [])
	update.assert_awaited_once_with(HOME)
	await t.ex.route(t.agent, summary)
	opening.assert_awaited_once_with(summary)
	assert t.ex.planner_context.page == (HOME, '收件箱 3')
	assert not t.ex.task_actions


@pytest.mark.parametrize(
	('budget', 'step_left', 'waits'),
	[(None, 90, [1.5] * 4), (62, 90, [1.5, 0.5]), (59, 90, []), (200, 1, [1]), (200, 0, [])],
)
async def test_timeout_respects_task_reserve_and_step_deadline(transition, tmp_path, monkeypatch, budget, step_left, waits):
	t = transition
	t.page.update(text='Workspace\n正在加载…')
	t.ex.settings.time_budget_seconds = budget
	t.ex.settings.wrap_up_seconds = 60
	t.ex.settings.answer_reserve_seconds = 10
	t.agent.settings.step_timeout = 90
	t.agent.step_start_time = 100
	monkeypatch.setattr('browser_use.agent.service.time', SimpleNamespace(time=lambda: 190 - step_left))
	summary = await t.agent._prepare_context(AgentStepInfo(0, 8))
	assert t.clock.waits == waits
	assert summary is t.summaries[0] and not summary.state_error and not t.ex.task_actions
	rows = [json.loads(line) for line in (tmp_path / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
	assert [r['elapsed'] for r in rows if r['event'] == 'initial_interstitial_timeout'] == ([sum(waits)] if waits else [])
	assert not any(r['event'] == 'finish_answer' for r in rows)
	if not waits:
		t.probe.assert_not_awaited()


@pytest.mark.parametrize(
	'changes',
	[
		{'url': 'about:blank'},
		{'url': 'https://example.org/', 'text': 'Read this static page.'},
		{'url': 'chrome://settings/'},
		{'url': 'data:text/plain,hello'},
		{'url': 'file:///local.html'},
		{'url': 'https:///missing'},
		{'url': 'http://host:invalid/'},
		{'title': 'Login'},
		{'title': 'Access denied'},
		{'text': '纯文本正文'},
		{'text': '没有找到结果'},
		{'text': '扫码登录'},
		{'title': '账号登录'},
		{'text': '请输入验证码'},
		{'title': 'ERR_CONNECTION_RESET'},
		{'error': 'Cannot capture'},
		{'controls': True},
		{'pdf': True},
	],
)
async def test_stable_page_or_error_is_never_held(transition, changes):
	t = transition
	t.page.update(changes)
	assert (await t.agent._prepare_context()) is t.summaries[0]
	assert not t.clock.waits
	t.probe.assert_not_awaited()


@pytest.mark.parametrize('change', ['tab', 'login', 'controls', 'content', 'url', 'document'])
async def test_refresh_on_focus_change_or_same_url_content(transition, change):
	t = transition

	def changed():
		if change == 'tab':
			t.agent.browser_session.agent_focus_target_id = 'other'
			t.page.update(target_id='other')
		elif change == 'url':
			t.page.update(url=HOME)
		elif change == 'document':
			t.page.update(document=15)
		elif change == 'controls':
			t.page.update(controls=True)
		else:
			t.page.update(text='扫码登录' if change == 'login' else '收件箱')

	t.clock.after_sleep = changed
	summary = await t.agent._prepare_context()
	assert len(t.summaries) == 2 and summary is t.summaries[1] and t.clock.waits == [1.5]
	assert summary.jev_viewport == t.page


async def test_redirect_during_last_sleep_uses_current_tab_without_extending_budget(transition, monkeypatch):
	t = transition
	browser = t.agent.browser_session
	monkeypatch.setattr(type(browser), 'get_focused_target', lambda _: SimpleNamespace(url=t.page['url']))

	def redirect():
		if t.clock.elapsed >= 5.5:
			t.page.update(url=HOME, document=9, title='Inbox', text='收件箱')

	t.clock.after_sleep = redirect
	summary = await t.agent._prepare_context()
	assert summary.url == HOME and summary.jev_viewport == t.page
	assert t.clock.elapsed == 6 and len(t.summaries) == 2


@pytest.mark.parametrize('interrupt', ['stopped', 'paused', 'cancel'])
async def test_stop_pause_and_cancellation_interrupt_wait(transition, interrupt):
	t = transition

	def stop():
		if interrupt == 'cancel':
			raise asyncio.CancelledError
		setattr(t.agent.state, interrupt, True)

	t.clock.after_sleep = stop
	with pytest.raises(asyncio.CancelledError if interrupt == 'cancel' else InterruptedError):
		await t.agent._prepare_context()
	assert t.clock.waits == [1.5] and len(t.summaries) == 1


@pytest.mark.parametrize('transition', [('0', '1'), ('1', '0'), ('1', '1')], indirect=True)
async def test_recapture_already_planned_and_disabled_paths_do_not_poll(transition):
	t = transition
	await t.ex.capture_browser_state(include_recent_events=False)
	t.probe.assert_not_awaited()
	if t.ex.wave4_collection and t.ex.skills:
		t.ex.skills.opening = 'already planned'
	await t.agent._prepare_context()
	t.probe.assert_not_awaited()
	assert not t.clock.waits


async def test_blank_page_only_waits_on_the_first_step_of_each_task(transition):
	t = transition
	t.agent.state.n_steps = 3
	await t.agent._prepare_context()
	t.probe.assert_not_awaited()
	assert not t.clock.waits

	t.ex.on_new_task()
	await t.agent._prepare_context()
	assert t.clock.waits == [1.5] * 4


async def test_probe_detects_a_visible_control_even_before_text(jev_browser, httpserver):
	url = serve_page(httpserver, '/jump', '<input hidden>')
	await jev_browser.navigate_to(url)
	initial = await browser_eval(jev_browser, service._INTERSTITIAL_VIEW)
	assert initial['url'] == url and not initial['text'] and not initial['controls']
	await browser_eval(jev_browser, 'document.querySelector("input").hidden = false')
	assert (await browser_eval(jev_browser, service._INTERSTITIAL_VIEW))['controls']
