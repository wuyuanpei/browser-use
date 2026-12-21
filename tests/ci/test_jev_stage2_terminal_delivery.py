"""Stage 2 tests: decoupled JEV_FINISH_ANSWER in legacy mode and opt-in compact Answer DOM preserving field evidence."""

from unittest.mock import AsyncMock

from browser_use import Agent
from browser_use.agent.jev.views import JevSettings
from browser_use.llm.deepseek.chat import ChatDeepSeek
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import make_agent, planner_action


def test_finish_answer_legacy_prompt_and_planner_max_tokens_cap(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1')
	# 1) Default JevSettings raises planner_max_tokens from 2048 -> 4096 when JEV_FINISH_ANSWER=1
	ds_default = ChatDeepSeek(model='deepseek-chat', api_key='test-key', max_tokens=None)
	agent_default = Agent(
		task='Check page',
		llm=ds_default,
		jev=JevSettings(context_mode='legacy', jev_api_key='test', trace_path=tmp_path / 't1.jsonl'),
		use_vision=False,
	)
	assert agent_default._jev is not None
	assert agent_default._jev._finish_answer is True
	assert agent_default._jev.planner_context is None
	assert getattr(agent_default.llm, 'max_tokens', None) == 4096
	# Legacy prompt includes finish answer guidance without referencing non-existent [[p1.2]] link_refs
	sys_text = str(agent_default._message_manager.system_prompt.content)
	assert 'Put the complete response in answer' in sys_text
	assert '"answer":"..."' in sys_text
	assert '[[p1.2]]' not in sys_text

	# 2) Explicit custom planner_max_tokens is respected
	ds_custom = ChatDeepSeek(model='deepseek-chat', api_key='test-key', max_tokens=None)
	agent_custom = Agent(
		task='Check page',
		llm=ds_custom,
		jev=JevSettings(
			context_mode='legacy',
			jev_api_key='test',
			planner_max_tokens=1024,
			trace_path=tmp_path / 't2.jsonl',
		),
		use_vision=False,
	)
	assert getattr(agent_custom.llm, 'max_tokens', None) == 1024


async def test_legacy_finish_answer_direct_delivery_and_fallback_in_chromium(jev_browser, httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1')
	url = serve_page(
		httpserver,
		'/scholar-done',
		'<h1>Scholar Ready</h1><p>Result confirmed on page.</p>',
	)
	fake = FakeJev(httpserver, [])
	direct_answer = f'Confirmed on {url}: Result confirmed on page.'
	agent = make_agent(
		f'Open {url} and confirm the message.',
		[
			planner_action(
				'finish',
				success=True,
				reason='Observed page text.',
				answer=direct_answer,
			)
		],
		JevSettings(
			context_mode='legacy',
			screenshot_policy='off',
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local',
			trace_path=tmp_path / 'trace.jsonl',
		),
		browser_session=jev_browser,
	)
	ex = agent._jev
	assert ex is not None and ex._finish_answer is True and ex.planner_context is None
	answer_spy = AsyncMock(side_effect=AssertionError('Answer helper should not be called on direct finish'))
	monkeypatch.setattr(ex.helpers, 'answer', answer_spy)

	history = await agent.run(max_steps=4)
	assert not fake.errors and history.is_successful()
	assert history.final_result() == direct_answer
	# Offline provenance is still preserved for independent evaluation
	assert ex.final_browser_observation is not None
	assert 'Scholar Ready' in ex.final_browser_observation.dom_text
	answer_spy.assert_not_awaited()


async def test_compact_answer_dom_preserves_single_screen_form_values_and_raw_offline_provenance(
	jev_browser, httpserver, tmp_path, monkeypatch
):
	monkeypatch.delenv('JEV_FINISH_ANSWER', raising=False)
	url = serve_page(
		httpserver,
		'/single-screen-scholar',
		"""
		<div class="outer-wrapper"><div class="inner-wrapper">
			<label>包含全部检索词</label>
			<input id="advanced-search-all" type="text" value="浏览器操控" />
		</div></div>
		<div class="outer-wrapper"><div class="inner-wrapper">
			<label>开始年份</label>
			<input id="advanced-search-year-start" type="text" value="2010" />
		</div></div>
		<div class="outer-wrapper">
			<input id="lang-zh" type="radio" name="lang" checked /><span>中文</span>
			<a id="help-link" href="https://example.test/help">检索帮助</a>
		</div>
		""",
	)
	captured_payloads: list[dict] = []

	async def capture_answer(payload, **_kwargs):
		captured_payloads.append(payload)
		return 'Form verified.'

	agent = make_agent(
		f'Open {url} and confirm filled values.',
		[planner_action('finish', success=True, reason='Verified filled form.')],
		JevSettings(
			context_mode='legacy',
			screenshot_policy='off',
			compact_answer_dom=True,
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local',
			trace_path=tmp_path / 'trace.jsonl',
		),
		browser_session=jev_browser,
	)
	ex = agent._jev
	assert ex is not None and ex.compact_answer_dom is True
	monkeypatch.setattr(ex.helpers, 'answer', capture_answer)

	history = await agent.run(max_steps=4)
	assert history.is_successful()
	assert len(captured_payloads) == 1
	online_dom = captured_payloads[0]['final_browser_observation']['dom_text']
	assert ex.final_browser_observation is not None
	offline_dom = ex.final_browser_observation.dom_text

	# 1) Offline provenance stays full raw indexed DOM (with [n] and id=) for benchmark/evaluation.py
	assert 'id=advanced-search-all' in offline_dom
	assert '/>' in offline_dom

	# 2) Online Answer payload uses compact component DOM (no id=, shorter) YET preserves all form values, radio checked, and link!
	assert len(online_dom) < len(offline_dom)
	assert 'id=advanced-search-all' not in online_dom
	assert 'value=浏览器操控' in online_dom
	assert 'value=2010' in online_dom
	assert 'checked=true' in online_dom
	assert '检索帮助' in online_dom
