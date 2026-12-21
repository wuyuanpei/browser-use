"""Stage 2 tests: decoupled JEV_FINISH_ANSWER in legacy mode and opt-in compact Answer DOM preserving field evidence."""

import re
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from browser_use import Agent
from browser_use.agent.jev.helpers import AnswerReply, ModelHelpers
from browser_use.agent.jev.views import ActionRecord, JevSettings
from browser_use.benchmark.models import runtime_settings
from browser_use.dom.views import SerializedDOMState
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.llm.views import ChatInvokeCompletion
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import make_agent, planner_action
from tests.ci.test_jev_research import observation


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


def test_benchmark_phase1_max_tokens_policy_respects_finish_answer_and_explicit_override(monkeypatch):
	monkeypatch.setenv('PLANNER_API_KEY', 'sk-test')
	monkeypatch.setenv('TEXT_MODEL_API_KEY', 'sk-test')
	monkeypatch.setenv('TYPESAFE_API_KEY', 'ts-test')
	monkeypatch.setenv('BROWSER_USE_BENCHMARK_JEV_LATENCY_BUNDLE', 'phase1')
	monkeypatch.delenv('PLANNER_MAX_TOKENS', raising=False)
	monkeypatch.delenv('JEV_FINISH_ANSWER', raising=False)

	# 1) Default phase1 baseline stays 2048
	s_base = runtime_settings(mode='isolated')
	assert s_base.execution.max_tokens == 2048

	# 2) JEV_FINISH_ANSWER=1 raises phase1 default to 4096 when PLANNER_MAX_TOKENS is unset
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1')
	s_finish = runtime_settings(mode='isolated')
	assert s_finish.execution.max_tokens == 4096

	# 3) Explicit PLANNER_MAX_TOKENS=2048 overrides for equal-budget mechanism ablation
	monkeypatch.setenv('PLANNER_MAX_TOKENS', '2048')
	s_equal = runtime_settings(mode='isolated')
	assert s_equal.execution.max_tokens == 2048


async def test_answer_helper_rejects_truncated_stop_reason():
	async def truncated_invoke(_role, _llm, _msgs, **_kwargs):
		return ChatInvokeCompletion(
			completion=AnswerReply(text='Cut off answer'),
			usage=None,
			stop_reason='length',
		)

	helpers = ModelHelpers(JevSettings(jev_api_key='test'), cast(Any, SimpleNamespace()), truncated_invoke, 30.0)
	with pytest.raises(ValueError, match='truncated'):
		await helpers.answer({'original_goal': 'Summarize'}, single_attempt=True)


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
	assert ex.final_browser_observation.captured_at is not None
	assert 'Scholar Ready' in ex.final_browser_observation.dom_text
	answer_spy.assert_not_awaited()

	# Fallback path: Planner omits answer -> Answer helper IS invoked with single_attempt=True
	fallback_calls: list[dict[str, Any]] = []

	async def fake_fallback(payload, **kwargs):
		fallback_calls.append({'payload': payload, 'kwargs': kwargs})
		return 'Fallback verified answer.'

	agent_fb = make_agent(
		f'Open {url} and confirm the message.',
		[
			planner_action(
				'finish',
				success=True,
				reason='Observed page text without direct answer.',
			)
		],
		JevSettings(
			context_mode='legacy',
			screenshot_policy='off',
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local',
			trace_path=tmp_path / 'trace_fb.jsonl',
		),
		browser_session=jev_browser,
	)
	ex_fb = agent_fb._jev
	assert ex_fb is not None and ex_fb._finish_answer is True
	monkeypatch.setattr(ex_fb.helpers, 'answer', fake_fallback)
	history_fb = await agent_fb.run(max_steps=4)
	assert history_fb.is_successful()
	assert len(fallback_calls) == 1
	assert fallback_calls[0]['kwargs'].get('single_attempt') is True
	assert history_fb.final_result() == 'Fallback verified answer.'


async def test_compact_answer_dom_preserves_single_screen_form_values_and_raw_offline_provenance(
	jev_browser, httpserver, tmp_path, monkeypatch
):
	monkeypatch.delenv('JEV_FINISH_ANSWER', raising=False)
	long_href = 'https://example.test/help/advanced-search/documentation?section=queries&version=2026&lang=zh-CN&ref=' + ('x' * 40)
	assert len(long_href) > 120
	url = serve_page(
		httpserver,
		'/single-screen-scholar',
		f"""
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
			<a id="help-link" href="{long_href}">检索帮助</a>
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

	# 1) Default attributes (href not forced): compact DOM is strictly shorter than raw DOM AND preserves form values & radio state
	assert re.search(r'\[\d+\]<input[^>]*id=advanced-search-all', offline_dom) is not None
	assert '/>' in offline_dom
	assert len(online_dom) < len(offline_dom)
	assert 'id=advanced-search-all' not in online_dom
	assert 'value=浏览器操控' in online_dom
	assert 'value=2010' in online_dom
	assert 'checked=true' in online_dom
	assert '检索帮助' in online_dom
	assert 'href=' not in online_dom

	# 2) When include_attributes explicitly requests href, compact DOM preserves the FULL untruncated >120-char href!
	agent.settings.include_attributes = ['id', 'value', 'checked', 'href']
	compact_with_href = ex._compact_answer_dom_text(agent, offline_dom)
	assert f'href={long_href}' in compact_with_href
	assert '...' not in compact_with_href


async def test_cross_task_scope_decoupled_from_finish_answer_and_drift_recorded(tmp_path, monkeypatch):
	# 1) In legacy mode, toggling JEV_FINISH_ANSWER must NOT alter cross-task capture/observation/action scope
	results: dict[str, tuple[int, int, int]] = {}
	for finish_flag in ('0', '1'):
		monkeypatch.setenv('JEV_FINISH_ANSWER', finish_flag)
		agent = make_agent(
			'Task 1',
			[],
			JevSettings(
				context_mode='legacy',
				jev_api_key='test',
				trace_path=tmp_path / f'trace_{finish_flag}.jsonl',
				capture_dir=tmp_path / f'cap_{finish_flag}',
			),
		)
		ex = agent._jev
		assert ex is not None
		agent.state.n_steps = 1
		ex.captures.add('sg1', 1, {'url': 'https://example.test/p1', 'title': 'P1', 'text': 'Body 1', 'links': []}, summarize=False)
		ex.observations.append(observation('https://example.test/p1', 'Body 1').model_copy(update={'step': 1}))
		ex.task_actions.append(
			ActionRecord(
				n=1,
				step=1,
				run_id='sg1',
				operation='CLICK',
				bu_action={'click': {'index': 1}},
				fingerprint_before='f1',
				url_before='https://example.test/p1',
				url_after='https://example.test/p1',
				status='executed_ok',
			)
		)
		agent.state.n_steps = 2
		ex.on_new_task()
		results[finish_flag] = (ex._capture_start(), ex._task_observation_start(), len(ex._task_scoped_actions()))
		await ex.aclose()
	assert results['0'] == results['1'] == (0, 0, 1)

	# 2) In aligned mode, captures, observations, and task_actions are all sliced together at the new task boundary
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1')
	agent_al = make_agent(
		'Task 1',
		[],
		JevSettings(
			context_mode='aligned',
			jev_api_key='test',
			trace_path=tmp_path / 'trace_al.jsonl',
			capture_dir=tmp_path / 'cap_al',
		),
	)
	ex_al = agent_al._jev
	assert ex_al is not None
	agent_al.state.n_steps = 1
	ex_al.captures.add('sg1', 1, {'url': 'https://example.test/p1', 'title': 'P1', 'text': 'Body 1', 'links': []}, summarize=False)
	ex_al.observations.append(observation('https://example.test/p1', 'Body 1').model_copy(update={'step': 1}))
	ex_al.task_actions.append(
		ActionRecord(
			n=1,
			step=1,
			run_id='sg1',
			operation='CLICK',
			bu_action={'click': {'index': 1}},
			fingerprint_before='f1',
			url_before='https://example.test/p1',
			url_after='https://example.test/p1',
			status='executed_ok',
		)
	)
	agent_al.state.n_steps = 3
	ex_al.on_new_task()
	assert ex_al._capture_start() == 1
	assert ex_al._task_observation_start() == 3
	assert ex_al._task_scoped_actions() == []

	# 3) Alignment drift metadata propagates into FinalBrowserObservation
	ex_al._routed_target = (3, 't1')
	ex_al._routed_observation = cast(
		Any,
		SimpleNamespace(
			url='https://example.test/dyn',
			title='Dyn',
			state_error=None,
			jev_alignment_drift={'components': ['text']},
			jev_viewport={'target_id': 't1', 'document': 1.0, 'url': 'https://example.test/dyn'},
			dom_state=SerializedDOMState(None, {}),
		),
	)
	# Provide a minimal llm_representation stub for this synthetic state
	ex_al._routed_observation.dom_state.llm_representation = lambda **_kw: '[1]<div>Loading...</div>'  # type: ignore[method-assign]
	_, final_obs = ex_al._build_final_browser_observation(agent_al, 3, 'https://example.test/dyn')
	assert final_obs is not None
	assert final_obs.alignment_drift == {'components': ['text']}
	assert final_obs.captured_at is not None
	await ex_al.aclose()
