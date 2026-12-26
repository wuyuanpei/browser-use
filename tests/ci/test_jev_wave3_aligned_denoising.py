"""Wave-3 tests: aligned+legacy planner views, static SystemPrompt, observed_effect denoising, and compact Answer DOM."""

import json
import re
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import AsyncMock

import pytest

from browser_use import Agent
from browser_use.agent.jev.context import EffectBasis, PlannerContext, observed_effect
from browser_use.agent.jev.helpers import AnswerReply, ModelHelpers
from browser_use.agent.jev.planner_options import PlannerOptions
from browser_use.agent.jev.prompts import render_handback
from browser_use.agent.jev.views import (
	ActionRecord,
	Candidate,
	DelegateSubgoalParams,
	Handback,
	JevSettings,
	Observation,
	SubgoalRun,
)
from browser_use.agent.prompts import SystemPrompt
from browser_use.agent.views import ActionResult, AgentStepInfo
from browser_use.dom.views import SerializedDOMState, SimplifiedNode
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.llm.views import ChatInvokeCompletion
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import finish, make_agent, planner_action, subgoal
from tests.ci.test_jev_dom_perception import _make_node as _make_dom_node
from tests.ci.test_jev_latency_phase1 import _make_node, _make_summary


async def test_aligned_mode_coexists_with_planner_options_and_applies_purify_calendar_and_dedup(tmp_path, monkeypatch):
	monkeypatch.delenv('BROWSER_USE_JEV_COMPONENT_VIEW', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_OPTIONS', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_CONTEXT', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_ROWS', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_DOM_PURIFY', raising=False)
	monkeypatch.setenv('JEV_COST_PILOT', 'D')

	trace_path = tmp_path / 'trace.jsonl'
	agent = Agent(
		task='Inspect the noisy calendar form',
		llm=create_mock_llm([]),
		jev=JevSettings(context_mode='aligned', jev_api_key='test', trace_path=trace_path),
		use_vision=False,
	)
	ex = agent._jev
	assert ex is not None
	try:
		assert isinstance(ex.planner_context, PlannerContext)
		assert isinstance(ex.planner_options, PlannerOptions)
		assert ex.planner_options == PlannerOptions(history=True, references=True, layout=True, finish=True)
		assert ex.input_views.compact_rows is True
		assert ex.input_views.purify_planner_dom is True

		run_cfg = next(
			row
			for line in trace_path.read_text(encoding='utf-8').splitlines()
			if (row := json.loads(line))['event'] == 'run_config'
		)
		assert run_cfg['planner_options'] == vars(ex.planner_options)
		assert run_cfg['compact_answer_dom'] is False

		# Build a DOM containing decorative <svg>, autocomplete=off noise, and a fieldset group
		# to confirm aligned mode receives purified DOM + real component relations through route().
		deco_svg = SimplifiedNode(original_node=_make_node(node_id=10, tag_name='svg'), children=[])
		noisy_input_node = _make_node(
			node_id=20,
			tag_name='input',
			attributes={
				'type': 'text',
				'autocomplete': 'off',
				'aria-autocomplete': 'none',
				'placeholder': 'Search',
			},
		)
		fieldset_node = _make_node(
			node_id=15,
			tag_name='fieldset',
			attributes={'aria-label': 'Filters'},
			children=[noisy_input_node],
		)
		noisy_input_node.parent_node = fieldset_node
		noisy_input = SimplifiedNode(
			original_node=noisy_input_node,
			children=[],
			is_interactive=True,
			selector_index=20,
		)
		fieldset_s = SimplifiedNode(original_node=fieldset_node, children=[noisy_input])
		root = SimplifiedNode(original_node=_make_node(node_id=1, tag_name='div'), children=[deco_svg, fieldset_s])
		dom = SerializedDOMState(_root=root, selector_map={20: noisy_input_node})
		summary = _make_summary(url='https://example.test/form', text='Search form', dom_state=dom)
		ex._routed_observation = summary
		ex._routed_target = (1, 'target-1')
		ex.planner_context.page = ('https://example.test/form', 'Search form')

		# Turn 1 via real Agent._get_next_action
		agent._pending_state_message_kwargs = dict(
			browser_state_summary=summary, step_info=AgentStepInfo(step_number=0, max_steps=20), skip_state_update=True
		)
		agent._get_model_output_with_retry = AsyncMock()
		agent._handle_post_llm_processing = AsyncMock()
		await agent._get_next_action(summary)
		turn1_msgs = agent._get_model_output_with_retry.call_args.args[0]
		turn1_state = turn1_msgs[1].text
		assert '<svg>' not in turn1_state
		assert 'autocomplete=off' not in turn1_state
		assert 'aria-autocomplete=none' not in turn1_state
		assert 'group="Filters"' in turn1_state
		# Calendar is frozen into Turn-1 prefix; <step_info> holds only step counter.
		assert turn1_state.index('Calendar:') < turn1_state.index('<observation step=')
		assert '<step_info>Step1 maximum:20</step_info>' in turn1_state
		ex.planner_context.commit(None, [])

		# Turn 2 after handback: Turn-1 prefix stays byte-identical AND <jev_state> omits repeated objective.
		goal = 'Select a date range from the calendar widget.'
		run = SubgoalRun(
			id='sg1',
			params=DelegateSubgoalParams(objective=goal, completion='Dates selected', reason='Pick dates'),
			identity='dates',
			max_actions=5,
			started_step=1,
			start_url='https://example.test/form',
			start_site='example.test',
		)
		ex.runs.append(run)
		route_res = ex._handback(run, ('step_done', 'done'), None)
		jev_state_msg = route_res.context_messages[0].text
		assert '<jev_state>' in jev_state_msg
		assert goal not in jev_state_msg
		assert 'Last subgoal: sg1 - handed back' in jev_state_msg

		agent._pending_state_message_kwargs = dict(
			browser_state_summary=summary, step_info=AgentStepInfo(step_number=1, max_steps=20), skip_state_update=True
		)
		await agent._get_next_action(summary)
		turn2_msgs = agent._get_model_output_with_retry.call_args.args[0]
		turn2_state = turn2_msgs[1].text
		assert turn2_state.startswith(turn1_state.split('<step_info>')[0])
		assert '<step_info>Step2 maximum:20</step_info>' in turn2_state
		assert turn2_state.count('Calendar:') == 1
		assert goal in turn2_state
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await ex.aclose()


async def test_static_system_prompt_for_skills_finish_answer_source_and_max_tokens_floor(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	ds = ChatDeepSeek(model='deepseek-chat', api_key='test-key', max_tokens=None)
	agent = Agent(
		task='Read source and finish directly',
		llm=ds,
		jev=JevSettings(
			context_mode='aligned',
			screenshot_policy='smart',
			jev_api_key='test',
			trace_path=tmp_path / 't1.jsonl',
		),
		use_vision=False,
	)
	ex = agent._jev
	assert ex is not None
	try:
		assert ex.skills is not None and ex._finish_answer is True and ex.save_current is True
		assert getattr(agent.llm, 'max_tokens', None) == 4096

		sys_msg = agent._message_manager.system_prompt
		sys_text = str(sys_msg.content)
		assert '<skill_protocol>' in sys_text
		assert '"answer":"..."' in sys_text
		assert '"save_current":true' in sys_text
		assert 'Choose one available action. Output exactly one action per step.' in sys_text
		assert 'Keep the outer action array.' in sys_text
		assert 'delegate_subgoal, edit_rich_text, or finish' not in sys_text
		assert 'If COLLECT is available:' not in sys_text
		assert 'On handback:' in sys_text

		# invoke_llm must NOT mutate messages[0] even when finish_only flips to True (preserving KV cache).
		seen_sys: list[str] = []

		async def fake_usage_invoke(_step, _role, _llm, messages, **_kwargs):
			seen_sys.append(str(messages[0].content))
			return ChatInvokeCompletion(completion='ok', usage=None)

		monkeypatch.setattr(ex.usage, 'invoke', fake_usage_invoke)
		await ex.invoke_llm('planner', agent.llm, [sys_msg])
		ex.finish_only = True
		await ex.invoke_llm('planner', agent.llm, [sys_msg])
		assert seen_sys == [sys_text, sys_text]

		# _force_completion_model aligns wording to finish.answer when _finish_answer is enabled.
		agent._force_completion_model('unused', 'Reached step limit.')
		ctx_msg = str(agent._message_manager.state.history.context_messages[-1].content)
		assert '"answer" of "finish"' in ctx_msg
		assert 'Put everything you verified into the reason' not in ctx_msg
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await ex.aclose()

	# Explicit planner_max_tokens is respected even when JEV_FINISH_ANSWER=1.
	ds_custom = ChatDeepSeek(model='deepseek-chat', api_key='test-key', max_tokens=None)
	agent_custom = Agent(
		task='Check cap',
		llm=ds_custom,
		jev=JevSettings(
			context_mode='aligned',
			screenshot_policy='smart',
			jev_api_key='test',
			planner_max_tokens=1024,
			trace_path=tmp_path / 't2.jsonl',
		),
		use_vision=False,
	)
	try:
		assert getattr(agent_custom.llm, 'max_tokens', None) == 1024
	finally:
		await agent_custom.eventbus.stop(clear=True, timeout=3)
		assert agent_custom._jev is not None
		await agent_custom._jev.aclose()


@pytest.mark.parametrize(('use_thinking', 'flash_mode'), [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize('save_current', [False, True])
def test_skills_and_finish_answer_combined_prompt_is_consistent_across_templates(use_thinking, flash_mode, save_current):
	sp = SystemPrompt(
		use_thinking=use_thinking,
		flash_mode=flash_mode,
		jev_mode='isolated',
		jev_component_view=True,
		jev_save_current=save_current,
		jev_skills=True,
		jev_finish_answer=True,
	)
	content = str(sp.get_system_message().content)
	assert '<skill_protocol>' in content
	assert '"answer":"..."' in content
	assert 'Choose one available action.' in content
	assert 'delegate_subgoal, edit_rich_text, or finish' not in content
	assert 'You have three actions:' not in content
	if save_current:
		assert '[[p1.2]]' in content
	else:
		assert '[[p1.2]]' not in content
		assert 'Output exactly one action.' in content
	assert 'ALWAYS use edit_rich_text (not delegate_subgoal)' in content
	assert 'Rich-text body item inside "action": {"edit_rich_text":' in content
	assert (
		'Typed Markdown characters are insufficient unless the editor visibly converts them; write actual HTML tags/styles via edit_rich_text'
		in content
	)
	assert 'Enable the required rich-text formatting before entering' not in content
	assert 'prefer edit_rich_text' not in content


async def test_injected_agent_state_refreshes_stale_framework_prompt_and_preserves_custom(tmp_path, monkeypatch):
	monkeypatch.delenv('JEV_SKILLS', raising=False)
	monkeypatch.delenv('JEV_FINISH_ANSWER', raising=False)
	a1 = make_agent(
		'Do task',
		[],
		JevSettings(context_mode='aligned', jev_api_key='test', trace_path=tmp_path / 't1.jsonl'),
	)
	saved_state = a1.state.model_copy(deep=True)
	assert saved_state.message_manager_state.history.system_message is not None
	assert '<skill_protocol>' not in str(saved_state.message_manager_state.history.system_message.content)
	assert a1._jev is not None
	await a1.eventbus.stop(clear=True, timeout=3)
	await a1._jev.aclose()

	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1')
	a2 = Agent(
		task='Do task',
		llm=create_mock_llm([]),
		jev=JevSettings(context_mode='aligned', jev_api_key='test', trace_path=tmp_path / 't2.jsonl'),
		injected_agent_state=saved_state,
		use_vision=False,
	)
	try:
		sent_sys = str(a2._message_manager.get_messages()[0].content)
		assert '<skill_protocol>' in sent_sys
		assert '"answer":"..."' in sent_sys
	finally:
		await a2.eventbus.stop(clear=True, timeout=3)
		assert a2._jev is not None
		await a2._jev.aclose()

	monkeypatch.delenv('JEV_SKILLS', raising=False)
	monkeypatch.delenv('JEV_FINISH_ANSWER', raising=False)
	a_custom = Agent(
		task='Custom task',
		llm=create_mock_llm([]),
		override_system_message='My custom planner instructions.',
		jev=JevSettings(context_mode='aligned', jev_api_key='test', trace_path=tmp_path / 't3.jsonl'),
		use_vision=False,
	)
	custom_state = a_custom.state.model_copy(deep=True)
	await a_custom.eventbus.stop(clear=True, timeout=3)
	assert a_custom._jev is not None
	await a_custom._jev.aclose()

	a_restored = Agent(
		task='Custom task',
		llm=create_mock_llm([]),
		jev=JevSettings(context_mode='aligned', jev_api_key='test', trace_path=tmp_path / 't4.jsonl'),
		injected_agent_state=custom_state,
		use_vision=False,
	)
	try:
		assert str(a_restored._message_manager.get_messages()[0].content) == 'My custom planner instructions.'
	finally:
		await a_restored.eventbus.stop(clear=True, timeout=3)
		assert a_restored._jev is not None
		await a_restored._jev.aclose()


def _obs_with_checkboxes(doc, states_map: dict[int, tuple[str, bool]]):
	nodes = {
		idx: _make_dom_node('input', node_id=idx, attrs={'type': 'checkbox', 'aria-label': label})
		for idx, (label, _) in states_map.items()
	}
	for idx, node in nodes.items():
		node.target_id = doc[0]
		node.frame_id = 'frame-1'
		node.backend_node_id = 1000 + idx
	clicks = [
		Candidate(
			key=str(idx),
			kind='element',
			index=idx,
			role='checkbox',
			tag='input',
			name=label,
			states={'checked': checked},
			document_key=(doc[0], int(doc[1])),
		)
		for idx, (label, checked) in states_map.items()
	]
	obs = Observation(
		step=1,
		url=doc[2],
		title='Cascade',
		visible_text='Cascade',
		fingerprint='fp',
		scroll={'x': 0, 'y': 0, 'pixels_above': 0, 'pixels_below': 0},
		links=[],
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		candidates={'CLICK': clicks},
	)
	summary = cast(
		Any,
		type(
			'S',
			(),
			{
				'url': doc[2],
				'state_error': None,
				'jev_alignment_drift': None,
				'jev_viewport': {'target_id': doc[0], 'document': doc[1], 'url': doc[2]},
				'dom_state': SerializedDOMState(None, nodes),
			},
		)(),
	)
	return obs, summary


def test_observed_effect_reports_group_bulk_selection_and_clearing():
	doc = ('t1', 1000.0, 'https://example.test/cascade')
	before_obs, before_sum = _obs_with_checkboxes(doc, {1: ('地方人大及其常委会', False)})
	after_obs, after_sum = _obs_with_checkboxes(
		doc,
		{
			1: ('地方人大及其常委会', True),
			2: ('北京', True),
			3: ('天津', True),
			4: ('甘肃', True),
			5: ('新疆', True),
			6: ('青海', True),
		},
	)
	basis = EffectBasis.capture(before_obs, before_sum, before_obs.candidates['CLICK'][0])
	rec = ActionRecord(
		n=1,
		step=1,
		run_id='sg1',
		operation='CLICK',
		bu_action={'click': {'index': 1}},
		fingerprint_before='a',
		url_before=doc[2],
		url_after=doc[2],
		status='executed_ok',
	)
	eff = observed_effect(rec, basis, after_obs, after_sum, None)
	assert eff['states'] == [{'checked': False}, {'checked': True}]
	assert eff['appeared_selected_count'] == 5
	assert len(eff['appeared_selected']) == 3
	assert 'other_selected' not in eff

	scroll_rec = rec.model_copy(update={'operation': 'SCROLL_DOWN', 'bu_action': {'scroll': {'down': True}}})
	scroll_eff = observed_effect(scroll_rec, basis, after_obs, after_sum, None)
	assert 'other_selected' not in scroll_eff and 'appeared_selected' not in scroll_eff

	unchecked_all_obs, unchecked_all_sum = _obs_with_checkboxes(
		doc,
		{
			1: ('地方人大及其常委会', False),
			2: ('北京', False),
			3: ('天津', False),
			4: ('甘肃', False),
			5: ('新疆', False),
			6: ('青海', False),
		},
	)
	basis_flip = EffectBasis.capture(unchecked_all_obs, unchecked_all_sum, unchecked_all_obs.candidates['CLICK'][0])
	eff_flip = observed_effect(rec, basis_flip, after_obs, after_sum, None)
	assert eff_flip['other_selected_count'] == 5
	assert len(eff_flip['other_selected']) == 3
	assert 'appeared_selected' not in eff_flip

	basis2 = EffectBasis.capture(after_obs, after_sum, after_obs.candidates['CLICK'][0])
	eff2 = observed_effect(rec, basis2, unchecked_all_obs, unchecked_all_sum, None)
	assert eff2['other_cleared_count'] == 5
	assert 'other_selected' not in eff2

	single_obs, single_sum = _obs_with_checkboxes(
		doc,
		{
			1: ('地方人大及其常委会', False),
			2: ('北京', False),
			3: ('天津', False),
			4: ('甘肃', True),
			5: ('新疆', False),
			6: ('青海', False),
		},
	)
	basis3 = EffectBasis.capture(unchecked_all_obs, unchecked_all_sum, unchecked_all_obs.candidates['CLICK'][3])
	eff3 = observed_effect(rec, basis3, single_obs, single_sum, None)
	assert eff3['states'] == [{'checked': False}, {'checked': True}]
	assert 'other_selected' not in eff3 and 'other_cleared' not in eff3 and 'appeared_selected' not in eff3


def test_observed_effect_scroll_compresses_left_view_and_wrappers_while_wait_keeps_dynamic_changes():
	doc = ('target-1', 1000.0, 'https://book.douban.com/tag/%E5%B0%8F%E8%AF%B4')

	def _mk(items):
		cands = []
		nodes = {}
		for idx, (role, name, placeholder) in items.items():
			cands.append(
				Candidate(
					key=str(idx),
					kind='element',
					index=idx,
					role=role,
					tag='input' if role in ('radio', 'textbox') else role,
					name=name,
					placeholder=placeholder,
					states={},
					document_key=(doc[0], int(doc[1])),
				)
			)
			node = _make_dom_node('input' if role in ('radio', 'textbox') else role, node_id=idx, attrs={'aria-label': name})
			node.target_id = doc[0]
			node.frame_id = 'frame-1'
			node.backend_node_id = 1000 + idx
			nodes[idx] = node
		obs = Observation(
			step=1,
			url=doc[2],
			title='豆瓣小说',
			visible_text='豆瓣小说',
			fingerprint='fp',
			scroll={'x': 0, 'y': 0, 'pixels_above': 0, 'pixels_below': 0},
			links=[],
			tabs=[],
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			candidates={'CLICK': cands, 'TYPE_TEXT': []},
		)
		summary = cast(
			Any,
			type(
				'S',
				(),
				{
					'url': doc[2],
					'state_error': None,
					'jev_alignment_drift': None,
					'jev_viewport': {'target_id': doc[0], 'document': doc[1], 'url': doc[2]},
					'dom_state': SerializedDOMState(None, nodes),
				},
			)(),
		)
		return obs, summary

	before_obs, before_sum = _mk({1: ('p', '旧段落', None), 2: ('button', '加载中', None)})
	after_obs, after_sum = _mk(
		{
			10: ('span', '素食者', None),
			11: ('div', '博士研究生', None),
			12: ('link', '素食者', None),
			13: ('radio', '1', None),
			14: ('radio', '1', None),
			15: ('textbox', '', '请输入'),
			16: ('link', '明亮的夜晚', None),
			17: ('link', '油炸绿番茄', None),
		}
	)
	basis = EffectBasis.capture(before_obs, before_sum, None)
	scroll_rec = ActionRecord(
		n=1,
		step=1,
		run_id='sg1',
		fingerprint_before='fp',
		operation='SCROLL_DOWN',
		bu_action={'scroll': {'down': True}},
		status='executed_ok',
		url_before=doc[2],
		url_after=doc[2],
	)
	scroll_eff = observed_effect(scroll_rec, basis, after_obs, after_sum, None)
	assert 'left_view' not in scroll_eff and 'left_view_count' not in scroll_eff
	assert scroll_eff['appeared'] == [
		'[12] link "素食者"',
		'[13] radio "1"',
		'[15] textbox "" placeholder="请输入"',
	]
	assert scroll_eff['appeared_count'] == 5

	wait_rec = scroll_rec.model_copy(update={'operation': 'WAIT', 'bu_action': {'wait': {'seconds': 2}}})
	wait_eff = observed_effect(wait_rec, basis, after_obs, after_sum, None)
	assert 'appeared' in wait_eff and 'left_view' in wait_eff
	assert any('加载中' in item for item in wait_eff['left_view'])


def test_render_handback_trims_intermediate_scroll_appeared_and_redundant_focus_preserving_href():
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective='Browse books', completion='Next page open', reason='Navigate'),
		identity='browse',
		max_actions=10,
		started_step=1,
		start_url='https://books.example/p1',
		start_site='books.example',
		actions=[
			ActionRecord(
				n=1,
				step=1,
				run_id='sg1',
				operation='SCROLL_DOWN',
				target_key='page',
				target_label='[page] the whole page',
				bu_action={'scroll': {'down': True}},
				fingerprint_before='f1',
				url_before='https://books.example/p1',
				status='executed_ok',
				page_changed=True,
			),
			ActionRecord(
				n=2,
				step=2,
				run_id='sg1',
				operation='TYPE_TEXT',
				target_key='42',
				target_label='[42] searchbox "Search"',
				text='Turing',
				bu_action={'input': {'index': 42, 'text': 'Turing', 'clear': True}},
				fingerprint_before='f2',
				url_before='https://books.example/p1',
				status='executed_ok',
				verified=True,
				page_changed=True,
			),
			ActionRecord(
				n=3,
				step=3,
				run_id='sg1',
				operation='SCROLL_DOWN',
				target_key='page',
				target_label='[page] the whole page',
				bu_action={'scroll': {'down': True}},
				fingerprint_before='f3',
				url_before='https://books.example/p1',
				status='executed_ok',
				page_changed=True,
			),
		],
		handback=Handback(reason='step_done', detail='done', step=4, new_text=['New book visible']),
	)
	effects = {
		1: {'appeared': ['[10] link "Old" href=https://books.example/old'], 'appeared_count': 12},
		2: {
			'readback': 'Turing',
			'states': [{'value': ''}, {'focused': True, 'value': 'Turing'}],
			'focus': [None, '[42] searchbox "Search"'],
		},
		3: {'appeared': ['[99] link "Next" href=https://books.example/p2'], 'appeared_count': 5},
	}
	rendered = render_handback(run, False, effects=effects, include_new_text_on_done=False, review_in_prompt=True)
	assert 'https://books.example/old' not in rendered
	assert '"appeared_count":12' in rendered
	assert '"readback":"Turing"' in rendered
	assert '"focus":' not in rendered
	assert 'https://books.example/p2' in rendered
	assert 'New book visible' not in rendered
	assert 'STEP_DONE is only a request.' not in rendered
	assert 'appeared' in effects[1] and 'focus' in effects[2]


@pytest.mark.parametrize('stop_reason', ['length', 'max_tokens'])
async def test_answer_helper_rejects_truncated_stop_reason(stop_reason):
	async def truncated_invoke(_role, _llm, _msgs, **_kwargs):
		return ChatInvokeCompletion(
			completion=AnswerReply(text='Cut off answer'),
			usage=None,
			stop_reason=stop_reason,
		)

	helpers = ModelHelpers(JevSettings(jev_api_key='test'), cast(Any, SimpleNamespace()), truncated_invoke, 30.0)
	with pytest.raises(ValueError, match='truncated'):
		await helpers.answer({'original_goal': 'Summarize'}, single_attempt=True)


async def test_legacy_planner_handback_includes_observed_effect_without_polluting_jev_clicks(jev_browser, httpserver, tmp_path):
	url = serve_page(
		httpserver,
		'/legacy-observed',
		"""
		<div><input id="all" type="checkbox" aria-label="ToggleAll" onchange="document.querySelectorAll('.prov').forEach(c => c.checked = this.checked)" /></div>
		<div><input class="prov" type="checkbox" aria-label="ProvA" /></div>
		<div><input class="prov" type="checkbox" aria-label="ProvB" /></div>
		<div><input class="prov" type="checkbox" aria-label="ProvC" /></div>
		<div><input class="prov" type="checkbox" aria-label="ProvD" /></div>
		""",
	)
	fake = FakeJev(httpserver, [{'operation': 'CLICK', 'target': 'ToggleAll'}, {'operation': 'STEP_DONE'}])
	trace_path = tmp_path / 'trace.jsonl'
	agent = make_agent(
		f'Open {url} and check ProvA only.',
		[
			subgoal('Check ProvA', 'ProvA is checked', requires_action=True),
			finish(),
		],
		JevSettings(
			context_mode='legacy',
			screenshot_policy='off',
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local',
			trace_path=trace_path,
			answer_llm=create_mock_llm(['{"text":"Checked"}']),
		),
		browser_session=jev_browser,
	)
	predict = AsyncMock(wraps=agent.get_model_output)
	agent.get_model_output = predict  # type: ignore[method-assign]
	history = await agent.run(max_steps=6)
	assert not fake.errors and history.is_successful()
	assert agent._jev is not None and agent._jev.planner_context is None

	after_msgs = predict.await_args_list[1].args[0]
	combined = '\n'.join(str(m.content) for m in after_msgs)
	assert 'observed=' in combined and '"other_selected_count":4' in combined

	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
	click_ev = next(e for e in events if e['event'] == 'action_result' and e['operation'] == 'CLICK')
	assert click_ev['observed_effect']['other_selected_count'] == 4

	assert len(fake.requests) == 2
	second_jev_str = json.dumps(fake.requests[1], ensure_ascii=False)
	assert 'other_selected' not in second_jev_str and 'recent_click' not in second_jev_str

	# on_new_task clears legacy _effects and _handback_message cleanly too.
	agent._jev.on_new_task()
	assert agent._jev._effects == {} and agent._jev._effect_basis is None and agent._jev._handback_message is None


async def test_compact_answer_dom_preserves_form_values_and_raw_offline_provenance(
	jev_browser, httpserver, tmp_path, monkeypatch
):
	monkeypatch.delenv('JEV_FINISH_ANSWER', raising=False)
	long_href = 'https://example.test/help/advanced-search/documentation?section=queries&version=2026&lang=zh-CN&ref=' + (
		'x' * 40
	)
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
	assert ex.final_browser_observation.captured_at is not None
	offline_dom = ex.final_browser_observation.dom_text

	# Offline provenance keeps raw DOM; online DOM preserves all form values, states, and full href when requested.
	assert re.search(r'\[\d+\]<input[^>]*id=advanced-search-all', offline_dom) is not None
	assert '/>' in offline_dom
	assert 'value=浏览器操控' in online_dom
	assert 'value=2010' in online_dom
	assert 'checked=true' in online_dom
	assert '检索帮助' in online_dom


async def test_aligned_d_pilot_no_two_turn_document_changed_contagion_and_dedups_handback_objective(tmp_path, monkeypatch):
	monkeypatch.delenv('BROWSER_USE_JEV_COMPONENT_VIEW', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_OPTIONS', raising=False)
	monkeypatch.setenv('JEV_COST_PILOT', 'D')

	trace_path = tmp_path / 'contagion.jsonl'
	agent = Agent(
		task='Navigate and toggle flag',
		llm=create_mock_llm([]),
		jev=JevSettings(context_mode='aligned', jev_api_key='test', trace_path=trace_path),
		use_vision=False,
	)
	ex = agent._jev
	assert ex is not None and ex.planner_context is not None
	try:
		items_dom = '\n'.join(f'[{i}]<button aria-label=Mail {i}>' for i in range(40))
		summary_a = _make_summary(url='https://mail.test/search', text='Search view')
		summary_b = _make_summary(url='https://mail.test/inbox', text='Inbox view')
		ex._routed_observation = summary_a
		ex._routed_target = (1, 'target-1')
		agent.state.n_steps = 1
		ex.planner_context.page = ('https://mail.test/search', 'Search view')
		ex.render_planner_state('task', 'state', items_dom)
		goal = 'Toggle the first meeting mail flag in the inbox.'
		ex.planner_context.commit(None, [ActionResult(long_term_memory=f'Delegated sg1 to System1: {goal}')])

		# Step 2: document_changed forces full on step 2 ONLY (unsafe stays False) and rewrites Objective to reference.
		run1 = SubgoalRun(
			id='sg1',
			params=DelegateSubgoalParams(objective=goal, completion='Flag toggled', reason='Toggle'),
			identity='flag',
			max_actions=5,
			started_step=1,
			start_url='https://mail.test/search',
			start_site='mail.test',
		)
		ex.runs.append(run1)
		ex._effects = {1: {'document_changed': True}}
		ex._handback(run1, ('unable', 'left search'), None)
		ex._routed_observation = summary_b
		ex._routed_target = (2, 'target-1')
		agent.state.n_steps = 2
		ex.planner_context.page = ('https://mail.test/inbox', 'Inbox view')
		turn2 = ex.render_planner_state('task', 'state', items_dom)
		assert 'Objective: see sg1 in agent_history.' in turn2
		assert turn2.count(goal) == 1
		ex.planner_context.commit(None, [])

		# Step 3: same inbox document, 1 local button change -> MUST emit delta:local_change (no 2-turn contagion!).
		ex._effects.clear()
		ex._handback_message = None
		agent.state.n_steps = 3
		ex.render_planner_state('task', 'state', items_dom.replace('Mail 5', 'Mail 5 flagged'))
		ex.planner_context.commit(None, [])

		# Step 4: simulate Planner page action (edit_rich_text) clearing stale document_changed effects in on_executed.
		ex._effects = {1: {'document_changed': True}}
		ex._source = 'llm'
		fake_action = SimpleNamespace(model_dump=lambda **_kw: {'edit_rich_text': {'mode': 'replace'}})
		agent.state.last_model_output = cast(Any, SimpleNamespace(action=[fake_action], memory='Edited'))
		await ex.on_executed(agent, [ActionResult(extracted_content='ok')])
		assert ex._effects == {}

		events = [
			json.loads(line)
			for line in trace_path.read_text(encoding='utf-8').splitlines()
			if json.loads(line)['event'] == 'planner_context'
		]
		assert [(e['step'], e['mode'], e['reason']) for e in events] == [
			(1, 'compact', 'indexed_rows'),
			(2, 'full', 'forced'),
			(3, 'delta', 'local_change'),
		]
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await ex.aclose()


async def test_aligned_wires_omit_new_marker_and_populates_latest_new_text_under_d(tmp_path, monkeypatch):
	monkeypatch.delenv('BROWSER_USE_JEV_COMPONENT_VIEW', raising=False)
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	from browser_use.agent.jev.views import DelegateSubgoalParams, SubgoalRun
	from browser_use.browser.views import BrowserStateSummary, TabInfo
	from browser_use.dom.views import EnhancedDOMTreeNode, NodeType, SerializedDOMState, SimplifiedNode

	modes: tuple[tuple[Literal['aligned', 'legacy'], bool], ...] = (('aligned', True), ('legacy', False))
	for mode, expect_omit in modes:
		agent = Agent(
			task='Check new marker wiring',
			llm=create_mock_llm([]),
			jev=JevSettings(
				context_mode=mode,
				mode='isolated',
				screenshot_policy='smart',
				jev_api_key='test-key',
				trace_path=tmp_path / f'{mode}.jsonl',
				capture_dir=tmp_path / f'cap-{mode}',
			),
		)
		ex = agent._jev
		assert ex is not None
		try:
			node = EnhancedDOMTreeNode(
				node_id=2,
				backend_node_id=2,
				node_type=NodeType.ELEMENT_NODE,
				node_name='BUTTON',
				node_value='',
				attributes={'aria-label': 'Go'},
				is_scrollable=False,
				is_visible=True,
				absolute_position=None,
				target_id='target-1',
				frame_id=None,
				session_id=None,
				content_document=None,
				shadow_root_type=None,
				shadow_roots=None,
				parent_node=None,
				children_nodes=[],
				ax_node=None,
				snapshot_node=None,
			)
			snode = SimplifiedNode(original_node=node, children=[], is_interactive=True, selector_index=2, is_new=True)
			root = SimplifiedNode(original_node=node, children=[snode])
			summary = BrowserStateSummary(
				dom_state=SerializedDOMState(_root=root, selector_map={2: node}),
				url='https://example.test/',
				title='Test',
				tabs=[TabInfo(url='https://example.test/', title='Test', target_id='target-1')],
				jev_viewport={
					'url': 'https://example.test/',
					'target_id': 'target-1',
					'document': 10.0,
					'text': 'Go',
					'links': [],
				},
			)
			captured_hints: list[Any] = []
			orig_create = agent._message_manager.create_state_messages

			def _spy_create(*args, **kwargs):
				captured_hints.append(kwargs.get('component_hints'))
				return orig_create(*args, **kwargs)

			monkeypatch.setattr(agent._message_manager, 'create_state_messages', _spy_create)
			ex._routed_observation = summary
			ex._routed_target = (1, 'target-1')
			if ex.planner_context is not None:
				ex.planner_context.page = ('https://example.test/', 'Go')
			agent._pending_state_message_kwargs = {'browser_state_summary': summary, 'model_output': None, 'result': None}
			# Exercise the exact wiring branch in _get_next_action before LLM call.
			monkeypatch.setattr(agent, '_get_model_output_with_retry', AsyncMock(side_effect=RuntimeError('stop-after-wire')))
			monkeypatch.setattr(ex, 'route', AsyncMock(return_value=SimpleNamespace(model_output=None, context_messages=[])))
			with pytest.raises(RuntimeError, match='stop-after-wire'):
				await agent._get_next_action(summary)
			assert len(captured_hints) == 1 and captured_hints[0] is not None
			assert captured_hints[0].omit_new_marker is expect_omit
			if mode == 'aligned':
				# Verify route() populates planner_context.latest_new_text on JEV_COST_PILOT=D (not just exact/AB).
				from browser_use.agent.jev import state as jev_state
				from browser_use.agent.jev.views import Observation

				assert ex.planner_context is not None
				run = SubgoalRun(
					id='sg1',
					params=DelegateSubgoalParams(objective='Click Go', completion='Done', reason='Test'),
					identity='click-go',
					max_actions=3,
					started_step=1,
					start_url='https://example.test/',
					start_site='example.test',
				)
				run.start_lines = ['Old header']
				ex.runs.append(run)
				agent.state.n_steps = 2
				fake_obs = Observation(
					step=2,
					url='https://example.test/',
					title='Test',
					scroll={},
					visible_text='Old header\nFresh confirmation line',
					links=[],
					candidates={'CLICK': [], 'TYPE_TEXT': []},
					tabs=[],
					can_go_back=False,
					is_pdf=False,
					state_error=None,
					fingerprint='fp-2',
				)
				monkeypatch.setattr(jev_state, 'observe', AsyncMock(return_value=fake_obs))
				monkeypatch.setattr(
					ex, '_handback_after_drain', AsyncMock(return_value=SimpleNamespace(model_output=None, context_messages=[]))
				)
				monkeypatch.setattr(ex, '_precheck', lambda *_a, **_kw: ('step_done', 'done'))
				monkeypatch.setattr(ex, 'route', type(ex).route.__get__(ex))
				agent.browser_session = cast(Any, SimpleNamespace(agent_focus_target_id='target-1'))
				await ex.route(agent, summary)
				assert ex.planner_context.latest_new_text == (2, {'Fresh confirmation line'})
		finally:
			await agent.eventbus.stop(clear=True, timeout=3)
			await ex.aclose()
