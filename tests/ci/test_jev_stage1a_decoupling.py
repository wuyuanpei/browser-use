"""Stage 1A tests: JEV_SKILLS + edit_rich_text + PR #27 keep_indices, and decoupled/enhanced observed_effect."""

import json
import re
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from browser_use import Agent
from browser_use.agent.jev import components
from browser_use.agent.jev.context import EffectBasis, observed_effect
from browser_use.agent.jev.views import ActionRecord, Candidate, JevSettings, Observation
from browser_use.agent.prompts import SystemPrompt
from browser_use.dom.views import NodeType, SerializedDOMState, SimplifiedNode
from browser_use.llm.views import ChatInvokeCompletion
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import finish, make_agent, planner_action, subgoal
from tests.ci.test_jev_dom_perception import _make_node


def _text_node(node_id: int, content: str):
	node = _make_node('#text', node_id=node_id)
	node.node_type = NodeType.TEXT_NODE
	node.node_value = content
	return node


def test_component_tree_keep_indices_preserves_interactive_wrappers_and_disables_compact_rows():
	# Interactive single-child div (e.g. contenteditable editor or hover container) must NOT be collapsed when keep_indices=True
	inner_text = SimplifiedNode(_text_node(11, 'Editor text'), [])
	editor_div = SimplifiedNode(
		_make_node('div', node_id=10, attrs={'contenteditable': 'true'}),
		[inner_text],
		is_interactive=True,
		selector_index=10,
	)
	# Plain non-interactive single-child wrapper div SHOULD still collapse
	btn_text = SimplifiedNode(_text_node(22, 'Submit'), [])
	btn = SimplifiedNode(_make_node('button', node_id=21), [btn_text], is_interactive=True, selector_index=21)
	plain_wrapper = SimplifiedNode(_make_node('div', node_id=20), [btn], is_interactive=False)
	# Also verify an interactive <svg> preserves its index when keep_indices=True
	svg_btn = SimplifiedNode(_make_node('svg', node_id=30), [], is_interactive=True, selector_index=30)
	root = SimplifiedNode(_make_node('main', node_id=1), [editor_div, plain_wrapper, svg_btn])
	nodes = {10: editor_div.original_node, 21: btn.original_node, 30: svg_btn.original_node}
	dom = SerializedDOMState(root, nodes)

	no_idx = components.planner_hints({21: {'icon_hint': 'send'}}, compact_rows=True, keep_indices=False)
	assert no_idx.render_row is not None
	out_no_idx = components.planner_dom(dom, ['type', 'role'], False, no_idx)
	assert '[10]' not in out_no_idx and '[21]' not in out_no_idx and '[30]' not in out_no_idx
	assert '<button icon_hint="send">' in out_no_idx

	with_idx = components.planner_hints({21: {'icon_hint': 'send'}}, compact_rows=True, keep_indices=True)
	assert with_idx.render_row is None
	assert with_idx.keep_indices is True
	out_with_idx = components.planner_dom(dom, ['type', 'role'], False, with_idx)
	assert '[10]<div' in out_with_idx
	assert '[21]<button icon_hint="send">' in out_with_idx
	assert '[30]<svg' in out_with_idx
	# Non-interactive wrapper div (node 20) still collapsed
	assert out_with_idx.count('<div') == 1


async def test_legacy_skills_with_pr27_keep_indices_and_rich_text_e2e(jev_browser, httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	url = serve_page(
		httpserver,
		'/legacy-skills-editor',
		"""
		<input id="title" value="Draft title" />
		<div id="body" contenteditable="true" style="width:420px;height:140px;border:1px solid #ccc">Initial</div>
		<button id="hover-btn" onmouseenter="this.setAttribute('data-hovered', 'yes')">Inspect Me</button>
		""",
	)
	open_picks = json.dumps({'decision': True, 'skills': [{'name': 'rich-text-editor', 'sections': [1]}]})
	fake = FakeJev(httpserver, [{'operation': 'STEP_DONE'}])
	agent = make_agent(
		f'Visit {url}, write bold text into the editor, hover the inspect button, and finish.',
		[],
		JevSettings(
			context_mode='legacy',
			screenshot_policy='always',
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local',
			trace_path=tmp_path / 'trace.jsonl',
			answer_llm=create_mock_llm(['{"text":"Done"}']),
		),
		browser_session=jev_browser,
	)
	ex = agent._jev
	assert ex is not None and ex.skills is not None
	assert ex.planner_context is None
	assert ex.input_views.planner is True
	assert ex.input_views.compact_rows is False

	# SystemMessage baked once with both component tree + indices + skill_protocol
	sys_text = str(agent._message_manager.system_prompt.content)
	assert 'an indented tree of page components with indices' in sys_text
	assert '<skill_protocol>' in sys_text

	# Dynamic planner LLM that reads the actual [N]<button> index from the Planner prompt and dispatches skill_element(hover)!
	planner_calls: list[list] = []
	step_idx = 0

	async def dynamic_llm(messages, output_format=None, **_kwargs):
		nonlocal step_idx
		step_idx += 1
		if step_idx == 1:
			# Selector opening call
			return ChatInvokeCompletion(
				completion=output_format.model_validate_json(open_picks) if output_format else open_picks,
				usage=None,
			)
		planner_calls.append(messages)
		user_text = str(messages[1].content)
		if len(planner_calls) == 1:
			raw = planner_action(
				'edit_rich_text',
				mode='replace',
				html='<p>Hello <strong>World</strong></p>',
				reason='Write formatted body',
			)
		elif len(planner_calls) == 2:
			m = re.search(r'\[(\d+)\]<button[^>]*>\s*Inspect Me', user_text)
			assert m is not None, f'Expected indexed hover button in planner prompt: {user_text}'
			hover_idx = int(m.group(1))
			raw = planner_action('skill_element', index=hover_idx, operation='hover')
		else:
			raw = finish()
		parsed = output_format.model_validate_json(raw) if output_format else raw
		return ChatInvokeCompletion(completion=parsed, usage=None)

	agent.llm.ainvoke = dynamic_llm  # type: ignore[method-assign]

	history = await agent.run(max_steps=6)
	assert not fake.errors and history.is_successful()
	# Verify rich text was written AND skill_element(hover) succeeded using the index the model actually read from PR #27 DOM
	body_html = await browser_eval(jev_browser, "document.querySelector('#body').innerHTML")
	assert 'World' in body_html and ('<strong>' in body_html or '<b>' in body_html)
	assert await browser_eval(jev_browser, "document.querySelector('#hover-btn').getAttribute('data-hovered')") == 'yes'

	assert len(planner_calls) >= 3
	# Byte-identical SystemMessage across turns
	assert planner_calls[0][0].content == planner_calls[-1][0].content
	first_user = str(planner_calls[0][1].content)
	# <task_skills> appears once before <agent_history>
	assert first_user.count('<task_skills>') == 1
	assert first_user.index('<task_skills>') < first_user.index('<agent_history>')
	# Compact PR #27 tree keeps numeric indices on interactive editor & button
	assert ']<div' in first_user and ']<button' in first_user


def _obs_with_checkboxes(doc, states_map: dict[int, tuple[str, bool]]):
	nodes = {
		idx: _make_node('input', node_id=idx, attrs={'type': 'checkbox', 'aria-label': label})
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
	# 1a) Parent checkbox clicked -> parent checked + 5 child checkboxes newly appear already checked -> appeared_selected (not other_selected)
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

	# 1b) Scrolling into view of an already-checked control must NOT emit other_selected or appeared_selected
	scroll_rec = rec.model_copy(update={'operation': 'SCROLL_DOWN', 'bu_action': {'scroll': {'down': True}}})
	scroll_eff = observed_effect(scroll_rec, basis, after_obs, after_sum, None)
	assert 'other_selected' not in scroll_eff and 'appeared_selected' not in scroll_eff

	# 1c) Already-visible sibling checkboxes flipping False -> True on CLICK -> other_selected reported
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

	# 2) Unchecking parent clears already-visible siblings -> other_cleared reported
	basis2 = EffectBasis.capture(after_obs, after_sum, after_obs.candidates['CLICK'][0])
	eff2 = observed_effect(rec, basis2, unchecked_all_obs, unchecked_all_sum, None)
	assert eff2['other_cleared_count'] == 5
	assert 'other_selected' not in eff2

	# 3) Ordinary single checkbox toggle -> zero group noise keys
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
			node = _make_node('input' if role in ('radio', 'textbox') else role, node_id=idx, attrs={'aria-label': name})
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
	# Passive span/div wrappers dropped; duplicate radio "1" deduplicated; book links & unnamed textbox kept
	assert scroll_eff['appeared'] == [
		'[12] link "素食者"',
		'[13] radio "1"',
		'[15] textbox "" placeholder="请输入"',
	]
	assert scroll_eff['appeared_count'] == 5

	# WAIT must retain both dynamic appeared controls and left_view (e.g. loading spinner gone)
	wait_rec = scroll_rec.model_copy(update={'operation': 'WAIT', 'bu_action': {'wait': {'seconds': 2}}})
	wait_eff = observed_effect(wait_rec, basis, after_obs, after_sum, None)
	assert 'appeared' in wait_eff and 'left_view' in wait_eff
	assert any('加载中' in item for item in wait_eff['left_view'])


@pytest.mark.parametrize(
	('use_thinking', 'flash_mode'),
	[(True, False), (False, False), (True, True)],
)
def test_skills_and_finish_answer_combined_prompt_is_consistent_across_templates(use_thinking, flash_mode):
	sp = SystemPrompt(
		use_thinking=use_thinking,
		flash_mode=flash_mode,
		jev_mode='isolated',
		jev_component_view=True,
		jev_keep_indices=True,
		jev_skills=True,
		jev_finish_answer=True,
	)
	content = str(sp.get_system_message().content)
	assert '<skill_protocol>' in content
	assert '"answer":"..."' in content
	assert 'Output exactly one action.' in content
	assert 'Choose one available action.' in content
	assert 'delegate_subgoal, edit_rich_text, or finish' not in content
	assert 'You have three actions:' not in content


def test_system_prompt_preserves_positional_arg_compatibility():
	# Arg #13 (index 12 after self, i.e. 13th param after max_actions_per_step) was jev_save_current before Stage 1A/2
	sp = SystemPrompt(
		1,  # max_actions_per_step
		None,  # override_system_message
		None,  # extend_system_message
		True,  # use_thinking
		False,  # flash_mode
		False,  # is_anthropic
		False,  # is_browser_use_model
		None,  # model_name
		'isolated',  # jev_mode
		'off',  # jev_screenshot_policy
		False,  # jev_compact_output
		False,  # jev_component_view
		True,  # jev_save_current (positional #13!)
	)
	content = str(sp.get_system_message().content)
	assert 'save_current=true' in content


async def test_injected_agent_state_refreshes_framework_prompt_and_aligns_finish_only(tmp_path, monkeypatch):
	# 1) Create initial agent without skills or finish_answer and capture its state
	monkeypatch.delenv('JEV_SKILLS', raising=False)
	monkeypatch.delenv('JEV_FINISH_ANSWER', raising=False)
	a1 = make_agent(
		'Do task',
		[],
		JevSettings(context_mode='legacy', jev_api_key='test', trace_path=tmp_path / 't1.jsonl'),
	)
	saved_state = a1.state.model_copy(deep=True)
	assert saved_state.message_manager_state.history.system_message is not None
	assert '<skill_protocol>' not in str(saved_state.message_manager_state.history.system_message.content)
	assert a1._jev is not None
	await a1._jev.aclose()

	# 2) Restore into a new agent with JEV_SKILLS=1 and JEV_FINISH_ANSWER=1 -> sent messages MUST reflect new prompt!
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1')
	a2 = Agent(
		task='Do task',
		llm=create_mock_llm([]),
		jev=JevSettings(context_mode='legacy', jev_api_key='test', trace_path=tmp_path / 't2.jsonl'),
		injected_agent_state=saved_state,
		use_vision=False,
	)
	sent_sys = str(a2._message_manager.get_messages()[0].content)
	assert '<skill_protocol>' in sent_sys
	assert '"answer":"..."' in sent_sys
	assert 'delegate_subgoal, edit_rich_text, or finish' not in sent_sys

	# 3) _force_completion_model with finish_answer aligns reminder to put response in answer, not reason
	a2._force_completion_model('unused', 'Reached limit.')
	ctx_msg = str(a2._message_manager.state.history.context_messages[-1].content)
	assert '"answer"' in ctx_msg and 'Put everything you verified into the reason' not in ctx_msg
	assert a2._jev is not None
	await a2._jev.aclose()

	# 4) Custom override_system_message on saved state is preserved when restored without override
	monkeypatch.delenv('JEV_SKILLS', raising=False)
	monkeypatch.delenv('JEV_FINISH_ANSWER', raising=False)
	a_custom = Agent(
		task='Custom task',
		llm=create_mock_llm([]),
		override_system_message='My custom planner instructions.',
		jev=JevSettings(context_mode='legacy', jev_api_key='test', trace_path=tmp_path / 't3.jsonl'),
		use_vision=False,
	)
	custom_state = a_custom.state.model_copy(deep=True)
	assert a_custom._jev is not None
	await a_custom._jev.aclose()
	a_restored_custom = Agent(
		task='Custom task',
		llm=create_mock_llm([]),
		jev=JevSettings(context_mode='legacy', jev_api_key='test', trace_path=tmp_path / 't4.jsonl'),
		injected_agent_state=custom_state,
		use_vision=False,
	)
	assert str(a_restored_custom._message_manager.get_messages()[0].content) == 'My custom planner instructions.'
	assert a_restored_custom._jev is not None
	await a_restored_custom._jev.aclose()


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

	# Planner second call receives observed_effect with other_selected_count=4 in handback!
	after_msgs = predict.await_args_list[1].args[0]
	combined = '\n'.join(str(m.content) for m in after_msgs)
	assert 'observed=' in combined and '"other_selected_count":4' in combined

	# Trace action_result includes observed_effect even in legacy mode
	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
	click_ev = next(e for e in events if e['event'] == 'action_result' and e['operation'] == 'CLICK')
	assert click_ev['observed_effect']['other_selected_count'] == 4

	# Jev requests must NOT receive observed_effect / recent_click magnet tags on CLICK candidates
	assert len(fake.requests) == 2
	second_jev_str = json.dumps(fake.requests[1], ensure_ascii=False)
	assert 'other_selected' not in second_jev_str and 'recent_click' not in second_jev_str
