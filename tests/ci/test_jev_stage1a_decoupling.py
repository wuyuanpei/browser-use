"""Stage 1A tests: JEV_SKILLS + edit_rich_text + PR #27 keep_indices, and decoupled/enhanced observed_effect."""

import json
from typing import Any, cast
from unittest.mock import AsyncMock

from browser_use.agent.jev import components
from browser_use.agent.jev.context import EffectBasis, observed_effect
from browser_use.agent.jev.skill_runtime import Element
from browser_use.agent.jev.views import ActionRecord, Candidate, JevSettings, Observation
from browser_use.dom.views import NodeType, SerializedDOMState, SimplifiedNode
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
	root = SimplifiedNode(_make_node('main', node_id=1), [editor_div, plain_wrapper])
	nodes = {10: editor_div.original_node, 21: btn.original_node}
	dom = SerializedDOMState(root, nodes)

	no_idx = components.planner_hints({21: {'icon_hint': 'send'}}, compact_rows=True, keep_indices=False)
	assert no_idx.render_row is not None
	out_no_idx = components.planner_dom(dom, ['type', 'role'], False, no_idx)
	assert '[10]' not in out_no_idx and '[21]' not in out_no_idx
	assert '<button icon_hint="send">' in out_no_idx

	with_idx = components.planner_hints({21: {'icon_hint': 'send'}}, compact_rows=True, keep_indices=True)
	assert with_idx.render_row is None
	assert with_idx.keep_indices is True
	out_with_idx = components.planner_dom(dom, ['type', 'role'], False, with_idx)
	assert '[10]<div' in out_with_idx
	assert '[21]<button icon_hint="send">' in out_with_idx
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
		f'Visit {url}, write bold text into the editor, and finish.',
		[
			open_picks,
			planner_action(
				'edit_rich_text',
				mode='replace',
				html='<p>Hello <strong>World</strong></p>',
				reason='Write formatted body',
			),
			finish(),
		],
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

	spy = AsyncMock(wraps=ex.usage.invoke)
	monkeypatch.setattr(ex.usage, 'invoke', spy)

	history = await agent.run(max_steps=6)
	assert not fake.errors and history.is_successful()
	# Verify rich text was written in default legacy + PR #27 + JEV_SKILLS mode
	body_html = await browser_eval(jev_browser, "document.querySelector('#body').innerHTML")
	assert 'World' in body_html and ('<strong>' in body_html or '<b>' in body_html)

	planner_calls = [c.args[3] for c in spy.await_args_list if c.args[1] == 'planner']
	assert len(planner_calls) >= 2
	# Byte-identical SystemMessage across turns
	assert planner_calls[0][0].content == planner_calls[-1][0].content
	first_user = str(planner_calls[0][1].content)
	# <task_skills> appears once before <agent_history>
	assert first_user.count('<task_skills>') == 1
	assert first_user.index('<task_skills>') < first_user.index('<agent_history>')
	# Compact PR #27 tree keeps numeric indices on interactive editor & button
	assert ']<div' in first_user and ']<button' in first_user

	# Also verify skill_element(hover) actually hits the indexed button in this live observation
	page = await ex.capture_browser_state(include_recent_events=False)
	ex._routed_target = (ex.step, jev_browser.agent_focus_target_id)
	ex._routed_observation = page
	btn_idx = next(i for i, n in page.dom_state.selector_map.items() if n.attributes.get('id') == 'hover-btn')
	hover_res = await agent.tools.registry.registry.actions['skill_element'].function(
		params=Element(index=btn_idx, operation='hover'),
		browser_session=jev_browser,
	)
	assert not hover_res.error
	assert await browser_eval(jev_browser, "document.querySelector('#hover-btn').getAttribute('data-hovered')") == 'yes'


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
	# 1) Parent checkbox clicked -> parent checked + 5 child checkboxes newly appear already checked (like #12)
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
	assert eff['other_selected_count'] == 5
	assert len(eff['other_selected']) == 3

	# 2) Unchecking parent clears already-visible siblings -> other_cleared reported
	cleared_obs, cleared_sum = _obs_with_checkboxes(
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
	basis2 = EffectBasis.capture(after_obs, after_sum, after_obs.candidates['CLICK'][0])
	eff2 = observed_effect(rec, basis2, cleared_obs, cleared_sum, None)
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
	basis3 = EffectBasis.capture(cleared_obs, cleared_sum, cleared_obs.candidates['CLICK'][3])
	eff3 = observed_effect(rec, basis3, single_obs, single_sum, None)
	assert eff3['states'] == [{'checked': False}, {'checked': True}]
	assert 'other_selected' not in eff3 and 'other_cleared' not in eff3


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
