"""Planner context must keep executable evidence and the agent's original history intact."""

import pytest

from browser_use import Agent
from browser_use.agent.jev.views import DelegateSubgoalParams, JevSettings, SubgoalRun
from browser_use.agent.message_manager.views import HistoryItem
from browser_use.agent.views import AgentStepInfo
from tests.ci.conftest import create_mock_llm
from tests.ci.test_jev_latency_phase1 import _make_summary


@pytest.fixture
async def planner(tmp_path, monkeypatch):
	monkeypatch.delenv('BROWSER_USE_JEV_COMPONENT_VIEW', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_CONTEXT', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_ROWS', raising=False)
	agent = Agent(
		task='Fill the form only.',
		llm=create_mock_llm(),
		jev=JevSettings(jev_api_key='test', trace_path=tmp_path / 'trace.jsonl', time_budget_seconds=300),
	)
	try:
		assert agent._jev is not None
		yield agent
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		if agent._jev is not None:
			await agent._jev.aclose()


def _stage(agent):
	ex = agent._jev
	goal = 'Fill dates.\nDo not submit.'
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective=goal, completion='Both dates visible.', reason='Verify dates.'),
		identity='dates',
		max_actions=5,
		started_step=1,
		start_url='https://example.com/form',
		start_site='example.com',
	)
	ex.runs.append(run)
	items = agent._message_manager.state.agent_history_items
	items.append(HistoryItem(step_number=1, action_results=f'Result\nDelegated sg1 to System1: {goal}'))
	for i in range(2, 8):
		items.append(
			HistoryItem(step_number=i, memory=f'System1 sg1: CLICK [{i}]', next_goal=goal, action_results=f'Result\nclicked {i}')
		)
	return run


def test_shared_goal_is_view_only_and_truncation_restores_objective(planner):
	ex = planner._jev
	mm = planner._message_manager
	run = _stage(planner)
	before = mm.agent_history_description
	result = ex._handback(run, ('no_effect', 'page unchanged'), None)
	history = mm._render_agent_history(compact_jev_history=True)
	assert history.count(run.params.objective) == 1
	assert history.count('System1 sg1: CLICK') == 6
	assert history.count('Result\nclicked') == 6
	assert mm.agent_history_description == before
	context = '\n'.join(m.text for m in result.context_messages)
	assert run.params.objective not in context
	assert 'Objective: see sg1 in agent_history.' in context
	assert 'Completion: Both dates visible.' in context and 'page unchanged' in context

	# A parse retry can have a shorter history than the original handback.
	mm.max_history_items = 6
	trimmed = mm._render_agent_history(compact_jev_history=True)
	assert 'previous steps omitted' in trimmed and 'Delegated sg1' not in trimmed
	assert run.params.objective in trimmed
	retry = '\n'.join(m.text for m in ex._planner().context_messages)
	assert retry.count(run.params.objective) == 1
	assert 'Objective: see' not in retry


async def test_context_through_real_agent_messages(planner):
	ex = planner._jev
	mm = planner._message_manager
	run = _stage(planner)
	ex._handback(run, ('step_done', 'review'), None)
	summary = _make_summary()
	planner._pending_state_message_kwargs = dict(
		browser_state_summary=summary, step_info=AgentStepInfo(step_number=8, max_steps=30), skip_state_update=True
	)
	from unittest.mock import AsyncMock

	planner._get_model_output_with_retry = AsyncMock()
	planner._handle_post_llm_processing = AsyncMock()
	await planner._get_next_action(summary)
	messages = planner._get_model_output_with_retry.call_args.args[0]
	body = mm.state.history.state_message.text
	assert body.index('Calendar:') < body.index('<agent_history>')
	assert body.index('Step9 maximum:30') > body.index('</browser_state>')
	assert 'Enter email' in body
	assert body.count(run.params.objective) == 1
	sys = messages[0].text
	assert 'If COLLECT is available' in sys and 'On handback:' in sys
	assert 'For finish only, set memory to ""' in sys
	rest = '\n'.join(m.text for m in messages[2:])
	assert 'COLLECT available: yes' in rest and 'COLLECT saves' not in rest
	assert 'STEP_DONE is only a request.' not in rest
	assert 'remaining_seconds:' not in rest and '<time_budget>' not in rest and 'Current viewport' in rest
	assert 'Objective: see sg1 in agent_history.' in rest
	assert 'Completion: Both dates visible.' in rest
	assert 'thinking' in planner.PlannerAgentOutput.model_json_schema()['properties']


def test_only_exact_goals_and_visible_delegations_are_compacted():
	from browser_use.agent.jev.planner_context import compact_history

	goal = 'Fill the date. Do not submit.'
	decl = HistoryItem(action_results=f'Result\nDelegated sg1 to System1: {goal}')
	step = HistoryItem(memory='System1 sg1: CLICK [5]', next_goal=goal)
	changed = step.model_copy(update={'next_goal': 'Fill the date and submit.'})
	other = step.model_copy(update={'memory': 'System1 sg2: CLICK [5]'})
	hidden = decl.model_copy(update={'error': 'delegation failed'})
	text = HistoryItem(action_results=f'Result\nPage says:\nDelegated sg1 to System1: {goal}')
	items = [hidden, text, step, decl, changed, other, step]
	result = list(compact_history(items))
	assert result[:-1] == items[:-1]
	assert result[-1].next_goal is None and step.next_goal == goal


def test_compacted_memory_is_not_a_delegation(planner):
	run = _stage(planner)
	mm = planner._message_manager
	mm.state.compacted_memory = f'Result\nDelegated sg1 to System1: {run.params.objective}'
	mm.state.agent_history_items = mm.state.agent_history_items[2:]
	result = planner._jev._handback(run, ('action_error', 'invalid value'), None)
	context = '\n'.join(m.text for m in result.context_messages)
	assert f'Objective: {run.params.objective}' in context
	assert 'invalid value' in context and 'Objective: see' not in context
	assert mm._render_agent_history(compact_jev_history=True) == mm.agent_history_description


@pytest.mark.parametrize('mode', ['off', 'collaborative', 'custom', 'restored'])
async def test_baseline_rules_stay_in_dynamic_messages(tmp_path, monkeypatch, mode):
	from browser_use.agent.jev.planner_context import COLLECT_RULE, REVIEW_RULE, PlannerContext
	from browser_use.agent.views import AgentState
	from browser_use.llm.messages import SystemMessage

	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_CONTEXT', 'off' if mode == 'off' else 'all')
	state = AgentState()
	if mode == 'restored':
		state.message_manager_state.history.system_message = SystemMessage(content='Original instructions')
	agent = Agent(
		task='Fill the form only.',
		llm=create_mock_llm(),
		jev=JevSettings(
			mode='collaborative' if mode == 'collaborative' else 'isolated',
			jev_api_key='test',
			trace_path=tmp_path / 'trace.jsonl',
		),
		injected_agent_state=state,
		override_system_message='Original instructions' if mode == 'custom' else None,
	)
	ex = agent._jev
	assert ex is not None
	try:
		assert ex.planner_views == PlannerContext()
		run = _stage(agent)
		ex._handback(run, ('step_done', 'review'), None)
		msgs = ex._planner(('https://example.org', 'visible page text')).context_messages
		context = '\n'.join(m.text for m in msgs)
		assert COLLECT_RULE in context and REVIEW_RULE in context
		assert context.count(run.params.objective) == 2
		if mode in ('custom', 'restored'):
			system = agent._message_manager.state.history.system_message
			assert system is not None and system.text == 'Original instructions'
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await ex.aclose()


def test_context_flags_are_independent(monkeypatch):
	from browser_use.agent.jev.planner_context import PlannerContext

	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_CONTEXT', raising=False)
	expected = PlannerContext(history=True, references=True, layout=True, finish=True)
	assert PlannerContext.configured(True) == expected
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_CONTEXT', 'all')
	assert PlannerContext.configured(True) == expected
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_CONTEXT', 'off')
	assert PlannerContext.configured(True) == PlannerContext()
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_CONTEXT', 'history,finish')
	assert PlannerContext.configured(True) == PlannerContext(history=True, finish=True)
	assert PlannerContext.configured(False) == PlannerContext()
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_CONTEXT', 'typo')
	with pytest.raises(ValueError, match='BROWSER_USE_JEV_PLANNER_CONTEXT'):
		PlannerContext.configured(True)


def test_calendar_is_refreshed_when_date_changes(monkeypatch, tmp_path):
	from datetime import datetime
	from unittest.mock import Mock

	from tests.ci.test_prompt_step_meta_suffix import _make_prompt

	prompt = _make_prompt(tmp_path)
	prompt.calendar_first = True
	clock = Mock()
	clock.now.side_effect = [datetime(2026, 12, 31, 23, 59), datetime(2027, 1, 1)]
	monkeypatch.setattr('browser_use.agent.prompts.datetime', clock)
	first = prompt.get_user_message(False).text
	second = prompt.get_user_message(False).text
	assert 'Today:2026-12-31' in first and 'Today:2027-01-01' in second
	assert first.count('Calendar:') == second.count('Calendar:') == 1
	assert first.partition('<agent_history>')[2] == second.partition('<agent_history>')[2]


def test_fold_system1_history_is_view_only_monotonic_and_preserves_errors_and_delegations(planner):
	mm = planner._message_manager
	items = mm.state.agent_history_items
	goal1 = 'Open form and fill Q1.'
	goal2 = 'Fill Q2 and Q3.'
	goal3 = 'Fill Q4.'

	# Turn 1: initial
	t1 = mm._render_agent_history(compact_jev_history=True, fold_jev_system1=True, active_handback_run_id=None)

	# Turn 2: Planner delegated sg1, System1 ran 3 scrolls + 1 click + 1 failed click, handed back sg1
	items.append(HistoryItem(step_number=1, memory='Need Q1', action_results=f'Result\nDelegated sg1 to System1: {goal1}'))
	items.append(
		HistoryItem(
			step_number=2,
			memory='System1 sg1: SCROLL_DOWN [page] the whole page (operation p=0.98, target p=1.00)',
			next_goal=goal1,
			action_results='Result\nScrolled down 0.8 pages',
		)
	)
	items.append(
		HistoryItem(
			step_number=3,
			memory='System1 sg1: SCROLL_DOWN [page] the whole page (operation p=0.95, target p=1.00)',
			next_goal=goal1,
			action_results='Result\nScrolled down 0.8 pages',
		)
	)
	items.append(
		HistoryItem(
			step_number=4,
			memory='System1 sg1: CLICK [10] radio "本科" (operation p=0.92, target p=0.81)',
			next_goal=goal1,
			action_results='Result\nClicked radio 本科',
		)
	)
	items.append(
		HistoryItem(
			step_number=5,
			memory='System1 sg1: TYPE_TEXT [12] textbox "月薪" text="5000" (operation p=0.88, target p=0.77)',
			next_goal=goal1,
			action_results='Error: element detached',
		)
	)
	t2 = mm._render_agent_history(compact_jev_history=True, fold_jev_system1=True, active_handback_run_id='sg1')
	t2_retry = mm._render_agent_history(compact_jev_history=True, fold_jev_system1=True, active_handback_run_id='sg1')
	# Active handback sg1 micro-steps omitted from <agent_history> (shown once in <system1_handback>), delegation kept verbatim
	assert t2 == t2_retry
	assert t2.startswith(t1)
	assert f'Delegated sg1 to System1: {goal1}' in t2
	assert 'SCROLL_DOWN' not in t2 and 'operation p=' not in t2

	# Turn 3: Planner delegated sg2, System1 ran 1 wait + 1 click, handed back sg2
	items.append(HistoryItem(step_number=6, memory='Q1 done', action_results=f'Result\nDelegated sg2 to System1: {goal2}'))
	items.append(
		HistoryItem(
			step_number=7,
			memory='System1 sg2: WAIT (operation p=0.99)',
			next_goal=goal2,
			action_results='Result\nWaited for 2 seconds',
		)
	)
	items.append(
		HistoryItem(
			step_number=8,
			memory='System1 sg2: CLICK [20] span "工学" (operation p=0.96, target p=0.84)',
			next_goal=goal2,
			action_results='Result\nClicked span 工学',
		)
	)
	t3 = mm._render_agent_history(compact_jev_history=True, fold_jev_system1=True, active_handback_run_id='sg2')
	# Strict monotonic prefix cache invariant: entire t2 is an exact byte prefix of t3!
	assert t3.startswith(t2)
	assert 'System1 sg1 summary (4 actions):' in t3
	assert 'CLICK [10] radio "本科"' in t3
	assert 'TYPE_TEXT [12] textbox "月薪" text="5000" [Error: element detached]' in t3
	assert 'scrolled x2' in t3
	assert 'operation p=' not in t3
	assert f'Delegated sg2 to System1: {goal2}' in t3

	# Turn 4: Planner delegated sg3, handed back sg3 -> t3 is exact byte prefix of t4!
	items.append(HistoryItem(step_number=9, memory='Q2 done', action_results=f'Result\nDelegated sg3 to System1: {goal3}'))
	t4 = mm._render_agent_history(compact_jev_history=True, fold_jev_system1=True, active_handback_run_id='sg3')
	assert t4.startswith(t3)
	assert 'System1 sg2 summary (2 actions): CLICK [20] span "工学"; waited x1' in t4

	# Underlying full history for Answer / evaluation must remain 100% untouched!
	raw_full = mm.agent_history_description
	assert raw_full.count('SCROLL_DOWN [page]') == 2
	assert 'operation p=0.98' in raw_full

	# Truncation edge case: when max_history_items drops Delegated sg2, sg2's goal is still preserved on the folded summary
	mm.max_history_items = 4
	trimmed = mm._render_agent_history(compact_jev_history=True, fold_jev_system1=True, active_handback_run_id='sg3')
	assert 'previous steps omitted' in trimmed
	assert goal2 in trimmed


def test_fold_system1_env_flag(monkeypatch):
	from browser_use.agent.jev.planner_context import fold_system1_enabled

	monkeypatch.delenv('BROWSER_USE_JEV_HISTORY_FOLD', raising=False)
	assert fold_system1_enabled(True) is False
	assert fold_system1_enabled(False) is False
	monkeypatch.setenv('BROWSER_USE_JEV_HISTORY_FOLD', 'on')
	assert fold_system1_enabled(True) is True
	assert fold_system1_enabled(False) is False
	monkeypatch.setenv('BROWSER_USE_JEV_HISTORY_FOLD', 'off')
	assert fold_system1_enabled(True) is False
	monkeypatch.setenv('BROWSER_USE_JEV_HISTORY_FOLD', 'invalid')
	with pytest.raises(ValueError, match='BROWSER_USE_JEV_HISTORY_FOLD'):
		fold_system1_enabled(True)


@pytest.mark.parametrize(
	('use_thinking', 'flash_mode'),
	[(True, False), (False, False), (True, True)],
)
def test_slimmed_planner_templates_preserve_all_replacement_anchors_and_guardrails(monkeypatch, use_thinking, flash_mode):
	from browser_use.agent.prompts import SystemPrompt

	# Default loads the proven base template even when jev_component_view=True
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_PROMPT', raising=False)
	default_prompt = str(
		SystemPrompt(
			use_thinking=use_thinking,
			flash_mode=flash_mode,
			jev_mode='isolated',
			jev_component_view=True,
			jev_compact_output=bool(use_thinking and not flash_mode),
			jev_finish_answer=True,
		).get_system_message().content
	)
	assert 'Never delegate a zero-action' not in default_prompt
	assert 'an indented tree of page components' in default_prompt
	if use_thinking and not flash_mode:
		assert 'Keep "thinking" to 1-2 brief sentences' in default_prompt
		assert 'do not delegate a read-only pre-scan or scroll-back re-check' in default_prompt
		assert 'unconfirmed offscreen fields, collection completeness, lazy/virtual-scroll lists, or rich-text formatting/structure' in default_prompt
		assert 'On multi-screen forms (<page_info> >1 page above/below)' in default_prompt
		assert 'never delegate a zero-action "read/summarize/report" stage' in default_prompt
		assert 'COLLECT, save_current, edit_rich_text, read_structure, rich-text toolbar stages' in default_prompt
		assert 'keep reason to one brief verification clause (<=30 words)' in default_prompt

	# Opt-in slim template preserves all replacement anchors and 6 safety guardrails
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_PROMPT', 'slim')

	base = str(
		SystemPrompt(
			use_thinking=use_thinking,
			flash_mode=flash_mode,
			jev_mode='isolated',
			jev_component_view=True,
			jev_compact_output=bool(use_thinking and not flash_mode),
			jev_finish_answer=True,
		).get_system_message().content
	)
	assert len(base) < 10500
	assert 'an indented tree of page components' in base
	assert 'interactive elements with indices' not in base
	assert 'Never delegate a zero-action' in base
	assert 'virtual-scroll or lazy-loaded' in base
	assert '"answer":"..."' in base
	assert 'answer helper writes it from the saved pages' not in base

	# Verify save_current + source_prompt anchors on slim template
	src = str(
		SystemPrompt(
			use_thinking=use_thinking,
			flash_mode=flash_mode,
			jev_mode='isolated',
			jev_component_view=True,
			jev_save_current=True,
			jev_finish_answer=True,
		).get_system_message().content
	)
	assert 'read_across_scroll=true' in src
	assert '"save_current":true' in src
	assert 'never the saved text' not in src

	# Verify rich_source and formatted_input anchors on slim template
	rich = str(
		SystemPrompt(
			use_thinking=use_thinking,
			flash_mode=flash_mode,
			jev_mode='isolated',
			jev_component_view=True,
			jev_rich_source=True,
		).get_system_message().content
	)
	assert 'source_body' in rich
	assert 'Group plain fields of one form or dialog into one subgoal.' in rich
	fmt = str(
		SystemPrompt(
			use_thinking=use_thinking,
			flash_mode=flash_mode,
			jev_mode='isolated',
			jev_component_view=True,
			jev_formatted_input=True,
		).get_system_message().content
	)
	assert 'formatted_body' in fmt

	# Verify JEV_SKILLS anchors
	skilled = str(
		SystemPrompt(
			use_thinking=use_thinking,
			flash_mode=flash_mode,
			jev_mode='isolated',
			jev_component_view=True,
			jev_keep_indices=True,
			jev_skills=True,
			jev_finish_answer=True,
		).get_system_message().content
	)
	assert '<skill_protocol>' in skilled
	assert 'System1 handles delegated actions.' in skilled
	assert 'Choose one available action.' in skilled
	assert 'an indented tree of page components with indices' in skilled
	assert 'Enable the required rich-text formatting before entering' not in skilled


async def test_optional_delegate_reason_switch_and_schema_isolation(monkeypatch, tmp_path):
	from browser_use.agent.jev.planner_context import optional_delegate_reason_enabled
	from browser_use.agent.jev.views import optional_reason_delegate_model

	monkeypatch.delenv('BROWSER_USE_JEV_OPTIONAL_DELEGATE_REASON', raising=False)
	assert not optional_delegate_reason_enabled(True)
	monkeypatch.setenv('BROWSER_USE_JEV_OPTIONAL_DELEGATE_REASON', 'on')
	assert optional_delegate_reason_enabled(True)
	assert not optional_delegate_reason_enabled(False)
	monkeypatch.setenv('BROWSER_USE_JEV_OPTIONAL_DELEGATE_REASON', 'invalid')
	with pytest.raises(ValueError, match='BROWSER_USE_JEV_OPTIONAL_DELEGATE_REASON'):
		optional_delegate_reason_enabled(True)

	# Base schema keeps reason strictly required and hides private tracking attribute.
	base_schema = DelegateSubgoalParams.model_json_schema()
	assert 'reason' in base_schema['required']
	assert '_reason_source' not in base_schema['properties']
	assert 'reason_source' not in base_schema['properties']

	# Compact subclass removes reason from required, recovers from objective, and tags reason_source.
	compact_cls = optional_reason_delegate_model(DelegateSubgoalParams)
	compact_schema = compact_cls.model_json_schema()
	assert 'reason' not in compact_schema['required']
	assert '_reason_source' not in compact_schema['properties']

	omitted = compact_cls.model_validate({'objective': 'Open docs', 'completion': 'Docs visible'})
	assert omitted.reason == 'Open docs'
	assert omitted.reason_source == 'fallback'
	assert 'reason_source' not in omitted.model_dump()

	explicit = compact_cls.model_validate({'objective': 'Open docs', 'completion': 'Docs visible', 'reason': 'Verified'})
	assert explicit.reason == 'Verified'
	assert explicit.reason_source == 'planner'

	# Legacy non-compact or component-view-off agent never uses the optional-reason subclass.
	monkeypatch.setenv('BROWSER_USE_JEV_OPTIONAL_DELEGATE_REASON', 'on')
	monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'both')
	agent_compact = Agent(
		task='Task',
		llm=create_mock_llm(),
		jev=JevSettings(
			jev_api_key='local-test', mode='isolated', compact_planner_output=True, trace_path=tmp_path / 't1.jsonl'
		),
	)
	agent_legacy = Agent(
		task='Task',
		llm=create_mock_llm(),
		jev=JevSettings(
			jev_api_key='local-test', mode='isolated', compact_planner_output=False, trace_path=tmp_path / 't2.jsonl'
		),
	)
	try:
		assert agent_compact._jev is not None and agent_compact._jev.optional_delegate_reason
		compact_action_schema = agent_compact._planner_output_format().model_json_schema()
		assert 'reason' not in compact_action_schema['$defs']['CompactDelegateSubgoalParams']['required']
		assert 'you may omit "reason" on delegate_subgoal' in str(agent_compact._message_manager.system_prompt.content)

		assert agent_legacy._jev is not None and not agent_legacy._jev.optional_delegate_reason
		legacy_action_schema = agent_legacy._planner_output_format().model_json_schema()
		assert 'reason' in legacy_action_schema['$defs']['DelegateSubgoalParams']['required']
	finally:
		for ag in (agent_compact, agent_legacy):
			await ag.eventbus.stop(clear=True, timeout=3)
			if ag._jev is not None:
				await ag._jev.aclose()


def test_compact_history_strips_only_strict_single_line_system1_noise():
	from browser_use.agent.jev.planner_context import compact_history

	items = [
		HistoryItem(step_number=1, action_results='Result\nDelegated sg1 to System1: Fill form'),
		HistoryItem(
			step_number=2,
			memory='System1 sg1: CLICK [10] button "Save" (operation p=0.91, target p=0.88)',
			action_results='Result\nClicked button "Save" id=el-id-12-3',
		),
		HistoryItem(
			step_number=3,
			memory='System1 sg1: CLICK [11] link "Docs" (operation p=0.95, target p=0.99)',
			action_results='Result\nClicked a "Docs". Automatically switched to new tab (tab_id: 2EA2).',
		),
		HistoryItem(
			step_number=4,
			memory='System1 sg1: TYPE_TEXT [12] textbox "Date" text="2026-01-01" (operation p=0.84, target p=1.00)',
			action_results="Result\nTyped '2026-01-01'",
		),
		HistoryItem(
			step_number=5,
			memory='System1 sg1: TYPE_TEXT [13] textbox "City" text="Sha" (operation p=0.84, target p=1.00)',
			action_results="Result\nTyped 'Sha'\n💡 This is an autocomplete field. Wait for suggestions to appear.",
		),
		HistoryItem(
			step_number=6,
			memory='System1 sg1: TYPE_TEXT [14] textbox "Date" text="2026-1-1" (operation p=0.84, target p=1.00)',
			action_results="Result\nTyped '2026-1-1'\n⚠️ Note: the field's actual value '2026-01-01' differs from typed text '2026-1-1'.",
		),
		HistoryItem(
			step_number=7,
			memory='System1 sg1: SCROLL_DOWN [page] the whole page (operation p=0.90, target p=1.00)',
			action_results='Result\nScrolled down the page 0.8 pages',
		),
		HistoryItem(
			step_number=8,
			memory='System1 sg1: SCROLL_DOWN [region:99] region "List" (operation p=0.90, target p=1.00)',
			action_results='Result\nScrolled region:99 down 420px',
		),
		HistoryItem(
			step_number=9,
			memory='System1 sg1: WAIT (operation p=0.97)',
			action_results='Result\nWaited for 2 seconds',
		),
		HistoryItem(
			step_number=10,
			memory='System1 sg1: COLLECT (operation p=0.93)',
			action_results='Result\nSaved page p1 (https://example.com/a): summary text',
		),
		HistoryItem(
			step_number=11,
			memory='Planner rich-text edit',
			action_results='Result\nedit_rich_text(replace): text_verified=True style_verified=True',
		),
	]
	out = list(compact_history(items))
	# Routine single-line echoes and probability tails are stripped while preserving every action line.
	assert out[1].memory == 'System1 sg1: CLICK [10] button "Save"'
	assert out[1].action_results is None
	assert out[3].memory == 'System1 sg1: TYPE_TEXT [12] textbox "Date" text="2026-01-01"'
	assert out[3].action_results is None
	assert out[6].memory == 'System1 sg1: SCROLL_DOWN [page] the whole page'
	assert out[6].action_results is None
	assert out[8].memory == 'System1 sg1: WAIT'
	assert out[8].action_results is None

	# Protected results (new tab, autocomplete hint, mismatch note, region scroll, COLLECT, rich-text) stay intact.
	assert out[2].memory == 'System1 sg1: CLICK [11] link "Docs"'
	assert out[2].action_results == items[2].action_results
	assert out[4].action_results == items[4].action_results
	assert out[5].action_results == items[5].action_results
	assert out[7].action_results == items[7].action_results
	assert out[9].action_results == items[9].action_results
	assert out[10] == items[10]

	# Original HistoryItems remain untouched.
	assert '(operation p=0.91' in (items[1].memory or '')
	assert items[1].action_results is not None


def test_render_handback_trims_intermediate_scroll_appeared_and_redundant_focus_preserving_href():
	from browser_use.agent.jev.prompts import render_handback
	from browser_use.agent.jev.views import ActionRecord, Handback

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
		handback=Handback(reason='step_done', detail='done', step=4),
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
	rendered = render_handback(run, False, effects=effects)
	# Intermediate scroll omits verbose appeared list while keeping appeared_count.
	assert 'https://books.example/old' not in rendered
	assert '"appeared_count":12' in rendered
	# Redundant focus=[None, target_label] is omitted while readback and states remain.
	assert '"readback":"Turing"' in rendered
	assert '"focus":' not in rendered
	# Final scroll preserves appeared list AND href verbatim.
	assert 'https://books.example/p2' in rendered
	# Original effects dict is never mutated.
	assert 'appeared' in effects[1] and 'focus' in effects[2]
