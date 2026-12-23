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
	assert 'remaining_seconds:' in rest and 'Current viewport' in rest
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
		assert ex.planner_context == PlannerContext()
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


def test_compact_history_strips_only_strict_single_line_system1_noise():
	from browser_use.agent.jev.planner_context import compact_history
	from browser_use.agent.message_manager.views import HistoryItem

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
	assert out[1].memory == 'System1 sg1: CLICK [10] button "Save"'
	assert out[1].action_results is None
	assert out[3].memory == 'System1 sg1: TYPE_TEXT [12] textbox "Date" text="2026-01-01"'
	assert out[3].action_results is None
	assert out[6].memory == 'System1 sg1: SCROLL_DOWN [page] the whole page'
	assert out[6].action_results is None
	assert out[8].memory == 'System1 sg1: WAIT'
	assert out[8].action_results is None

	assert out[2].memory == 'System1 sg1: CLICK [11] link "Docs"'
	assert out[2].action_results == items[2].action_results
	assert out[4].action_results == items[4].action_results
	assert out[5].action_results == items[5].action_results
	assert out[7].action_results == items[7].action_results
	assert out[9].action_results == items[9].action_results
	assert out[10] == items[10]

	assert '(operation p=0.91' in (items[1].memory or '')
	assert items[1].action_results is not None
