"""Real-Chromium CI tests for Round-4 progress tracking, stagnation notice, dead-control suppression, and stop-loss."""

import json
from typing import Literal

from browser_use import Agent
from browser_use.agent.jev import JevSettings
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_executor import planner_action, subgoal


def _read_trace(path) -> list[dict]:
	return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


async def test_checkbox_state_progress_and_oscillation_rejection(jev_browser, httpserver, tmp_path):
	"""Checkbox clicks count as state_progress on a visited page; toggling back to a seen state does not."""
	url = serve_page(
		httpserver,
		'/checkbox-progress',
		"""
		<label><input id="cb1" type="checkbox"> Option A</label>
		<label><input id="cb2" type="checkbox"> Option B</label>
		""",
	)
	FakeJev(
		httpserver,
		[
			# Subgoal 1: check Option A (new URL -> url_new, records S0 and S1)
			{'operation': 'CLICK', 'target': {'role': 'checkbox', 'element': 'Option A'}},
			{'operation': 'STEP_DONE'},
			# Subgoal 2: check Option B on already-visited URL (new state S2 -> state_progress)
			{'operation': 'CLICK', 'target': {'role': 'checkbox', 'element': 'Option B'}},
			{'operation': 'STEP_DONE'},
			# Subgoal 3: uncheck Option B returning to already-seen state S1 -> no progress
			{'operation': 'CLICK', 'target': {'role': 'checkbox', 'element': 'Option B'}},
			{'operation': 'STEP_DONE'},
		],
	)
	trace_path = tmp_path / 'trace.jsonl'
	agent = Agent(
		task=f'Open {url} and test checkboxes.',
		llm=create_mock_llm(
			[
				subgoal('Check Option A'),
				subgoal('Check Option B'),
				subgoal('Uncheck Option B'),
				planner_action('finish', success=True, reason='Done'),
			]
		),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			trace_path=trace_path,
			min_operation_probability=0,
			min_target_probability=0,
			answer_llm=create_mock_llm(['{"text":"Done."}']),
		),
	)
	await agent.run(max_steps=15)
	handbacks = [e for e in _read_trace(trace_path) if e.get('event') == 'handback']
	assert len(handbacks) == 3
	assert handbacks[0]['progress'] is True
	assert handbacks[0]['progress_reason'] == 'url_new'
	assert handbacks[1]['progress'] is True
	assert handbacks[1]['progress_reason'] == 'state_progress'
	assert handbacks[2]['progress'] is False
	assert handbacks[2]['progress_reason'] is None
	assert agent._jev is not None
	assert agent._jev._no_progress_runs == 1


async def test_scroll_progress_and_empty_rescroll_rejection(jev_browser, httpserver, tmp_path):
	"""Scrolling to a new viewport position counts as state_progress; scrolling back to a seen position does not."""
	url = serve_page(
		httpserver,
		'/scroll-progress',
		"""
		<div style="height: 220vh; padding-top: 10px">100</div>
		<div id="bottom">200</div>
		""",
	)
	FakeJev(
		httpserver,
		[
			# Subgoal 1: stay at top (url_new, seeds S_top)
			{'operation': 'STEP_DONE'},
			# Subgoal 2: scroll down to new scroll offset (state_progress, seeds S_down)
			{'operation': 'SCROLL_DOWN', 'target': 'page'},
			{'operation': 'STEP_DONE'},
			# Subgoal 3: scroll back up to S_top (already seen -> no progress)
			{'operation': 'SCROLL_UP', 'target': 'page'},
			{'operation': 'STEP_DONE'},
		],
	)
	trace_path = tmp_path / 'trace.jsonl'
	agent = Agent(
		task=f'Open {url} and scroll.',
		llm=create_mock_llm(
			[
				subgoal('Inspect top'),
				subgoal('Scroll down'),
				subgoal('Scroll back up'),
				planner_action('finish', success=True, reason='Done'),
			]
		),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			trace_path=trace_path,
			min_operation_probability=0,
			min_target_probability=0,
			answer_llm=create_mock_llm(['{"text":"Done."}']),
		),
	)
	await agent.run(max_steps=15)
	handbacks = [e for e in _read_trace(trace_path) if e.get('event') == 'handback']
	assert len(handbacks) == 3
	assert handbacks[0]['progress_reason'] == 'url_new'
	assert handbacks[1]['progress'] is True
	assert handbacks[1]['progress_reason'] == 'state_progress'
	assert handbacks[2]['progress'] is False
	assert handbacks[2]['progress_reason'] is None


async def test_stagnation_decision_point_count_and_policy_hint(jev_browser, httpserver, tmp_path):
	"""<stagnation_decision_point> reports actual run count and only mentions screenshot_required under smart policy."""
	url = serve_page(httpserver, '/stagnation-notice', '<p>Static page</p>')
	await jev_browser.navigate_to(url)

	policies: tuple[tuple[Literal['always', 'smart'], bool], ...] = (('always', False), ('smart', True))
	for policy, expect_hint in policies:
		agent = Agent(
			task='Check stagnation notice.',
			llm=create_mock_llm([]),
			browser_session=jev_browser,
			use_judge=False,
			jev=JevSettings(
				jev_api_key='local-test',
				jev_base_url=httpserver.url_for('/'),
				screenshot_policy=policy,
				trace_path=tmp_path / f'trace_{policy}.jsonl',
			),
		)
		assert agent._jev is not None
		agent._jev._no_progress_runs = 4
		route_res = agent._jev._planner((url, 'Static page'))
		assert route_res.context_messages is not None
		notice = next(
			(
				m.content
				for m in route_res.context_messages
				if isinstance(m.content, str) and '<stagnation_decision_point>' in m.content
			),
			'',
		)
		assert 'The last 4 delegated stages made no substantive progress.' in notice
		assert ('screenshot_required=true' in notice) is expect_hint


async def test_dead_control_suppressed_once_across_subgoal_then_restored(jev_browser, httpserver, tmp_path):
	"""Repeated no_effect click on one control suppresses it for 1 decision cycle of the next subgoal, then restores it."""
	url = serve_page(
		httpserver,
		'/dead-control',
		"""
		<button id="dead" type="button">Dead Tab</button>
		<button id="other" type="button">Other Tab</button>
		<button id="real" type="button" onclick="document.getElementById('out').textContent='Opened'">Real Tab</button>
		<div id="out">Idle</div>
		""",
	)
	fake = FakeJev(
		httpserver,
		[
			# Subgoal 1: click Dead Tab twice -> no_effect handback (arms _dead_click TTL=1)
			{'operation': 'CLICK', 'target': 'Dead Tab'},
			{'operation': 'CLICK', 'target': 'Dead Tab'},
			# Subgoal 2 step 1: Dead Tab is suppressed; click Other Tab (no-op) -> consumes TTL=1
			{'operation': 'CLICK', 'target': 'Other Tab'},
			# Subgoal 2 step 2: Dead Tab is restored in candidates; click Real Tab -> done
			{'operation': 'CLICK', 'target': 'Real Tab'},
			{'operation': 'STEP_DONE'},
		],
	)
	trace_path = tmp_path / 'trace.jsonl'
	agent = Agent(
		task=f'Open {url} and open Real Tab.',
		llm=create_mock_llm(
			[
				subgoal('Open the target tab'),
				subgoal('Try another tab'),
				planner_action('finish', success=True, reason='Opened'),
			]
		),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			trace_path=trace_path,
			min_operation_probability=0,
			min_target_probability=0,
			answer_llm=create_mock_llm(['{"text":"Opened."}']),
		),
	)
	history = await agent.run(max_steps=16)
	assert history.is_successful()
	assert not fake.errors
	# Request 0 & 1 (Subgoal 1): Dead Tab offered
	assert any(
		'Dead Tab' in FakeJev.field(k, v, 'element') for k, v in fake.requests[0]['questions']['click_target']['criteria'].items()
	)
	# Request 2 (Subgoal 2 Step 1): Dead Tab suppressed, Other/Real Tab still offered
	req2_criteria = fake.requests[2]['questions']['click_target']['criteria']
	assert all('Dead Tab' not in FakeJev.field(k, v, 'element') for k, v in req2_criteria.items())
	assert any('Real Tab' in FakeJev.field(k, v, 'element') for k, v in req2_criteria.items())
	# Request 3 (Subgoal 2 Step 2): TTL=1 expired, Dead Tab is restored
	req3_criteria = fake.requests[3]['questions']['click_target']['criteria']
	assert any('Dead Tab' in FakeJev.field(k, v, 'element') for k, v in req3_criteria.items())
	suppressed = [e for e in _read_trace(trace_path) if e.get('event') == 'dead_control_suppressed']
	assert len(suppressed) == 1
	assert suppressed[0]['clicks_after'] == suppressed[0]['clicks_before'] - 1


async def test_dead_control_not_suppressed_when_sole_candidate(jev_browser, httpserver, tmp_path):
	"""Never suppress a dead control if it is the only clickable candidate on the page."""
	url = serve_page(httpserver, '/sole-dead', '<button id="only" type="button">Only Button</button>')
	fake = FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': 'Only Button'},
			{'operation': 'CLICK', 'target': 'Only Button'},
			{'operation': 'UNABLE'},
		],
	)
	trace_path = tmp_path / 'trace.jsonl'
	agent = Agent(
		task=f'Open {url} and click Only Button.',
		llm=create_mock_llm(
			[
				subgoal('Click Only Button'),
				subgoal('Retry Only Button'),
				planner_action('finish', success=False, reason='Unresponsive'),
			]
		),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			trace_path=trace_path,
			min_operation_probability=0,
			min_target_probability=0,
			answer_llm=create_mock_llm(['{"text":"Unresponsive."}']),
		),
	)
	await agent.run(max_steps=12)
	assert not fake.errors
	req2_criteria = fake.requests[2]['questions']['click_target']['criteria']
	assert any('Only Button' in FakeJev.field(k, v, 'element') for k, v in req2_criteria.items())
	assert not [e for e in _read_trace(trace_path) if e.get('event') == 'dead_control_suppressed']


async def test_dead_control_not_suppressed_on_rich_text_page(jev_browser, httpserver, tmp_path):
	"""Rich-text pages (obs.editor_format_node present) must never suppress toolbar or page click controls."""
	url = serve_page(
		httpserver,
		'/rich-text-dead',
		"""
		<button id="swatch" type="button">Red Swatch</button>
		<button id="bold" type="button">Bold</button>
		<div id="ed" role="textbox" aria-label="Body" contenteditable="true" style="width:300px;height:100px">Hello</div>
		""",
	)
	fake = FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': 'Red Swatch'},
			{'operation': 'CLICK', 'target': 'Red Swatch'},
			{'operation': 'STEP_DONE'},
		],
	)
	trace_path = tmp_path / 'trace.jsonl'
	agent = Agent(
		task=f'Open {url} and format text.',
		llm=create_mock_llm(
			[
				subgoal('Click Red Swatch'),
				subgoal('Retry formatting'),
				planner_action('finish', success=True, reason='Done'),
			]
		),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			trace_path=trace_path,
			min_operation_probability=0,
			min_target_probability=0,
			answer_llm=create_mock_llm(['{"text":"Done."}']),
		),
	)
	await agent.run(max_steps=12)
	assert not fake.errors
	req2_criteria = fake.requests[2]['questions']['click_target']['criteria']
	assert any('Red Swatch' in FakeJev.field(k, v, 'element') for k, v in req2_criteria.items())
	assert not [e for e in _read_trace(trace_path) if e.get('event') == 'dead_control_suppressed']


async def test_dead_control_cleared_when_page_state_changes(jev_browser, httpserver, tmp_path):
	"""If progress_state_key changes before the next subgoal, the armed dead-control suppression must clear."""
	from tests.ci.jev_support import browser_eval
	from tests.ci.test_jev_executor import close_driver, routed, start_stage

	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<button id="dead" type="button">Dead Tab</button>
		<button id="alt" type="button">Alt Tab</button>
		<div id="status">Initial status line</div>
		""",
	)
	fake = FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': 'Dead Tab'},
			{'operation': 'CLICK', 'target': 'Dead Tab'},
			{'operation': 'STEP_DONE'},
		],
	)
	try:
		assert (await routed(agent)).model_output is not None
		assert (await routed(agent)).model_output is not None
		# Third route observes second no-effect -> hands back and arms _dead_click
		assert (await routed(agent)).model_output is None
		assert executor._dead_click is not None
		assert executor._dead_click_ttl == 1

		# Mutate visible page state before starting the next subgoal
		await browser_eval(jev_browser, "document.getElementById('status').textContent = 'Updated status line'")
		from browser_use.agent.jev.views import DelegateSubgoalParams

		res = await executor.delegate(
			DelegateSubgoalParams(objective='Retry', completion='Done', reason='State changed'), jev_browser
		)
		assert not res.error
		assert (await routed(agent)).model_output is None
		assert not fake.errors
		# Request 2 (new subgoal): Dead Tab must NOT be suppressed because progress_state_key changed
		req2_criteria = fake.requests[2]['questions']['click_target']['criteria']
		assert any('Dead Tab' in FakeJev.field(k, v, 'element') for k, v in req2_criteria.items())
		assert executor._dead_click is None
	finally:
		await close_driver(agent)


async def test_stagnation_stop_loss_forces_finish_only_at_limit(jev_browser, httpserver, tmp_path):
	"""Hitting NO_PROGRESS_FINISH_LIMIT (6) forces finish_only=True, emits <stagnation_stop_loss>, and locks schema."""
	from browser_use.agent.jev.views import NO_PROGRESS_FINISH_LIMIT

	url = serve_page(httpserver, '/stagnation-stop', '<p>Empty cascader</p>')
	await jev_browser.navigate_to(url)
	trace_path = tmp_path / 'trace_stop.jsonl'
	agent = Agent(
		task='Select option from broken dropdown.',
		llm=create_mock_llm([]),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			screenshot_policy='always',
			trace_path=trace_path,
		),
	)
	assert agent._jev is not None
	# At limit - 1 (5): advisory <stagnation_decision_point> only, finish_only remains False
	agent._jev._no_progress_runs = NO_PROGRESS_FINISH_LIMIT - 1
	res5 = agent._jev._planner((url, 'Empty cascader'))
	assert agent._jev.finish_only is False
	assert agent._planner_output_format() is agent.PlannerAgentOutput
	assert any(isinstance(m.content, str) and '<stagnation_decision_point>' in m.content for m in (res5.context_messages or []))

	# At limit (6): hard stop-loss -> finish_only=True, <stagnation_stop_loss>, schema switches to PlannerDoneAgentOutput
	agent._jev._no_progress_runs = NO_PROGRESS_FINISH_LIMIT
	res6 = agent._jev._planner((url, 'Empty cascader'))
	assert agent._jev.finish_only is True
	assert agent._planner_output_format() is agent.PlannerDoneAgentOutput
	assert any(isinstance(m.content, str) and '<stagnation_stop_loss>' in m.content for m in (res6.context_messages or []))
	assert any(
		e.get('event') == 'stagnation_stop_loss' and e.get('no_progress_runs') == NO_PROGRESS_FINISH_LIMIT
		for e in _read_trace(trace_path)
	)


async def test_discarded_click_drift_does_not_trigger_step_error(jev_browser, httpserver, tmp_path):
	"""A single click_name_drift discard must let System1 re-observe instead of aborting as step_error."""
	from browser_use.agent.views import AgentStepInfo
	from tests.ci.jev_support import browser_eval
	from tests.ci.test_jev_executor import close_driver, routed, start_stage

	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body='<button id="btn" type="button">保存草稿</button>',
	)
	FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': '保存草稿'},
			{'operation': 'CLICK', 'target': '继续编辑'},
		],
	)
	try:
		out1 = await routed(agent, execute=False)
		assert out1.model_output is not None
		await browser_eval(jev_browser, "document.getElementById('btn').textContent = '继续编辑'")
		agent.state.last_model_output = out1.model_output
		await agent._execute_actions()
		assert executor.last_step_was_discarded() is True
		await agent._post_process()
		assert agent.state.consecutive_failures == 0

		summary2 = await agent._prepare_context(AgentStepInfo(1, 20))
		out2 = await executor.route(agent, summary2)
		assert out2.model_output is not None
		assert executor.runs[-1].handback is None
	finally:
		await close_driver(agent)


def test_negative_save_and_submit_constraints_block_controls():
	from browser_use.agent.jev import rules

	assert rules.forbids_save('编辑个人资料但不要保存或提交') is True
	assert rules.forbids_submit('只填1-10题，填写就好，不要提交') is True
	assert rules.forbids_save('新建一篇笔记并保存') is False
	assert rules.is_save_control('button', '保存') is True
	assert rules.is_save_control('link', '保存') is False
	assert rules.is_submit_control('button', '提交') is True
