"""Real-Chromium CI tests for Round-4 progress tracking, stagnation notice, dead-control suppression, and stop-loss."""

import json
from typing import Literal

import pytest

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

	# At limit (6): hard stop-loss -> finish_only=True, <stagnation_stop_loss>, wire schema stays stable (KV cache)
	agent._jev._no_progress_runs = NO_PROGRESS_FINISH_LIMIT
	res6 = agent._jev._planner((url, 'Empty cascader'))
	assert agent._jev.finish_only is True
	assert agent._planner_output_format() is agent.PlannerAgentOutput
	assert any(isinstance(m.content, str) and '<stagnation_stop_loss>' in m.content for m in (res6.context_messages or []))
	# Sticky across subsequent step's _update_action_models_for_page() and does not duplicate trace events
	await agent._update_action_models_for_page(url)
	assert agent._jev.finish_only is True
	assert agent._planner_output_format() is agent.PlannerAgentOutput
	agent._jev._planner((url, 'Empty cascader'))
	stop_events = [
		e
		for e in _read_trace(trace_path)
		if e.get('event') == 'stagnation_stop_loss' and e.get('no_progress_runs') == NO_PROGRESS_FINISH_LIMIT
	]
	assert len(stop_events) == 1
	# Reset cleanly on new task
	agent._jev.on_new_task()
	assert agent._jev.finish_only is False
	assert agent._jev._stagnation_stop_loss is False
	await agent._update_action_models_for_page(url)
	assert agent._planner_output_format() is agent.PlannerAgentOutput


async def test_stagnation_stop_loss_works_in_aligned_mode(jev_browser, httpserver, tmp_path):
	"""Sticky stagnation stop-loss also locks finish_only and emits <stagnation_stop_loss> in aligned mode."""
	from browser_use.agent.jev.views import NO_PROGRESS_FINISH_LIMIT

	url = serve_page(httpserver, '/stagnation-aligned', '<p>Stalled aligned page</p>')
	await jev_browser.navigate_to(url)
	agent = Agent(
		task='Read stalled aligned page.',
		llm=create_mock_llm([]),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			context_mode='aligned',
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			screenshot_policy='smart',
			trace_path=tmp_path / 'trace_aligned_stop.jsonl',
		),
	)
	try:
		assert agent._jev is not None and agent._jev.planner_context is not None
		agent._jev._no_progress_runs = NO_PROGRESS_FINISH_LIMIT
		res = agent._jev._planner((url, 'Stalled aligned page'))
		assert agent._jev.finish_only is True
		assert agent._planner_output_format() is agent.PlannerAgentOutput
		assert any(isinstance(m.content, str) and '<stagnation_stop_loss>' in m.content for m in (res.context_messages or []))
		await agent._update_action_models_for_page(url)
		assert agent._jev.finish_only is True
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		if agent._jev is not None:
			await agent._jev.aclose()


async def test_discarded_click_drift_does_not_trigger_step_error(jev_browser, httpserver, tmp_path):
	"""A click_name_drift discard must clear stale consecutive_failures and let System1 re-observe."""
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
		# Simulate a prior unrelated failure before this pre-dispatch discard
		agent.state.consecutive_failures = 2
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
	assert rules.forbids_save('Fill the form and do not click Save button.') is True
	assert rules.forbids_submit("Enter values, don't press the submit button") is True
	assert rules.forbids_save('新建一篇笔记并保存') is False
	assert rules.forbids_save('先不要保存，检查完成后点击保存') is False
	assert rules.forbids_submit('先不要提交，核对无误后再提交') is False
	assert rules.forbids_save('Do not save until all fields are checked') is False
	assert rules.is_save_control('button', '保存') is True
	assert rules.is_save_control('button', '保存草稿') is True
	assert rules.is_save_control('button', 'Save draft') is True
	assert rules.is_save_control('link', '保存') is False
	assert rules.is_submit_control('button', '提交') is True
	assert rules.is_submit_control('button', '提交申请') is True
	assert rules.is_submit_control('button', 'Save and submit') is True


async def test_forbidden_save_and_submit_blocked_under_default_record_mode(jev_browser, httpserver, tmp_path):
	"""Default JevSettings (risky_action='record') must still deterministically block forbidden save CLICK and submit PRESS_ENTER."""
	from browser_use.agent.jev.views import DelegateSubgoalParams, JevChecks
	from tests.ci.test_jev_executor import close_driver, routed, start_stage

	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		goal='填写表单内容，不要保存也不要提交',
		checks=JevChecks(),
		body=(
			'<form id="f" onsubmit="window.__submitted=true; return false;">'
			'<input id="q" type="text" placeholder="名称" />'
			'<button id="save" type="button" onclick="window.__saved=true">保存草稿</button>'
			'<button id="sub" type="submit">提交申请</button>'
			'</form>'
		),
	)
	FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': '保存草稿'},
			{'operation': 'TYPE_TEXT', 'target': '名称'},
			{'operation': 'PRESS_ENTER'},
		],
	)
	try:
		assert executor.settings.checks.mode('risky_action') == 'record'
		# 1) Forbidden save CLICK is blocked with risk_denied even in default record mode
		res1 = await routed(agent, execute=False)
		assert res1.model_output is None
		assert executor.runs[-1].handback is not None
		assert executor.runs[-1].handback.reason == 'risk_denied'
		assert 'saving' in executor.runs[-1].handback.detail

		# 2) Forbidden submit PRESS_ENTER after typing is also blocked with risk_denied
		delegate = agent.tools.registry.registry.actions['delegate_subgoal'].function
		await delegate(
			params=DelegateSubgoalParams(
				objective='Enter name',
				completion='Name entered',
				inputs='名称=Alpha',
				reason='Step 2',
				may_submit=True,
			),
			browser_session=jev_browser,
		)
		typed = await routed(agent, execute=True)
		assert typed.model_output is not None
		res2 = await routed(agent, execute=False)
		assert res2.model_output is None
		assert executor.runs[-1].handback is not None
		assert executor.runs[-1].handback.reason == 'risk_denied'
		assert 'submitting' in executor.runs[-1].handback.detail
	finally:
		await close_driver(agent)


def test_subgoal_progress_key_distinguishes_pagination_masks_clocks_and_ignores_bg_tab_churn():
	"""Unit invariants for pagination vs live clocks/counters and background-tab URL churn vs tab open/close."""
	from browser_use.agent.jev import state
	from browser_use.agent.jev.views import Candidate, Observation

	def make_obs(
		text: str,
		*,
		title: str = '列表',
		clicks: list[Candidate] | None = None,
		tabs: list[dict[str, str]] | None = None,
	) -> Observation:
		tab_list = list(tabs or [])
		click_list = list(clicks or [])
		for tab in tab_list:
			click_list.append(
				Candidate(
					key=tab.get('key', 'tab:1'),
					kind='tab',
					role='tab',
					name=tab.get('title') or tab['url'],
					href=tab['url'],
					tab_id=tab.get('tab_id'),
				)
			)
		return Observation(
			step=1,
			url='https://example.org/items',
			title=title,
			scroll={'y': 0, 'viewport_height': 800, 'page_height': 800, 'pixels_above': 0, 'pixels_below': 0},
			visible_text=text,
			links=[],
			candidates={'CLICK': click_list, 'TYPE_TEXT': [], 'SELECT': [], 'SCROLL_UP': [], 'SCROLL_DOWN': []},
			tabs=tab_list,
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			fingerprint='fp',
		)

	# 1) Numeric-only pagination & active pagination button changes are distinguished by subgoal_progress_key
	p2 = make_obs(
		'第 2 页\n编号 1002\n[1002] 记录',
		clicks=[
			Candidate(key='1', kind='element', role='button', name='1'),
			Candidate(key='2', kind='element', role='button', name='2', states={'current': True}),
			Candidate(key='3', kind='element', role='button', name='3'),
			Candidate(key='4', kind='element', role='button', name='下一页'),
		],
	)
	p3 = make_obs(
		'第 3 页\n编号 1003\n[1003] 记录',
		clicks=[
			Candidate(key='1', kind='element', role='button', name='1'),
			Candidate(key='2', kind='element', role='button', name='2'),
			Candidate(key='3', kind='element', role='button', name='3', states={'current': True}),
			Candidate(key='4', kind='element', role='button', name='下一页'),
		],
	)
	assert state.progress_state_key(p2) == state.progress_state_key(p3)
	assert state.subgoal_progress_key(p2) != state.subgoal_progress_key(p3)

	# Moving aria-current="page" alone from button 1 to button 2 also changes subgoal_progress_key
	cur1 = make_obs(
		'Items',
		clicks=[
			Candidate(key='1', kind='element', role='button', name='1', states={'current': True}),
			Candidate(key='2', kind='element', role='button', name='2'),
		],
	)
	cur2 = make_obs(
		'Items',
		clicks=[
			Candidate(key='1', kind='element', role='button', name='1'),
			Candidate(key='2', kind='element', role='button', name='2', states={'current': True}),
		],
	)
	assert state.subgoal_progress_key(cur1) != state.subgoal_progress_key(cur2)

	# 2) Ticking clocks, relative timers, live counters, and title badge counters remain masked
	c1 = make_obs(
		'播放中 00:01 / 05:00\n时间12:00:01\n2026-12-25T12:00:01Z\nUpdated 5s ago\n更新于 5 秒前\n在线 101\nOnline: 102\n12 条评论\nTicks: 1',
		title='(1) 收件箱 12:00:01',
	)
	c2 = make_obs(
		'播放中 00:02 / 05:00\n时间12:00:02\n2026-12-25T12:00:02Z\nUpdated 6s ago\n更新于 6 秒前\n在线 102\nOnline: 105\n13 条评论\nTicks: 2',
		title='(2) 收件箱 12:00:02',
	)
	assert state.progress_state_key(c1) == state.progress_state_key(c2)
	assert state.subgoal_progress_key(c1) == state.subgoal_progress_key(c2)

	# Pagination still advances even when a clock ticks on the same page
	mix1 = make_obs('Page 2 / Item 102\n12:00:01')
	mix2_same_page = make_obs('Page 2 / Item 102\n12:00:02')
	mix3_next_page = make_obs('Page 3 / Item 103\n12:00:03')
	assert state.subgoal_progress_key(mix1) == state.subgoal_progress_key(mix2_same_page)
	assert state.subgoal_progress_key(mix2_same_page) != state.subgoal_progress_key(mix3_next_page)

	# 3) Background tab URL/title churn does NOT change keys, while opening/closing a background tab DOES
	bg1 = make_obs(
		'Static active page',
		tabs=[{'key': 'tab:1', 'tab_id': 'B123', 'title': 'BG One', 'url': 'https://bg.example/step?n=1'}],
	)
	bg2 = make_obs(
		'Static active page',
		tabs=[{'key': 'tab:1', 'tab_id': 'B123', 'title': 'BG Two', 'url': 'https://bg.example/other?n=2'}],
	)
	bg_added = make_obs(
		'Static active page',
		tabs=[
			{'key': 'tab:1', 'tab_id': 'B123', 'title': 'BG Two', 'url': 'https://bg.example/other?n=2'},
			{'key': 'tab:2', 'tab_id': 'C456', 'title': 'New Tab', 'url': 'https://bg.example/new'},
		],
	)
	assert state.progress_state_key(bg1) == state.progress_state_key(bg2)
	assert state.subgoal_progress_key(bg1) == state.subgoal_progress_key(bg2)
	assert state.meaningful_fingerprint(bg1) == state.meaningful_fingerprint(bg2)
	assert state.progress_state_key(bg2) != state.progress_state_key(bg_added)
	assert state.subgoal_progress_key(bg2) != state.subgoal_progress_key(bg_added)
	assert state.meaningful_fingerprint(bg2) != state.meaningful_fingerprint(bg_added)


@pytest.mark.parametrize('context_mode', ['legacy', 'aligned'])
async def test_pagination_numeric_only_changes_do_not_trigger_stagnation_stop_loss(
	jev_browser, httpserver, tmp_path, monkeypatch, context_mode: Literal['legacy', 'aligned']
):
	"""Paginating 7+ pages on the same URL with only page numbers/IDs and aria-current changing must NOT trigger stop-loss."""
	monkeypatch.setenv('JEV_SKILLS', '0')
	url = serve_page(
		httpserver,
		f'/pagination-{context_mode}',
		"""
		<div id="info">第 1 页 / 编号 1001</div>
		<div id="pager">
			<button id="p1" type="button" aria-current="page" onclick="go(1)">1</button>
			<button id="p2" type="button" onclick="go(2)">2</button>
			<button id="p3" type="button" onclick="go(3)">3</button>
			<button id="p4" type="button" onclick="go(4)">4</button>
			<button id="p5" type="button" onclick="go(5)">5</button>
			<button id="p6" type="button" onclick="go(6)">6</button>
			<button id="p7" type="button" onclick="go(7)">7</button>
			<button id="p8" type="button" onclick="go(8)">8</button>
			<button id="p9" type="button" onclick="go(9)">9</button>
			<button id="next" type="button" onclick="go(page + 1)">下一页</button>
		</div>
		<script>
			let page = 1;
			function go(n) {
				page = n;
				document.getElementById('info').textContent = '第 ' + page + ' 页 / 编号 ' + (1000 + page);
				for (let i = 1; i <= 9; i++) {
					const btn = document.getElementById('p' + i);
					if (i === page) btn.setAttribute('aria-current', 'page');
					else btn.removeAttribute('aria-current');
				}
			}
		</script>
		""",
	)
	fake_steps = []
	for page_num in range(2, 10):
		target = '"8"' if page_num == 8 else '下一页'
		fake_steps.append({'operation': 'CLICK', 'target': target})
		fake_steps.append({'operation': 'STEP_DONE'})
	fake = FakeJev(httpserver, fake_steps)
	trace_path = tmp_path / f'trace_pagination_{context_mode}.jsonl'
	agent = Agent(
		task=f'Open {url} and paginate through pages 1 to 9.',
		llm=create_mock_llm(
			[
				*[subgoal(f'Advance to page {p}') for p in range(2, 10)],
				planner_action('finish', success=True, reason='Reached page 9'),
			]
		),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			context_mode=context_mode,
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			trace_path=trace_path,
			min_operation_probability=0,
			min_target_probability=0,
			answer_llm=create_mock_llm(['{"text":"Reached page 9."}']),
		),
	)
	history = await agent.run(max_steps=40)
	assert history.is_successful()
	assert not fake.errors
	events = _read_trace(trace_path)
	handbacks = [e for e in events if e.get('event') == 'handback']
	assert len(handbacks) == 8
	assert handbacks[0]['progress'] is True and handbacks[0]['progress_reason'] == 'url_new'
	assert all(h['progress'] is True and h['progress_reason'] == 'state_progress' for h in handbacks[1:])
	assert not [e for e in events if e.get('event') == 'stagnation_stop_loss']
	assert agent._jev is not None
	assert agent._jev._no_progress_runs == 0
	assert agent._jev.finish_only is False
	assert agent._jev._stagnation_stop_loss is False
	assert agent._jev.last_observation is not None
	assert '第 9 页 / 编号 1009' in agent._jev.last_observation.visible_text


async def test_pagination_oscillation_still_triggers_stagnation_stop_loss(jev_browser, httpserver, tmp_path):
	"""Bouncing back and forth between already-seen pages (Page 1 <-> Page 2) must still trigger stagnation_stop_loss."""
	from browser_use.agent.jev.views import NO_PROGRESS_FINISH_LIMIT

	url = serve_page(
		httpserver,
		'/pagination-oscillate',
		"""
		<div id="info">第 1 页 / 编号 1001</div>
		<button id="prev" type="button" onclick="go(1)">上一页</button>
		<button id="next" type="button" onclick="go(2)">下一页</button>
		<script>
			function go(n) {
				document.getElementById('info').textContent = '第 ' + n + ' 页 / 编号 ' + (1000 + n);
			}
		</script>
		""",
	)
	fake_steps = []
	for i in range(NO_PROGRESS_FINISH_LIMIT + 1):
		fake_steps.append({'operation': 'CLICK', 'target': '下一页' if i % 2 == 0 else '上一页'})
		fake_steps.append({'operation': 'STEP_DONE'})
	fake = FakeJev(httpserver, fake_steps)
	trace_path = tmp_path / 'trace_pagination_oscillate.jsonl'
	agent = Agent(
		task=f'Open {url} and inspect pages.',
		llm=create_mock_llm(
			[
				*[subgoal(f'Flip page attempt {i + 1}') for i in range(NO_PROGRESS_FINISH_LIMIT + 1)],
				planner_action('finish', success=False, reason='Oscillating between pages 1 and 2'),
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
			answer_llm=create_mock_llm(['{"text":"Stuck oscillating."}']),
		),
	)
	await agent.run(max_steps=40)
	assert not fake.errors
	events = _read_trace(trace_path)
	handbacks = [e for e in events if e.get('event') == 'handback']
	assert len(handbacks) == NO_PROGRESS_FINISH_LIMIT + 1
	assert handbacks[0]['progress_reason'] == 'url_new'
	assert all(h['progress'] is False for h in handbacks[1:])
	assert len([e for e in events if e.get('event') == 'stagnation_stop_loss']) == 1
	assert agent._jev is not None
	assert agent._jev._no_progress_runs == NO_PROGRESS_FINISH_LIMIT
	assert agent._jev.finish_only is True
	assert agent._jev._stagnation_stop_loss is True


@pytest.mark.parametrize('context_mode', ['legacy', 'aligned'])
async def test_background_tab_url_churn_does_not_prevent_stagnation_stop_loss(
	jev_browser, httpserver, tmp_path, monkeypatch, context_mode: Literal['legacy', 'aligned']
):
	"""A background tab mutating its URL/title on every step must NOT reset _no_progress_runs or suppress stop-loss."""
	monkeypatch.setenv('JEV_SKILLS', '0')
	from browser_use.agent.jev.views import NO_PROGRESS_FINISH_LIMIT
	from browser_use.browser.events import CloseTabEvent

	bg_url = serve_page(httpserver, f'/bg-churn-{context_mode}', '<p>Background tab</p><script>window.__bg=0;</script>')
	active_url = serve_page(
		httpserver,
		f'/stuck-bg-{context_mode}',
		'<p>Static active page</p><button id="dead" type="button">Dead Control</button>',
	)
	await jev_browser.navigate_to(bg_url)
	bg_target_id = jev_browser.agent_focus_target_id
	assert bg_target_id is not None
	await jev_browser.navigate_to(active_url, new_tab=True)

	orig_summary = type(jev_browser).get_browser_state_summary
	seen_bg_urls: set[str] = set()
	bg_counter = {'n': 0}

	async def churn_then_summary(self, *args, **kwargs):
		if self is jev_browser:
			bg_counter['n'] += 1
			n = bg_counter['n']
			cdp_bg = await self.get_or_create_cdp_session(bg_target_id, focus=False)
			await cdp_bg.cdp_client.send.Runtime.evaluate(
				params={
					'expression': f"history.replaceState(null, '', '/bg-churn-{context_mode}?step={n}'); document.title = 'BG {n}';",
					'returnByValue': True,
				},
				session_id=cdp_bg.session_id,
			)
		summary = await orig_summary(self, *args, **kwargs)
		if self is jev_browser:
			for tab in summary.tabs:
				if tab.target_id == bg_target_id and tab.url:
					seen_bg_urls.add(tab.url)
		return summary

	monkeypatch.setattr(type(jev_browser), 'get_browser_state_summary', churn_then_summary)

	fake_steps = []
	for _ in range(NO_PROGRESS_FINISH_LIMIT + 1):
		fake_steps.append({'operation': 'CLICK', 'target': 'Dead Control'})
		fake_steps.append({'operation': 'STEP_DONE'})
	fake = FakeJev(httpserver, fake_steps)
	trace_path = tmp_path / f'trace_bg_churn_{context_mode}.jsonl'
	agent = Agent(
		task='Inspect the static active page and resolve the dead control.',
		llm=create_mock_llm(
			[
				*[subgoal(f'Try dead control {i + 1}') for i in range(NO_PROGRESS_FINISH_LIMIT + 1)],
				planner_action('finish', success=False, reason='Static page stalled despite background tab churn'),
			]
		),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			context_mode=context_mode,
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			trace_path=trace_path,
			min_operation_probability=0,
			min_target_probability=0,
			answer_llm=create_mock_llm(['{"text":"Stalled."}']),
		),
	)
	try:
		await agent.run(max_steps=40)
		assert not fake.errors
		assert len(seen_bg_urls) >= NO_PROGRESS_FINISH_LIMIT
		events = _read_trace(trace_path)
		handbacks = [e for e in events if e.get('event') == 'handback']
		assert len(handbacks) == NO_PROGRESS_FINISH_LIMIT + 1
		assert handbacks[0]['progress_reason'] == 'url_new'
		assert all(h['progress'] is False for h in handbacks[1:])
		assert len([e for e in events if e.get('event') == 'stagnation_stop_loss']) == 1
		assert agent._jev is not None
		assert agent._jev._no_progress_runs == NO_PROGRESS_FINISH_LIMIT
		assert agent._jev.finish_only is True
		assert agent._jev._stagnation_stop_loss is True
	finally:
		monkeypatch.undo()
		close_event = jev_browser.event_bus.dispatch(CloseTabEvent(target_id=bg_target_id))
		await close_event


@pytest.mark.parametrize('context_mode', ['legacy', 'aligned'])
async def test_ticking_clock_and_live_counter_still_trigger_stagnation_stop_loss(
	jev_browser, httpserver, tmp_path, monkeypatch, context_mode: Literal['legacy', 'aligned']
):
	"""A static page with a ticking clock, relative timer, and live counter must still trigger stagnation_stop_loss."""
	monkeypatch.setenv('JEV_SKILLS', '0')
	from browser_use.agent.jev.views import NO_PROGRESS_FINISH_LIMIT

	url = serve_page(
		httpserver,
		f'/clock-stuck-{context_mode}',
		"""
		<p id="clock">时间 12:00:01</p>
		<p id="ago">Updated 1s ago</p>
		<p id="online">在线 101</p>
		<button id="dead" type="button">Dead Control</button>
		""",
	)
	await jev_browser.navigate_to(url)
	orig_summary = type(jev_browser).get_browser_state_summary
	tick_state = {'n': 1}
	seen_texts: set[str] = set()

	async def tick_then_summary(self, *args, **kwargs):
		if self is jev_browser:
			tick_state['n'] += 1
			n = tick_state['n']
			cdp = await self.get_or_create_cdp_session()
			await cdp.cdp_client.send.Runtime.evaluate(
				params={
					'expression': (
						f"document.getElementById('clock').textContent = '时间 12:00:{n:02d}';"
						f"document.getElementById('ago').textContent = 'Updated {n}s ago';"
						f"document.getElementById('online').textContent = '在线 {100 + n}';"
					),
					'returnByValue': True,
				},
				session_id=cdp.session_id,
			)
		return await orig_summary(self, *args, **kwargs)

	monkeypatch.setattr(type(jev_browser), 'get_browser_state_summary', tick_then_summary)

	fake_steps = []
	for _ in range(NO_PROGRESS_FINISH_LIMIT + 1):
		fake_steps.append({'operation': 'CLICK', 'target': 'Dead Control'})
		fake_steps.append({'operation': 'STEP_DONE'})
	fake = FakeJev(httpserver, fake_steps)
	trace_path = tmp_path / f'trace_clock_stuck_{context_mode}.jsonl'
	agent = Agent(
		task='Inspect the static ticking page.',
		llm=create_mock_llm(
			[
				*[subgoal(f'Check static clock page {i + 1}') for i in range(NO_PROGRESS_FINISH_LIMIT + 1)],
				planner_action('finish', success=False, reason='Page is stuck despite ticking clock'),
			]
		),
		browser_session=jev_browser,
		use_judge=False,
		jev=JevSettings(
			context_mode=context_mode,
			jev_api_key='local-test',
			jev_base_url=httpserver.url_for('/'),
			trace_path=trace_path,
			min_operation_probability=0,
			min_target_probability=0,
			answer_llm=create_mock_llm(['{"text":"Stuck."}']),
		),
	)
	await agent.run(max_steps=40)
	assert not fake.errors
	assert agent._jev is not None
	seen_texts.update(o.visible_text for o in agent._jev.observations)
	assert len(seen_texts) >= 4
	events = _read_trace(trace_path)
	handbacks = [e for e in events if e.get('event') == 'handback']
	assert len(handbacks) == NO_PROGRESS_FINISH_LIMIT + 1
	assert handbacks[0]['progress_reason'] == 'url_new'
	assert all(h['progress'] is False for h in handbacks[1:])
	assert len([e for e in events if e.get('event') == 'stagnation_stop_loss']) == 1
	assert agent._jev._no_progress_runs == NO_PROGRESS_FINISH_LIMIT
	assert agent._jev.finish_only is True
	assert agent._jev._stagnation_stop_loss is True
