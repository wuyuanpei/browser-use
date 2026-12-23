"""Real-Chromium CI tests for Round-4 progress tracking, stagnation notice, dead-control suppression, and stop-loss."""

import json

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

	for policy, expect_hint in (('always', False), ('smart', True)):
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
