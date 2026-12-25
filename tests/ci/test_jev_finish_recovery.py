"""Recovery at the Planner finish action when an aligned viewport cannot be saved."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import make_agent, planner_action, subgoal
from tests.ci.test_jev_source_pilot import settings


@pytest.mark.parametrize('requested_success', [False, True])
async def test_explicit_incomplete_finish_survives_failed_save(httpserver, tmp_path, monkeypatch, requested_success):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_FINISH_RECOVERY', '1')
	config = settings(httpserver, tmp_path)
	agent = make_agent('Read three reviews for the requested product', [], config)

	result = await agent.tools.registry.execute_action(
		'finish',
		{
			'success': requested_success,
			'reason': 'Only two reviews were found.',
			'unverified_requirements': ['Third review'],
			'save_current': True,
		},
	)

	assert result.is_done and result.success is False
	assert not result.error
	assert 'Third review' in result.extracted_content
	assert 'viewport was not saved' in result.extracted_content
	assert agent._jev is not None
	assert not agent._jev.captures.records
	assert config.trace_path is not None
	events = [json.loads(line) for line in Path(config.trace_path).read_text(encoding='utf-8').splitlines()]
	assert any(e['event'] == 'finish_save_recovery' and e['outcome'] == 'finished_incomplete' for e in events)


@pytest.mark.parametrize(
	('recovery', 'expected_success', 'expected_outcome'),
	[
		({'unverified_requirements': []}, True, 'finished_from_saved_evidence'),
		({}, False, 'completion_unconfirmed'),
		({'save_current': True, 'unverified_requirements': []}, True, 'finished_after_save'),
	],
)
async def test_planner_reviews_preserved_evidence_after_failed_save(
	httpserver, tmp_path, monkeypatch, recovery, expected_success, expected_outcome
):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_FINISH_RECOVERY', '1')
	first = serve_page(httpserver, '/reviews', '<h1>Requested product</h1><p>Review: clear sizing.</p>')
	second = serve_page(httpserver, '/other', '<h1>Unrelated page</h1>')
	fake = FakeJev(httpserver, [{'operation': 'STEP_DONE'}])
	config = settings(httpserver, tmp_path)
	agent = make_agent(
		f'Visit {first} and read the review of the requested product.',
		[
			subgoal('Inspect the second page', 'Second page visible', start_url=second, save_current=True),
			planner_action('finish', success=True, reason='Found the review.', save_current=True, unverified_requirements=[]),
			planner_action('finish', success=True, reason='Review supported by p1.', **recovery),
		],
		config,
	)
	original = agent.get_model_output
	decisions = 0

	async def dispatch_with_one_drifting_frame(messages):
		nonlocal decisions
		decisions += 1
		if decisions == 2:
			assert agent._jev is not None and agent._jev._routed_observation is not None
			agent._jev._routed_observation.jev_alignment_drift = {'components': ['text']}
		if decisions == 3:
			assert any('save_current=false' in str(message.content) for message in messages)
		return await original(messages)

	monkeypatch.setattr(agent, 'get_model_output', dispatch_with_one_drifting_frame)
	assert agent._jev is not None
	answer = AsyncMock(wraps=agent._jev.helpers.answer)
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	history = await agent.run(max_steps=6)

	assert not fake.errors and history.is_done() and history.is_successful() is expected_success
	assert decisions == 3
	errors = [error for error in history.errors() if error]
	assert len(errors) == 1
	assert 'viewport was not saved' in errors[0] and 'save_current=false' in errors[0]
	assert answer.await_args is not None
	pages = answer.await_args.args[0]['collected_pages']
	assert pages[0]['url'] == first and 'Review: clear sizing.' in pages[0]['text']
	assert [page['url'] for page in pages] == ([first, second] if recovery.get('save_current') else [first])
	assert config.trace_path is not None
	events = [json.loads(line) for line in Path(config.trace_path).read_text(encoding='utf-8').splitlines()]
	assert [e['outcome'] for e in events if e['event'] == 'finish_save_recovery'] == [
		'review_requested',
		expected_outcome,
	]


async def test_viewport_save_failure_can_be_reviewed_after_a_new_page_action(httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_FINISH_RECOVERY', '1')
	url = serve_page(
		httpserver, '/details', '<button onclick="this.textContent=\'Opened\'">Open details</button><p>Review title</p>'
	)
	fake = FakeJev(httpserver, [{'operation': 'CLICK', 'target': 'Open details'}, {'operation': 'STEP_DONE'}])
	config = settings(httpserver, tmp_path)
	retry = planner_action('finish', success=True, reason='Ready.', save_current=True, unverified_requirements=[])
	agent = make_agent(
		f'Visit {url} and obtain the third review.',
		[
			retry,
			subgoal('Open the additional details', 'The details have been opened'),
			retry,
			planner_action('finish', success=False, reason='Review unavailable.', unverified_requirements=['Third review']),
		],
		config,
	)
	original = agent.get_model_output
	decisions = 0

	async def dispatch_with_drifting_frames(messages):
		nonlocal decisions
		decisions += 1
		if decisions in (1, 3):
			assert agent._jev is not None and agent._jev._routed_observation is not None
			agent._jev._routed_observation.jev_alignment_drift = {'components': ['text']}
		return await original(messages)

	monkeypatch.setattr(agent, 'get_model_output', dispatch_with_drifting_frames)
	history = await agent.run(max_steps=7)

	assert not fake.errors and history.is_done() and history.is_successful() is False
	assert decisions == 4
	assert agent._jev is not None
	assert not agent._jev.captures.records
	assert config.trace_path is not None
	events = [json.loads(line) for line in Path(config.trace_path).read_text(encoding='utf-8').splitlines()]
	assert [e['outcome'] for e in events if e['event'] == 'finish_save_recovery'] == [
		'review_requested',
		'review_requested',
		'finished_incomplete',
	]


@pytest.mark.parametrize(
	('second_save', 'expected_outcome'), [(True, 'repeated_save_unavailable'), (False, 'completion_unconfirmed')]
)
async def test_unavailable_viewport_without_evidence_cannot_finish_successfully(
	httpserver, tmp_path, monkeypatch, second_save, expected_outcome
):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_FINISH_RECOVERY', '1')
	config = settings(httpserver, tmp_path)
	agent = make_agent('Read the ranking for the requested period', [], config)
	params = {'success': True, 'reason': 'The ranking was verified.', 'unverified_requirements': [], 'save_current': True}

	first = await agent.tools.registry.execute_action('finish', params)
	second = await agent.tools.registry.execute_action('finish', {**params, 'save_current': second_save})

	assert first.error and not first.is_done
	assert second.is_done and second.success is False
	assert 'The ranking was verified.' not in second.extracted_content
	assert agent._jev is not None
	assert not agent._jev.captures.records
	assert config.trace_path is not None
	events = [json.loads(line) for line in Path(config.trace_path).read_text(encoding='utf-8').splitlines()]
	assert [e['outcome'] for e in events if e['event'] == 'finish_save_recovery'] == ['review_requested', expected_outcome]


@pytest.mark.parametrize('route', ['?record=2', '#record-2'])
async def test_finish_reviews_a_new_object_at_the_same_document_path(httpserver, tmp_path, monkeypatch, route):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_FINISH_RECOVERY', '1')
	url = httpserver.url_for('/records')
	agent = make_agent('Find the requested record', [], settings(httpserver, tmp_path))
	frame = SimpleNamespace(url=url, jev_viewport={'target_id': 'tab', 'document': 42.0, 'url': url})
	assert agent._jev is not None
	monkeypatch.setattr(agent._jev, '_routed_observation', frame)
	agent._jev._routed_target = (agent._jev.step, 'tab')
	params = {'success': True, 'reason': 'Found it.', 'unverified_requirements': [], 'save_current': True}

	first = await agent.tools.registry.execute_action('finish', params)
	frame.url = frame.jev_viewport['url'] = url + route
	second = await agent.tools.registry.execute_action('finish', params)

	assert first.error and not first.is_done
	assert second.error and not second.is_done
	assert 'viewport was not saved' in second.error
