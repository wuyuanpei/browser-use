"""Offline checks for Source evidence and Planner validation between delegated stages."""

import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from browser_use.agent.jev.decision import build_state
from browser_use.agent.jev.research import CaptureStore
from browser_use.agent.jev.views import JevSettings, SourceProgressDelegateParams, SubgoalRun
from browser_use.agent.service import Agent
from browser_use.llm.exceptions import ModelOutputFormatError
from browser_use.llm.messages import UserMessage
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_research import observation

URL = 'https://example.test/reviews'


def test_null_optional_progress_matches_omitting_fields():
	payload = {'objective': 'Check date', 'completion': 'Date verified', 'reason': 'Review'}
	explicit_null = SourceProgressDelegateParams.model_validate({**payload, 'remaining_requirements': None, 'evidence_ids': None})
	assert explicit_null.model_dump() == SourceProgressDelegateParams.model_validate(payload).model_dump()
	assert explicit_null.remaining_requirements == explicit_null.evidence_ids == []


@pytest.mark.parametrize(
	('field', 'value'),
	[
		('remaining_requirements', 'Check date'),
		('remaining_requirements', ['']),
		('remaining_requirements', ['a' * 121]),
		('evidence_ids', 'p1'),
		('evidence_ids', ['p1'] * 5),
		('evidence_ids', ['p0']),
	],
)
def test_optional_progress_still_validates_non_null_input(field, value):
	with pytest.raises(ValidationError) as error:
		SourceProgressDelegateParams.model_validate(
			{
				'objective': 'Check date',
				'completion': 'Date verified',
				'reason': 'Review',
				field: value,
			}
		)
	assert error.value.errors()[0]['loc'][0] == field


def test_remaining_requirements_preserves_more_than_three_within_total_budget():
	requirements = ['只查看已关注来源', '按最近一周筛选', '每条附原文链接', '最多三条']
	params = SourceProgressDelegateParams(
		objective='Read',
		completion='Requirements satisfied',
		reason='Review',
		remaining_requirements=requirements,
	)
	assert params.remaining_requirements == requirements
	assert (
		len(
			SourceProgressDelegateParams.model_validate(
				{
					**params.model_dump(),
					'remaining_requirements': ['字' * 120, 'a' * 120, 'b' * 119, 'c'],
				}
			).remaining_requirements
		)
		== 4
	)


def test_remaining_requirements_reports_actual_and_maximum_total_length():
	with pytest.raises(ValidationError) as error:
		SourceProgressDelegateParams(
			objective='Read',
			completion='Requirements satisfied',
			reason='Review',
			remaining_requirements=['字' * 120, 'a' * 120, 'b' * 120, 'c'],
		)
	(issue,) = error.value.errors(include_input=False)
	assert issue['loc'] == ('remaining_requirements',)
	assert issue['type'] == 'requirements_total_length'
	assert issue.get('ctx') == {'actual_length': 361, 'max_length': 360}
	assert '361' in issue['msg'] and '360' in issue['msg']


async def test_planner_retry_reports_safe_budget_and_real_field_errors(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_EXECUTION_FEEDBACK', '1')
	agent = make_agent(
		'Read the reports',
		[],
		JevSettings(context_mode='aligned', screenshot_policy='smart', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'),
	)
	secret = 'PRIVATE-REQUIREMENT'
	requirements = [secret + 'x' * (120 - len(secret)), 'y' * 120, 'z' * 120, '!']
	with pytest.raises(ValidationError) as error:
		agent.PlannerAgentOutput.model_validate(
			{
				'action': [
					{
						'delegate_subgoal': {
							'objective': 'Read',
							'reason': 'Review',
							'remaining_requirements': requirements,
							'PRIVATE-UNKNOWN-KEY': 'PRIVATE-VALUE',
						}
					}
				],
			}
		)
	valid = agent.PlannerAgentOutput.model_validate(
		{
			'action': [{'delegate_subgoal': {'objective': 'Read', 'completion': 'Reports read', 'reason': 'Review'}}],
		}
	)
	provider = AsyncMock(side_effect=[error.value, valid])
	monkeypatch.setattr(agent, 'get_model_output', provider)
	assert await agent._get_model_output_with_retry([UserMessage(content='Plan next stage')]) is valid
	assert provider.await_count == 2
	assert provider.await_args is not None
	feedback = provider.await_args.args[0][-1].text
	assert 'remaining_requirements' in feedback and '361' in feedback and '360' in feedback
	assert 'completion' in feedback and 'missing' in feedback
	assert 'extra_forbidden' in feedback
	# The ordinary diagnostic stops at five issues. Check all unrelated union
	# branches on the original exception, regardless of their order in that preview.
	for branch in ('EditRichTextActionModel', 'FinishActionModel'):
		assert any(branch in issue['loc'] for issue in error.value.errors(include_input=False))
		assert branch not in feedback
	assert 'edit_rich_text' not in feedback and 'finish: missing' not in feedback and 'PRIVATE' not in feedback
	format_error = Agent._planner_format_error(error.value)
	assert format_error is not None and 'DelegateSubgoalActionModel' in format_error
	assert len(format_error.split('; ')) == 5
	wrapped = ModelOutputFormatError('PRIVATE', raw_text='PRIVATE')
	wrapped.__cause__ = error.value
	assert Agent._planner_format_error(wrapped, isolated=True) == Agent._planner_format_error(error.value, isolated=True)


def test_isolated_planner_feedback_does_not_copy_provider_error_text():
	error = ModelOutputFormatError('PRIVATE-PROVIDER-HINT', raw_text='PRIVATE-MODEL-OUTPUT')
	format_error = Agent._planner_format_error(error, isolated=True)
	assert format_error is not None
	assert 'PRIVATE' not in format_error
	assert Agent._planner_format_error(error) == 'PRIVATE-PROVIDER-HINT'
	error.__cause__ = json.JSONDecodeError('PRIVATE-JSON-HINT', '{broken', 1)
	assert Agent._planner_format_error(error, isolated=True) == 'Invalid JSON at line 1, column 2'


@pytest.mark.parametrize('feedback', [False, True])
def test_source_research_uses_safe_current_task_captures(tmp_path, feedback):
	store = CaptureStore(tmp_path, 'test')
	page = {'url': URL, 'title': 'Reviews', 'text': 'Current review'}
	store.add('sg1', 1, page)
	obs = observation(URL, page['text'])
	assert not store.available(obs)
	store.start_task()
	assert store.available(obs)
	credentialed = store.add('sg2', 2, {**page, 'url': 'https://user:private@example.test/reviews'})
	malformed = store.add('sg2', 2, {**page, 'url': 'https://example.test/a b'})
	current = store.add('sg2', 2, page)
	params = SourceProgressDelegateParams(
		objective='Check date',
		completion='Date verified',
		reason='Review',
		evidence_ids=[credentialed.id, malformed.id, current.id],
	)
	state = store.research_state(obs, 'sg2', progress=params if feedback else None, first_capture=1, known_url=True, aligned=True)
	assert state is not None
	assert [r['id'] for r in state['collected_pages']] == [current.id]
	if feedback:
		assert state['evidence_progress']['evidence_ids'] == [current.id]
		assert [r['id'] for r in state['evidence_progress']['sources']] == [current.id]
	assert len(store.records) == 4


@pytest.mark.parametrize('context_mode', ['legacy', 'aligned'])
async def test_follow_up_starts_fresh_source_index_and_preserves_legacy_history(tmp_path, monkeypatch, context_mode):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	agent = make_agent(
		'Capture the reviews',
		[],
		JevSettings(
			context_mode=context_mode, screenshot_policy='smart', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'
		),
		file_system_path=str(tmp_path),
	)
	executor = agent._jev
	assert executor is not None
	text = 'First question review'
	record = executor.captures.add('sg1', 1, {'url': URL, 'title': 'Reviews', 'text': text})
	await agent.eventbus.stop(clear=True, timeout=3)
	agent.add_new_task('Review the source again')
	assert executor.captures.path(record).is_file()
	assert executor.captures.is_saved(URL, text) == (context_mode == 'legacy')
	context = executor._planner((URL, text)).context_messages[0].text
	expected = 1 if context_mode == 'legacy' else 0
	assert f'Saved pages: {expected} total' in context
	await agent.eventbus.stop(clear=True, timeout=3)


def test_evidence_references_keep_task_url_and_view_scope(tmp_path):
	store = CaptureStore(tmp_path, 'test')
	store.add('previous-task', 1, {'url': URL, 'title': 'Reviews', 'text': 'Previous task'})
	other = store.add('sg2', 2, {'url': URL + '#item-b', 'title': 'Reviews', 'text': 'Item B'})
	old_view = store.add('sg2', 3, {'url': URL, 'title': 'Reviews', 'text': 'All reviews\nItem C'})
	current = store.add('sg3', 4, {'url': URL, 'title': 'Reviews', 'text': 'Recent reviews\nItem A'})
	obs = observation(URL, current.text).model_copy(update={'title': 'Reviews', 'step': 5})
	params = SourceProgressDelegateParams(
		objective='Check recent reviews',
		completion='Original requirements still apply',
		reason='Continue',
		remaining_requirements=['Find the publication date'],
		evidence_ids=['p1', other.id, old_view.id, current.id],
	)
	state = store.research_state(obs, 'sg4', progress=params, first_capture=1, known_url=True, aligned=True)
	assert state is not None
	progress = state['evidence_progress']
	assert progress['remaining_requirements'] == ['Find the publication date']
	assert progress['evidence_ids'] == [other.id, old_view.id, current.id]
	assert {r['id']: r['relation'] for r in progress['sources']} == {
		other.id: 'other_url',
		old_view.id: 'same_url_unverified',
		current.id: 'current_view',
	}
	assert next(r for r in progress['sources'] if r['id'] == current.id) == {
		'id': current.id,
		'relation': 'current_view',
		'step': 4,
	}
	assert [r['id'] for r in state['collected_pages']] == [other.id, old_view.id, current.id]
	for known_url, expected_other in [(True, 'other_url'), (False, 'unknown')]:
		state = store.research_state(obs, 'sg4', progress=params, first_capture=1, known_url=known_url)
		assert state is not None
		relations = {r['id']: r['relation'] for r in state['evidence_progress']['sources']}
		assert 'current_view' not in relations.values() and relations[other.id] == expected_other
	no_refs = params.model_copy(update={'remaining_requirements': [], 'evidence_ids': []})
	state = store.research_state(obs, 'sg4', progress=no_refs, first_capture=1, known_url=True, aligned=True)
	assert state is not None
	assert state['evidence_progress']['sources'][0]['id'] == current.id
	assert 'evidence_ids' not in state['evidence_progress']


def test_unverified_requirements_reach_jev_without_any_capture(tmp_path):
	obs = observation('about:blank', '')
	params = SourceProgressDelegateParams(
		objective='Check the date',
		completion='Date verified',
		reason='Continue',
		remaining_requirements=['Find the publication date'],
		evidence_ids=['p99'],
	)
	run = SubgoalRun(
		id='sg1',
		params=params,
		identity='date',
		max_actions=5,
		started_step=1,
		start_url=obs.url,
		start_site=None,
	)
	research = CaptureStore(tmp_path, 'test').research_state(obs, run.id, progress=params)
	state = build_state(obs, run, 'Read three dated reviews', [], research)
	assert state['original_goal'] == 'Read three dated reviews'
	assert state['research']['evidence_progress'] == {'remaining_requirements': ['Find the publication date']}


@pytest.mark.parametrize(('pilot', 'feedback', 'enabled'), [('D', '1', False), ('Source', '0', False), ('Source', '1', True)])
async def test_planner_delegation_only_passes_existing_task_references(tmp_path, monkeypatch, pilot, feedback, enabled):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	monkeypatch.setenv('JEV_EXECUTION_FEEDBACK', feedback)
	agent = make_agent(
		'Read the reviews',
		[],
		JevSettings(context_mode='aligned', screenshot_policy='smart', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'),
		file_system_path=str(tmp_path),
	)
	tool = agent.tools.registry.registry.actions['delegate_subgoal']
	fields = tool.param_model.model_fields
	assert ('evidence_ids' in fields) == ('remaining_requirements' in fields) == enabled
	if not enabled:
		return
	assert agent._jev is not None
	store = agent._jev.captures
	page = {'url': URL, 'title': 'Reviews', 'text': 'One review'}
	old = store.add('sg1', 1, page)
	agent.add_new_task('Check the review date')
	current = store.add('sg2', 2, page)
	delegate = AsyncMock()
	monkeypatch.setattr(agent._jev, 'delegate', delegate)
	params = tool.param_model(
		objective='Check the date',
		completion='Date verified',
		reason='Continue',
		evidence_ids=[old.id, 'p3', current.id, current.id],
	)
	await tool.function(params=params, browser_session=agent.browser_session)
	assert delegate.await_args is not None
	accepted = delegate.await_args.args[0]
	assert accepted.evidence_ids == [current.id]
	future = store.add('sg2', 3, page)
	assert future.id == 'p3'
	research = store.research_state(observation(URL, page['text']), 'sg2', progress=accepted, first_capture=1)
	assert research is not None
	assert research['evidence_progress']['evidence_ids'] == [current.id]
	assert future.id in [entry['id'] for entry in research['evidence_progress']['sources']]
	with pytest.raises(ValidationError):
		tool.param_model(objective='Check the date', completion='Date verified', reason='Continue', evidence_ids=['guess'])
