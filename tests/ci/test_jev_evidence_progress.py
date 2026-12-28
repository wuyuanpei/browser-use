"""Offline checks for Source evidence and Planner validation between delegated stages."""

import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from browser_use.agent.jev.research import CaptureStore
from browser_use.agent.jev.views import JevSettings
from browser_use.agent.service import Agent
from browser_use.llm.exceptions import ModelOutputFormatError
from browser_use.llm.messages import UserMessage
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_research import observation

URL = 'https://example.test/reviews'


async def test_planner_retry_reports_safe_budget_and_real_field_errors(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_SKILLS', '0')
	agent = make_agent(
		'Read the reports',
		[],
		JevSettings(context_mode='aligned', screenshot_policy='smart', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'),
	)
	secret = 'PRIVATE-SELECTION'
	oversized_select = secret + 'x' * 4000
	with pytest.raises(ValidationError) as error:
		agent.PlannerAgentOutput.model_validate(
			{
				'action': [
					{
						'delegate_subgoal': {
							'objective': 'Read',
							'reason': 'Review',
							'select_text': oversized_select,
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
	assert 'select_text' in feedback and 'string_too_long' in feedback and '4000' in feedback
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


def test_source_research_uses_safe_current_task_captures(tmp_path):
	store = CaptureStore(tmp_path, 'test')
	page = {'url': URL, 'title': 'Reviews', 'text': 'Current review'}
	store.add('sg1', 1, page)
	obs = observation(URL, page['text'])
	assert not store.available(obs)
	store.start_task()
	assert store.available(obs)
	store.add('sg2', 2, {**page, 'url': 'https://user:private@example.test/reviews'})
	store.add('sg2', 2, {**page, 'url': 'https://example.test/a b'})
	current = store.add('sg2', 2, page)
	state = store.research_state(obs, 'sg2', first_capture=1)
	assert state is not None
	assert [r['id'] for r in state['collected_pages']] == [current.id]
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
