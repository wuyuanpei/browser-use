"""Exercise Ultron-aligned FINISH through the registry and finalizer without a browser."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from browser_use.agent.jev.finish_evidence import required_answer_gap
from browser_use.agent.jev.views import JevSettings
from browser_use.browser.views import BrowserStateSummary
from browser_use.dom.views import SerializedDOMState
from browser_use.llm.messages import SystemMessage
from tests.ci.test_jev_agent_integration import make_agent

PAGE = 'https://example.test/details?from=list'
ITEM = 'https://example.test/entry'
TITLE = 'An original title'
LINKS = [{'text': TITLE, 'url': ITEM}]
DOM = f'<browser_state>\n{TITLE}\n</browser_state>'


def finish(answer=None, refs=None, **kwargs):
	return {
		'success': True,
		'reason': 'Reviewed source.',
		'unverified_requirements': [],
		'answer': answer,
		'refs': refs,
		**kwargs,
	}


def offline_agent(tmp_path, monkeypatch, enabled=True, task='Report the original evidence'):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1' if enabled else '0')
	monkeypatch.delenv('JEV_FINISH_RECOVERY', raising=False)
	return make_agent(
		task,
		[],
		JevSettings(
			jev_api_key='test',
			context_mode='aligned',
			screenshot_policy='smart',
			trace_path=tmp_path / 'trace.jsonl',
			capture_dir=str(tmp_path),
		),
	)


async def render_offline(agent, text=TITLE, links=LINKS, document=10.0):
	summary = BrowserStateSummary(
		dom_state=Mock(spec=SerializedDOMState, _root=None, selector_map={}, llm_representation=Mock(return_value=DOM)),
		url=PAGE,
		title='Item',
		tabs=[],
		jev_viewport={'url': PAGE, 'text': text, 'links': links, 'target_id': 'tab', 'document': document},
	)
	await agent._jev.route(SimpleNamespace(browser_session=SimpleNamespace(agent_focus_target_id='tab')), summary)
	assert f'<observation step="{agent._jev.step}">' in agent._jev.render_planner_state('Original request', 'State', DOM)


async def finalize_offline(agent, params, result):
	agent.history.history.append(
		SimpleNamespace(
			metadata=SimpleNamespace(step_number=agent._jev.step),
			result=[result],
			state=SimpleNamespace(url=PAGE, title='Item'),
			model_output=SimpleNamespace(action=[SimpleNamespace(model_dump=lambda **_: {'finish': params})]),
		)
	)
	offline = SimpleNamespace(
		history=agent.history,
		state=agent.state,
		settings=agent.settings,
		task=agent.task,
		sensitive_data=agent.sensitive_data,
		browser_session=SimpleNamespace(agent_focus_target_id='tab'),
	)
	await agent._jev.finalize_if_done(offline)
	await agent._jev.finalize_if_done(offline)


def events(tmp_path, name):
	rows = [json.loads(line) for line in (tmp_path / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
	return [row for row in rows if row['event'] == name]


@pytest.mark.parametrize(
	('task', 'answer', 'expected'),
	[
		('搜索并返回标题和票价', '标题已收集；票价未确认。', '票价'),
		('查找门店并返回地址', '地址没有任何缺失。', None),
		('搜索评分，返回标题和链接', '评分缺失。', None),
		('搜索评分，返回标题和链接', '返回链接；未找到可用结果。', None),
		('查询并列出符合条件的日期', '没有符合筛选条件的结果。', None),
		('查找如何读取价格', '价格未显示。', None),
		('查找并返回电影标题', '标题：《未找到》', None),
		('Find and return the title', 'Title: “Missing”', None),
		('查找并返回标题和链接', '标题：《未找到》，链接未获取。', '链接'),
		('Find and return the title and dates', 'Dates were not confirmed.', 'date'),
		('Compare and list the title', 'The candidate is missing.', None),
		('Search for films and return a title', 'No missing titles.', None),
		('Search and list the time', 'Runtime is unavailable.', None),
		('Find and return the title and link', 'Title: Item. Link not found.', 'link'),
		('Find and return the link', 'Link: https://example.test/missing', None),
	],
)
def test_required_field_gap_parity(task, answer, expected):
	assert required_answer_gap(task, answer) == expected


@pytest.mark.parametrize('skills', ['0', '1'])
async def test_natural_answer_is_unchanged_and_url_check_only_records_counts(tmp_path, monkeypatch, skills):
	monkeypatch.setenv('JEV_SKILLS', skills)
	agent = offline_agent(tmp_path, monkeypatch)
	assert agent._jev is not None
	await render_offline(agent)
	answer = AsyncMock()
	read = AsyncMock()
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	monkeypatch.setattr(agent._jev, '_read_viewport_text', read)
	quoted = '1. 商家：“这句引文内容不在已保存页面，但交付不得改写它。”'
	url = 'https://unseen.test/details?source=unseen'
	draft = f'{quoted}\n[1] [[普通括号]] [[1, 2], [3, 4]] {ITEM}\n{url}（备注）'
	params = finish(draft, ['p9'])
	registry = agent.tools.registry
	assert set(registry.registry.actions['finish'].param_model.model_fields) == {
		'success',
		'reason',
		'unverified_requirements',
		'answer',
		'refs',
		'save_current',
	}
	result = await registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.is_done and result.success and result.extracted_content == draft
	assert agent._jev.final_browser_observation is not None
	answer.assert_not_awaited()
	read.assert_not_awaited()
	(record,) = events(tmp_path, 'finish_answer_urls')
	assert record['url_count'] == 2 and record['unobserved_url_count'] == 1
	assert url not in str(record) and ITEM not in str(record)


@pytest.mark.parametrize('document', [10.0, 11.0])
async def test_current_reference_requires_saved_matching_view(tmp_path, monkeypatch, document):
	agent = offline_agent(tmp_path, monkeypatch)
	assert agent._jev is not None
	await render_offline(agent)
	assert agent._jev._retain_viewport() is None
	await agent._jev.on_executed(agent, [])
	agent.state.n_steps += 1
	await render_offline(agent, document=document)
	helper = AsyncMock(return_value='Separate answer.')
	monkeypatch.setattr(agent._jev.helpers, 'answer', helper)
	monkeypatch.setattr(agent._jev, '_read_viewport_text', AsyncMock(return_value={'url': PAGE, 'text': TITLE, 'title': TITLE}))
	params = finish('Source [[current]].', ['current'])
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.success
	if document == 10.0:
		assert result.extracted_content == f'Source {PAGE}.'
		helper.assert_not_awaited()
	else:
		assert result.extracted_content == 'Separate answer.'
		helper.assert_awaited_once()


async def test_finish_resolves_current_and_item_refs_from_an_explicit_save(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch)
	assert agent._jev is not None
	await render_offline(agent)
	answer = AsyncMock()
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	params = finish('See [[p1.1]] at [[current]].', ['current'], save_current=True)
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.success and result.extracted_content == f'See {TITLE} ({ITEM}) at {PAGE}.'
	answer.assert_not_awaited()


async def test_follow_up_excludes_previous_task_captures_from_draft_and_fallback(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch)
	assert agent._jev is not None
	await render_offline(agent)
	assert agent._jev._retain_viewport() is None
	await agent._jev.on_executed(agent, [])
	agent.state.n_steps += 1
	await agent.eventbus.stop(clear=True)
	agent.add_new_task('Report the new task findings')
	await render_offline(agent)
	answer = AsyncMock(return_value='No evidence was saved for the follow-up.')
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	monkeypatch.setattr(agent._jev, '_read_viewport_text', AsyncMock(return_value={'url': PAGE, 'text': TITLE, 'title': TITLE}))
	params = finish('See [[p1.1]].', ['p1'])
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.extracted_content == 'No evidence was saved for the follow-up.'
	answer.assert_awaited_once()
	assert answer.await_args is not None
	assert answer.await_args.args[0]['collected_pages'] == []


async def test_gap_refuses_once_and_returns_same_answer_as_partial(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch, task='查询并返回标题和链接')
	assert agent._jev is not None
	await render_offline(agent)
	helper = AsyncMock()
	monkeypatch.setattr(agent._jev.helpers, 'answer', helper)
	params = finish('标题：示例。链接未获取。')
	registry = agent.tools.registry
	refused = await registry.execute_action('finish', params)
	assert not refused.is_done and '链接' in refused.error
	agent.state.n_steps += 1
	result = await registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.is_done and result.success is False
	assert result.extracted_content == params['answer'] and result.metadata['finish_status'] == 'partial'
	assert [row['outcome'] for row in events(tmp_path, 'finish_gap')] == ['review_requested', 'partial']
	helper.assert_not_awaited()
	agent._jev.on_new_task()
	assert not (await registry.execute_action('finish', params)).is_done


@pytest.mark.parametrize(('success', 'budget', 'unverified'), [(True, True, []), (False, False, []), (True, False, ['Link'])])
async def test_failed_or_forced_finish_preserves_answer_without_review(tmp_path, monkeypatch, success, budget, unverified):
	agent = offline_agent(tmp_path, monkeypatch, task='Find and return a title and link')
	assert agent._jev is not None
	await render_offline(agent)
	agent._jev.finish_only = budget
	helper = AsyncMock()
	monkeypatch.setattr(agent._jev.helpers, 'answer', helper)
	params = finish('Title: Example. Link not found.', success=success, unverified_requirements=unverified)
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.is_done and result.success is False and result.extracted_content == params['answer']
	assert result.metadata['finish_status'] == 'partial'
	assert 'review_requested' not in {row['outcome'] for row in events(tmp_path, 'finish_gap')}
	helper.assert_not_awaited()


@pytest.mark.parametrize('draft', [None, '[[p9]]', '[[1]]', 'Cut off [[p1'])
async def test_empty_or_internal_protocol_falls_back_once_with_original_payload(tmp_path, monkeypatch, draft):
	agent = offline_agent(tmp_path, monkeypatch)
	assert agent._jev is not None
	await render_offline(agent)
	assert agent._jev._retain_viewport() is None
	reply = 'Synthesis with https://not-seen.test and [1].'
	answer = AsyncMock(return_value=reply)
	read = AsyncMock(return_value={'url': PAGE, 'title': 'Item', 'text': 'live final viewport'})
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	monkeypatch.setattr(agent._jev, '_read_viewport_text', read)
	params = finish(draft, ['p9'])
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.success and result.extracted_content == reply
	assert answer.await_args is not None
	assert answer.await_count == 1 and answer.await_args.kwargs['single_attempt'] is True
	payload = answer.await_args.args[0]
	assert payload['last_page']['text'] == 'live final viewport'
	assert payload['collected_pages'][0]['text'] == TITLE
	assert payload['final_browser_observation']['dom_text'] == DOM


async def test_missing_partial_answer_uses_saved_results_without_claiming_success(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch)
	assert agent._jev is not None
	await render_offline(agent)
	assert agent._jev._retain_viewport() is None
	answer = AsyncMock(return_value=f'Only one item verified: {TITLE}.')
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	monkeypatch.setattr(agent._jev, '_read_viewport_text', AsyncMock(return_value={'url': PAGE, 'text': TITLE}))
	params = finish(success=False, reason='One item is still missing.')
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.success is False and result.extracted_content == answer.return_value
	answer.assert_awaited_once()


async def test_truncated_structured_finish_uses_separate_answer(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch)
	assert agent._jev is not None
	await render_offline(agent)
	params = finish('A cut off draft')
	completion = agent.PlannerAgentOutput.model_validate({'action': [{'finish': params}]})
	monkeypatch.setattr(
		agent._jev.usage, 'invoke', AsyncMock(return_value=SimpleNamespace(completion=completion, stop_reason='length'))
	)
	await agent._jev.invoke_llm('planner', agent.llm, [SystemMessage(content='Planner')])
	answer = AsyncMock(return_value='Separate answer.')
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	monkeypatch.setattr(agent._jev, '_read_viewport_text', AsyncMock(return_value={'url': PAGE, 'text': TITLE, 'title': TITLE}))
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.success and result.extracted_content == 'Separate answer.'
	assert events(tmp_path, 'finish_answer')[0]['route'] == 'truncated'
	answer.assert_awaited_once()


async def test_independent_answer_uses_one_attempt_and_cannot_report_success_with_explicit_gap(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch, task='Find and provide the title and link')
	assert agent._jev is not None
	await render_offline(agent)
	params = finish()
	helper = AsyncMock(return_value=SimpleNamespace(text='Title: Example. Link unavailable.'))
	monkeypatch.setattr(agent._jev.helpers, '_call', helper)
	monkeypatch.setattr(agent._jev, '_read_viewport_text', AsyncMock(return_value={'url': PAGE, 'text': TITLE, 'title': TITLE}))
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.is_done and result.success is False
	assert result.extracted_content == 'Title: Example. Link unavailable.'
	assert result.metadata['finish_status'] == 'partial'
	helper.assert_awaited_once()
	helper.reset_mock(side_effect=True)
	helper.side_effect = ValueError('invalid generated response')
	with pytest.raises(ValueError):
		await agent._jev.helpers.answer({}, single_attempt=True)
	helper.assert_awaited_once()


async def test_fallback_failure_is_incomplete_and_removes_internal_refs(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch)
	assert agent._jev is not None
	await render_offline(agent)
	answer = AsyncMock(return_value='An unresolved link [[p9.1]].')
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	monkeypatch.setattr(agent._jev, '_read_viewport_text', AsyncMock(return_value={'url': PAGE, 'text': TITLE, 'title': TITLE}))
	params = finish(reason='Reviewed source [[p9]].')
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.success is False and result.extracted_content and '[[p9]]' not in result.extracted_content
	assert result.metadata and result.metadata['finish_status'] == 'partial'
	answer.assert_awaited_once()


async def test_save_failure_precedes_answer_gap_and_keeps_existing_recovery(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch, task='Find and return a title and link')
	assert agent._jev is not None
	agent._jev.finish_recovery = True
	await render_offline(agent)
	monkeypatch.setattr(agent._jev, '_retain_viewport', lambda: 'The viewport could not be saved.')
	params = finish('Title: Item. Link not found.', save_current=True)
	registry = agent.tools.registry
	result = await registry.execute_action('finish', params)
	assert not result.is_done and 'viewport was not saved' in result.error and not agent._jev._finish_gap_reviewed
	result = await registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert result.is_done and result.success is False and result.extracted_content == params['answer']
	assert not events(tmp_path, 'finish_gap')


async def test_disabled_contract_still_returns_original_action_reason(tmp_path, monkeypatch):
	agent = offline_agent(tmp_path, monkeypatch, enabled=False)
	assert agent._jev is not None
	registry = agent.tools.registry
	assert 'answer' not in registry.registry.actions['finish'].param_model.model_fields
	result = await registry.execute_action(
		'finish', {'success': True, 'reason': 'Reviewed source.', 'unverified_requirements': []}
	)
	assert result.is_done and result.success and result.extracted_content == 'Reviewed source.'
	assert result.metadata is None
