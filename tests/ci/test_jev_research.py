import json
from unittest.mock import AsyncMock

import pytest

from browser_use.agent.jev.research import CaptureStore
from browser_use.agent.jev.views import ActionRecord, DelegateSubgoalParams, Observation, SubgoalRun
from tests.ci.test_jev_executor import close_driver
from tests.ci.test_jev_finish_evidence import finalize_offline, finish, offline_agent


def observation(url, text):
	return Observation(
		step=3,
		url=url,
		title='Current',
		visible_text=text,
		links=[],
		candidates={},
		scroll={},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='page',
	)


def test_capture_durability_incremental_page_and_source(tmp_path):
	store = CaptureStore(tmp_path / 'captures', 'agent-a')
	obs = observation('https://test.example/page#section', 'Title\nFirst item')
	assert not store.directory.exists()
	assert store.available(obs)
	p = store.add(
		'sg1',
		3,
		{
			'url': obs.url,
			'title': obs.title,
			'text': obs.visible_text,
			'links': [
				{'text': 'Next', 'url': 'https://test.example/next'},
				{'text': 'Next', 'url': 'https://test.example/next'},
				{'text': 'bad', 'url': 'javascript:alert(1)'},
			],
		},
	)
	file = store.path(p)
	assert file.name == 'agent-a_p0001.json'
	assert json.loads(file.read_text(encoding='utf-8'))['summary_status'] == 'pending'
	p.summary_status = 'failed'
	p.summary_error = 'TimeoutError'
	store.write(p)
	assert json.loads(file.read_text(encoding='utf-8'))['text'] == obs.visible_text
	assert not store.available(observation('https://test.example/page', 'First item'))
	assert store.available(observation('https://test.example/page', 'Title\nSecond item'))
	assert not store.available(observation('https://test.example/new', '  '))
	assert not store.available(observation('about:blank', 'Text'))
	research = store.research_state(obs)
	assert research and research['current_page_saved'] and research['collected_pages'][0]['id'] == 'p1'
	assert 'text' not in research['collected_pages'][0]
	assert p.links == [{'text': 'Next', 'url': 'https://test.example/next'}]


INBOX = 'https://example.test/mail?folder=inbox'


def mail_click(index, step, n=1):
	return ActionRecord(
		n=n,
		step=step,
		run_id='sg1',
		operation='CLICK',
		bu_action={'click': {'index': index}},
		fingerprint_before='inbox',
		url_before=INBOX,
		url_after=f'{INBOX}#read/{index}',
		target_label=str(index),
		status='executed_ok',
	)


def mail_history(ex):
	obs = observation(INBOX, 'Inbox')
	obs.step = ex.step
	run = SubgoalRun(
		id='sg2',
		params=DelegateSubgoalParams(objective='Check saved messages', completion='All accounted for', reason='Review'),
		identity='review',
		max_actions=10,
		started_step=obs.step,
		start_url=INBOX,
		start_site='example.test',
	)
	request = ex._system1_request(run, obs, ex.agent.task, {'click'}, ['STEP_DONE'], None, None, {}, {'before': 0}, None)
	return request.state['task_actions']


@pytest.mark.parametrize('disabled', [None, 'JEV_WAVE4_COLLECTION', 'JEV_SKILLS'])
async def test_mail_click_receipts_in_system1_and_final_answer(tmp_path, monkeypatch, disabled):
	for flag in ('JEV_WAVE4_COLLECTION', 'JEV_SKILLS'):
		monkeypatch.setenv(flag, '0' if disabled == flag else '1')
	agent = offline_agent(tmp_path, monkeypatch, task='Report saved messages')
	ex = agent._jev
	assert ex is not None
	agent.state.n_steps = 12
	ex.task_actions.extend([mail_click(1539, 8), mail_click(1524, 10, n=2)])
	for step, url, title in [(7, INBOX, 'Inbox'), (11, f'{INBOX}#read/1524', 'Message')]:
		page = {'url': url, 'title': title, 'text': title + ' body'}
		ex._bind_evidence(ex.captures.add('sg1', step, page, summarize=False), 'collect')

	unsaved = {'run': 'sg1', 'operation': 'CLICK', 'target': '1539', 'result': 'ok'}
	saved = {**unsaved, 'target': '1524'}
	if not disabled:
		saved.update(collected_capture='p2', collected_object='o2')
	assert mail_history(ex) == [unsaved, saved]
	answer = AsyncMock(return_value='One message saved.')
	monkeypatch.setattr(ex.helpers, 'answer', answer)
	monkeypatch.setattr(ex, '_read_viewport_text', AsyncMock(return_value={'url': INBOX, 'text': 'Inbox'}))
	params = finish(success=False, reason='Not all messages saved.')
	result = await agent.tools.registry.execute_action('finish', params)
	await finalize_offline(agent, params, result)
	assert answer.await_args is not None and answer.await_args.args[0]['action_history'] == [unsaved, saved]
	await close_driver(agent)


@pytest.mark.parametrize('barrier', ['different_run', 'back', 'gap', 'same_url', 'wait', 'other_click'])
async def test_only_the_contiguous_opener_can_receive_a_capture(tmp_path, monkeypatch, barrier):
	agent = offline_agent(tmp_path, monkeypatch)
	ex = agent._jev
	assert ex is not None
	try:
		click = mail_click(1, 4)
		url = click.url_after
		assert url is not None
		ex.task_actions.append(click)
		if barrier == 'same_url':
			click.url_before = url
		if barrier in ('back', 'wait', 'other_click'):
			operation = {'back': 'GO_BACK', 'wait': 'WAIT', 'other_click': 'CLICK'}[barrier]
			ex.task_actions.append(click.model_copy(update={'n': 2, 'step': 5, 'operation': operation, 'url_before': url}))
		step = 5 if barrier in ('different_run', 'same_url') else 6
		run = 'sg2' if barrier == 'different_run' else 'sg1'
		record = ex.captures.add(run, step, {'url': url, 'title': 'Mail', 'text': 'Body'}, summarize=False)
		ex._bind_evidence(record, 'collect')
		rows = mail_history(ex)
		assert [row.get('collected_capture') for row in rows if 'collected_capture' in row] == (
			['p1'] if barrier == 'wait' else []
		)
		assert all(row['result'] == 'ok' for row in rows)
	finally:
		await close_driver(agent)


async def test_receipt_requires_one_bound_object_in_the_current_task(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_WAVE4_COLLECTION', '1')
	monkeypatch.setenv('JEV_SKILLS', '1')
	agent = offline_agent(tmp_path, monkeypatch)
	ex = agent._jev
	assert ex is not None
	agent.state.n_steps = 4
	ex.task_actions.append(mail_click(1, 1))
	bare = {'run': 'sg1', 'operation': 'CLICK', 'target': '1', 'result': 'ok'}
	page = {'url': f'{INBOX}#read/1', 'title': 'Message', 'text': 'Message body'}
	first = ex.captures.add('sg1', 2, page, summarize=False)
	assert mail_history(ex) == [bare]
	ex._bind_evidence(first, 'collect')
	more = ex.captures.add('sg1', 3, {**page, 'text': 'More text'}, scroll_start=1, summarize=False)
	ex._bind_evidence(more, 'scroll')
	assert mail_history(ex) == [{**bare, 'collected_capture': 'p1', 'collected_object': 'o1'}]
	other = ex.captures.add('sg1', 4, {**page, 'title': 'Different message'}, summarize=False)
	ex._bind_evidence(other, 'collect')
	assert mail_history(ex) == [bare]

	ex.on_new_task()
	ex.task_actions.append(mail_click(1, 4))
	ex._bind_evidence(other, 'handback')
	assert mail_history(ex) == [bare]
	await close_driver(agent)
