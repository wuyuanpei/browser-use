import json
from dataclasses import FrozenInstanceError
from typing import Any, Literal
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ConfigDict, Field

from browser_use.agent.jev.research import Capture, CaptureStore, ForegroundProjection
from browser_use.agent.jev.views import ActionRecord, DelegateSubgoalParams, ForegroundState, Observation, SubgoalRun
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


class _OriginalCapture(BaseModel):
	model_config = ConfigDict(extra='forbid')
	id: str
	agent_id: str
	run_id: str | None
	step: int
	url: str
	title: str
	observed_at: str
	text: str
	links: list[dict[str, str]]
	summary: str | None = None
	summary_status: Literal['pending', 'ok', 'failed', 'skipped'] = 'pending'
	summary_error: str | None = None
	scroll_start: int | None = None
	link_titles: dict[str, str] = Field(default_factory=dict, exclude_if=lambda titles: not titles)


@pytest.mark.parametrize('projected', [False, True])
@pytest.mark.parametrize('scroll_start', [None, 1])
def test_capture_projection_is_memory_only_and_old_readers_keep_all_raw_data(tmp_path, projected, scroll_start):
	store = CaptureStore(tmp_path, 'agent')
	page: dict[str, Any] = {
		'url': 'https://example.test/list#one',
		'title': 'List',
		'text': 'Footer\nDetails',
		'links': [{'text': 'Details', 'url': 'https://example.test/one'}],
	}
	view = ForegroundProjection('Detail preview', 'Details', 'item-1', 'video', 'close-12') if projected else None
	rec = store.add('sg1', 2, page, summarize=False, scroll_start=scroll_start, foreground_projection=view)
	rec.summary = 'Footer'
	store.write(rec)
	assert rec.foreground_projection == view
	if view:
		with pytest.raises(FrozenInstanceError):
			setattr(view, 'summary', 'other')
	legacy = _OriginalCapture(
		id='p1',
		agent_id='agent',
		run_id='sg1',
		step=2,
		observed_at=rec.observed_at,
		url=page['url'],
		title=page['title'],
		text=page['text'],
		links=page['links'],
		summary='Footer',
		summary_status='skipped',
		scroll_start=scroll_start,
	)
	raw_json = store.path(rec).read_bytes()
	assert rec.model_dump() == legacy.model_dump()
	assert json.loads(raw_json) == legacy.model_dump(exclude={'scroll_start'} if scroll_start is None else None)
	assert _OriginalCapture.model_validate(rec.model_dump()) == _OriginalCapture.model_validate_json(raw_json) == legacy
	assert Capture.model_validate_json(raw_json).foreground_projection is None


def test_foreground_identity_is_used_by_both_collect_availability_and_summary(tmp_path):
	store = CaptureStore(tmp_path, 'agent')
	url = 'https://example.test/search#feed'
	text = 'Repeated background\nSame title'
	obs = observation(url, text)
	view = ForegroundProjection('A' * 350, 'First detail', 'item-1')
	rec = store.add('sg1', 2, {'url': url, 'title': 'Feed', 'text': text}, summarize=False, foreground_projection=view)
	rec.summary = 'Background'
	assert store.is_saved(url, text) and store.is_saved(url, text, object_identity='item-1')
	assert not store.is_saved(url, text + '\nMore', object_identity='item-1')
	assert not store.is_saved(url, text, object_identity='item-2')
	for identity, saved in (('item-1', True), ('item-2', False), (None, True)):
		obs.foreground_state = ForegroundState(target_id='tab', document=7, url=url, body='Detail', object_identity=identity)
		state = store.research_state(obs)
		assert state is not None and state['current_page_saved'] == saved
		assert state['collect_available'] == store.available(obs) == (not saved)
		assert state['collected_pages'][0]['summary'] == 'A' * 300
		message = store.planner_state('isolated', 'jev', None, (url, text), object_identity=identity)
		assert ('Current page saved: yes' in message) == saved
	assert rec.summary == 'Background'
	store.start_task()
	assert not store.is_saved(url, text, object_identity='item-1')
	store.add('sg1', 1, {'url': url, 'title': 'Feed', 'text': text}, summarize=False)
	assert store.is_saved(url, text, object_identity='item-2')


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


@pytest.mark.parametrize('same_url', [False, True])
async def test_foreground_without_id_needs_a_unique_destination_for_a_receipt(tmp_path, monkeypatch, same_url):
	agent = offline_agent(tmp_path, monkeypatch)
	ex = agent._jev
	assert ex is not None
	try:
		click = mail_click(1, 1)
		url = click.url_after
		assert url
		if same_url:
			click.url_before = url
		ex.task_actions.append(click)

		def save(body, *, run='sg1', offset=None):
			record = ex.captures.add(
				run,
				len(ex.captures.records) + 2,
				{'url': url, 'title': 'Shared title', 'text': 'Same background'},
				foreground_projection=ForegroundProjection('Shared preview', body),
				scroll_start=offset,
				summarize=False,
			)
			ex._bind_evidence(record, 'collect' if offset is None else 'scroll')

		save('葡萄成熟时节的小村庄与远山')
		save('葡萄成熟时节的小村庄与远山。')
		save('另一段完全不同的连续滚动正文', offset=40)
		(obj,) = ex.evidence_ledger.objects
		assert obj.capture_ids == ['p1', 'p2', 'p3'] and obj.anchor == '葡萄成熟时节的小村庄与远山'
		(row,) = mail_history(ex)
		assert row['result'] == 'ok'
		if same_url:
			assert 'collected_capture' not in row and 'collected_object' not in row
		else:
			assert row['collected_capture'] == 'p1' and row['collected_object'] == 'o1'

		second = mail_click(1, 5, n=2)
		second.url_before = url
		ex.task_actions.append(second)
		save('铁路信号机维护及值班安排', offset=0)
		assert len(ex.evidence_ledger.objects) == 2
		assert all('collected_capture' not in r and 'collected_object' not in r for r in mail_history(ex))
		save('铁路信号机维护及值班安排', offset=0)
		assert ex.evidence_ledger.objects[-1].capture_ids == ['p4', 'p5']
		save('铁路信号机维护及值班安排', run='sg2', offset=40)
		assert len(ex.evidence_ledger.objects) == 3
		save('天体物理实验数据', run='sg2')
		assert len(ex.evidence_ledger.objects) == 4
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
