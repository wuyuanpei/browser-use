"""Execution evidence carried to System1 and to the Planner."""

from unittest.mock import AsyncMock

import pytest

from browser_use.agent.jev.decision import build_state
from browser_use.agent.jev.prompts import render_handback
from browser_use.agent.jev.views import ActionRecord, DelegateSubgoalParams, Handback, Observation, ScrollEffect, SubgoalRun
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import finish, make_agent, subgoal
from tests.ci.test_jev_decision import record
from tests.ci.test_jev_source_pilot import settings


@pytest.mark.parametrize(('enabled', 'pilot'), [(False, 'RichSource'), (True, 'D'), (True, 'RichSource')])
async def test_segment_feedback_in_actual_jev_request(httpserver, tmp_path, monkeypatch, enabled, pilot):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	if enabled:
		monkeypatch.setenv('JEV_EXECUTION_FEEDBACK', '1')
	else:
		monkeypatch.delenv('JEV_EXECUTION_FEEDBACK', raising=False)
	url = serve_page(
		httpserver,
		'/draft',
		'<input aria-label="Title">'
		'<button aria-pressed="false" onclick="this.setAttribute(\'aria-pressed\',\'true\')">Show preview</button>'
		'<div role="textbox" aria-label="Body" contenteditable="true" style="height:160px"></div>',
	)
	fake = FakeJev(
		httpserver,
		[
			{'operation': 'TYPE_TEXT', 'target': 'Title'},
			{'operation': 'CLICK', 'target': 'Show preview'},
			{'operation': 'STEP_DONE'},
		],
	)
	value = 'https://example.test/private-draft'
	agent = make_agent(
		f'Open {url}, write the specified Title, and show preview.',
		[subgoal('Set up draft preview', 'Preview is shown', start_url=url, inputs=f'Title={value}'), finish()],
		settings(httpserver, tmp_path),
	)
	planner = AsyncMock(wraps=agent.get_model_output)
	monkeypatch.setattr(agent, 'get_model_output', planner)
	history = await agent.run(max_steps=7)
	assert history.is_successful() and not fake.errors
	before, after_typing, after_click = (request['state'] for request in fake.requests)
	assert planner.await_args is not None
	handback = '\n'.join(message.text for message in planner.await_args.args[0])
	assert all('recent_execution' not in state for state in (before, after_typing, after_click))
	assert 'segment_actions' not in before
	assert after_click['segment_actions'][0]['text'] == value
	typed, clicked = after_click['segment_actions']
	assert typed['result'] == clicked['result'] == 'ok'
	assert typed['operation'] == 'TYPE_TEXT' and clicked['operation'] == 'CLICK'
	if not enabled:
		for row in [*after_typing['segment_actions'], typed, clicked]:
			assert not {'input_readback', 'target_state_changes', 'scroll_moved'} & row.keys()
		assert '<execution_feedback>' not in handback
		return
	assert after_typing['segment_actions'][0]['input_readback'] == typed['input_readback'] == 'matched'
	assert clicked['target_state_changes'] == ['pressed']
	assert 'input_readback' not in clicked
	if pilot == 'RichSource':
		assert 'Typing/paste actions dispatched: 1.' in handback
		assert 'Readback matched: 1, did not match: 0, unknown: 0.' in handback
	else:
		assert '<execution_feedback>' not in handback


def test_handback_does_not_count_toolbar_click_or_discarded_input_as_typing():
	url = 'https://example.test/editor'
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(
			objective='Insert the link and fill the table', completion='Review the draft', reason='Edit'
		),
		identity='Edit',
		max_actions=5,
		started_step=1,
		start_url=url,
		start_site='example.test',
		handback=Handback(step=4, reason='step_done', detail='Review'),
		actions=[
			ActionRecord(
				n=1,
				step=2,
				run_id='sg1',
				operation='CLICK',
				bu_action={'click': {'index': 7}},
				fingerprint_before='original',
				url_before=url,
				status='executed_ok',
				page_changed=True,
			),
			ActionRecord(
				n=2,
				step=3,
				run_id='sg1',
				operation='TYPE_TEXT',
				bu_action={'input': {'index': 8}},
				fingerprint_before='changed',
				url_before=url,
				status='discarded',
			),
		],
	)
	message = render_handback(
		run,
		False,
		execution_feedback=True,
		effects={1: {'appeared': ['Table'], 'states': [{'pressed': False}, {'pressed': True}]}},
	)
	feedback = message.split('<execution_feedback>')[1].split('</execution_feedback>')[0]
	assert 'Typing/paste actions dispatched: 0.' in feedback
	assert 'Readback matched:' not in feedback
	assert 'Verify the editor content' in feedback


def test_handback_ties_readback_to_numbered_input_actions():
	run = SubgoalRun(
		id='sg2',
		params=DelegateSubgoalParams(objective='Edit the draft', completion='Review the draft', reason='Edit'),
		identity='Edit',
		max_actions=8,
		started_step=1,
		start_url='https://example.org',
		start_site='example.org',
		handback=Handback(step=8, reason='action_error', detail='Review'),
		actions=[
			record(1).model_copy(update={'operation': 'CLICK'}),
			record(2, status='discarded'),
			record(3),
			record(4).model_copy(update={'target_label': 'Title', 'text': 'My title', 'verified': True}),
			record(5, status='executed_failed').model_copy(
				update={
					'target_label': 'Body',
					'text': 'My article',
					'bu_action': {'paste_body': {'index': 8, 'text': 'My article'}},
					'verified': False,
				}
			),
			record(6, status='executed_failed').model_copy(update={'verified': False}),
			record(7, status='unknown'),
		],
	)
	message = render_handback(run, False, execution_feedback=True, effects={6: {'readback': 'Different text'}})
	feedback = message.split('<execution_feedback>')[1].split('</execution_feedback>')[0]
	assert 'Typing/paste actions dispatched: 5.' in feedback
	assert '3. TYPE_TEXT Title' in message and '4. TYPE_TEXT Body' in message
	assert '#3 readback=matched status=executed_ok' in feedback
	assert '#4 readback=unknown status=executed_failed' in feedback
	assert '#5 readback=not_matched status=executed_failed' in feedback
	assert '#6 readback=unknown status=unknown' in feedback
	assert '#2' not in feedback and 'My title' not in feedback and 'My article' not in feedback
	assert 'applies only to the field targeted by that action' in feedback


def test_segment_feedback_only_extends_recent_rows_with_evidence():
	url = 'https://example.org'
	obs = Observation(
		step=7,
		url=url,
		title='Draft',
		scroll={'y': 0},
		visible_text='',
		links=[],
		candidates={},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='draft',
	)
	run = SubgoalRun(
		id='sg2',
		params=DelegateSubgoalParams(objective='Edit', completion='Draft shown', reason='Edit the draft'),
		identity='Edit',
		max_actions=7,
		started_step=1,
		start_url=url,
		start_site='example.org',
	)
	confirmed = record(3).model_copy(update={'verified': True})
	unconfirmed = record(4, status='executed_failed').model_copy(update={'verified': False, 'error': 'The editor rejected input'})
	mismatched = record(5, status='executed_failed').model_copy(update={'verified': False})
	scrolled = record(6).model_copy(
		update={
			'operation': 'SCROLL_DOWN',
			'page_changed': False,
			'scroll_effect': ScrollEffect(target_key='region:table', target_delta_y=2, measurable=True, url_changed=False),
		}
	)
	run.actions = [record(1), record(2), confirmed, unconfirmed, mismatched, scrolled, record(7, status='discarded')]
	prior_stage = record(3, source='sg1')
	baseline = build_state(obs, run, 'Fill in the draft', [prior_stage, *run.actions])
	state = build_state(
		obs,
		run,
		'Fill in the draft',
		[prior_stage, *run.actions],
		execution_effects={
			3: {'readback': 'existing text', 'states': [{'value': 'existing text'}, {'value': 'existing text'}]},
			5: {'readback': '', 'states': [{'value': 'old'}, {'value': ''}]},
		},
	)
	assert 'recent_execution' not in state
	rows = state['segment_actions']
	assert [entry['n'] for entry in rows] == [1, 2, 3, 4, 5, 6]
	assert rows[:2] == baseline['segment_actions'][:2]
	last_four = rows[-4:]
	assert [entry['n'] for entry in last_four] == [3, 4, 5, 6]
	assert state['task_actions'] == baseline['task_actions']
	assert [entry['input_readback'] for entry in last_four[:3]] == ['matched', 'unknown', 'not_matched']
	assert last_four[1]['result'] == 'error: The editor rejected input'
	assert 'target_state_changes' not in last_four[0]
	assert last_four[2]['target_state_changes'] == ['value']
	assert last_four[3]['scroll_moved'] is True and last_four[3]['page_changed'] is False
	extra = []
	for row, original in zip(rows, baseline['segment_actions'], strict=True):
		assert {key: row[key] for key in original} == original
		extra.append({key: value for key, value in row.items() if key not in original})
	assert extra == [
		{},
		{},
		{'input_readback': 'matched'},
		{'input_readback': 'unknown'},
		{'input_readback': 'not_matched', 'target_state_changes': ['value']},
		{'scroll_moved': True},
	]

	click = record(1).model_copy(update={'operation': 'CLICK'})
	run.actions = [click]
	assert build_state(obs, run, 'Review draft', [], execution_effects={}) == build_state(obs, run, 'Review draft', [])
