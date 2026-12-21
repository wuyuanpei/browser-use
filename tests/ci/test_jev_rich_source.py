"""Protect prescribed text through rich editing and verification."""

import json
from unittest.mock import AsyncMock

import pytest

from browser_use.agent.jev.decision import resolve_source_body
from browser_use.agent.jev.views import JevSettings, RichSourceDelegateParams, SourceBlock
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_browser as _browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import finish, make_agent, subgoal
from tests.ci.test_jev_source_pilot import settings


def resolve(task, blocks):
	params = RichSourceDelegateParams(objective='Write', completion='Written', reason='Requested', source_body=blocks)
	return resolve_source_body(params, task)


@pytest.mark.parametrize(('flag', 'pilot'), [('JEV_FIRST_WRITE', 'RichSource'), ('JEV_SOURCE_SELECTION', 'Source')])
def test_retired_route_flags_reject_explicit_enable(tmp_path, monkeypatch, flag, pilot):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	monkeypatch.setenv('JEV_EXECUTION_FEEDBACK', '1')
	options = JevSettings(
		context_mode='aligned', screenshot_policy='smart', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'
	)
	monkeypatch.setenv(flag, '0')
	assert make_agent('Review draft', [], options)._jev is not None
	monkeypatch.setenv(flag, '1')
	with pytest.raises(ValueError, match=rf'Retired {flag}'):
		make_agent('Review draft', [], options)


def test_source_body_rejects_mixed_inputs():
	params = RichSourceDelegateParams(
		objective='Write',
		completion='Written',
		reason='Requested',
		inputs='Title=Headline',
		source_body=[SourceBlock(quote='Body')],
	)
	with pytest.raises(ValueError, match='Omit inputs.*separate stage'):
		resolve_source_body(params, 'Body')
	assert 'Omit when using source_body' in RichSourceDelegateParams.model_json_schema()['properties']['inputs']['description']


@pytest.mark.parametrize('bad_quote', [False, True])
async def test_mixed_source_body_feedback_preserves_valid_blocks_without_dispatch(tmp_path, monkeypatch, bad_quote):
	monkeypatch.setenv('JEV_COST_PILOT', 'RichSource')
	agent = make_agent(
		'Write private-body text and an item named private-bullet.',
		[],
		JevSettings(context_mode='aligned', screenshot_policy='smart', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'),
	)
	params = RichSourceDelegateParams(
		objective='Write',
		completion='Written',
		reason='Requested',
		start_url='https://example.test/editor',
		inputs='Title=private-title',
		source_body=[
			SourceBlock(quote='private-body'),
			SourceBlock(kind='bullet', quote='private-wrong' if bad_quote else 'private-bullet'),
		],
	)
	tool = agent.tools.registry.registry.actions['delegate_subgoal']
	page_action = AsyncMock()
	monkeypatch.setattr(agent.tools.registry, 'execute_action', page_action)
	result = await tool.function(params=params, browser_session=agent.browser_session)
	page_action.assert_not_awaited()
	assert agent._jev is not None
	assert not agent._jev.runs and 'private-' not in result.error
	assert 'inputs' in result.error and 'source_body' in result.error and 'separate stage' in result.error
	assert 'No action was executed' in result.error
	if bad_quote:
		assert 'block 2' in result.error and 'quote' in result.error and 'Validated' not in result.error
	else:
		assert 'Validated 2 source_body blocks' in result.error and 'preserve them' in result.error
		assert 'empty editor is visible' in result.error


def test_preserve_source_and_append_generated_text():
	resolved = resolve(
		'写入“写好故事的三个关键点”及日期',
		[
			{'quote': '写好故事的三个关键点', 'text': '2026-12-15', 'marks': [{'text': '关键点', 'bold': True, 'italic': True}]},
			{'kind': 'bullet', 'text': 'Composed item'},
		],
	)
	assert resolved.source_text == '写好故事的三个关键点2026-12-15\nComposed item'
	assert resolved.formatted_body is not None
	spans = resolved.formatted_body[0].spans
	assert [s.text for s in spans] == ['写好故事的三个', '关键点', '2026-12-15']
	assert spans[1].bold and spans[1].italic
	assert resolved.formatted_body[1].kind == 'bullet'


@pytest.mark.parametrize(
	'block',
	[
		{'quote': '写好故事的关键点'},
		{'text': 'aaa', 'marks': [{'text': 'aa'}]},
		{'text': 'abc', 'marks': [{'text': 'ab'}, {'text': 'bc'}]},
		{'text': 'abc', 'marks': [{'text': 'xyz'}]},
		{},
	],
)
def test_reject_changed_quote_and_ambiguous_marks(block):
	with pytest.raises(ValueError):
		resolve('写入“写好故事的三个关键点”', [block])


@pytest.mark.parametrize('corrupt', [False, True])
async def test_source_body_pastes_entire_passage(httpserver, tmp_path, monkeypatch, corrupt):
	monkeypatch.setenv('JEV_COST_PILOT', 'RichSource')
	url = serve_page(
		httpserver,
		'/write',
		"""
		<div aria-label="Body" contenteditable="true" role="textbox" style="height:200px"></div>
		<script>
		document.querySelector('div').onpaste = function(event) {
			event.preventDefault();
			this.innerHTML = event.clipboardData.getData('text/html').replace('blue ', 'REPLACE');
		};
		</script>""".replace('REPLACE', '' if corrupt else 'blue '),
	)
	fake = FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': 'Body'}, {'operation': 'STEP_DONE'}])
	blocks = [{'quote': 'Three blue birds', 'marks': [{'text': 'birds', 'bold': True}]}, {'kind': 'bullet', 'quote': 'Sky'}]
	agent = make_agent(
		f'Visit {url} and type "Three blue birds" with bold birds, then a list item "Sky".',
		[subgoal('Fill Body', 'Text present', source_body=blocks, requires_action=True), finish()],
		settings(httpserver, tmp_path),
	)
	history = await agent.run(max_steps=6)
	assert not fake.errors
	assert agent._jev is not None
	action = agent._jev.task_actions[0]
	assert action.bu_action['paste_body']['text'] == 'Three blue birds\nSky'
	assert action.verified is not corrupt
	if corrupt:
		assert action.status == 'executed_failed'
	else:
		assert history.is_successful()
	schema = json.dumps(agent.PlannerAgentOutput.model_json_schema())
	assert 'source_body' in schema and 'formatted_body' not in schema
