"""Agent entry points, planner output schemas and end-to-end effects on real local pages."""

import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ValidationError
from pytest_httpserver import HTTPServer

from browser_use import Agent, BrowserProfile, BrowserSession, ChatDeepSeek, Tools
from browser_use.agent.jev import JevSettings
from browser_use.agent.jev.prompts import ANSWER_PROMPT, SYSTEM1_VISION_EXTENSION
from browser_use.agent.jev.questions import GO_BACK_RULE
from browser_use.agent.jev.state import read_visible_text
from browser_use.agent.prompts import SystemPrompt
from browser_use.agent.views import AgentHistoryList, AgentStepInfo
from browser_use.llm.exceptions import ModelProviderError
from browser_use.llm.messages import UserMessage
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, capture_logger, serve_page, serve_two_page_site
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401


def planner_action(name, **params):
	return json.dumps({'memory': 'Evaluate the visible evidence', 'action': [{name: params}]})


def subgoal(objective, completion, **kw):
	return planner_action('delegate_subgoal', objective=objective, completion=completion, reason='Proceed with this stage', **kw)


def finish(success=True):
	return planner_action('finish', success=success, reason='The requested evidence was reviewed.')


def isolated_browser():
	return BrowserSession(
		browser_profile=BrowserProfile(
			headless=True,
			keep_alive=False,
			user_data_dir=None,
			executable_path=os.environ.get('JEV_TEST_CHROME_PATH'),
			enable_default_extensions=False,
		)
	)


def make_agent(task, outputs, settings, **kwargs):
	return Agent(
		task=task,
		llm=create_mock_llm(outputs),
		jev=settings,
		browser_session=kwargs.pop('browser_session', None) or isolated_browser(),
		use_judge=False,
		use_vision=False,
		enable_signal_handler=False,
		message_compaction=False,
		**kwargs,
	)


@pytest.mark.parametrize('period', ['All-time ranking', 'Past 24 hours'])
async def test_planner_checks_original_capture_after_leaving_source(httpserver, tmp_path, period, monkeypatch):
	daily = period == 'Past 24 hours'
	url = serve_page(httpserver, '/ranking', f'<h1>{period}</h1><p>1. Alpha</p><a href="/other">Next page</a>')
	serve_page(httpserver, '/other', '<h1>Other page</h1>')
	fake = FakeJev(
		httpserver, [{'operation': 'COLLECT'}, {'operation': 'CLICK', 'target': 'Next page'}, {'operation': 'STEP_DONE'}]
	)
	answer = 'Daily leader: Alpha.' if daily else 'Alpha leads the chart. The daily leader is unverified.'
	agent = make_agent(
		f'Open {url} and collect the leader of the daily chart.',
		[
			subgoal('Read and save the chart', 'The chart is saved and the next page is open'),
			planner_action(
				'finish',
				success=True,
				reason='Alpha is ranked first in p1.',
				unverified_requirements=[] if daily else ['The requested daily ranking period is unverified.'],
			),
		],
		JevSettings(
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local-test',
			trace_path=tmp_path / 'trace.jsonl',
			capture_dir=tmp_path / 'captures',
			summary_llm=create_mock_llm(['{"summary":"Alpha is ranked first."}']),
			answer_llm=create_mock_llm([json.dumps({'text': answer})]),
		),
	)
	predict = AsyncMock(wraps=agent.get_model_output)
	monkeypatch.setattr(agent, 'get_model_output', predict)
	history = await agent.run(max_steps=8)

	assert not fake.errors and history.is_done() and history.is_successful() is daily
	assert history.final_result() == answer
	assert predict.await_count == 2
	assert predict.await_args is not None
	messages = [m.content for m in predict.await_args.args[0] if isinstance(m.content, str)]
	evidence = next((m for m in messages if m.startswith('Saved capture evidence')), '')
	assert evidence, 'Planner must receive the saved original text in its finish decision'
	assert period in evidence and url in evidence and 'p1' in evidence
	assert any('Current viewport' in m and 'Other page' in m for m in messages)
	assert agent._jev is not None and agent._jev.usage.roles['planner'].calls == 2


async def test_planner_url_handoff_defers_back_despite_real_history(jev_browser, httpserver, tmp_path):
	previous = serve_page(httpserver, '/previous', '<p>Previous page</p>')
	landing = serve_page(httpserver, '/landing', '<button onclick="this.textContent=\'Opened\'">Open details</button>')
	fake = FakeJev(httpserver, [{'operation': 'CLICK', 'target': 'Open details'}, {'operation': 'STEP_DONE'}])
	agent = make_agent(
		f'Visit {previous} and read the details.',
		[subgoal('Open the details', 'Details opened', start_url=landing), finish()],
		JevSettings(
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local-test',
			trace_path=tmp_path / 'trace.jsonl',
			answer_llm=create_mock_llm(['{"text":"Opened."}']),
		),
		browser_session=jev_browser,
	)
	observed = []

	async def log_history(at_step):
		obs = at_step._jev.last_observation
		if obs and obs.url == landing:
			observed.append(obs.can_go_back)

	history = await agent.run(max_steps=6, on_step_end=log_history)
	assert history.is_successful() and not fake.errors
	assert observed and observed[0] is True
	first, second = fake.requests
	for request, offered in ((first, False), (second, True)):
		question = request['questions']['operation']
		assert ('GO_BACK' in question['criteria']) is offered
		assert (GO_BACK_RULE in question['instructions']) is offered
	assert 'Opened' in second['state']['page']['text']


def action_names(output):
	schema = output.model_json_schema()

	def resolve(node):
		return schema['$defs'][node['$ref'].split('/')[-1]] if '$ref' in node else node

	item = resolve(schema['properties']['action']['items'])
	return {name for option in item.get('anyOf', [item]) for name in resolve(option)['properties']}


@pytest.fixture(scope='module')
def pr5_planner():
	# Pure PR5 schemas and prompt bodies. Shared definitions and identical prompts are stored once.
	return json.loads((Path(__file__).with_name('fixtures') / 'jev_planner_pr5.golden').read_bytes())


def assert_pr5_prompt(golden, key, prompt):
	if '/override' not in key:
		for addition in (
			'After two site errors on the same step, complete the remaining required steps that can proceed independently before retrying.',
			'Before finishing, check that every required action was delegated or executed and verify its outcome.',
			'For rich-text editors (email bodies, articles, posts, notes), ALWAYS use edit_rich_text (not delegate_subgoal) to compose, clear/replace, append, or format the body (font family, font size, bold/italic/color, lists, links, tables—even when the task mentions inserting a link) in one verified step; System1 cannot press Ctrl+A, Delete, Backspace, or drag-select. Use delegate_subgoal(select_text=...) with the editor toolbar ONLY as fallback if edit_rich_text fails on a plain textarea or its readback reports stripped/remapped styles.',
			'State required preconditions and ordering inside objective; reason is only for your own verification and is not shown to System1.',
		):
			line = f'- {addition}\n'
			assert prompt.count(line) == 1
			prompt = prompt.replace(line, '')
		if key.startswith('isolated/'):
			rt_fallback = '- Typed Markdown characters are insufficient unless the editor visibly converts them; write actual HTML tags/styles via edit_rich_text, and only use editor toolbar controls as fallback when edit_rich_text reports stripped/remapped styles or a plain non-rich editor.'
			rt_orig = (
				'- For rich-text formatting or a list, activate the appropriate editor control and verify the resulting format. '
				'Typed Markdown characters are insufficient unless the editor visibly converts them. To start a list below existing prose, '
				'include the newline with the preceding text stage, then choose the list control on the new line.'
			)
			assert rt_fallback in prompt
			prompt = prompt.replace(rt_fallback, rt_orig, 1)
			assert 'Saved captures include original text excerpts and summaries; verify facts from originals.' in prompt
			prompt = prompt.replace(
				'Saved captures include original text excerpts and summaries; verify facts from originals.',
				'You see only URL, title, summary and counts, never the saved text.',
				1,
			)
			assert 'You have three actions: delegate_subgoal, edit_rich_text, and finish.' in prompt
			prompt = prompt.replace(
				'You have three actions: delegate_subgoal, edit_rich_text, and finish.',
				'You have exactly two actions: delegate_subgoal and finish.',
				1,
			)
			rt_item_hint = (
				' Rich-text body item inside "action": '
				'{"edit_rich_text":{"mode":"replace","html":"<p style=\'font-size:16pt\'>...</p>","reason":"..."}}.'
			)
			assert rt_item_hint in prompt
			prompt = prompt.replace(rt_item_hint, '', 1)
			assert 'The action list contains exactly one action: delegate_subgoal, edit_rich_text, or finish.' in prompt
			prompt = prompt.replace(
				'The action list contains exactly one action: delegate_subgoal, edit_rich_text, or finish.',
				'The action list contains exactly one action: delegate_subgoal or finish.',
				1,
			)
	prompt_bytes = prompt.encode()
	digest = golden['prompt_sha256'][key]
	assert prompt_bytes == golden['prompts'][digest].encode()
	assert hashlib.sha256(prompt_bytes).hexdigest() == digest


def test_answer_prompt_preserves_supported_judgments_and_counts_nights():
	assert 'a consistency judgment or contradiction only when the completion review or a saved page supports it' in ANSWER_PROMPT
	assert 'subtract the check-in date from the checkout date' in ANSWER_PROMPT


@pytest.mark.parametrize('mode', ['isolated', 'collaborative'])
@pytest.mark.parametrize(
	('variant', 'flash', 'thinking'), [('planner', False, True), ('no_thinking', False, False), ('flash', True, True)]
)
async def test_planner_screenshot_policy_schema_and_prompt(mode, variant, flash, thinking, pr5_planner, tmp_path, monkeypatch):
	# PR5 snapshots include the indexed DOM instructions.
	monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'off')
	expected = {'$defs': pr5_planner['definitions'][mode], **pr5_planner['output'][variant]}
	for policy in ('off', 'always', 'smart'):
		settings = JevSettings(
			jev_api_key='local-test',
			mode=mode,
			screenshot_policy=policy,
			compact_planner_output=False,
			trace_path=tmp_path / 'trace.jsonl',
		)
		agent = make_agent(
			'Check planner contract', [], settings, flash_mode=flash, use_thinking=thinking, max_actions_per_step=1
		)
		try:
			schema = agent._planner_output_format().model_json_schema()
			prompt = agent._message_manager.system_prompt.content
			assert isinstance(prompt, str)
			if policy == 'smart':
				assert prompt.endswith('\n' + SYSTEM1_VISION_EXTENSION)
				prompt = prompt.removesuffix('\n' + SYSTEM1_VISION_EXTENSION)
				# Account for Pydantic's smart model name in the $defs key, title and reference.
				schema = json.loads(json.dumps(schema).replace('DelegateSubgoalParamsSmart', 'DelegateSubgoalParams'))
				delegate = schema['$defs']['DelegateSubgoalParams']
				for key, datatype in (('screenshot_required', 'boolean'), ('screenshot_reason', 'string')):
					assert key not in delegate['required']
					field = delegate['properties'].pop(key)
					assert field['default'] is None and field['anyOf'] == [{'type': datatype}, {'type': 'null'}]
			inputs = schema['$defs']['DelegateSubgoalParams']['properties']['inputs']
			label_guidance = ' For multiple fields, write visible field labels as "Label=value" pairs.'
			assert inputs['description'].endswith(label_guidance)
			inputs['description'] = inputs['description'].removesuffix(label_guidance)
			delegate_props = schema['$defs']['DelegateSubgoalParams']['properties']
			for sel_key, sel_schema in (
				('select_text', {'type': 'string', 'maxLength': 4000}),
				('select_occurrence', {'type': 'integer'}),
			):
				assert sel_key not in schema['$defs']['DelegateSubgoalParams']['required']
				sel_field = delegate_props.pop(sel_key)
				assert sel_field['default'] is None and sel_field['anyOf'] == [sel_schema, {'type': 'null'}]
			# Account for the dedicated edit_rich_text atomic Planner action (added in V3.3).
			assert 'EditRichTextParams' in schema['$defs']
			schema['$defs'].pop('EditRichTextParams')
			edit_model_keys = [k for k in list(schema['$defs']) if k.startswith('EditRichTextActionModel')]
			assert len(edit_model_keys) == 1
			edit_model_ref = f'#/$defs/{edit_model_keys[0]}'
			schema['$defs'].pop(edit_model_keys[0])
			action_items = schema['properties']['action']['items']
			if '$ref' in action_items:
				union_key = action_items['$ref'].split('/')[-1]
				union_def = schema['$defs'][union_key]
				if 'anyOf' in union_def:
					union_def['anyOf'] = [item for item in union_def['anyOf'] if item.get('$ref') != edit_model_ref]
			elif 'anyOf' in action_items:
				action_items['anyOf'] = [item for item in action_items['anyOf'] if item.get('$ref') != edit_model_ref]
			if mode == 'isolated':
				finish_schema = schema['$defs']['FinishParams']
				assert 'unverified_requirements' not in finish_schema['required']
				field = finish_schema['properties'].pop('unverified_requirements')
				assert field == {
					'anyOf': [{'type': 'array', 'items': {'type': 'string'}}, {'type': 'null'}],
					'default': None,
					'description': (
						'For a collected task, list unmet or unverified user requirements. '
						'Use [] when every requirement is supported.'
					),
					'title': 'Unverified Requirements',
				}
			assert json.dumps(schema, ensure_ascii=False).encode() == json.dumps(expected, ensure_ascii=False).encode()
			assert_pr5_prompt(pr5_planner, f'{mode}/{variant}', prompt)
		finally:
			await agent.eventbus.stop(clear=True, timeout=3)
			assert agent._jev is not None
			await agent._jev.aclose()


@pytest.mark.parametrize('mode', ['isolated', 'collaborative'])
def test_smart_vision_extension_for_all_template_inputs(mode, pr5_planner, caplog):
	inputs = {
		'planner': {},
		'no_thinking': {'use_thinking': False},
		'flash': {'flash_mode': True},
		'anthropic_flash': {'is_anthropic': True, 'flash_mode': True},
		'anthropic_45_flash': {'is_anthropic': True, 'model_name': 'claude-opus-4-5', 'flash_mode': True},
		'browser_use': {'is_browser_use_model': True},
		'browser_use_no_thinking': {'is_browser_use_model': True, 'use_thinking': False},
		'browser_use_flash': {'is_browser_use_model': True, 'flash_mode': True},
		'override': {'override_system_message': 'Custom planner instructions.'},
		'override_extend': {
			'override_system_message': 'Custom planner instructions.',
			'extend_system_message': 'Caller extension.',
		},
		'extend': {'extend_system_message': 'Caller extension.'},
	}
	with capture_logger(caplog, 'browser_use.agent.prompts', logging.WARNING):
		for variant, kwargs in inputs.items():
			for policy in ('off', 'always', 'smart'):
				caplog.clear()
				text = (
					SystemPrompt(max_actions_per_step=1, jev_mode=mode, jev_screenshot_policy=policy, **kwargs)
					.get_system_message()
					.content
				)
				assert isinstance(text, str)
				if 'override_system_message' in kwargs:
					assert 'Custom system message supplied' in caplog.text
				elif policy == 'smart':
					assert text.count(SYSTEM1_VISION_EXTENSION) == 1
					suffix = '\n' + SYSTEM1_VISION_EXTENSION
					assert text.endswith(suffix)
					text = text.removesuffix(suffix)
				assert_pr5_prompt(pr5_planner, f'{mode}/{variant}', text)


@pytest.mark.parametrize('flash,thinking', [(False, True), (False, False), (True, True)])
def test_planner_templates_and_agent_schema(flash, thinking, tmp_path):
	settings = JevSettings(jev_api_key='local-test', trace_path=tmp_path / 'trace.jsonl')
	a = make_agent('Check formats', [], settings, flash_mode=flash, use_thinking=thinking)
	assert {'navigate', 'click', 'finish', 'delegate_subgoal', 'edit_rich_text', 'collect_page'} <= action_names(a.AgentOutput)
	assert action_names(a._planner_output_format()) == {'delegate_subgoal', 'edit_rich_text', 'finish'}
	assert action_names(a.PlannerDoneAgentOutput) == {'finish'}
	assert not a.settings.enable_planning and a.settings.max_actions_per_step == 1
	for is_anthropic, is_bu in [(True, False), (False, True), (False, False)]:
		msg = (
			SystemPrompt(
				flash_mode=flash,
				use_thinking=thinking,
				is_anthropic=is_anthropic,
				is_browser_use_model=is_bu,
				jev_mode='isolated',
			)
			.get_system_message()
			.content
		)
		assert all(s in msg for s in ('delegate_subgoal', 'finish', 'review_note', 'STEP_DONE'))


def test_shared_tools_and_sensitive_data(tmp_path, monkeypatch):
	class Report(BaseModel):
		result: str

	opts = JevSettings(jev_api_key='local-test', trace_path=tmp_path / 'trace.jsonl')
	tools = Tools()
	first = make_agent('First', [], opts, tools=tools)
	second = make_agent('Second', [], opts, tools=tools)
	assert (
		first.tools.registry.registry.actions['delegate_subgoal'].function
		is not second.tools.registry.registry.actions['delegate_subgoal'].function
	)
	off = make_agent('Native', [], None, tools=first.tools)
	assert 'delegate_subgoal' not in action_names(off.AgentOutput)
	assert off._planner_output_format() is off.AgentOutput
	with pytest.raises(ValueError, match='isolated'):
		make_agent('Sensitive', [], opts, sensitive_data={'user': 'test'})
	with pytest.raises(ValueError, match='isolated'):
		make_agent('Schema', [], opts, output_model_schema=Report)
	collab = make_agent('Delegate', [], opts.model_copy(update={'mode': 'collaborative'}))
	assert {'click', 'delegate_subgoal', 'done'} <= action_names(collab._planner_output_format())
	assert not {'finish', 'collect_page'} & action_names(collab._planner_output_format())
	sensitive = make_agent('Sensitive', [], opts.model_copy(update={'mode': 'collaborative'}), sensitive_data={'user': 'test'})
	assert sensitive._jev is None
	monkeypatch.delenv('TYPESAFE_API_KEY', raising=False)
	with pytest.raises(ValueError, match='(?i)key'):
		make_agent('No key', [], JevSettings())


async def test_forced_finish_and_planner_retries(tmp_path, caplog):
	caplog.set_level('INFO')
	empty = json.dumps({'memory': 'No action', 'action': []})
	a = make_agent(
		'Review the current page',
		[empty, empty],
		JevSettings(
			jev_api_key='local-test',
			trace_path=tmp_path / 'trace.jsonl',
			answer_llm=create_mock_llm([json.dumps({'text': 'Unable to continue'})]),
		),
	)
	info = AgentStepInfo(step_number=3, max_steps=4)
	await a._force_done_after_last_step(info)
	assert a._jev is not None
	assert a._jev.finish_only and a._planner_output_format() is a.PlannerAgentOutput
	assert 'click' in action_names(a.AgentOutput)
	await a._update_action_models_for_page('about:blank')
	assert not a._jev.finish_only
	# BU attaches its console handler to its own logger and disables propagation to root.
	agent_logs = logging.getLogger('browser_use')
	agent_logs.addHandler(caplog.handler)
	try:
		history = await a.run(max_steps=2)
	finally:
		agent_logs.removeHandler(caplog.handler)
	assert history.is_done() and history.is_successful() is False
	assert history.final_result() == 'Unable to continue'
	final_logs = [record.getMessage() for record in caplog.records if 'Final Result:' in record.getMessage()]
	assert len(final_logs) == 1 and 'Unable to continue' in final_logs[0]
	usage = a._jev.usage_by_role()['planner']
	assert (usage['decisions'], usage['calls'], usage['missing_usage_calls']) == (1, 2, 2)


async def test_finish_only_keeps_wire_schema_stable_and_enforces_terminal_action(tmp_path):
	"""finish_only must not swap wire tool schemas (preserving KV cache) and must reject non-terminal actions."""
	disallowed = json.dumps(
		{
			'memory': 'Try delegating again',
			'action': [
				{'delegate_subgoal': {'objective': 'Keep clicking', 'completion': 'Done', 'reason': 'Retry'}},
			],
		}
	)
	valid_finish = json.dumps(
		{
			'memory': 'Wrap up now',
			'action': [{'finish': {'success': False, 'reason': 'Stopped at limit'}}],
		}
	)
	# Case 1: first response emits disallowed delegate_subgoal -> rejected, retried once, accepts finish.
	a = make_agent(
		'Finish only retry', [disallowed, valid_finish], JevSettings(jev_api_key='local-test', trace_path=tmp_path / 't1.jsonl')
	)
	assert a._jev is not None
	schema_before = a._planner_output_format()
	a._jev.finish_only = True
	assert a._planner_output_format() is schema_before is a.PlannerAgentOutput
	out = await a._get_model_output_with_retry([UserMessage(content='Only finish now.')])
	assert [next(iter(act.model_dump(exclude_unset=True))) for act in out.action] == ['finish']
	assert out.action[0].model_dump(exclude_unset=True)['finish']['reason'] == 'Stopped at limit'

	# Case 2: both attempts emit disallowed delegate_subgoal -> synthesizes finish(success=False), never dispatches delegate_subgoal.
	b = make_agent(
		'Finish only fallback', [disallowed, disallowed], JevSettings(jev_api_key='local-test', trace_path=tmp_path / 't2.jsonl')
	)
	assert b._jev is not None
	b._jev.finish_only = True
	out2 = await b._get_model_output_with_retry([UserMessage(content='Only finish now.')])
	assert [next(iter(act.model_dump(exclude_unset=True))) for act in out2.action] == ['finish']
	fin = out2.action[0].model_dump(exclude_unset=True)['finish']
	assert fin['success'] is False and 'finish_only' in fin['reason']


@pytest.mark.parametrize('invalid', [subgoal('Read the page', 'Page visible', review_note_placeholder='invalid'), '{"action":'])
@pytest.mark.parametrize('recover', [True, False])
async def test_planner_repairs_malformed_deepseek_output(httpserver, tmp_path, monkeypatch, invalid, recover):
	serve_page(httpserver, '/repair', '<main>Visible evidence</main>')
	second = finish() if recover else invalid
	responses = [
		SimpleNamespace(
			usage=None,
			choices=[
				SimpleNamespace(message=SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(arguments=raw))]))
			],
		)
		for raw in (invalid, second)
	]
	create = AsyncMock(side_effect=responses)
	monkeypatch.setattr(
		ChatDeepSeek, '_client', lambda self: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
	)
	agent = Agent(
		task='Read the page',
		llm=ChatDeepSeek(api_key='local-test'),
		jev=JevSettings(jev_api_key='local-test', answer_llm=create_mock_llm([json.dumps({'text': 'Reviewed'})])),
		browser_session=isolated_browser(),
		use_judge=False,
		enable_signal_handler=False,
		initial_actions=[{'navigate': {'url': httpserver.url_for('/repair')}}],
	)
	history = await agent.run(max_steps=2)
	assert create.await_count == 2
	request = create.await_args
	assert request is not None
	messages = json.dumps(request.kwargs['messages'])
	if 'review_note_placeholder' in invalid:
		assert 'action.0.delegate_subgoal: extra_forbidden' in messages
		assert 'review_note_placeholder' not in messages
	else:
		assert 'Invalid JSON' in messages
	assert history.is_done() and history.is_successful() is recover
	assert not any('delegate_subgoal' in action for action in history.model_actions())


@pytest.mark.parametrize(
	'error', [TimeoutError('request timed out'), ModelProviderError('authentication failed', status_code=401)]
)
async def test_planner_does_not_reprompt_for_transport_or_auth_errors(monkeypatch, error):
	agent = make_agent('Read the page', [], JevSettings(jev_api_key='local-test'))
	request = AsyncMock(side_effect=error)
	monkeypatch.setattr(agent.llm, 'ainvoke', request)

	history = await agent.run(max_steps=1)

	assert request.await_count == 1
	assert not history.is_done()
	expected = 'timed out' if isinstance(error, TimeoutError) else 'authentication failed'
	assert any(expected in item for item in history.errors() if item)


@pytest.mark.parametrize('flash,thinking', [(False, True), (False, False), (True, True)])
async def test_public_run_save_and_replay(httpserver: HTTPServer, tmp_path: Path, flash, thinking):
	site = serve_two_page_site(httpserver)
	fake = FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': 'Go to second page'},
			{'operation': 'CLICK', 'target': 'Save'},
			{'operation': 'STEP_DONE'},
		],
	)
	trace = tmp_path / 'trace.jsonl'
	answer = 'The browser shows Saved.'
	settings = JevSettings(
		jev_base_url=httpserver.url_for('/'),
		jev_api_key='local-test',
		trace_path=trace,
		answer_llm=create_mock_llm([json.dumps({'text': answer})]),
	)
	a = make_agent(
		f'Open {site.first} and save on the second page.',
		[subgoal('Save on the second page', 'Saved is visible', may_submit=True, requires_action=True), finish()],
		settings,
		flash_mode=flash,
		use_thinking=thinking,
	)
	visible = []

	async def capture_final(agent):
		if agent.history.is_done():
			visible.append((await read_visible_text(agent.browser_session))['text'])
			assert agent.history.final_result() == answer

	history = await a.run(max_steps=9, on_step_end=capture_final)
	assert not fake.errors and len(fake.requests) == 3
	assert len(site.save_requests) == 1 and len(visible) == 1 and 'Saved' in visible[0]
	assert history.final_result() == answer
	assert [h.metadata.decision_source for h in history.history if h.metadata and h.metadata.step_number > 0] == [
		'llm',
		'system1',
		'system1',
		'llm',
	]
	initial_output = history.history[0].model_output
	assert initial_output and initial_output.action[0].model_dump(exclude_none=True).get('navigate')
	events = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
	assert [e['status'] for e in events if e['event'] == 'action_result'] == ['executed_ok', 'executed_ok']
	assert events[-1]['event'] == 'usage_summary'
	if flash:
		history_file = tmp_path / 'history.json'
		history.save_to_file(history_file)
		assert len(AgentHistoryList.load_from_file(history_file, a.AgentOutput).history) == len(history.history)
		with pytest.raises(ValidationError):
			AgentHistoryList.load_from_file(history_file, a.PlannerAgentOutput)
		replay = make_agent(
			'Replay local save', [], settings.model_copy(update={'trace_path': tmp_path / 'replay.jsonl'}), flash_mode=True
		)
		await replay.load_and_rerun(history_file, summary_llm=create_mock_llm(), delay_between_actions=0, max_step_interval=0)
		assert len(site.save_requests) == 2


@pytest.mark.parametrize('entry_point', ['step', 'take_step'])
async def test_single_step_driver_has_final_answer(entry_point, httpserver, tmp_path):
	url = serve_page(httpserver, '/done', '<p>Verified on this page</p>')
	helper = create_mock_llm(['{"text":"Answer from the finishing page"}'])
	agent = make_agent(
		'Review the current page',
		[finish()],
		JevSettings(jev_api_key='test', answer_llm=helper, trace_path=tmp_path / 'trace.jsonl'),
	)
	assert agent._jev is not None
	try:
		await agent.browser_session.start()
		await agent.browser_session.navigate_to(url)
		await getattr(agent, entry_point)(AgentStepInfo(step_number=0, max_steps=4))
		assert agent.state.last_result and agent.state.last_result[-1].extracted_content == 'Answer from the finishing page'
		assert agent.history.final_result() == 'Answer from the finishing page'
		await agent._jev.finalize_if_done(agent)
		assert agent._jev.usage_by_role()['answer']['calls'] == 1
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await agent.close()


async def test_time_budget_preserves_planner_result_when_answer_helper_is_slow(httpserver, tmp_path):
	url = serve_page(httpserver, '/budget-done', '<p>No matches</p>')
	trace = tmp_path / 'budget.jsonl'
	reason = 'The page reports no matches for the requested filters.'
	agent = make_agent(
		'Apply the filters and report the matches or data insufficiency.',
		[planner_action('finish', success=False, reason=reason)],
		JevSettings(jev_api_key='test', time_budget_seconds=3, trace_path=trace),
	)
	assert agent._jev is not None

	async def slow_answer(_payload):
		await asyncio.sleep(4)
		return 'Answer delivered too late'

	agent._jev.helpers.answer = AsyncMock(side_effect=slow_answer)
	try:
		await agent.browser_session.start()
		await agent.browser_session.navigate_to(url)
		agent._jev.on_new_task()
		await agent.take_step(AgentStepInfo(step_number=0, max_steps=4))
		assert agent.history.final_result() == reason
		assert not agent.history.is_successful()
		agent._jev.helpers.answer.assert_awaited_once()
		events = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
		assert any(event['event'] == 'final_answer' and event['error'] == 'time_budget' for event in events)
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await agent.close()


@pytest.mark.parametrize('mode', ['record', 'off'])
async def test_record_and_off_keep_reachable_business_effect(httpserver: HTTPServer, tmp_path: Path, mode):
	site = serve_two_page_site(httpserver)
	fake = FakeJev(
		httpserver,
		[
			{'operation': 'STEP_DONE'},
			{'operation': 'CLICK', 'target': 'Go to second page', 'p': 0.65, 'confidence': 0.99},
			{'operation': 'CLICK', 'target': 'Save'},
			{'operation': 'STEP_DONE'},
		],
	)
	work = 'Save on the second page'
	condition = 'Saved is visible'
	trace = tmp_path / 'trace.jsonl'
	agent = make_agent(
		f'Open {site.first} and save.',
		[
			subgoal(work, condition, requires_action=True, may_submit=True),
			subgoal(work, condition, requires_action=True, may_submit=True, review_note='The Save button was never pressed.'),
			finish(),
		],
		JevSettings(
			jev_api_key='test',
			jev_base_url=httpserver.url_for('/'),
			checks=mode,
			trace_path=trace,
			answer_llm=create_mock_llm(['{"text":"Saved"}']),
		),
	)
	observation = []

	async def verify(at_step):
		if at_step.history.is_done():
			observation.append((await read_visible_text(at_step.browser_session))['text'])

	history = await agent.run(max_steps=10, on_step_end=verify)
	assert not fake.errors and len(fake.requests) == 4
	assert len(site.save_requests) == 1 and observation and 'Saved' in observation[0]
	assert history.final_result() == 'Saved'
	events = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
	checks = [e for e in events if e['event'] == 'check']
	if mode == 'record':
		assert {'confidence', 'completion'} <= {e['name'] for e in checks if e['outcome'] == 'would_block'}
	else:
		assert checks == []


async def test_off_uses_native_done_without_jev_trace(httpserver: HTTPServer, tmp_path: Path, jev_browser):
	url = serve_page(httpserver, '/native', '<p>Native hello</p>')
	path = tmp_path / 'disabled.jsonl'
	agent = make_agent(
		f'Open {url} and report the greeting',
		[planner_action('done', text='Native hello', success=True)],
		JevSettings(mode='off', trace_path=path),
		browser_session=jev_browser,
	)
	history = await agent.run(max_steps=3)
	assert history.is_successful() and history.final_result() == 'Native hello'
	assert all(h.metadata.decision_source == 'llm' for h in history.history if h.metadata)
	assert not path.exists()


@pytest.mark.parametrize(('mode', 'terminal'), [('isolated', 'finish'), ('collaborative', 'done')])
@pytest.mark.parametrize(
	('remaining', 'reserve', 'forced', 'terminal_only'),
	[
		(None, 25, False, False),
		(None, 25, True, True),
		(200, 25, True, True),
		(60.1, 25, False, False),
		(60, 25, False, True),
		(42, 25, False, True),
		(85.1, 85, False, False),
		(85, 85, False, True),
	],
)
def test_planner_budget_messages_and_actions(tmp_path, monkeypatch, mode, terminal, remaining, reserve, forced, terminal_only):
	settings = JevSettings(
		jev_api_key='local-test',
		mode=mode,
		time_budget_seconds=345 if remaining is not None else None,
		answer_reserve_seconds=reserve,
		trace_path=tmp_path / 'trace.jsonl',
	)
	agent = make_agent('Inspect the page', [], settings)
	executor = agent._jev
	assert executor is not None
	monkeypatch.setattr(executor, '_time_remaining', lambda: remaining)
	executor.finish_only = forced
	messages = executor._planner().context_messages
	actions = action_names(agent._planner_output_format())
	assert executor.finish_only is terminal_only
	assert any('<time_budget>' in str(m.content) for m in messages) == (terminal_only and remaining is not None)
	assert any(f'Only the {terminal} action is valid' in str(m.content) for m in messages) == terminal_only
	assert agent._planner_output_format() is agent.PlannerAgentOutput
	assert {'delegate_subgoal', terminal} <= actions
