"""Regression tests for PR-G3: aligned + Source smart-decoupling and core hardening."""

import json
from copy import deepcopy
from datetime import datetime as real_datetime
from typing import Any, Literal
from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import pytest
from pydantic import ValidationError

from browser_use.agent.jev import components, decision
from browser_use.agent.jev.context import PlannerContext
from browser_use.agent.jev.finish_evidence import FinishEvidence
from browser_use.agent.jev.research import Capture
from browser_use.agent.jev.snapshot import PageFrame, exact_reference, render_snapshot
from browser_use.agent.jev.trace import JevTrace
from browser_use.agent.jev.views import (
	ActionRecord,
	DelegateSubgoalParams,
	DelegateSubgoalParamsSmart,
	FormattedDelegateParams,
	FormattedDelegateParamsSmart,
	Handback,
	JevSettings,
	ResolvedBodyParams,
	RichSourceDelegateParams,
	RichSourceDelegateParamsSmart,
	SourceBlock,
	SourceDelegateParams,
	SourceDelegateParamsSmart,
	SourceProgressDelegateParams,
	SourceProgressDelegateParamsSmart,
	SubgoalRun,
	TextSpan,
)
from browser_use.agent.prompts import AgentMessagePrompt
from browser_use.agent.views import ActionResult, AgentStepInfo
from browser_use.browser.views import BrowserStateSummary, PageInfo, TabInfo
from browser_use.dom.views import SerializedDOMState
from browser_use.filesystem.file_system import FileSystem
from browser_use.llm.schema import SchemaOptimizer
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.jev_support import serve_page
from tests.ci.test_jev_agent_integration import make_agent, planner_action, subgoal
from tests.ci.test_jev_executor import _VisionJev
from tests.ci.test_jev_latency_phase1 import _sample_dom_state

URL = 'https://example.test/items'
DOC = ('tab-1234', 100.5, URL)


def _find_action_props(schema: dict[str, Any], action_name: str) -> dict[str, Any]:
	"""Extract a single action's parameter properties from an optimized AgentOutput JSON schema."""
	items = schema['properties']['action']['items']
	branches = items.get('anyOf', [items])
	for branch in branches:
		props = branch.get('properties', {})
		if action_name in props:
			action_schema = props[action_name]
			if 'properties' in action_schema:
				return action_schema['properties']
			for option in action_schema.get('anyOf', []):
				if isinstance(option, dict) and 'properties' in option:
					return option['properties']
	raise AssertionError(f'Action {action_name!r} not found in optimized schema')


def _make_browser_state(url: str = URL, title: str = 'Items') -> BrowserStateSummary:
	return BrowserStateSummary(
		url=url,
		title=title,
		tabs=[TabInfo(target_id='abcd1234', url=url, title=title)],
		page_info=PageInfo(
			viewport_width=1280,
			viewport_height=720,
			page_width=1280,
			page_height=1440,
			scroll_x=0,
			scroll_y=0,
			pixels_above=0,
			pixels_below=720,
			pixels_left=0,
			pixels_right=0,
		),
		dom_state=SerializedDOMState(_root=None, selector_map={}),
		is_pdf_viewer=False,
		recent_events=None,
		closed_popup_messages=[],
		screenshot=None,
	)


def _make_step_run(step: int, *, executed: bool = True) -> SubgoalRun:
	actions = (
		[
			ActionRecord(
				n=1,
				step=step - 1,
				run_id='sg1',
				operation='TYPE_TEXT',
				bu_action={},
				fingerprint_before='fp',
				url_before=URL,
				status='executed_ok',
			)
		]
		if executed
		else []
	)
	return SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective='Inspect page', completion='Observed', reason='Check state'),
		identity='inspect',
		max_actions=15,
		started_step=max(1, step - 1),
		start_url=URL,
		start_site='example.test',
		actions=actions,
		handback=Handback(step=step, reason='step_done', detail='done'),
	)


# ---------------------------------------------------------------------------
# 1. Reverse Smart inheritance, MRO, validators, and real outbound schema audit
# ---------------------------------------------------------------------------


def test_reverse_smart_inheritance_mro_and_validators():
	non_smart_classes: list[type[DelegateSubgoalParams]] = [
		FormattedDelegateParams,
		RichSourceDelegateParams,
		SourceDelegateParams,
		SourceProgressDelegateParams,
	]
	smart_pairs: list[tuple[type[DelegateSubgoalParams], type[DelegateSubgoalParamsSmart]]] = [
		(FormattedDelegateParams, FormattedDelegateParamsSmart),
		(RichSourceDelegateParams, RichSourceDelegateParamsSmart),
		(SourceDelegateParams, SourceDelegateParamsSmart),
		(SourceProgressDelegateParams, SourceProgressDelegateParamsSmart),
	]

	for cls in non_smart_classes:
		assert issubclass(cls, DelegateSubgoalParams)
		assert not issubclass(cls, DelegateSubgoalParamsSmart)
		assert 'screenshot_required' not in cls.model_fields
		assert 'screenshot_reason' not in cls.model_fields
		with pytest.raises(ValidationError):
			cls.model_validate(
				{
					'objective': 'Read page',
					'completion': 'Read',
					'reason': 'Verify',
					'screenshot_required': True,
				}
			)

	for base_cls, smart_cls in smart_pairs:
		assert issubclass(smart_cls, base_cls)
		assert issubclass(smart_cls, DelegateSubgoalParamsSmart)
		assert 'screenshot_required' in smart_cls.model_fields
		assert 'screenshot_reason' in smart_cls.model_fields
		# _recover_missing_reason uses screenshot_reason fallback on Smart classes and objective on non-Smart classes
		recovered_non_smart = base_cls.model_validate({'objective': 'Open report', 'completion': 'Opened', 'reason': '   '})
		assert recovered_non_smart.reason == 'Open report'
		recovered_smart = smart_cls.model_validate(
			{
				'objective': 'Open report',
				'completion': 'Opened',
				'reason': '',
				'screenshot_required': True,
				'screenshot_reason': 'Need visual verification of chart',
			}
		)
		assert recovered_smart.reason == 'Need visual verification of chart'
		assert recovered_smart.screenshot_required is True
		# _validate_select_occurrence preserved on both
		with pytest.raises(ValidationError, match='select_occurrence'):
			base_cls.model_validate({'objective': 'A', 'completion': 'B', 'reason': 'C', 'select_occurrence': 0})
		with pytest.raises(ValidationError, match='select_occurrence'):
			smart_cls.model_validate({'objective': 'A', 'completion': 'B', 'reason': 'C', 'select_occurrence': -2})

	# RichSourceDelegateParamsSmart keeps RichSourceDelegateParams's custom inputs description
	assert (
		'Omit when using source_body' in RichSourceDelegateParamsSmart.model_json_schema()['properties']['inputs']['description']
	)

	# ResolvedBodyParams inherits from FormattedDelegateParamsSmart
	assert issubclass(ResolvedBodyParams, FormattedDelegateParamsSmart)
	assert issubclass(ResolvedBodyParams, FormattedDelegateParams)
	assert issubclass(ResolvedBodyParams, DelegateSubgoalParamsSmart)

	# SourceProgress validators preserved on both non-Smart and Smart variants
	for progress_cls in (SourceProgressDelegateParams, SourceProgressDelegateParamsSmart):
		null_progress = progress_cls.model_validate(
			{
				'objective': 'Collect items',
				'completion': 'Done',
				'reason': 'Verify',
				'remaining_requirements': None,
				'evidence_ids': None,
			}
		)
		assert null_progress.remaining_requirements == []
		assert null_progress.evidence_ids == []
		with pytest.raises(ValidationError) as exc_info:
			progress_cls.model_validate(
				{
					'objective': 'Collect items',
					'completion': 'Done',
					'reason': 'Verify',
					'remaining_requirements': ['a' * 120, 'b' * 120, 'c' * 120, 'd'],
				}
			)
		assert exc_info.value.errors(include_input=False)[0]['type'] == 'requirements_total_length'


@pytest.mark.parametrize('policy', ['always', 'off', 'smart'])
@pytest.mark.parametrize(
	('pilot', 'feedback', 'skills', 'expected_fields', 'forbidden_fields'),
	[
		('D', '0', '0', set(), {'save_current', 'read_across_scroll', 'formatted_body', 'source_body', 'skill_refs'}),
		('Source', '0', '0', {'save_current', 'read_across_scroll'}, {'remaining_requirements', 'formatted_body', 'source_body'}),
		(
			'Source',
			'1',
			'0',
			{'save_current', 'read_across_scroll', 'remaining_requirements', 'evidence_ids'},
			{'formatted_body', 'source_body'},
		),
		('Rich', '0', '0', {'formatted_body'}, {'source_body', 'save_current', 'read_across_scroll'}),
		('RichSource', '0', '0', {'source_body'}, {'formatted_body', 'save_current', 'read_across_scroll'}),
		(
			'Source',
			'0',
			'1',
			{'save_current', 'read_across_scroll', 'skill_refs'},
			{'formatted_body', 'source_body'},
		),
		(
			'Source',
			'1',
			'1',
			{'save_current', 'read_across_scroll', 'remaining_requirements', 'evidence_ids', 'skill_refs'},
			{'formatted_body', 'source_body'},
		),
	],
)
async def test_outbound_schema_audit_via_schema_optimizer(
	tmp_path,
	monkeypatch,
	policy: Literal['always', 'off', 'smart'],
	pilot: str,
	feedback: str,
	skills: str,
	expected_fields: set[str],
	forbidden_fields: set[str],
):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	monkeypatch.setenv('JEV_EXECUTION_FEEDBACK', feedback)
	monkeypatch.setenv('JEV_SKILLS', skills)
	agent = make_agent(
		'Audit outbound schema',
		[],
		JevSettings(
			context_mode='aligned',
			screenshot_policy=policy,
			jev_api_key='local-test',
			trace_path=tmp_path / 'trace.jsonl',
		),
	)
	assert agent._jev is not None
	try:
		optimized = SchemaOptimizer.create_optimized_json_schema(agent._planner_output_format())
		serialized = json.dumps(optimized, ensure_ascii=False)
		delegate_props = _find_action_props(optimized, 'delegate_subgoal')

		if policy in ('always', 'off'):
			assert 'screenshot_required' not in serialized
			assert 'screenshot_reason' not in serialized
			assert 'screenshot_required' not in delegate_props
			assert 'screenshot_reason' not in delegate_props
		else:
			assert 'screenshot_required' in delegate_props
			assert 'screenshot_reason' in delegate_props

		for field in expected_fields:
			assert field in delegate_props, f'Missing expected field {field!r} for pilot={pilot} policy={policy}'
		for field in forbidden_fields:
			assert field not in delegate_props, f'Unexpected field {field!r} for pilot={pilot} policy={policy}'

		if pilot == 'Source':
			finish_props = _find_action_props(optimized, 'finish')
			assert 'save_current' in finish_props
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await agent._jev.aclose()


# ---------------------------------------------------------------------------
# 2. Real runtime checks in always/off: run_config, Source, resolve_source_body, stagnation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
	(
		'context_mode',
		'pilot',
		'policy',
		'planner_max_tokens',
		'expected_save_current',
		'expected_formatted_input',
		'expected_experiment',
	),
	[
		('aligned', 'Source', 'always', 2048, True, False, 'Source'),
		('aligned', 'Source', 'off', 4096, True, False, 'Source'),
		('aligned', 'Rich', 'always', None, False, True, 'Rich'),
		('aligned', 'RichSource', 'off', 1024, False, True, 'RichSource'),
		('legacy', 'Source', 'always', 2048, False, False, None),
	],
)
async def test_run_config_audit_fields_across_modes_and_policies(
	tmp_path,
	monkeypatch,
	context_mode: Literal['legacy', 'aligned'],
	pilot: str,
	policy: Literal['always', 'off', 'smart'],
	planner_max_tokens: int | None,
	expected_save_current: bool,
	expected_formatted_input: bool,
	expected_experiment: str | None,
):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	monkeypatch.delenv('JEV_EXECUTION_FEEDBACK', raising=False)
	monkeypatch.delenv('JEV_SKILLS', raising=False)
	trace_path = tmp_path / 'trace.jsonl'
	agent = make_agent(
		'Audit run_config',
		[],
		JevSettings(
			context_mode=context_mode,
			screenshot_policy=policy,
			planner_max_tokens=planner_max_tokens,
			jev_api_key='local-test',
			trace_path=trace_path,
		),
	)
	assert agent._jev is not None
	try:
		assert agent._jev.save_current is expected_save_current
		assert agent._jev.formatted_input is expected_formatted_input
		events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
		run_config = next(e for e in events if e['event'] == 'run_config')
		assert run_config['save_current'] is expected_save_current
		assert run_config['formatted_input'] is expected_formatted_input
		assert run_config['planner_context_experiment'] == expected_experiment
		assert run_config['planner_max_tokens'] == planner_max_tokens
		assert run_config['screenshot_policy'] == policy
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await agent._jev.aclose()


def test_resolve_source_body_supports_non_smart_and_smart_params():
	task = 'Write "Quarterly summary" with bold Quarterly.'
	blocks = [SourceBlock(quote='Quarterly summary', marks=[TextSpan(text='Quarterly', bold=True)])]

	non_smart = RichSourceDelegateParams(
		objective='Fill body',
		completion='Body written',
		reason='Compose report',
		source_body=blocks,
	)
	resolved_non_smart = decision.resolve_source_body(non_smart, task)
	assert isinstance(resolved_non_smart, ResolvedBodyParams)
	assert resolved_non_smart.source_text == 'Quarterly summary'
	assert resolved_non_smart.formatted_body is not None
	assert resolved_non_smart.screenshot_required is None
	assert resolved_non_smart.screenshot_reason is None

	smart = RichSourceDelegateParamsSmart(
		objective='Fill body',
		completion='Body written',
		reason='Compose report',
		source_body=blocks,
		screenshot_required=True,
		screenshot_reason='Verify editor toolbar alignment',
	)
	resolved_smart = decision.resolve_source_body(smart, task)
	assert isinstance(resolved_smart, ResolvedBodyParams)
	assert resolved_smart.source_text == 'Quarterly summary'
	assert resolved_smart.screenshot_required is True
	assert resolved_smart.screenshot_reason == 'Verify editor toolbar alignment'


@pytest.mark.parametrize('policy', ['always', 'off', 'smart'])
async def test_stagnation_prompt_gates_screenshot_hint_to_smart_only(tmp_path, policy: Literal['always', 'off', 'smart']):
	agent = make_agent(
		'Check stagnation prompt',
		[],
		JevSettings(
			context_mode='aligned',
			screenshot_policy=policy,
			jev_api_key='local-test',
			trace_path=tmp_path / 'trace.jsonl',
		),
	)
	assert agent._jev is not None
	try:
		agent._jev._no_progress_runs = 3
		route = agent._jev._planner(None)
		stagnation = next(
			msg.text
			for msg in route.context_messages
			if isinstance(msg.content, str) and '<stagnation_decision_point>' in msg.content
		)
		if policy == 'smart':
			assert 'Choose a different route or URL, set screenshot_required=true if layout is ambiguous, or finish' in stagnation
		else:
			assert 'screenshot_required' not in stagnation
			assert 'Choose a different route or URL, or finish with the available evidence' in stagnation
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await agent._jev.aclose()


@pytest.mark.parametrize('policy', ['always', 'off'])
async def test_source_runtime_save_current_and_read_across_scroll_without_smart(
	httpserver, tmp_path, monkeypatch, policy: Literal['always', 'off']
):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.delenv('JEV_EXECUTION_FEEDBACK', raising=False)
	monkeypatch.delenv('JEV_SKILLS', raising=False)

	intro_url = serve_page(httpserver, '/intro', '<h1>Intro evidence</h1><p>Initial note</p>')
	article_url = serve_page(
		httpserver,
		'/article',
		'<div style="height:110vh">Earlier scroll section</div><p>Later scroll section</p><div style="height:75vh"></div>',
	)
	fake = _VisionJev(httpserver, [{'operation': 'SCROLL_DOWN', 'target': 'whole page'}, {'operation': 'STEP_DONE'}])
	trace_path = tmp_path / f'trace-{policy}.jsonl'
	agent = make_agent(
		f'Visit {intro_url}, save it, then read both sections of the scrollable article.',
		[
			subgoal(
				'Read the scrollable article',
				'Both sections are visible',
				start_url=article_url,
				save_current=True,
				read_across_scroll=True,
			),
			planner_action('finish', success=True, reason='Saved intro and both scroll views', unverified_requirements=[]),
		],
		JevSettings(
			context_mode='aligned',
			screenshot_policy=policy,
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local-test',
			trace_path=trace_path,
			time_budget_seconds=345,
			answer_llm=create_mock_llm(['{"text":"Collected all three views"}']),
		),
	)
	assert agent._jev is not None
	answer = AsyncMock(wraps=agent._jev.helpers.answer)
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)

	history = await agent.run(max_steps=6)
	assert not fake.errors and history.is_successful()
	assert agent._jev.save_current is True
	assert len(agent._jev.captures.records) == 3

	intro_cap, scroll_first, scroll_last = agent._jev.captures.records
	assert intro_cap.url == intro_url and 'Intro evidence' in intro_cap.text and intro_cap.scroll_start is None
	assert scroll_first.url == article_url and 'Earlier scroll section' in scroll_first.text
	assert scroll_first.scroll_start is not None
	assert scroll_last.url == article_url and 'Later scroll section' in scroll_last.text
	assert scroll_last.scroll_start is not None

	assert answer.await_args is not None
	collected_pages = answer.await_args.args[0]['collected_pages']
	assert len(collected_pages) == 3
	assert any('Intro evidence' in page['text'] for page in collected_pages)
	assert any('Earlier scroll section' in page['text'] for page in collected_pages)
	assert any('Later scroll section' in page['text'] for page in collected_pages)

	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
	run_config = next(e for e in events if e['event'] == 'run_config')
	assert run_config['save_current'] is True
	assert run_config['screenshot_policy'] == policy
	assert run_config['planner_context_experiment'] == 'Source'
	capture_sources = [e['source'] for e in events if e['event'] == 'capture']
	assert capture_sources.count('planner_viewport') == 1
	assert capture_sources.count('scroll_viewport') == 2


# ---------------------------------------------------------------------------
# 3. AgentMessagePrompt: legacy byte-equality, calendar_first, aligned 6-turn freeze
# ---------------------------------------------------------------------------


def test_agent_message_prompt_legacy_calendar_first_false_byte_identical(tmp_path, monkeypatch):
	import browser_use.agent.prompts as prompts_mod

	class _FixedDateTime:
		@classmethod
		def now(cls) -> real_datetime:
			return real_datetime(2026, 12, 25, 10, 0, 0)

	monkeypatch.setattr(prompts_mod, 'datetime', _FixedDateTime)
	bs = _make_browser_state()
	fs = FileSystem(base_dir=str(tmp_path), create_default_files=False)

	expected_calendar = (
		'Today:2026-12-25\n'
		'Calendar: today 2026-12-25 Fri; +1d 2026-12-26 Sat; +2d 2026-12-27 Sun; '
		'+3d 2026-12-28 Mon; +4d 2026-12-29 Tue; +5d 2026-12-30 Wed; +6d 2026-12-31 Thu; +7d 2027-01-01 Fri'
	)

	with_step = AgentMessagePrompt(
		browser_state_summary=bs,
		file_system=fs,
		agent_history_description='<step>done</step>',
		task='Book train ticket',
		step_info=AgentStepInfo(step_number=3, max_steps=50),
		calendar_first=False,
	)
	content = with_step.get_user_message(use_vision=False).content
	assert isinstance(content, str)
	expected_prefix = (
		'<user_request>\nBook train ticket\n</user_request>\n\n'
		'<agent_history>\n<step>done</step>\n</agent_history>\n\n'
		'<agent_state>\n' + with_step._get_agent_state_description().strip('\n') + '\n</agent_state>\n'
		'<browser_state>\n' + with_step._get_browser_state_description().strip('\n') + '\n</browser_state>\n'
	)
	assert content == f'{expected_prefix}<step_info>Step4 maximum:50\n{expected_calendar}</step_info>\n'

	without_step = AgentMessagePrompt(
		browser_state_summary=bs,
		file_system=fs,
		agent_history_description='<step>done</step>',
		task='Book train ticket',
		step_info=None,
		calendar_first=False,
	)
	content_no_step = without_step.get_user_message(use_vision=False).content
	assert isinstance(content_no_step, str)
	assert content_no_step == f'{expected_prefix}<step_info>{expected_calendar}</step_info>\n'


def test_agent_message_prompt_legacy_calendar_first_true_with_and_without_step_info(tmp_path, monkeypatch):
	import browser_use.agent.prompts as prompts_mod

	class _FixedDateTime:
		@classmethod
		def now(cls) -> real_datetime:
			return real_datetime(2026, 12, 25, 10, 0, 0)

	monkeypatch.setattr(prompts_mod, 'datetime', _FixedDateTime)
	bs = _make_browser_state()
	fs = FileSystem(base_dir=str(tmp_path), create_default_files=False)

	with_step = AgentMessagePrompt(
		browser_state_summary=bs,
		file_system=fs,
		agent_history_description='<step>done</step>',
		task='Check schedule',
		step_info=AgentStepInfo(step_number=2, max_steps=20),
		calendar_first=True,
	).get_user_message(use_vision=False)
	assert isinstance(with_step.content, str)
	assert with_step.content.startswith('<user_request>\nCheck schedule\n</user_request>\n\nToday:2026-12-25\nCalendar: ')
	assert with_step.content.index('Calendar:') < with_step.content.index('<agent_history>')
	assert with_step.content.endswith('<step_info>Step3 maximum:20</step_info>\n')
	assert with_step.content.count('Calendar:') == 1

	without_step = AgentMessagePrompt(
		browser_state_summary=bs,
		file_system=fs,
		agent_history_description='<step>done</step>',
		task='Check schedule',
		step_info=None,
		calendar_first=True,
	).get_user_message(use_vision=False)
	assert isinstance(without_step.content, str)
	assert without_step.content.startswith('<user_request>\nCheck schedule\n</user_request>\n\nToday:2026-12-25\nCalendar: ')
	assert '<step_info>' not in without_step.content
	assert '</step_info>' not in without_step.content


def test_aligned_six_turn_calendar_freeze_and_monotonic_prefix(tmp_path, monkeypatch):
	import browser_use.agent.prompts as prompts_mod

	current_now = [real_datetime(2026, 12, 25, 23, 58, 0)]

	class _ClockDateTime:
		@classmethod
		def now(cls) -> real_datetime:
			return current_now[0]

	monkeypatch.setattr(prompts_mod, 'datetime', _ClockDateTime)

	context = PlannerContext()
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent')
	fs = FileSystem(base_dir=str(tmp_path), create_default_files=False)

	previous_prefix = ''
	for turn in range(1, 7):
		if turn >= 4:
			# Cross midnight mid-task; Turn-1 calendar must remain frozen for KV cache preservation.
			current_now[0] = real_datetime(2026, 12, 26, 0, turn, 0)
		url = f'https://example.test/page-{turn}'
		bs = _make_browser_state(url=url, title=f'Page {turn}')
		prompt = AgentMessagePrompt(
			browser_state_summary=bs,
			file_system=fs,
			agent_history_description='',
			task='Collect next-week ticket prices',
			step_info=AgentStepInfo(step_number=turn - 1, max_steps=20),
		)

		def _render_state(request: str, agent_state: str, browser_state: str, *, _turn: int = turn, _url: str = url) -> str:
			frame = PageFrame(browser_state, f'Viewport text turn {_turn}', ('tab-1234', float(_turn), _url))
			return context.render(
				request,
				agent_state,
				frame,
				run=None,
				handback=f'Handback {_turn}' if _turn > 1 else None,
				captures=[],
				trace=trace,
				step=_turn,
			)

		msg = prompt.get_user_message(use_vision=False, render_state=_render_state)
		assert isinstance(msg.content, str)
		prefix, marker, tail = msg.content.partition('<step_info>')
		assert marker == '<step_info>'
		assert tail == f'Step{turn} maximum:20</step_info>\n'
		assert 'Today:' not in tail and 'Calendar:' not in tail

		assert prefix.count('Today:2026-12-25') == 1
		assert 'Today:2026-12-26' not in prefix
		assert prefix.count('Calendar:') == 1
		assert prefix.index('Today:2026-12-25') < prefix.index('Read observations in order.')

		if previous_prefix:
			assert prefix.startswith(previous_prefix), f'Prefix diverged on turn {turn}'
		previous_prefix = prefix
		context.commit(None, [ActionResult(extracted_content=f'step {turn} done')])


# ---------------------------------------------------------------------------
# 4. context.py: text_source mode guards + regulatory link filter
# ---------------------------------------------------------------------------


def test_context_text_source_modes_and_compact_branch1(tmp_path, monkeypatch):
	trace_path = tmp_path / 'trace.jsonl'
	trace = JevTrace(trace_path, 'agent')
	indexed_dom = (
		'Current tab: 1234\nAvailable tabs:\nTab 1234: https://example.test/items - Items\n'
		'<page_info>0.0 pages above, 2.0 pages below</page_info>\nInteractive elements:\n'
		+ '\n'.join(f'[{i}]<button aria-label=Row {i} />' for i in range(60))
	)
	viewport_1 = 'Visible compact viewport line 1'

	# (a) compact frame: branch-2 text_source on step 1, branch-1 text_source on step 2, and exact_reference from compact
	monkeypatch.setenv('JEV_COST_PILOT', 'exact')
	ctx_compact = PlannerContext()
	cap_step1_live = Capture(
		id='p1',
		agent_id='agent',
		run_id='sg1',
		step=1,
		url=URL,
		title='Items',
		observed_at='now',
		text=viewport_1,
		links=[],
		summary_status='skipped',
	)
	frame_1 = PageFrame(indexed_dom, viewport_1, DOC)
	turn_1 = ctx_compact.render(
		'task\n', 'state\n', frame_1, run=None, handback=None, captures=[cap_step1_live], trace=trace, step=1
	)
	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
	assert events[-1]['mode'] == 'compact'
	assert '"text_source":"viewport of observation step 1"' in turn_1
	assert '"text":"Visible compact viewport line 1"' not in turn_1
	ctx_compact.commit(None, [])

	# Turn 2: same frame with empty actions -> exact_reference works because Turn 1 compact populated full_step=1!
	# Meanwhile, a new capture at step 2 with summary_status='ready' on a reference snapshot must NOT emit text_source for step 2.
	cap_step2_on_ref = Capture(
		id='p2',
		agent_id='agent',
		run_id='sg2',
		step=2,
		url=URL,
		title='Items',
		observed_at='now',
		text=viewport_1,
		links=[],
		summary='Ready summary',
		summary_status='ok',
	)
	turn_2_ref = ctx_compact.render(
		'task\n',
		'state\n',
		frame_1,
		run=_make_step_run(2, executed=False),
		handback='hb2',
		captures=[cap_step1_live, cap_step2_on_ref],
		trace=trace,
		step=2,
	)
	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
	assert events[-1]['mode'] == 'reference'
	appended_2 = turn_2_ref[len(turn_1) :]
	assert '"text_source":"viewport of observation step 2"' not in appended_2
	assert '"text":"Visible compact viewport line 1"' in appended_2

	# Branch-1 after Turn 1 compact: navigate to a different URL on Turn 2 while saving Turn 1's viewport (summary_status='skipped')
	ctx_branch1 = PlannerContext()
	turn_b1 = ctx_branch1.render('task\n', 'state\n', frame_1, run=None, handback=None, captures=[], trace=trace, step=1)
	ctx_branch1.commit(None, [])
	other_doc = ('tab-1234', 200.5, 'https://example.test/next')
	cap_saved_from_compact = Capture(
		id='p1',
		agent_id='agent',
		run_id=None,
		step=1,
		url=URL,
		title='Items',
		observed_at='now',
		text=viewport_1,
		links=[],
		summary_status='skipped',
	)
	turn_b2 = ctx_branch1.render(
		'task\n',
		'state\n',
		PageFrame('Next page DOM', 'Next page viewport', other_doc),
		run=None,
		handback='navigated',
		captures=[cap_saved_from_compact],
		trace=trace,
		step=2,
	)
	assert '"text_source":"viewport of observation step 1"' in turn_b2[len(turn_b1) :]

	# (b) full frame emits text_source; delta frame falls back to full data['text']
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	ctx_delta = PlannerContext()
	# Ambiguous [0]literal forces mode='full' on step 1
	full_dom = indexed_dom + '\n[0]literal'
	frame_full = PageFrame(full_dom, 'Viewport A', DOC)
	cap_full = Capture(
		id='p1',
		agent_id='agent',
		run_id='sg1',
		step=1,
		url=URL,
		title='Items',
		observed_at='now',
		text='Viewport A',
		links=[],
		summary_status='skipped',
	)
	turn_full = ctx_delta.render(
		'task\n', 'state\n', frame_full, run=None, handback=None, captures=[cap_full], trace=trace, step=1
	)
	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
	assert events[-1]['mode'] == 'full'
	assert '"text_source":"viewport of observation step 1"' in turn_full
	ctx_delta.commit(None, [])

	delta_dom = full_dom.replace('Row 30', 'Row 30 Updated')
	frame_delta = PageFrame(delta_dom, 'Viewport B', DOC)
	cap_delta = Capture(
		id='p2',
		agent_id='agent',
		run_id='sg1',
		step=2,
		url=URL,
		title='Items',
		observed_at='now',
		text='Viewport B',
		links=[],
		summary_status='skipped',
	)
	turn_delta = ctx_delta.render(
		'task\n',
		'state\n',
		frame_delta,
		run=_make_step_run(2, executed=True),
		handback='updated row',
		captures=[cap_full, cap_delta],
		trace=trace,
		step=2,
	)
	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
	assert events[-1]['mode'] == 'delta'
	appended_delta = turn_delta[len(turn_full) :]
	assert '"text_source":"viewport of observation step 2"' not in appended_delta
	assert '"text":"Viewport B"' in appended_delta


def test_context_regulatory_link_filter_before_limit_and_non_mutating(tmp_path):
	links: list[dict[str, str]] = [
		{'text': 'ICP 1', 'url': 'https://beian.miit.gov.cn/'},
		{'text': 'Keep 1', 'url': 'https://notbeian.gov.cn/policy'},
		{'text': 'ICP 2', 'url': 'https://www.beian.gov.cn/portal/registerSystemInfo?recordcode=11010502030143'},
		{'text': 'ICP 3', 'url': 'https://beian.mps.gov.cn/#/query/webSearch'},
		{'text': 'Keep 2', 'url': 'https://example.test/article?ref=beian.miit.gov.cn'},
		{'text': 'ICP 4', 'url': 'http://BEIAN.MIIT.GOV.CN./home'},
		{'text': 'ICP 5', 'url': 'https://sub.beian.mps.gov.cn/check'},
		*[{'text': f'Item {i}', 'url': f'https://example.test/item/{i}'} for i in range(3, 12)],
	]
	record = Capture(
		id='p1',
		agent_id='agent',
		run_id='sg1',
		step=1,
		url=URL,
		title='Portal',
		observed_at='now',
		text='Portal body',
		links=links,
		link_titles={'p1.2': 'Keep 1'},
	)
	original_links = deepcopy(record.links)
	original_titles = deepcopy(record.link_titles)

	output = PlannerContext().render(
		'task\n',
		'state\n',
		PageFrame('DOM', 'Other viewport', DOC),
		run=None,
		handback=None,
		captures=[record],
		trace=JevTrace(tmp_path / 'trace.jsonl', 'agent'),
		step=2,
	)
	capture_line = next(line for line in output.splitlines() if line.startswith('{"id":"p1"'))
	payload = json.loads(capture_line)
	urls = [item['url'] for item in payload['links']]

	# Regulatory hosts filtered BEFORE [:10], so all 10 non-regulatory links survive in original order.
	assert len(urls) == 10
	assert urls == [
		'https://notbeian.gov.cn/policy',
		'https://example.test/article?ref=beian.miit.gov.cn',
		*[f'https://example.test/item/{i}' for i in range(3, 11)],
	]
	assert all(
		(urlsplit(u).hostname or '')
		not in {'beian.miit.gov.cn', 'beian.gov.cn', 'www.beian.gov.cn', 'beian.mps.gov.cn', 'sub.beian.mps.gov.cn'}
		for u in urls
	)
	assert payload['link_refs'] == {'p1.2': 'Keep 1'}
	# Never mutate the underlying Capture record.
	assert record.links == original_links
	assert record.link_titles == original_titles


# ---------------------------------------------------------------------------
# 5. Compact DOM contract test: PR #27 component views + synthetic purify/compact_rows
# ---------------------------------------------------------------------------


def test_compact_dom_contract_component_views_and_purified_rows(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'exact')

	# Part A: PR #27 component view rendered from real SerializedDOMState
	dom = _sample_dom_state()
	component_tree = components.planner_dom(dom, None, False, components.planner_hints({2: {'group': 'Contact'}}))
	assert '[2]' not in component_tree and 'group="Contact"' in component_tree
	component_browser = (
		'<browser_state>\nCurrent tab: 1234\nAvailable tabs:\nTab 1234: https://example.test/items - Items\n'
		f'<page_info>0.0 pages above, 1.0 pages below</page_info>\nInteractive elements:\n{component_tree}\n</browser_state>\n'
	)
	# Part B: Synthetic purified + compact_rows DOM simulating future purify_planner_dom / compact_rows output
	purified_rows = '\n'.join(f'row {i}: button "Card {i}" href=/card/{i}' for i in range(45))
	purified_browser = (
		'<browser_state>\nCurrent tab: 1234\nAvailable tabs:\nTab 1234: https://example.test/items - Items\n'
		f'<page_info>0.0 pages above, 1.0 pages below</page_info>\nInteractive elements:\n{purified_rows}\n</browser_state>\n'
	)

	frame_comp = PageFrame(component_browser, 'Contact form\nEnter email', DOC)
	frame_pure = PageFrame(purified_browser, 'Card 0\nCard 1\nCard 2', DOC)
	frame_pure_edited = PageFrame(
		purified_browser.replace('row 22: button "Card 22"', 'row 22: button "Card 22 Selected"'),
		'Card 0\nCard 1\nCard 2',
		DOC,
	)

	# render_snapshot + exact_reference contract
	snap_comp = render_snapshot(frame_comp, None)
	assert snap_comp.mode == 'full' and 'group="Contact"' in snap_comp.text and frame_comp.viewport in snap_comp.text
	ref_comp = exact_reference(frame_comp, frame_comp, 1)
	assert ref_comp is not None and ref_comp.mode == 'reference' and 'step 1' in ref_comp.text

	snap_pure = render_snapshot(frame_pure, None)
	assert snap_pure.mode == 'full' and 'row 44: button "Card 44"' in snap_pure.text
	snap_delta = render_snapshot(frame_pure_edited, frame_pure)
	assert snap_delta.mode == 'delta' and 'Card 22 Selected' in snap_delta.text
	ref_pure = exact_reference(frame_pure, frame_pure, 2)
	assert ref_pure is not None and ref_pure.mode == 'reference'

	# FinishEvidence.saved_current contract on component & purified PageFrames
	evidence = FinishEvidence()
	sample_links = [{'text': 'Card 0', 'url': 'https://example.test/card/0'}]
	evidence.prepare(1, frame_comp, frame_comp.viewport, sample_links)
	evidence.commit()
	saved_record = Capture(
		id='p1',
		agent_id='agent',
		run_id='sg1',
		step=1,
		url=URL,
		title='Items',
		observed_at='now',
		text=frame_comp.viewport,
		links=sample_links,
		summary_status='skipped',
	)
	evidence.prepare(2, frame_comp, frame_comp.viewport, sample_links)
	assert evidence.saved_current([saved_record], 2, save_requested=False) == 'p1'
	evidence.retained = (2, 'p2')
	assert evidence.saved_current([saved_record], 2, save_requested=True) == 'p2'

	# Multi-turn PlannerContext prefix monotonicity across component view -> purified -> delta -> exact_reference
	ctx = PlannerContext()
	trace = JevTrace(tmp_path / 'contract.jsonl', 'agent')
	t1 = ctx.render('task\n', 'state\n', frame_comp, run=None, handback=None, captures=[saved_record], trace=trace, step=1)
	assert '"text_source":"viewport of observation step 1"' in t1
	ctx.commit(None, [ActionResult(extracted_content='t1')])

	t2 = ctx.render(
		'task\n',
		'state\n',
		frame_pure,
		run=_make_step_run(2, executed=True),
		handback='loaded list',
		captures=[saved_record],
		trace=trace,
		step=2,
		force_full=True,
	)
	assert t2.startswith(t1)
	ctx.commit(None, [ActionResult(extracted_content='t2')])

	cap_delta = Capture(
		id='p2',
		agent_id='agent',
		run_id='sg1',
		step=3,
		url=URL,
		title='Items',
		observed_at='now',
		text=frame_pure_edited.viewport,
		links=[],
		summary_status='skipped',
	)
	t3 = ctx.render(
		'task\n',
		'state\n',
		frame_pure_edited,
		run=_make_step_run(3, executed=True),
		handback='selected card 22',
		captures=[saved_record, cap_delta],
		trace=trace,
		step=3,
	)
	assert t3.startswith(t2)
	# Step 3 is delta -> cap_delta must emit text (not dangling text_source for step 3)
	assert '"text_source":"viewport of observation step 3"' not in t3[len(t2) :]
	assert '"text":"Card 0\\nCard 1\\nCard 2"' in t3[len(t2) :]
	ctx.commit(None, [ActionResult(extracted_content='t3')])

	t4 = ctx.render(
		'task\n',
		'state\n',
		frame_pure,
		run=_make_step_run(4, executed=False),
		handback='rechecked',
		captures=[saved_record, cap_delta],
		trace=trace,
		step=4,
		force_full=True,
	)
	assert t4.startswith(t3)
	ctx.commit(None, [ActionResult(extracted_content='t4')])

	t5 = ctx.render(
		'task\n',
		'state\n',
		frame_pure,
		run=_make_step_run(5, executed=False),
		handback='unchanged',
		captures=[saved_record, cap_delta],
		trace=trace,
		step=5,
	)
	assert t5.startswith(t4)
	assert 'identical to full observation step 4' in t5[len(t4) :]
