"""Tests for Jev Phase 1 latency and token optimizations."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from browser_use.agent.jev import state as jev_state
from browser_use.agent.jev.views import JevSettings
from browser_use.agent.service import Agent
from browser_use.agent.views import ActionResult, AgentHistory, StepMetadata
from browser_use.benchmark.models import runtime_settings
from browser_use.browser.views import BrowserStateHistory, BrowserStateSummary, TabInfo
from browser_use.dom.views import (
	DEFAULT_INCLUDE_ATTRIBUTES,
	DOMRect,
	EnhancedDOMTreeNode,
	NodeType,
	SerializedDOMState,
	SimplifiedNode,
)
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.llm.messages import UserMessage
from browser_use.llm.schema import SchemaOptimizer
from tests.ci.conftest import create_mock_llm


def _make_node(
	*,
	node_id: int,
	tag_name: str,
	attributes: dict[str, str] | None = None,
	node_type: NodeType = NodeType.ELEMENT_NODE,
	node_value: str = '',
	children: list[EnhancedDOMTreeNode] | None = None,
) -> EnhancedDOMTreeNode:
	return EnhancedDOMTreeNode(
		node_id=node_id,
		backend_node_id=node_id * 10,
		node_type=node_type,
		node_name=tag_name.upper() if node_type == NodeType.ELEMENT_NODE else '#text',
		node_value=node_value,
		attributes=attributes or {},
		is_scrollable=False,
		is_visible=True,
		absolute_position=DOMRect(x=0, y=0, width=100, height=40),
		target_id='tab-1',
		frame_id='frame-1',
		session_id='sess-1',
		content_document=None,
		shadow_root_type=None,
		shadow_roots=None,
		parent_node=None,
		children_nodes=children,
		ax_node=None,
		snapshot_node=None,
	)


def _sample_dom_state() -> SerializedDOMState:
	img_node = _make_node(
		node_id=2,
		tag_name='img',
		attributes={
			'alt': 'Product Hero',
			'src': 'https://cdn.example.com/assets/very-long-hash-banner-image.jpg?w=800',
		},
	)
	link_node = _make_node(
		node_id=1,
		tag_name='a',
		attributes={'id': 'nav-card-123', 'href': '/item/1', 'aria-label': 'Open product'},
		children=[img_node],
	)
	input_node = _make_node(
		node_id=3,
		tag_name='input',
		attributes={'id': 'email-field', 'type': 'email', 'placeholder': 'Enter email'},
	)
	body_node = _make_node(node_id=4, tag_name='body', children=[link_node, input_node])

	img_s = SimplifiedNode(original_node=img_node, children=[], should_display=True, is_interactive=False)
	link_s = SimplifiedNode(
		original_node=link_node,
		children=[img_s],
		should_display=True,
		is_interactive=True,
		selector_index=1,
	)
	input_s = SimplifiedNode(
		original_node=input_node,
		children=[],
		should_display=True,
		is_interactive=True,
		selector_index=2,
	)
	root_s = SimplifiedNode(original_node=body_node, children=[link_s, input_s], should_display=True, is_interactive=False)
	return SerializedDOMState(_root=root_s, selector_map={1: link_node, 2: input_node})


def _make_summary(
	*,
	url: str = 'https://example.com/form',
	title: str = 'Form',
	text: str = 'Form page visible text',
	target_id: str = 'target-1',
	screenshot: str | None = None,
	state_error: str | None = None,
	dom_state: SerializedDOMState | None = None,
) -> BrowserStateSummary:
	summary = BrowserStateSummary(
		dom_state=dom_state if dom_state is not None else _sample_dom_state(),
		url=url,
		title=title,
		tabs=[],
		screenshot=screenshot,
		state_error=state_error,
	)
	summary.jev_viewport = {
		'url': url,
		'title': title,
		'text': text,
		'links': [],
		'regions': [],
		'scroll': (0, 0),
		'target_id': target_id,
		'document': 100.0,
	}
	summary.jev_screenshot_deferred = screenshot is None
	return summary


def test_latency_optimized_updates_preset():
	default_iso = JevSettings()
	assert default_iso.mode == 'isolated'
	assert default_iso.reuse_state_after_delegate is True
	assert default_iso.prune_planner_dom_attributes is True
	assert default_iso.dedup_planner_viewport is False
	assert default_iso.compact_planner_output is True
	assert default_iso.planner_max_tokens == 2048
	assert default_iso.trim_answer_dom is False
	assert default_iso.record_latency_metrics is True

	iso = JevSettings(**JevSettings.latency_optimized_updates())
	assert iso.mode == 'isolated'
	assert iso.reuse_state_after_delegate is True
	assert iso.prune_planner_dom_attributes is True
	assert iso.dedup_planner_viewport is False
	assert iso.compact_planner_output is True
	assert iso.planner_max_tokens == 2048
	assert iso.trim_answer_dom is False
	assert iso.record_latency_metrics is True

	off_iso = JevSettings(**JevSettings.latency_off_updates())
	assert off_iso.reuse_state_after_delegate is False
	assert off_iso.prune_planner_dom_attributes is False
	assert off_iso.dedup_planner_viewport is False
	assert off_iso.compact_planner_output is False
	assert off_iso.planner_max_tokens is None
	assert off_iso.trim_answer_dom is False
	assert off_iso.record_latency_metrics is False


def test_compact_planner_output_schema_and_validation(tmp_path: Path):
	settings = JevSettings(
		mode='isolated',
		jev_api_key='test-key',
		compact_planner_output=True,
		trace_path=tmp_path / 'trace.jsonl',
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Collect the current page', llm=create_mock_llm([]), jev=settings)

	# Outbound JSON schema after SchemaOptimizer (DeepSeek / OpenAI wire path)
	schema = SchemaOptimizer.create_optimized_json_schema(agent.PlannerAgentOutput)
	props = schema['properties']
	assert set(schema['required']) == {'thinking', 'memory', 'action'}
	assert 'thinking' in props and 'memory' in props and 'action' in props
	assert 'evaluation_previous_goal' not in props
	assert 'next_goal' not in props
	assert schema.get('additionalProperties') is False

	action_items = props['action']['items']
	variants = action_items.get('anyOf') or [action_items]
	action_names = {name for variant in variants for name in variant.get('properties', {})}
	assert 'delegate_subgoal' in action_names
	assert 'finish' in action_names
	assert 'scroll_region' not in action_names

	# System1's AgentOutput schema stays untouched
	base_schema = agent.AgentOutput.model_json_schema()
	assert 'evaluation_previous_goal' in base_schema['properties']
	assert 'next_goal' in base_schema['properties']

	# Roundtrip validation succeeds without evaluation_previous_goal / next_goal
	parsed = agent.PlannerAgentOutput.model_validate(
		{
			'thinking': 'Delegate form interaction to System1.',
			'memory': 'On target page.',
			'action': [
				{
					'delegate_subgoal': {
						'objective': 'Submit search query',
						'completion': 'Results visible',
						'reason': 'Multi-step form',
					}
				}
			],
		}
	)
	assert parsed.current_state.thinking == 'Delegate form interaction to System1.'
	assert parsed.current_state.evaluation_previous_goal == ''
	assert parsed.current_state.next_goal == ''

	# System prompt includes neutral compact output extension without capping or nudging thinking length
	sys_text = agent._message_manager.system_prompt.text
	assert '<compact_output>' in sys_text
	assert '1-2 concise sentences' not in sys_text
	assert 'Use "thinking" freely' not in sys_text


def test_planner_max_tokens_caps_deepseek_without_mutating_caller(tmp_path: Path):
	caller_llm = ChatDeepSeek(model='deepseek-flash', api_key='test-key', max_tokens=None)
	settings = JevSettings(
		mode='collaborative',
		jev_api_key='test-key',
		planner_max_tokens=2048,
		trace_path=tmp_path / 'trace.jsonl',
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Test cap', llm=caller_llm, jev=settings)
	assert isinstance(agent.llm, ChatDeepSeek)
	assert agent.llm.max_tokens == 2048
	assert caller_llm.max_tokens is None

	# Explicit max_tokens on caller LLM is preserved
	explicit_llm = ChatDeepSeek(model='deepseek-flash', api_key='test-key', max_tokens=4096)
	agent2 = Agent(task='Test explicit', llm=explicit_llm, jev=settings)
	assert isinstance(agent2.llm, ChatDeepSeek)
	assert agent2.llm.max_tokens == 4096


def test_prune_planner_dom_attributes_preserves_index_and_strips_image_src_and_id(tmp_path: Path):
	dom_state = _sample_dom_state()
	default_text = dom_state.llm_representation(include_attributes=DEFAULT_INCLUDE_ATTRIBUTES)
	assert '[1]' in default_text
	assert '[2]' in default_text
	assert 'id=nav-card-123' in default_text
	assert 'id=email-field' in default_text
	assert 'image_src=very-long-hash-banner-image.jpg' in default_text
	assert 'image_alt=Product Hero' in default_text

	settings = JevSettings(
		mode='collaborative',
		jev_api_key='test-key',
		prune_planner_dom_attributes=True,
		trace_path=tmp_path / 'trace.jsonl',
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Prune test', llm=create_mock_llm([]), jev=settings)
	assert 'id' not in agent._message_manager.include_attributes
	assert agent._message_manager.include_image_src is False

	pruned_text = dom_state.llm_representation(
		include_attributes=agent._message_manager.include_attributes,
		include_image_src=agent._message_manager.include_image_src,
	)
	assert '[1]' in pruned_text
	assert '[2]' in pruned_text
	assert 'image_alt=Product Hero' in pruned_text
	assert 'placeholder=Enter email' in pruned_text
	assert 'id=nav-card-123' not in pruned_text
	assert 'id=email-field' not in pruned_text
	assert 'image_src=' not in pruned_text


async def test_reuse_state_after_delegate_hit_drift_and_deferred_screenshot(tmp_path: Path):
	trace_path = tmp_path / 'trace.jsonl'
	settings = JevSettings(
		mode='isolated',
		jev_api_key='test-key',
		screenshot_policy='smart',
		reuse_state_after_delegate=True,
		record_latency_metrics=True,
		trace_path=trace_path,
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Submit form', llm=create_mock_llm([]), jev=settings)
	assert agent._jev is not None
	executor = agent._jev
	mock_browser = MagicMock()
	mock_browser.agent_focus_target_id = 'target-1'
	mock_browser.get_current_page_url = AsyncMock(return_value='https://example.com/form')
	mock_browser.update_cached_selector_map = MagicMock()
	agent.browser_session = mock_browser

	# 1. Planner step captures state -> delegates without start_url/start_tab
	summary = _make_summary(screenshot=None)
	executor._routed_observation = summary
	executor._source = 'llm'
	params_model = agent.PlannerAgentOutput.model_validate(
		{
			'thinking': 'Delegate form fill.',
			'memory': 'On form.',
			'evaluation_previous_goal': 'Loaded.',
			'next_goal': 'Fill form.',
			'action': [
				{
					'delegate_subgoal': {
						'objective': 'Fill email field',
						'completion': 'Email filled',
						'reason': 'Use System1',
					}
				}
			],
		}
	)
	agent.state.last_model_output = params_model
	delegate_params = params_model.action[0].model_dump(exclude_unset=True)['delegate_subgoal']
	from browser_use.agent.jev.views import DelegateSubgoalParamsSmart

	res = await executor.delegate(DelegateSubgoalParamsSmart.model_validate(delegate_params), mock_browser)
	assert not res.error
	await executor.on_executed(agent, [res])
	assert executor._reusable_delegate_state is summary

	# Case A: aligned live viewport -> reuses cached summary without calling capture_aligned_state
	aligned_live = dict(summary.jev_viewport or {})
	with (
		patch.object(executor, '_read_viewport_text', new=AsyncMock(return_value=aligned_live)),
		patch.object(jev_state, 'capture_aligned_state', new=AsyncMock()) as full_capture,
	):
		got = await executor.capture_browser_state(include_recent_events=False)
		assert got is summary
		full_capture.assert_not_awaited()

	# Case B: viewport drifted -> falls back cleanly to capture_aligned_state
	executor._reusable_delegate_state = summary
	drifted_live = {**(summary.jev_viewport or {}), 'text': 'Completely different popup modal text'}
	fresh_summary = _make_summary(text='Completely different popup modal text')
	with (
		patch.object(executor, '_read_viewport_text', new=AsyncMock(return_value=drifted_live)),
		patch.object(jev_state, 'capture_aligned_state', new=AsyncMock(return_value=fresh_summary)) as full_capture,
	):
		got = await executor.capture_browser_state(include_recent_events=False)
		assert got is fresh_summary
		full_capture.assert_awaited_once()

	# Case C: screenshot requested on cached text-only state -> uses capture_deferred_screenshot only
	executor._reusable_delegate_state = summary
	with (
		patch.object(executor, '_read_viewport_text', new=AsyncMock(return_value=aligned_live)),
		patch.object(jev_state, 'capture_deferred_screenshot', new=AsyncMock(return_value='ZmFrZS1wbmc=')) as shot_mock,
		patch.object(jev_state, 'capture_aligned_state', new=AsyncMock()) as full_capture,
	):
		got = await executor.capture_browser_state(include_recent_events=False, include_screenshot=True)
		assert got.screenshot == 'ZmFrZS1wbmc='
		assert got.jev_screenshot_deferred is False
		shot_mock.assert_awaited_once()
		full_capture.assert_not_awaited()

	# Case D: delegate with start_url does NOT arm state reuse
	mock_nav = AsyncMock(return_value=ActionResult(extracted_content='Navigated'))
	with patch.object(agent.tools.registry, 'execute_action', new=mock_nav):
		nav_res = await executor.delegate(
			DelegateSubgoalParamsSmart(
				objective='Open other page',
				completion='Other page loaded',
				reason='Need another page',
				start_url='https://example.com/other',
			),
			mock_browser,
		)
	assert not nav_res.error
	await executor.on_executed(agent, [nav_res])
	assert executor._reusable_delegate_state is None

	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines() if line.strip()]
	reused_events = [e for e in events if e['event'] == 'state_reused']
	assert len(reused_events) == 3
	assert reused_events[0]['hit'] is True
	assert reused_events[1]['hit'] is False and reused_events[1]['reason'] == 'viewport_drift'
	assert reused_events[2]['hit'] is True and reused_events[2]['deferred_screenshot'] is True


def test_dedup_planner_viewport_skips_when_dom_present_and_keeps_on_error(tmp_path: Path):
	settings = JevSettings(
		mode='collaborative',
		jev_api_key='test-key',
		dedup_planner_viewport=True,
		trace_path=tmp_path / 'trace.jsonl',
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Dedup test', llm=create_mock_llm([]), jev=settings)
	assert agent._jev is not None
	executor = agent._jev

	# Valid DOM -> omits redundant viewport message
	executor._routed_observation = _make_summary(state_error=None)
	routed = executor._planner(('https://example.com/form', 'Form page visible text'))
	assert not any('Current viewport from the same page observation' in m.text for m in routed.context_messages)

	# state_error present -> keeps viewport fallback
	executor._routed_observation = _make_summary(state_error='Snapshot failed')
	routed_err = executor._planner(('https://example.com/form', 'Form page visible text'))
	assert any('Current viewport from the same page observation' in m.text for m in routed_err.context_messages)


@pytest.mark.parametrize('context_mode', ['legacy', 'aligned'])
async def test_trim_answer_dom_omits_duplicate_dom_when_evidence_present(tmp_path: Path, context_mode, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	settings = JevSettings(
		context_mode=context_mode,
		mode='isolated',
		jev_api_key='test-key',
		trim_answer_dom=True,
		trace_path=tmp_path / 'trace.jsonl',
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Summarize page', llm=create_mock_llm([]), jev=settings)
	assert agent._jev is not None
	executor = agent._jev
	mock_browser = MagicMock()
	mock_browser.agent_focus_target_id = 'target-1'
	agent.browser_session = mock_browser

	summary = _make_summary(url='https://example.com/form', text='Visible summary text')
	executor._routed_observation = summary
	executor._routed_target = (1, 'target-1')

	if context_mode == 'aligned':
		executor.captures.add(None, 1, {'url': summary.url, 'title': 'Form', 'text': 'Visible summary text'})
	finish_output = agent.PlannerAgentOutput.model_validate(
		{
			'thinking': 'Done.',
			'memory': 'All done.',
			'evaluation_previous_goal': 'Ok.',
			'next_goal': 'Finish.',
			'action': [{'finish': {'success': True, 'reason': 'Verified visible text.', 'unverified_requirements': []}}],
		}
	)
	finish_result = ActionResult(is_done=True, success=True, extracted_content='Verified visible text.')
	agent.history.history.append(
		AgentHistory(
			model_output=finish_output,
			result=[finish_result],
			state=BrowserStateHistory(
				url='https://example.com/form',
				title='Form',
				tabs=[],
				interacted_element=[None],
				screenshot_path=None,
			),
			metadata=StepMetadata(step_start_time=0.0, step_end_time=1.0, step_number=1),
		)
	)
	agent.state.last_result = [finish_result]

	captured_payloads: list[dict[str, Any]] = []

	async def fake_answer(payload: dict[str, Any]) -> str:
		captured_payloads.append(payload)
		return 'Final concise answer.'

	with (
		patch.object(
			executor,
			'_read_viewport_text',
			new=AsyncMock(return_value={'url': 'https://example.com/form', 'title': 'Form', 'text': 'Visible summary text'}),
		),
		patch.object(executor.helpers, 'answer', new=fake_answer),
	):
		await executor.finalize_if_done(agent)

	assert len(captured_payloads) == 1
	assert 'final_browser_observation' not in captured_payloads[0]
	assert captured_payloads[0]['last_page']['text'] == 'Visible summary text'
	# Local DOM provenance for evaluators must still be recorded even when answer payload omits it.
	assert executor.final_browser_observation is not None
	assert executor.final_browser_observation.url == 'https://example.com/form'
	assert executor.final_browser_observation.target_id == 'target-1'
	assert executor.final_browser_observation.source_document == 100.0
	assert 'Open product' in executor.final_browser_observation.dom_text


async def test_collaborative_done_records_final_browser_observation_without_answer_llm(tmp_path: Path):
	settings = JevSettings(
		mode='collaborative',
		jev_api_key='test-key',
		compact_planner_output=True,
		trace_path=tmp_path / 'trace.jsonl',
	)
	agent = Agent(task='Read rendered DOM and finish directly', llm=create_mock_llm([]), jev=settings)
	assert agent._jev is not None
	executor = agent._jev
	mock_browser = MagicMock()
	mock_browser.agent_focus_target_id = 'target-1'
	agent.browser_session = mock_browser

	summary = _make_summary(url='https://example.com/list', text='Top item only')
	executor._routed_observation = summary
	executor._routed_target = (2, 'target-1')

	done_output = agent.PlannerAgentOutput.model_validate(
		{
			'thinking': 'All items visible in rendered DOM.',
			'memory': 'Read items.',
			'action': [{'done': {'text': 'Item 1, Item 2, Item 3', 'success': True}}],
		}
	)
	done_result = ActionResult(is_done=True, success=True, extracted_content='Item 1, Item 2, Item 3')
	agent.history.history.append(
		AgentHistory(
			model_output=done_output,
			result=[done_result],
			state=BrowserStateHistory(
				url='https://example.com/list',
				title='List',
				tabs=[],
				interacted_element=[None],
				screenshot_path=None,
			),
			metadata=StepMetadata(step_start_time=0.0, step_end_time=1.0, step_number=2),
		)
	)
	agent.state.last_result = [done_result]

	answer_mock = AsyncMock(return_value='Should not run')
	with patch.object(executor.helpers, 'answer', new=answer_mock):
		await executor.finalize_if_done(agent)

	answer_mock.assert_not_awaited()
	assert executor.finalized_step == 2
	assert executor.final_browser_observation is not None
	assert executor.final_browser_observation.url == 'https://example.com/list'
	assert executor.final_browser_observation.step == 2
	assert executor.final_browser_observation.target_id == 'target-1'
	assert executor.final_browser_observation.source_document == 100.0
	assert 'Open product' in executor.final_browser_observation.dom_text


async def test_planner_max_tokens_preserves_monkeypatches_and_does_not_mutate_caller(tmp_path: Path):
	caller_llm = ChatDeepSeek(model='deepseek-flash', api_key='test-key', max_tokens=None)
	seen_max_tokens: list[int | None] = []

	async def fake_create(**kwargs: Any) -> Any:
		seen_max_tokens.append(kwargs.get('max_tokens'))
		return SimpleNamespace(
			choices=[SimpleNamespace(message=SimpleNamespace(content='ok', tool_calls=None), finish_reason='stop')],
			usage=SimpleNamespace(
				prompt_tokens=100,
				completion_tokens=20,
				total_tokens=120,
				model_extra={},
				prompt_tokens_details=None,
			),
		)

	fake_client = lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
	object.__setattr__(caller_llm, '_client', fake_client)

	settings = JevSettings(
		mode='isolated',
		jev_api_key='test-key',
		planner_max_tokens=2048,
		trace_path=tmp_path / 'trace.jsonl',
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Cap without mutating caller', llm=caller_llm, jev=settings, calculate_cost=True)

	# Caller LLM must not be mutated by token_cost_service.register_llm
	assert 'ainvoke' not in caller_llm.__dict__
	assert str(id(caller_llm)) not in agent.token_cost_service.registered_llms
	assert str(id(agent.llm)) in agent.token_cost_service.registered_llms
	# Non-field monkeypatch (_client) survives cloning and tracks usage on the cloned llm
	await agent.llm.ainvoke([UserMessage(content='hello')])
	assert seen_max_tokens == [2048]
	assert caller_llm.max_tokens is None
	summary = await agent.token_cost_service.get_usage_summary()
	assert summary.total_tokens == 120

	# Wrapped ainvoke on caller LLM still enforces planner_max_tokens and restores caller afterward
	wrapped_llm = ChatDeepSeek(model='deepseek-flash', api_key='test-key', max_tokens=None)
	object.__setattr__(wrapped_llm, '_client', fake_client)
	original_ainvoke = wrapped_llm.ainvoke
	wrapper_calls = 0

	async def traced(messages: Any, output_format: Any = None, **kwargs: Any) -> Any:
		nonlocal wrapper_calls
		wrapper_calls += 1
		return await original_ainvoke(messages, output_format=output_format, **kwargs)

	object.__setattr__(wrapped_llm, 'ainvoke', traced)
	seen_max_tokens.clear()
	agent2 = Agent(task='Cap wrapped ainvoke', llm=wrapped_llm, jev=settings)
	await agent2.llm.ainvoke([UserMessage(content='hello wrapped')])
	assert wrapper_calls == 1
	assert seen_max_tokens == [2048]
	assert wrapped_llm.max_tokens is None


def test_dedup_planner_viewport_keeps_fallback_on_empty_rendered_dom_and_changed_page(tmp_path: Path):
	settings = JevSettings(
		mode='collaborative',
		jev_api_key='test-key',
		dedup_planner_viewport=True,
		trace_path=tmp_path / 'trace.jsonl',
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Dedup edge cases', llm=create_mock_llm([]), jev=settings)
	assert agent._jev is not None
	executor = agent._jev

	# Non-None _root that serializes to empty string -> must keep viewport fallback
	canvas_node = _make_node(node_id=10, tag_name='canvas')
	body_node = _make_node(node_id=11, tag_name='body', children=[canvas_node])
	empty_root = SimplifiedNode(
		original_node=body_node,
		children=[SimplifiedNode(original_node=canvas_node, children=[], should_display=True, is_interactive=False)],
		should_display=True,
		is_interactive=False,
	)
	empty_dom = SerializedDOMState(_root=empty_root, selector_map={})
	assert empty_dom.llm_representation() == ''
	executor._routed_observation = _make_summary(dom_state=empty_dom)
	routed_empty = executor._planner(('https://example.com/form', 'Canvas visible text'))
	assert any('Current viewport from the same page observation' in m.text for m in routed_empty.context_messages)

	# Page changed after routing (e.g. confidence recheck observation_changed) -> must keep new viewport
	executor._routed_observation = _make_summary(url='https://example.com/a', text='Old page text')
	routed_changed = executor._planner(('https://example.com/b', 'New page text after change'))
	assert any(
		'https://example.com/b' in m.text and 'New page text after change' in m.text for m in routed_changed.context_messages
	)


async def test_reuse_state_falls_back_on_deferred_screenshot_error_and_tabs_changed(tmp_path: Path):
	trace_path = tmp_path / 'trace.jsonl'
	settings = JevSettings(
		mode='isolated',
		jev_api_key='test-key',
		screenshot_policy='smart',
		reuse_state_after_delegate=True,
		record_latency_metrics=True,
		trace_path=trace_path,
		capture_dir=tmp_path / 'captures',
	)
	agent = Agent(task='Fallback safety', llm=create_mock_llm([]), jev=settings)
	assert agent._jev is not None
	executor = agent._jev
	tab1 = TabInfo(target_id='target-1', url='https://example.com/form', title='Form')
	tab2 = TabInfo(target_id='target-2', url='https://example.com/report', title='Report')

	mock_browser = MagicMock()
	mock_browser.agent_focus_target_id = 'target-1'
	mock_browser.get_current_page_url = AsyncMock(return_value='https://example.com/form')
	mock_browser.update_cached_selector_map = MagicMock()
	mock_browser.get_tabs = AsyncMock(return_value=[tab1])
	agent.browser_session = mock_browser

	summary = _make_summary(screenshot=None)
	summary.tabs = [tab1]
	aligned_live = dict(summary.jev_viewport or {})
	fresh_summary = _make_summary(text='Fresh summary')
	fresh_summary.tabs = [tab1, tab2]

	# 1. Deferred screenshot raises TimeoutError -> falls back cleanly to capture_aligned_state
	executor._reusable_delegate_state = summary
	with (
		patch.object(executor, '_read_viewport_text', new=AsyncMock(return_value=aligned_live)),
		patch.object(jev_state, 'capture_deferred_screenshot', new=AsyncMock(side_effect=TimeoutError('shot timeout'))),
		patch.object(jev_state, 'capture_aligned_state', new=AsyncMock(return_value=fresh_summary)) as full_capture,
	):
		got = await executor.capture_browser_state(include_recent_events=False, include_screenshot=True)
		assert got is fresh_summary
		full_capture.assert_awaited_once()

	# 2. Background tab opened while focus target unchanged -> falls back to capture_aligned_state
	mock_browser.get_tabs = AsyncMock(return_value=[tab1, tab2])
	executor._reusable_delegate_state = summary
	with (
		patch.object(executor, '_read_viewport_text', new=AsyncMock(return_value=aligned_live)),
		patch.object(jev_state, 'capture_aligned_state', new=AsyncMock(return_value=fresh_summary)) as full_capture,
	):
		got2 = await executor.capture_browser_state(include_recent_events=False, include_screenshot=False)
		assert got2 is fresh_summary
		full_capture.assert_awaited_once()

	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines() if line.strip()]
	reasons = [e.get('reason') for e in events if e['event'] == 'state_reused' and e['hit'] is False]
	assert reasons == ['deferred_screenshot_error', 'tabs_changed']


def test_compact_planner_output_prompt_matches_schema_when_thinking_disabled(tmp_path: Path):
	settings = JevSettings(
		mode='isolated',
		jev_api_key='test-key',
		compact_planner_output=True,
		trace_path=tmp_path / 'trace.jsonl',
	)
	agent_no_think = Agent(task='No thinking', llm=create_mock_llm([]), jev=settings, use_thinking=False)
	assert '<compact_output>' not in agent_no_think._message_manager.system_prompt.text
	schema_no_think = agent_no_think.PlannerAgentOutput.model_json_schema()
	assert 'thinking' not in schema_no_think['properties']
	assert 'evaluation_previous_goal' in schema_no_think['properties']

	agent_flash = Agent(task='Flash mode', llm=create_mock_llm([]), jev=settings, flash_mode=True)
	assert '<compact_output>' not in agent_flash._message_manager.system_prompt.text


def test_prune_planner_dom_attributes_strips_id_even_when_only_id_requested(tmp_path: Path):
	settings = JevSettings(
		mode='collaborative',
		jev_api_key='test-key',
		prune_planner_dom_attributes=True,
		trace_path=tmp_path / 'trace.jsonl',
	)
	agent = Agent(task='Only id configured', llm=create_mock_llm([]), jev=settings, include_attributes=['id'])
	assert agent._message_manager.include_attributes == []
	rendered = _sample_dom_state().llm_representation(
		include_attributes=agent._message_manager.include_attributes,
		include_image_src=agent._message_manager.include_image_src,
	)
	assert '[1]' in rendered
	assert 'id=' not in rendered
	assert 'placeholder=' not in rendered


def test_benchmark_latency_bundle_does_not_alter_direct_mode_max_tokens(monkeypatch: Any):
	monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-key')
	monkeypatch.setenv('REPORT_TEXT_MODEL_API_KEY', 'eval-key')
	monkeypatch.setenv('TYPESAFE_API_KEY', 'jev-key')
	monkeypatch.setenv('BROWSER_USE_BENCHMARK_JEV_LATENCY_BUNDLE', 'phase1')
	monkeypatch.delenv('PLANNER_MAX_TOKENS', raising=False)

	direct_settings = runtime_settings(mode='direct', model_profile='final_report')
	assert direct_settings.jev is None
	assert direct_settings.execution.max_tokens == 4096

	iso_settings = runtime_settings(mode='isolated', model_profile='final_report')
	assert iso_settings.jev is not None
	assert iso_settings.execution.max_tokens == 2048
