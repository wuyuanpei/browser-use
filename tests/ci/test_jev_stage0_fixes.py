"""Regression tests for Stage 0 correctness fixes across Jev, Skills, DeepSeek, and Agent retries."""

import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import BadRequestError

from browser_use.agent.jev.rich_text import ResolvedEditor, execute_rich_text_edit, sanitize_rich_html
from browser_use.agent.jev.skill_catalog import SkillSession, create_builtin_skill_store, parse_skill_picks
from browser_use.agent.jev.skill_runtime import Load, Opening
from browser_use.agent.jev.snapshot import PageFrame, planner_outline, render_snapshot
from browser_use.agent.jev.views import JevSettings
from browser_use.dom.views import SerializedDOMState, SimplifiedNode
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.llm.exceptions import ModelOutputFormatError, ModelProviderError
from browser_use.llm.messages import SystemMessage, UserMessage
from browser_use.llm.views import ChatInvokeCompletion
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_dom_perception import _make_node
from tests.ci.test_jev_research import observation

DOC = ('target-1', 1000.0, 'https://example.test/page')


def _dummy_editor() -> ResolvedEditor:
	node = _make_node('div', node_id=7, attrs={'contenteditable': 'true'})
	return ResolvedEditor(node=node, label='Body', is_iframe=False)


async def test_rich_text_verification_fails_closed_on_detached_or_empty_payload(monkeypatch):
	editor = _dummy_editor()
	summary = SimpleNamespace(dom_state=SerializedDOMState(None, {}), url='https://example.test/compose', title='Compose')
	monkeypatch.setattr(
		'browser_use.agent.jev.rich_text._resolve_rich_text_editor_async',
		AsyncMock(return_value=(editor, None)),
	)
	monkeypatch.setattr('browser_use.agent.jev.rich_text._cdp_focus_node', AsyncMock())
	monkeypatch.setattr('browser_use.agent.jev.state.read_rich_text_format', AsyncMock(return_value=None))

	for bad_verify in (
		json.dumps({'ok': False, 'error': 'Rich-text host is detached.'}),
		'{}',
		None,
	):
		calls = AsyncMock(
			side_effect=[
				json.dumps({'ok': True, 'engine': 'ce', 'writePath': 'tier1_insertHTML', 'beforeNormText': '', 'htmlChanged': True}),
				bad_verify,
			]
		)
		monkeypatch.setattr('browser_use.agent.jev.rich_text._call_on_node', calls)
		res = await execute_rich_text_edit(
			cast(Any, SimpleNamespace()),
			cast(Any, summary),
			None,
			mode='replace',
			html_content='<p>Hello world</p>',
		)
		assert res.ok is False
		assert res.text_verified is False
		assert res.style_verified is False
		assert res.error


async def test_rich_text_local_edit_refuses_when_editor_lacks_focus(monkeypatch):
	editor = _dummy_editor()
	summary = SimpleNamespace(dom_state=SerializedDOMState(None, {}), url='https://example.test/compose', title='Compose')
	monkeypatch.setattr(
		'browser_use.agent.jev.rich_text._resolve_rich_text_editor_async',
		AsyncMock(return_value=(editor, None)),
	)
	monkeypatch.setattr('browser_use.agent.jev.rich_text._cdp_focus_node', AsyncMock())
	backspace = AsyncMock()
	insert = AsyncMock()
	monkeypatch.setattr('browser_use.agent.jev.rich_text._cdp_press_backspace', backspace)
	monkeypatch.setattr('browser_use.agent.jev.rich_text._cdp_insert_text', insert)
	prep = json.dumps({'ok': True, 'engine': 'ce', 'hasFocus': False, 'matchCount': 1, 'beforeNormText': 'hello'})
	monkeypatch.setattr('browser_use.agent.jev.rich_text._call_on_node', AsyncMock(return_value=prep))

	res = await execute_rich_text_edit(
		cast(Any, SimpleNamespace()),
		cast(Any, summary),
		None,
		mode='delete_text',
		target_text='hello',
	)
	assert res.ok is False
	assert 'focus' in (res.error or '').lower()
	backspace.assert_not_awaited()
	insert.assert_not_awaited()

	# Also refuse if selection shifted or was lost after waitFrames
	prep_shifted = json.dumps(
		{'ok': True, 'engine': 'ce', 'hasFocus': True, 'selectionValid': False, 'matchCount': 2, 'beforeNormText': 'hello hello'}
	)
	monkeypatch.setattr('browser_use.agent.jev.rich_text._call_on_node', AsyncMock(return_value=prep_shifted))
	res_shifted = await execute_rich_text_edit(
		cast(Any, SimpleNamespace()),
		cast(Any, summary),
		None,
		mode='delete_text',
		target_text='hello',
	)
	assert res_shifted.ok is False
	assert 'selection' in (res_shifted.error or '').lower()
	backspace.assert_not_awaited()


def test_rich_text_sanitizer_respects_css_bold_and_italic_resets():
	sanitized = sanitize_rich_html(
		'<p><strong style="font-weight:400">PlainStrong</strong> '
		'<em style="font-style:normal">PlainEm</em> '
		'<strong>RealBold</strong></p>'
	)
	assert not any(r.bold and 'PlainStrong' in r.text for r in sanitized.runs)
	assert not any(r.italic and 'PlainEm' in r.text for r in sanitized.runs)
	assert any(r.bold and 'RealBold' in r.text for r in sanitized.runs)


async def test_format_retry_preserves_long_url_restoration_and_finish_only_hint(tmp_path):
	long_url = 'https://example.test/search?q=' + ('a' * 90)
	agent = make_agent(
		'Finish with the full URL',
		[],
		JevSettings(jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'),
	)
	assert agent._jev is not None
	seen_messages: list[list] = []

	async def fake_ainvoke(messages, **_kwargs):
		seen_messages.append(messages)
		user_text = str(messages[1].content)
		short_url = next(tok for tok in user_text.split() if tok.startswith('https://example.test/search?'))
		if len(seen_messages) == 1:
			raise ModelOutputFormatError('action: missing', model='mock-llm')
		output = agent._planner_output_format().model_validate(
			{'action': [{'finish': {'success': True, 'reason': f'Result URL: {short_url}'}}]}
		)
		return ChatInvokeCompletion(completion=output, usage=None)

	agent.llm.ainvoke = fake_ainvoke  # type: ignore[method-assign]
	agent._jev.finish_only = True
	input_messages = [SystemMessage(content='sys'), UserMessage(content=f'Visit {long_url} now')]

	result = await agent._get_model_output_with_retry(input_messages)
	assert len(seen_messages) == 2
	# Original input_messages must not be mutated in place
	assert long_url in str(input_messages[1].content)
	# Retry feedback in finish_only mode must not suggest delegate_subgoal
	retry_feedback = str(seen_messages[1][-1].content)
	assert 'finish' in retry_feedback and 'delegate_subgoal' not in retry_feedback
	# Restored finish action must contain the original unshortened URL
	dumped = result.action[0].model_dump(exclude_none=True)
	assert dumped['finish']['reason'] == f'Result URL: {long_url}'
	await agent._jev.aclose()


async def test_cross_task_aligned_capture_scope_resets_dedup_without_save_current(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_FINISH_ANSWER', '1')
	agent = make_agent(
		'Collect page A',
		[],
		JevSettings(
			context_mode='aligned',
			screenshot_policy='always',
			jev_api_key='test',
			trace_path=tmp_path / 'trace.jsonl',
			capture_dir=tmp_path / 'captures',
		),
	)
	ex = agent._jev
	assert ex is not None and not ex.save_current and ex._finish_answer
	page = {'url': 'https://example.test/doc', 'title': 'Doc', 'text': 'Important paragraph on doc', 'links': []}
	ex.captures.add('sg1', 1, page, summarize=False)
	assert ex.captures.is_saved(page['url'], page['text']) is True

	ex.on_new_task()
	assert ex.captures.is_saved(page['url'], page['text']) is False
	obs = observation(page['url'], page['text']).model_copy(update={'step': 2})
	assert ex.captures.available(obs) is True
	state_block = ex.captures.planner_state(
		'isolated',
		'jev',
		None,
		(page['url'], page['text']),
		first_capture=ex._capture_start(),
	)
	assert 'Saved pages: 0 total;' in state_block
	assert 'Current page saved: no. COLLECT available: yes.' in state_block
	research = ex.captures.research_state(obs, 'sg2', first_capture=ex._capture_start())
	assert research is not None
	assert research['collect_available'] is True
	assert research['collected_pages'] == []
	await ex.aclose()


def test_render_snapshot_avoids_double_browser_state_with_trailing_newline():
	raw = '<browser_state>\nCurrent tab: 1\nInteractive elements:\n[1]<button>Go</button>\n</browser_state>\n'
	res = render_snapshot(PageFrame(raw, 'Go', DOC), None)
	assert res.text.count('<browser_state>') == 1
	assert res.text.count('</browser_state>') == 1
	assert '<browser_state>\n<browser_state>' not in res.text


async def test_aligned_skills_skips_planner_outline_to_preserve_indices(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'outline')
	agent = make_agent(
		'Hover on the button',
		[],
		JevSettings(context_mode='aligned', screenshot_policy='smart', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'),
	)
	ex = agent._jev
	assert ex is not None and ex.skills is not None and ex.planner_context is not None
	nodes = {
		i: _make_node('button', node_id=i, attrs={'title': f'Action Button {i}', 'class': f'btn-item-{i}'})
		for i in range(1, 25)
	}
	root = SimplifiedNode(
		_make_node('main', node_id=100), [SimplifiedNode(n, [], is_interactive=True, selector_index=i) for i, n in nodes.items()]
	)
	dom = SerializedDOMState(root, nodes)
	raw_dom = dom.llm_representation(['title', 'class'])
	browser_state = '<browser_state>\nCurrent tab: 1\nInteractive elements:\n' + raw_dom + '\n</browser_state>\n'
	# Prove the fixture actually triggers planner_outline() without the skills guard (non-vacuous test)
	control_frame = PageFrame(browser_state, 'Action Button 1', DOC)
	outlined = planner_outline(control_frame, nodes)
	assert outlined.browser_state != control_frame.browser_state
	assert '[1]' not in outlined.browser_state

	ex._routed_target = (ex.step, DOC[0])
	ex.planner_context.page = (DOC[2], 'Action Button 1')
	ex._routed_observation = cast(
		Any,
		SimpleNamespace(
			url=DOC[2],
			state_error=None,
			jev_alignment_drift=None,
			jev_document=DOC,
			jev_viewport={'target_id': DOC[0], 'document': DOC[1], 'url': DOC[2], 'text': 'Action Button 1', 'links': []},
			dom_state=dom,
		),
	)
	rendered = ex.render_planner_state('task', '<agent_state>\n</agent_state>\n', browser_state)
	assert '[1]' in rendered and '[24]' in rendered
	assert rendered.count('<browser_state>') == 1
	await ex.aclose()


async def test_deepseek_preserves_http_status_code_on_provider_error(monkeypatch):
	llm = ChatDeepSeek(model='deepseek-chat', api_key='test-key')
	req = httpx.Request('POST', 'https://api.deepseek.com/v1/chat/completions')
	resp = httpx.Response(400, request=req, json={'error': {'message': 'Image inputs are unsupported'}})
	err = BadRequestError('Image inputs are unsupported', response=cast(Any, resp), body=None)
	fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=err))))
	monkeypatch.setattr(llm, '_client', lambda: fake_client)

	with pytest.raises(ModelProviderError) as exc_info:
		await llm.ainvoke([UserMessage(content='hello')])
	assert exc_info.value.status_code == 400


async def test_skill_invalid_sections_do_not_widen_and_skill_load_errors_use_error_field(tmp_path, monkeypatch):
	store = create_builtin_skill_store()
	# All-invalid sections on a sectioned skill must be skipped, not widened to load the full skill
	picks = parse_skill_picks([{'name': 'zhihu', 'sections': [99, 'bad', 0]}], store)
	assert picks == []
	# SkillSession.opening() must NOT fall back to keywords and widen zhihu#1..#7 when sections are invalid
	sess_invalid_num = SkillSession(store)
	body_num = sess_invalid_num.opening('在知乎看热榜', 'https://www.zhihu.com/hot', [{'name': 'zhihu', 'sections': [99]}])
	assert body_num == ''
	assert sess_invalid_num.sections == {}
	assert sess_invalid_num.last_opening_used_fallback is False
	# Opening.legacy_picks must NOT collapse ['bad'] into [] (whole skill)
	opening_bad = Opening.model_validate({'decision': True, 'skills': [{'name': 'zhihu', 'sections': ['bad']}]})
	sess_invalid_str = SkillSession(store)
	body_str = sess_invalid_str.opening('在知乎看热榜', 'https://www.zhihu.com/hot', opening_bad.model_dump()['skills'])
	assert body_str == ''
	assert sess_invalid_str.sections == {}
	assert sess_invalid_str.last_opening_used_fallback is False
	# Unknown skill still triggers keyword fallback as before
	sess_unknown = SkillSession(store)
	body_unknown = sess_unknown.opening('在知乎看热榜', 'https://www.zhihu.com/hot', ['bogus-skill'])
	assert '## Skill: zhihu' in body_unknown
	assert sess_unknown.last_opening_used_fallback is True
	# Mixed valid + invalid still preserves only valid sections
	mixed = parse_skill_picks([{'name': 'zhihu', 'sections': [99, 2]}], store)
	assert mixed is not None and [(p.name, p.sections) for p in mixed] == [('zhihu', [2])]
	# Unsectioned skill still ignores section numbers
	unsec = parse_skill_picks([{'name': 'collect-long-list', 'sections': [1, 2]}], store)
	assert unsec is not None and [(p.name, p.sections) for p in unsec] == [('collect-long-list', [])]

	monkeypatch.setenv('JEV_SKILLS', '1')
	agent = make_agent(
		'Test skill load errors',
		[],
		JevSettings(context_mode='aligned', screenshot_policy='smart', jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'),
	)
	assert agent._jev is not None
	tool = agent.tools.registry.registry.actions['skill_load']
	bad_skill = await tool.function(params=Load(name='no-such-skill'))
	assert bad_skill.error and 'skill_not_found' in bad_skill.error
	assert not bad_skill.extracted_content
	bad_part = await tool.function(params=Load(name='zhihu#99'))
	assert bad_part.error and 'skill_part_not_found' in bad_part.error
	assert not bad_part.extracted_content
	await agent._jev.aclose()
