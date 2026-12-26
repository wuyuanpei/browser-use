"""Offline handoff checks. No browser session or provider is started."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from browser_use.agent.jev import rich_text
from browser_use.agent.jev.decision import Decision, build_state
from browser_use.agent.jev.skill_catalog import SkillSession
from browser_use.agent.jev.skill_runtime import Element, Opening, adapt, invented_markup
from browser_use.agent.jev.views import Candidate, JevSettings, Observation
from browser_use.agent.views import AgentOutput
from browser_use.browser.views import BrowserStateSummary
from browser_use.dom.views import SerializedDOMState
from browser_use.llm.messages import UserMessage
from tests.ci.test_jev_agent_integration import action_names, make_agent, planner_action


def test_catalog_and_legacy_selection():
	schema = Opening.model_json_schema()
	assert len(schema['$defs']['Selection']['properties']['name']['enum']) == 25
	assert 'array' == schema['$defs']['Selection']['properties']['sections']['type']
	raw = Opening.model_validate({'decision': True, 'skills': ['>zhihu', 'rich-text-editor', 'picker-selection']})
	s = SkillSession()
	body = s.label_sections(s.opening('', '', raw.model_dump()['skills']))
	assert 'tables) [zhihu#4]' in body
	assert 'content [rich-text-editor#1]' in body
	assert 'rich-text-editor#2' not in s.sections
	assert '## Skill: bilibili' in SkillSession().opening('', '', [{'name': '> bilibili'}])
	assert '## Skill: bilibili' not in SkillSession().opening('', '', ['bilibili.fake'])
	assert SkillSession().opening('知乎', 'https://www.zhihu.com/', []) == ''
	assert '## Skill: zhihu' in SkillSession().opening('知乎', 'https://www.zhihu.com/', ['bogus'])


def test_missing_wrong_and_empty_refs():
	s = SkillSession()
	s.opening('', '', [{'name': 'rich-text-editor', 'sections': [1]}])
	for _ in range(3):
		assert s.resolve_refs(['rich-text-editor#1', 'rich-text-editor#5']) == (
			['rich-text-editor#1'],
			[],
			['rich-text-editor#5'],
		)
		assert s.resolve_refs(['rich-text-editor#5'])[0] == ['rich-text-editor#1']
	assert s.resolve_refs(['unknown#1']) == (None, [], ['unknown#1'])
	assert s.resolve_refs([]) == ([], [], [])
	assert s.resolve_refs(['zhihu#99'])[0] is None
	with pytest.raises(ValueError):
		s.expand('zhihu.search', {'keyword': 'docs'})
	refs, added, ignored = s.resolve_refs(['rich-text-editor#2', 'zhihu#4'])
	assert refs == ['rich-text-editor#2', 'zhihu#4'] and not ignored
	assert len(added) == 2 and 'Draft.js' in added[1]
	assert 'zhihu#2' not in s.sections
	assert s.resolve_refs(['zhihu#4'])[1] == []


@pytest.fixture
def executor(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	agent = make_agent(
		'Insert the link Example with destination https://example.org/ into the article.',
		[],
		JevSettings(
			jev_api_key='offline', context_mode='aligned', screenshot_policy='smart', trace_path=tmp_path / 'trace.jsonl'
		),
	)
	return agent._jev


async def delegate(ex, refs, **kwargs):
	tool = ex.agent.tools.registry.registry.actions['delegate_subgoal']
	browser = SimpleNamespace(get_current_page_url=AsyncMock(return_value='https://zhuanlan.zhihu.com/write'))
	params = tool.param_model(objective='Add link', completion='Clickable label', reason='Requested', skill_refs=refs, **kwargs)
	result = await tool.function(params=params, browser_session=browser)
	assert not result.error
	return result


def observation():
	field = Candidate(key='42', kind='element', index=42, role='textbox', name='Body', value='Existing paragraph', rich_text=True)
	obs = Observation(
		step=1,
		url='https://zhuanlan.zhihu.com/write',
		title='Draft',
		scroll={},
		visible_text=field.value or '',
		links=[],
		candidates={
			'TYPE_TEXT': [Candidate(key='11', kind='element', index=11, role='textbox', name='Title'), field],
			'CLICK': [],
		},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='f',
	)
	return field, obs


async def test_handoff_and_no_literal_markup(executor):
	ex = executor
	ex.skills.session.opening('', '', ['>zhihu', 'rich-text-editor', 'picker-selection'])
	result = await delegate(
		ex,
		['rich-text-editor#1', 'rich-text-editor#2', 'rich-text-editor#5'],
		inputs='Example | https://example.org/',
		text_mode='append',
	)
	assert 'Chinese 字号' in result.long_term_memory
	run = ex.runs[-1]
	field, obs = observation()
	run.skill_context = ex.skills.stage(run, obs)
	assert list(run.skill_context) == ['zhihu#4', 'rich-text-editor#1', 'rich-text-editor#2']
	assert 'zhihu#4' not in ex.skills.stage(run, obs.model_copy(update={'url': 'https://example.org/'}))
	state = build_state(obs, run, ex.agent.task, [], None, vision=None)
	context = state['current_subgoal']['skill_context']
	assert 'toolbar' in context['zhihu#4']
	assert 'TYPE_TEXT({' not in str(context)
	assert '<a href' not in str(context)
	ex.helpers.invoke = AsyncMock(
		return_value=SimpleNamespace(completion={'text': '\n<a href="https://example.org/">Example</a>'})
	)
	choice = Decision(operation='TYPE_TEXT', operation_probability=1, target=field)
	stop, value = await ex._action_check(run, obs, choice)
	assert stop and stop[0] == 'text_unavailable' and 'select_text' in stop[1] and value is None
	call = ex.helpers.invoke.await_args
	assert call is not None
	messages = call.args[2]
	assert 'literal text' in messages[0].content
	assert json.loads(messages[1].content)['subgoal']['skill_context'] == context
	ex.helpers.invoke.return_value = SimpleNamespace(completion={'text': '\nExample'})
	assert await ex._action_check(run, obs, choice) == (None, '\nExample')
	await ex.aclose()


async def test_pr25_formatted_edit_does_not_call_text(executor, monkeypatch):
	ex = executor
	tools = ex.agent.tools.registry.registry.actions
	assert 'source_body' not in tools['delegate_subgoal'].param_model.model_fields
	assert 'paste_body' not in tools
	_, obs = observation()
	native_edit = AsyncMock(
		return_value=rich_text.RichTextEditResult(
			ok=True, text_verified=True, style_verified=False, summary_text='One style was stripped.'
		)
	)
	monkeypatch.setattr(rich_text, 'execute_rich_text_edit', native_edit)
	monkeypatch.setattr(ex, '_fresh_rich_text_context', AsyncMock(return_value=(None, obs, None)))
	ex.helpers.invoke = AsyncMock()
	editor = tools['edit_rich_text']
	html = '<p><strong>Opening</strong></p><ul><li>One</li></ul>'
	result = await editor.function(params=editor.param_model(mode='replace', html=html), browser_session=SimpleNamespace())
	assert not result.error and result.extracted_content == 'One style was stripped.'
	assert native_edit.await_args is not None
	assert native_edit.await_args.kwargs['html_content'] == html
	assert ex._planner_actions[-1]['operation'] == 'EDIT_RICH_TEXT(replace)'
	ex.helpers.invoke.assert_not_awaited()
	await ex.aclose()


def test_tool_examples_and_prescribed_html():
	text = SkillSession().opening('', '', ['rich-text-editor'])
	for executor in [True, False]:
		guide = adapt(text, executor=executor)
		assert '"format":"rich"' not in guide and '<strong>' not in guide
		assert 'display text' in guide and 'edit_rich_text' in guide
		assert 'skill_element select_text' not in guide and 'source_body' not in guide
	assert set(Element.model_json_schema()['properties']['operation']['enum']) == {'select_text', 'read_structure', 'hover'}
	assert invented_markup('<table><tr><td>A</td></tr></table>', 'insert a table')
	assert not invented_markup('2 < 4 > 1', 'example')
	assert not invented_markup('<b>test</b>', 'Show the source <b>test</b> literally.')


@pytest.mark.parametrize(
	('materials', 'url_field'),
	[
		('Example | https://example.org/', False),
		('https://example.org/ | Example', False),
		('Example｜https://example.org/', False),
		('Body=Example | https://example.org/', False),
		('[Example](https://example.org/)', False),
		('Example | https://example.org/', True),
	],
)
async def test_single_link_field_resolves_bundle_and_blocks_echo(executor, materials, url_field):
	ex = executor
	ex.skills.session.opening('', '', ['rich-text-editor'])
	field, obs = observation()
	if url_field:
		field = Candidate(key='88', kind='element', index=88, role='textbox', name='链接到', input_type='url')
	obs.candidates['TYPE_TEXT'] = [field]
	choice = Decision(operation='TYPE_TEXT', operation_probability=1, target=field)
	await delegate(ex, ['rich-text-editor#1'], inputs=materials, text_mode='append')
	run = ex.runs[-1]
	run.skill_context = ex.skills.stage(run, obs)
	ex.helpers.invoke = AsyncMock(return_value=SimpleNamespace(completion={'text': f'\n{materials}'}))
	stop, value = await ex._action_check(run, obs, choice)
	assert ex.helpers.invoke.await_count == 1
	assert stop and stop[0] == 'text_unavailable' and value is None
	if not url_field:
		assert 'select_text' in stop[1]
	ex.helpers.invoke.return_value = SimpleNamespace(completion={'text': 'Example https://example.org/'})
	stop, value = await ex._action_check(run, obs, choice)
	assert stop and value is None
	correct = 'https://example.org/' if url_field else '\nExample'
	ex.helpers.invoke.return_value = SimpleNamespace(completion={'text': correct})
	assert await ex._action_check(run, obs, choice) == (None, correct)
	assert ex.helpers.invoke.await_count == 3
	await ex.aclose()


@pytest.mark.parametrize(
	('literal', 'kind'),
	[
		('Example', 'rich'),
		('https://example.org/', 'url'),
		('https://example.org/?ref=1', 'rich'),
		('Example | https://example.org/', 'verbatim'),
		('Example | https://example.org/?ref=1', 'verbatim'),
		('See https://example.org/ for details', 'rich'),
		('明天在 https://example.org/ 开会', 'rich'),
		('See https://example.org/ for details', 'plain'),
		('Project | https://example.org/', 'plain'),
	],
)
async def test_literal_link_input_keeps_the_complete_value(executor, literal, kind):
	ex = executor
	field, obs = observation()
	if kind == 'verbatim':
		ex.agent.task = f'Append the exact line “{literal}” into the article.'
	if kind in ('url', 'plain'):
		field.rich_text = False
		field.input_type = 'url' if kind == 'url' else 'text'
	obs.candidates['TYPE_TEXT'] = [field]
	await delegate(ex, [], inputs=literal, text_mode='append')
	choice = Decision(operation='TYPE_TEXT', operation_probability=1, target=field)
	ex.helpers.invoke = AsyncMock()
	assert await ex._action_check(ex.runs[-1], obs, choice) == (None, literal)
	ex.helpers.invoke.assert_not_awaited()
	await ex.aclose()


async def test_disabled_skills_preserve_literal_route(tmp_path, monkeypatch):
	field, obs = observation()
	obs.candidates['TYPE_TEXT'] = [field]
	choice = Decision(operation='TYPE_TEXT', operation_probability=1, target=field)
	monkeypatch.delenv('JEV_SKILLS', raising=False)
	off_agent = make_agent(
		'Insert the link Example with destination https://example.org/ into the article.',
		[],
		JevSettings(jev_api_key='offline', context_mode='aligned', screenshot_policy='smart', trace_path=tmp_path / 'off.jsonl'),
	)
	off_ex = off_agent._jev
	assert off_ex is not None
	assert off_ex.skills is None
	off_tool = off_ex.agent.tools.registry.registry.actions['delegate_subgoal']
	off_browser = SimpleNamespace(get_current_page_url=AsyncMock(return_value='https://zhuanlan.zhihu.com/write'))
	await off_tool.function(
		params=off_tool.param_model(
			objective='Add link',
			completion='Done',
			reason='Requested',
			inputs='Example | https://example.org/',
			text_mode='append',
		),
		browser_session=off_browser,
	)
	off_ex.helpers.invoke = AsyncMock()
	assert await off_ex._action_check(off_ex.runs[-1], obs, choice) == (None, 'Example | https://example.org/')
	off_ex.helpers.invoke.assert_not_awaited()
	await off_ex.aclose()


@pytest.mark.parametrize('pilot', ['Source', 'D'])
async def test_rich_editor_skill_wire_contract(tmp_path, monkeypatch, pilot):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	page = 'https://zhuanlan.zhihu.com/write'
	picks = json.dumps(
		{
			'decision': True,
			'skills': [{'name': 'zhihu', 'sections': [4]}, {'name': 'rich-text-editor', 'sections': [1]}],
		}
	)
	agent = make_agent(
		'Draft a post with an inline link and a table.',
		[picks, planner_action('finish', success=True, reason='Verified', unverified_requirements=[])],
		JevSettings(
			jev_api_key='offline',
			context_mode='aligned',
			screenshot_policy='smart',
			trace_path=tmp_path / 'trace.jsonl',
			capture_dir=str(tmp_path),
		),
	)
	ex = agent._jev
	assert ex is not None and ex.skills is not None
	registry = agent.tools.registry
	tools = registry.registry.actions
	finish_fields = tools['finish'].param_model.model_fields
	actions = agent.PlannerAgentOutput.model_json_schema()
	draw = str(actions)
	assert 'edit_rich_text' in draw and 'select_text' in tools['delegate_subgoal'].param_model.model_fields
	assert 'source_body' not in draw and 'formatted_body' not in draw and 'paste_body' not in tools
	assert ('save_current' in finish_fields) == (pilot == 'Source')
	assert action_names(agent.PlannerDoneAgentOutput) == {'finish'}
	wire = AsyncMock(wraps=ex.usage.invoke)
	monkeypatch.setattr(ex.usage, 'invoke', wire)
	stub = SimpleNamespace(agent_focus_target_id='tab', get_current_page_url=AsyncMock(return_value=page))
	monkeypatch.setattr(agent, 'browser_session', stub)
	dom = '<browser_state>\nDraft body.\n</browser_state>'
	summary = BrowserStateSummary(
		dom_state=SerializedDOMState(_root=None, selector_map={}),
		url=page,
		title='Draft',
		tabs=[],
		jev_viewport={'url': page, 'target_id': 'tab', 'document': 10.0, 'text': 'Draft body.', 'links': []},
	)
	await ex.route(agent, summary)
	opening = ex.render_planner_state(agent.task, 'Draft open', dom)
	assert opening.count('<task_skills>') == 1
	assert 'edit_rich_text' in opening and 'If the edit readback shows stripped formatting,' in opening
	assert 'If the table was dropped in readback' in opening and 'the editor drops' not in opening
	assert 'Do both after the one rich fill' not in opening
	assert 'source_body' not in opening and 'operation=select_text' not in opening
	reply = await ex.invoke_llm(
		'planner',
		agent.llm,
		[agent._message_manager.system_prompt, UserMessage(content=opening)],
		output_format=agent.PlannerAgentOutput,
		session_id='mock-only',
	)
	assert wire.await_args is not None
	system = wire.await_args.args[3][0].content
	assert 'edit_rich_text' in system and 'delegate_subgoal(select_text=...)' in system
	assert 'source_body' not in system and 'formatted_body' not in system
	assert 'operation":"select_text' not in system and 'three actions' not in system
	assert ex.usage_by_role()['selector']['calls'] == 1

	# The PR bridge selects before accepting the delegated toolbar stage.
	_, obs = observation()
	phrase = 'Example' * 50
	selection = AsyncMock(return_value=rich_text.RichTextSelectResult(ok=True, selected_text=phrase))
	monkeypatch.setattr(rich_text, 'select_rich_text_substring', selection)
	monkeypatch.setattr(ex, '_fresh_rich_text_context', AsyncMock(return_value=(summary, obs, None)))
	tool = tools['delegate_subgoal']
	params = tool.param_model(
		objective='Apply toolbar link',
		completion='Target destination is visible',
		reason='Readback rejected the inline link',
		select_text=phrase,
		select_occurrence=2,
		requires_action=True,
		skill_refs=['zhihu#4'],
	)
	assert not (await tool.function(params=params, browser_session=stub)).error
	selection.assert_awaited_once()
	assert selection.await_args is not None
	assert selection.await_args.args[3] == phrase and selection.await_args.kwargs['occurrence'] == 2
	run = ex.active_run
	assert run is not None
	run.skill_context = ex.skills.stage(run, obs)
	state = build_state(obs, run, agent.task, [], None)['current_subgoal']
	assert state['selected_text'] == phrase and list(state['skill_context']) == ['zhihu#4']

	assert isinstance(reply.completion, AgentOutput)
	finish_values = reply.completion.action[0].model_dump(exclude_unset=True)['finish']
	assert finish_values['success'] is True
	await ex.aclose()


def test_mail_and_rich_editor_adapt_gate_toolbar_recipes_behind_edit_rich_text():
	from browser_use.agent.jev.skill_runtime import planner_prompt
	from browser_use.agent.prompts import SystemPrompt

	for skill_name in ('mail-139', 'qq-mail', 'sina-mail', 'rich-text-editor'):
		raw = SkillSession().opening('', '', [{'name': skill_name, 'sections': [1]}])
		planner_guide = adapt(raw, executor=False)
		exec_guide = adapt(raw, executor=True)
		assert '<a href' not in planner_guide and '<a href' not in exec_guide
		assert '<strong>' not in planner_guide and '<strong>' not in exec_guide

	m139_raw = SkillSession().opening('', '', [{'name': 'mail-139', 'sections': [1]}])
	m139_planner = adapt(m139_raw, executor=False)
	assert 'edit_rich_text' in m139_planner
	assert 'The site remaps inline styles' not in m139_planner
	assert 'To use the toolbar link dialog' not in m139_planner
	assert 'Only if edit_rich_text readback reports a dropped link' in m139_planner
	assert '显示文字' in m139_planner and '链接到' in m139_planner and '确定' in m139_planner
	m139_exec = adapt(m139_raw, executor=True)
	assert 'Only when Planner delegates a toolbar link fallback' in m139_exec
	assert 'The site remaps inline styles' not in m139_exec

	qq_planner = adapt(SkillSession().opening('', '', [{'name': 'qq-mail', 'sections': [1]}]), executor=False)
	assert 'Compose links via edit_rich_text first; only if readback drops the link' in qq_planner
	assert 'For a toolbar hyperlink, open 插入' not in qq_planner

	sina_planner = adapt(SkillSession().opening('', '', [{'name': 'sina-mail', 'sections': [1]}]), executor=False)
	assert 'Only if edit_rich_text readback drops a link' in sina_planner
	assert 'Only if edit_rich_text readback remaps a font size' in sina_planner

	rt_planner = adapt(SkillSession().opening('', '', [{'name': 'rich-text-editor', 'sections': [1]}]), executor=False)
	assert 'Use a specific editor control when the user asks for it.' not in rt_planner
	assert 'ALWAYS use edit_rich_text with supported HTML' in rt_planner
	assert 'Only as toolbar fallback if edit_rich_text readback kept the display text but dropped its href' in rt_planner

	sys_prompt = str(
		SystemPrompt(
			use_thinking=True,
			flash_mode=False,
			jev_mode='isolated',
			jev_component_view=True,
			jev_skills=True,
			jev_finish_answer=True,
		)
		.get_system_message()
		.content
	)
	assert 'or the task explicitly requires a named' not in sys_prompt
	assert 'A stage may apply the needed toolbar controls before appending' not in sys_prompt
	assert 'even after a non-step_done review handback' in sys_prompt
	assert planner_prompt('A stage may apply the needed toolbar controls before appending.')  # smoke check


def test_form_filling_adapt_removes_snapshot_params_and_forbids_collect():
	from browser_use.agent.jev.planner_options import COLLECT_RULE

	assert 'Do not use COLLECT to read form or questionnaire prompts/options' in COLLECT_RULE

	form_raw = SkillSession().opening('', '', [{'name': 'form-filling', 'sections': []}])
	form_planner = adapt(form_raw, executor=False)
	form_exec = adapt(form_raw, executor=True)
	for guide in (form_planner, form_exec):
		assert 'inspect current browser_state({' not in guide
		assert 'browser_snapshot(' not in guide
		assert 'never scroll past the requested range or use COLLECT to read form questions' in guide
	assert 'verify each completed section in browser_state' in form_planner

	picker_raw = SkillSession().opening('', '', [{'name': 'picker-selection', 'sections': []}])
	picker_planner = adapt(picker_raw, executor=False)
	assert 'inspect current browser_state({' not in picker_planner
	assert 'browser_snapshot(' not in picker_planner
	assert 'scroll to reveal it' in picker_planner
