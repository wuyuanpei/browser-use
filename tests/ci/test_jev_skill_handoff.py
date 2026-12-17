"""Offline handoff checks. No browser session or provider is started."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from browser_use.agent.jev.decision import Decision, build_state
from browser_use.agent.jev.skill_runtime import Opening, adapt, invented_markup
from browser_use.agent.jev.ultron_skills import SkillSession
from browser_use.agent.jev.views import Candidate, JevSettings, Observation
from tests.ci.test_jev_agent_integration import make_agent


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
	monkeypatch.setenv('JEV_ULTRON_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'RichSource')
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


async def test_structured_source_does_not_call_text(executor):
	ex = executor
	ex.skills.session.opening('', '', ['rich-text-editor'])
	await delegate(
		ex,
		['rich-text-editor#1'],
		source_body=[{'text': 'Opening', 'marks': [{'text': 'Opening', 'bold': True}]}, {'kind': 'bullet', 'text': 'One'}],
	)
	field, obs = observation()
	field.value = ''
	run = ex.runs[-1]
	run.skill_context = ex.skills.stage(run, obs)
	ex.helpers.invoke = AsyncMock()
	choice = Decision(operation='TYPE_TEXT', operation_probability=1, target=field)
	assert await ex._action_check(run, obs, choice) == (None, 'Opening\nOne')
	ex.helpers.invoke.assert_not_awaited()
	await ex.aclose()


def test_tool_examples_and_prescribed_html():
	text = SkillSession().opening('', '', ['rich-text-editor'])
	for executor in [True, False]:
		guide = adapt(text, True, executor=executor)
		assert '"format":"rich"' not in guide and '<strong>' not in guide
		assert 'display text' in guide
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
	monkeypatch.delenv('JEV_ULTRON_SKILLS', raising=False)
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
