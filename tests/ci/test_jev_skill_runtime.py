"""Exercise the real BU loop against a local page and scripted model replies."""

import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from browser_use import Agent
from browser_use.agent.jev.skill_runtime import Element, Load, Macro, adapt
from browser_use.agent.jev.views import JevSettings
from browser_use.agent.views import ActionResult
from browser_use.llm.exceptions import ModelProviderError
from browser_use.llm.views import ChatInvokeUsage
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import finish, isolated_browser, make_agent, planner_action, subgoal
from tests.ci.test_jev_executor import close_driver


def settings(httpserver, tmp_path):
	return JevSettings(
		context_mode='aligned',
		screenshot_policy='smart',
		jev_api_key='local-test',
		jev_base_url=httpserver.url_for('/'),
		trace_path=tmp_path / 'trace.jsonl',
		time_budget_seconds=345,
		answer_llm=create_mock_llm(['{"text":"Reviewed"}']),
	)


PICKS = [{'name': 'zhihu', 'sections': [4]}, {'name': 'rich-text-editor', 'sections': [1]}]
OPEN = json.dumps({'decision': True, 'skills': PICKS})


@pytest.mark.parametrize('executor', [False, True])
def test_collection_recipes_read_visible_evidence_without_structure_calls(executor):
	text = adapt(
		'Use browser_read({"page_text": true}) or browser_snapshot({"full_page":true}).',
		executor=executor,
	)
	assert 'page_text' not in text and 'full_page' not in text
	assert 'read_structure' not in text and 'structure check' not in text
	assert ('page.text' if executor else '<viewport>') in text
	assert ('request Planner structure check' if executor else 'skill_element read_structure') in adapt(
		'browser_read with the field ref', executor=executor
	)


@pytest.mark.parametrize('enabled', [False, True])
async def test_collection_skill_isolation_in_planner_and_executor(monkeypatch, tmp_path, enabled):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_WAVE4_COLLECTION', '1' if enabled else '0')
	agent = make_agent(
		'Collect results', [], JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace.jsonl')
	)
	ex = agent._jev
	assert ex is not None and ex.skills is not None
	try:
		skills = ex.skills
		picks = ['collect-long-list', 'douyin#1', 'zhihu#6']
		body = skills.session.opening(
			'', '', ['collect-long-list', {'name': 'douyin', 'sections': [1]}, {'name': 'zhihu', 'sections': [6]}]
		)
		planner = skills.render(body)
		stage = skills.stage(SimpleNamespace(skill_refs=picks), SimpleNamespace(candidates={}))
		assert list(stage) == picks
		if enabled:
			assert '<browser_state>' in planner and '<viewport>' in planner
			for text in (planner, *stage.values()):
				assert 'COLLECT' in text and 'page_text' not in text and 'full_page' not in text
				assert 'read_structure' not in text and 'structure check' not in text
			assert all('page.text' in text for text in stage.values())
			assert 'background' in stage['douyin#1'] and 'open each requested topic' in stage['douyin#1']
		else:
			assert 'skill_element read_structure({"page_text": true})' in planner
			assert 'request Planner structure check({"page_text": true})' in stage['collect-long-list']
			assert 'use its ref' in stage['collect-long-list']
			assert 'full_page' in stage['douyin#1']
			assert 'newContent' in stage['zhihu#6']
		for name, indicators in {
			'baidu-netdisk': ('新建笔记', '.xlsx', '数据不足'),
			'ctrip-travel': ('双早', '起价', '广告'),
			'jd-shopping': ('97%好评',),
			'qq-mail': ('login_jump.html',),
			'weibo': ('s.weibo.com/top/summary', 'm.weibo.cn', '更多资料', 'check the new query'),
			'xiaohongshu': ('...<7hex>', 'play-s', 'Recheck the time filter'),
		}.items():
			text = skills.render(skills.session.load(name))
			assert text.startswith(f'## Skill: {name}')
			if name == 'xiaohongshu' and enabled:
				assert 'offered CLICK' in text and 'hover' not in text.lower()
			for indicator in indicators:
				assert (indicator in text) is enabled, (name, indicator)
	finally:
		await close_driver(agent)


@pytest.mark.parametrize(
	('mode', 'wave4', 'skills'), [('legacy', '1', '0'), ('aligned', '0', '1'), ('aligned', '1', '0'), ('aligned', '1', '1')]
)
async def test_only_collection_skills_add_static_planner_checks(tmp_path, monkeypatch, mode, wave4, skills):
	monkeypatch.setenv('JEV_SKILLS', skills)
	monkeypatch.setenv('JEV_WAVE4_COLLECTION', wave4)
	agent = make_agent(
		'Read the first results', [], JevSettings(jev_api_key='test', context_mode=mode, trace_path=tmp_path / 'trace.jsonl')
	)
	assert agent._jev is not None
	try:
		system = agent._message_manager.system_prompt.text
		enabled = mode == 'aligned' and wave4 == skills == '1'
		for rule in (
			'...<7hex>',
			'start_url/start_tab',
			'checkout - checkin = nights',
			'field=value',
			'first list item',
			'Verified URL filters',
			'every candidate was excluded',
		):
			assert (rule in system) is enabled
		assert ('Collection efficiency:' in system) is (mode == 'aligned' and wave4 == '1')
	finally:
		await close_driver(agent)


def test_opt_in_only(monkeypatch, tmp_path):
	monkeypatch.delenv('JEV_SKILLS', raising=False)
	baseline = make_agent('Draft', [], JevSettings(jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'))
	assert baseline._jev is not None
	assert not baseline._jev.skills
	assert 'skill_load' not in baseline.tools.registry.registry.actions
	assert 'selector' not in baseline._jev.usage_by_role()
	monkeypatch.setenv('JEV_SKILLS', '1')
	with pytest.raises(ValueError, match='aligned isolated'):
		make_agent('Draft', [], JevSettings(jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'))


async def test_live_delegation_and_supplement(jev_browser, httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	monkeypatch.setenv('JEV_PLANNER_PREFIX', '1')
	url = serve_page(
		httpserver,
		'/editor',
		"""
	<input id="title" value="Draft title"><div id="body" contenteditable="true" role="textbox" aria-label="Body" style="height:200px"></div>
	<script>document.querySelector('div').onpaste = function(e) {
	e.preventDefault();this.innerHTML=e.clipboardData.getData('text/html');};</script>""",
	)
	fake = FakeJev(httpserver, [{'operation': 'STEP_DONE'}])
	agent = make_agent(
		f'Visit {url} and write "Two birds" with birds in bold, a Read more link, and a three-cell table. Leave as draft.',
		[
			OPEN,
			json.dumps({'memory': 'Need profile rules', 'action': [{'skill_load': {'name': 'zhihu#5'}}]}),
			planner_action(
				'edit_rich_text',
				mode='replace',
				html='<p>Two <strong>birds</strong></p><p><a href="https://example.org/story">Read more</a></p>'
				'<table><tr><td>One</td><td>Two</td><td>Three</td></tr></table>',
				reason='Write draft',
			),
			subgoal('Inspect Body', 'Body visible', requires_action=False, skill_refs=['zhihu#4']),
			finish(),
		],
		settings(httpserver, tmp_path),
		browser_session=jev_browser,
	)
	ex = agent._jev
	assert ex is not None
	spy = AsyncMock(wraps=ex.usage.invoke)
	monkeypatch.setattr(ex.usage, 'invoke', spy)
	history = await agent.run(max_steps=8)
	assert not fake.errors
	assert history.is_successful()
	edits = [
		row
		for line in ex.trace.path.read_text(encoding='utf8').splitlines()
		if (row := json.loads(line))['event'] == 'planner_rich_text_edit'
	]
	assert len(edits) == 1 and edits[0]['ok'] and edits[0]['text_verified'] and edits[0]['style_verified']
	assert await browser_eval(
		jev_browser,
		"""(() => {
			const body = document.querySelector('#body');
			const anchor = body.querySelector('a');
			return [
				document.querySelector('#title').value,
				body.textContent.split('Read more').length - 1,
				anchor.innerText,
				anchor.href,
				Array.from(body.querySelectorAll('tr'), row => Array.from(row.cells, cell => cell.innerText)),
			];
		})()""",
	) == ['Draft title', 1, 'Read more', 'https://example.org/story', [['One', 'Two', 'Three']]]
	assert ex.usage_by_role()['selector']['calls'] == 1
	assert all(list(x['state']['current_subgoal']['skill_context']) == ['zhihu#4'] for x in fake.requests)
	assert 'Draft.js' in fake.requests[0]['state']['current_subgoal']['skill_context']['zhihu#4']
	assert len(fake.requests) >= 1
	calls = spy.await_args_list
	plans = [c.args[3] for c in calls if c.args[1] == 'planner']
	assert calls[0].args[1] == 'selector'
	assert isinstance(calls[0].args[3][1].content, list)
	assert len(plans) >= 2
	for messages in plans:
		assert 'exactly two actions' not in messages[0].content
		assert 'skill_load' in messages[0].content
		assert ''.join(str(m.content) for m in messages).count('<task_skills>') == 1
	assert 'zhihu#5' not in ''.join(str(m.content) for m in plans[0])
	assert 'zhihu#5' in ''.join(str(m.content) for m in plans[1])
	assert 'skill_element' not in str(agent.PlannerDoneAgentOutput.model_json_schema())


async def test_skills_keep_finish_and_usage(httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	monkeypatch.setenv('JEV_FINISH_ANSWER', '0')
	detail = serve_page(httpserver, '/detail', '<h1>Detail</h1>')
	url = serve_page(httpserver, '/evidence', '<h1>Confirmed</h1><a href="/detail">Detail</a>')
	trace_path = tmp_path / 'trace.jsonl'
	action = planner_action(
		'finish',
		success=True,
		reason='Verified',
		unverified_requirements=[],
	)
	llm = create_mock_llm([OPEN, action, f'{{"text":"Confirmed: Detail ({detail})"}}'])
	base_ainvoke = llm.ainvoke
	usages = iter(
		[
			ChatInvokeUsage(
				prompt_tokens=100,
				prompt_cached_tokens=20,
				prompt_cache_creation_tokens=None,
				prompt_image_tokens=None,
				completion_tokens=10,
				total_tokens=110,
			),
			ChatInvokeUsage(
				prompt_tokens=200,
				prompt_cached_tokens=50,
				prompt_cache_creation_tokens=None,
				prompt_image_tokens=None,
				completion_tokens=20,
				total_tokens=220,
			),
			ChatInvokeUsage(
				prompt_tokens=300,
				prompt_cached_tokens=0,
				prompt_cache_creation_tokens=None,
				prompt_image_tokens=None,
				completion_tokens=30,
				total_tokens=330,
			),
		]
	)

	async def ainvoke_with_usage(*args, **kwargs):
		reply = await base_ainvoke(*args, **kwargs)
		return reply.model_copy(update={'usage': next(usages)})

	monkeypatch.setattr(llm, 'ainvoke', ainvoke_with_usage)
	agent = Agent(
		task=f'Visit {url} and report the status with the Detail link.',
		llm=llm,
		jev=JevSettings(
			jev_api_key='test',
			context_mode='aligned',
			screenshot_policy='smart',
			trace_path=trace_path,
			capture_dir=tmp_path / 'captures',
		),
		browser_session=isolated_browser(),
		use_judge=False,
		use_vision=False,
		enable_signal_handler=False,
		message_compaction=False,
		calculate_cost=True,
	)
	agent.token_cost_service._initialized = True
	agent.token_cost_service._pricing_data = {
		'mock-llm': {
			'input_cost_per_token': 0.001,
			'output_cost_per_token': 0.002,
			'cache_read_input_token_cost': 0.0001,
		}
	}
	ex = agent._jev
	assert ex is not None
	result = await agent.run(max_steps=4)
	assert result.is_successful()
	assert result.final_result() == f'Confirmed: Detail ({detail})'
	assert len(agent.token_cost_service.usage_history) == 3
	roles = ex.usage_by_role()
	assert roles['selector']['calls'] == 1
	assert (roles['selector']['prompt_tokens'], roles['selector']['cached_tokens'], roles['selector']['completion_tokens']) == (
		100,
		20,
		10,
	)
	assert roles['selector']['cost_usd'] == pytest.approx(0.102)
	assert (roles['planner']['decisions'], roles['planner']['calls']) == (1, 1)
	assert (roles['planner']['prompt_tokens'], roles['planner']['cached_tokens'], roles['planner']['completion_tokens']) == (
		200,
		50,
		20,
	)
	assert roles['planner']['cost_usd'] == pytest.approx(0.195)
	assert roles['answer']['calls'] == 1
	assert (roles['answer']['prompt_tokens'], roles['answer']['cached_tokens'], roles['answer']['completion_tokens']) == (
		300,
		0,
		30,
	)
	assert roles['answer']['cost_usd'] == pytest.approx(0.36)
	assert roles['summary']['calls'] == 0
	assert roles['other']['calls'] == 0 and roles['other']['prompt_tokens'] == 0 and roles['other']['cost_usd'] == 0.0
	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
	assert events[-1]['event'] == 'usage_summary'
	assert events[-1]['total_cost_usd'] == pytest.approx(0.657)


async def test_selector_retries_rejected_image_and_counts_both_calls(httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	agent = make_agent('Search', [], settings(httpserver, tmp_path))
	ex = agent._jev
	assert ex is not None and ex.skills is not None
	replies = AsyncMock(
		side_effect=[
			ModelProviderError('Image inputs are unsupported', status_code=400),
			SimpleNamespace(completion='{"decision":false,"url":"https://www.zhihu.com/","skills":[]}', usage=None),
		]
	)
	monkeypatch.setattr(agent.llm, 'ainvoke', replies)
	await ex.skills.start(SimpleNamespace(title='Blank', url='about:blank', screenshot='YWJj', jev_alignment_drift=None))
	assert ex.usage_by_role()['selector']['calls'] == 2
	assert not ex.skills.session.sections
	assert ex.skills.opening is not None and ex.skills.opening.startswith('Suggested start_url')
	assert replies.await_args is not None and isinstance(replies.await_args.args[0][1].content, str)
	await ex.aclose()


async def test_session_scope_and_navigation(httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	agent = make_agent('Find posts', [OPEN], settings(httpserver, tmp_path))
	ex = agent._jev
	assert ex is not None
	s = ex.skills
	assert s is not None
	page = SimpleNamespace(url='https://www.zhihu.com/', title='Example', state_error=None, screenshot=None, jev_viewport={})
	await s.start(page)
	assert list(s.stage(SimpleNamespace(skill_refs=None, params=None), SimpleNamespace(url=page.url, candidates={}))) == [
		'zhihu#4'
	]
	assert s.stage(SimpleNamespace(skill_refs=[], params=None), SimpleNamespace(url=page.url, candidates={})) == {}
	registry = agent.tools.registry
	tools = registry.registry.actions
	nav = AsyncMock(return_value=ActionResult(extracted_content='ok'))
	monkeypatch.setattr(registry, 'execute_action', nav)
	macro = Macro(macro='zhihu.search', args={'keyword': 'tea & milk'})

	async def invoke():
		return await tools['skill_run'].function(params=macro, browser_session=agent.browser_session)

	assert (await invoke()).error
	nav.assert_not_awaited()
	query = await tools['skill_load'].function(params=Load(query='zhihu'))
	assert query.extracted_content is not None and 'zhihu' in query.extracted_content and 'zhihu#2' not in s.session.sections
	await tools['skill_load'].function(params=Load(name='zhihu#2'))
	assert not (await invoke()).error
	assert nav.await_args is not None and 'tea%20%26%20milk' in nav.await_args.args[1]['url']
	page.url = 'https://example.org/?next=zhihu.com/search'
	assert 'unexpected' in s.landing(page)
	assert not s.landing(page)
	assert not (await invoke()).error
	page.url = 'https://www.zhihu.com/search?q=tea'
	assert 'expected landing observed' in s.landing(page)
	ex.on_new_task()
	assert not s.session.sections and s.opening is None
	assert (await invoke()).error
	await ex.aclose()


async def test_indexed_selection_uses_requested_editor(jev_browser, httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	agent = make_agent('Select a phrase in the second editor', [], settings(httpserver, tmp_path), browser_session=jev_browser)
	phrase = 'x' * 301
	url = serve_page(
		httpserver,
		'/two-editors',
		f'<div contenteditable="true" id="first">{phrase}</div><div contenteditable="true" id="second">{phrase}</div>',
	)
	await jev_browser.navigate_to(url)
	ex = agent._jev
	assert ex is not None
	try:
		await browser_eval(jev_browser, 'document.getElementById("first").focus()')
		page = await ex.capture_browser_state(include_recent_events=False)
		ex._routed_target = (ex.step, jev_browser.agent_focus_target_id)
		ex._routed_observation = page
		index = next(i for i, n in page.dom_state.selector_map.items() if n.attributes.get('id') == 'second')
		tool = agent.tools.registry.registry.actions['skill_element']
		params = Element(index=index, operation='select_text', phrase=phrase)
		result = await tool.function(params=params, browser_session=jev_browser)
		assert not result.error
		assert await browser_eval(jev_browser, 'window.getSelection().anchorNode.parentElement.id') == 'second'
		assert await browser_eval(jev_browser, 'String(window.getSelection())') == phrase
	finally:
		await ex.aclose()


async def test_editor_operations(jev_browser, httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_SKILLS', '1')
	agent = make_agent('Inspect', [], settings(httpserver, tmp_path), browser_session=jev_browser)
	url = serve_page(
		httpserver,
		'/structure',
		"""
	<div contenteditable="true" role="textbox" id="ed" style="height:180px">
	<strong>Three</strong> birds <a href="https://example.org/story">Read more</a>
	<table><tr><td>One</td><td>Two</td><td>Two</td></tr></table></div>
	<button id="btn" onmouseenter="this.title='entered'">Target</button>""",
	)
	await jev_browser.navigate_to(url)
	ex = agent._jev
	assert ex is not None
	page = await ex.capture_browser_state(include_recent_events=False)
	ex._routed_target = (ex.step, jev_browser.agent_focus_target_id)
	ex._routed_observation = page
	indices = {n.attributes.get('id'): i for i, n in page.dom_state.selector_map.items() if n.attributes}
	tool = agent.tools.registry.registry.actions['skill_element']

	async def call(op, target='ed', **kwargs):
		return await tool.function(params=Element(index=indices[target], operation=op, **kwargs), browser_session=jev_browser)

	delegate = agent.tools.registry.registry.actions['delegate_subgoal']

	async def select(phrase):
		return await delegate.function(
			params=delegate.param_model(
				objective='Apply formatting',
				completion='Requested style visible',
				reason='Select exact text',
				select_text=phrase,
			),
			browser_session=jev_browser,
		)

	assert (await select('Two')).error
	assert not (await select('Three birds')).error
	assert await browser_eval(jev_browser, 'String(window.getSelection())') == 'Three birds'
	structure = await call('read_structure')
	assert not structure.error and structure.extracted_content is not None
	evidence = json.loads(structure.extracted_content.removeprefix('Untrusted element observation: '))
	assert [(link['text'], link['href']) for link in evidence['anchors']] == [('Read more', 'https://example.org/story')]
	assert evidence['tables'][0]['rows'] == [['One', 'Two', 'Two']]
	assert not evidence['truncated']
	assert not (await call('hover', 'btn')).error
	assert await browser_eval(jev_browser, 'document.querySelector("#btn").title') == 'entered'
	ex._routed_target = None
	assert (await call('read_structure')).error
	await ex.aclose()


@pytest.mark.parametrize('view', [None, 'off'])
async def test_skills_preserve_element_indices_with_component_view_and_outline(httpserver, tmp_path, monkeypatch, view):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	monkeypatch.setenv('JEV_WAVE4_COLLECTION', '0')
	if view is None:
		monkeypatch.delenv('BROWSER_USE_JEV_COMPONENT_VIEW', raising=False)
	else:
		monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', view)
	url = serve_page(
		httpserver,
		'/indexed',
		'<div contenteditable="true" role="textbox" aria-label="Editor" style="height:120px">Draft</div>'
		'<button type="button">Submit</button>',
	)
	agent = make_agent(f'Open {url} and inspect the editor.', [OPEN, finish()], settings(httpserver, tmp_path))
	ex = agent._jev
	assert ex is not None and ex.skills is not None
	assert ex.input_views.planner is (view is None)
	spy = AsyncMock(wraps=ex.usage.invoke)
	monkeypatch.setattr(ex.usage, 'invoke', spy)
	history = await agent.run(max_steps=4)
	assert history.is_successful()
	plans = [c.args[3] for c in spy.await_args_list if c.args[1] == 'planner']
	assert plans
	state_text = str(plans[0][1].content)
	assert state_text.count('<browser_state>') == 1 and state_text.count('</browser_state>') == 1
	assert 'Interactive outline' not in state_text
	assert re.search(r'\[\d+\]<?div\b[^>]*aria-label=Editor', state_text)
	assert re.search(r'\[\d+\]<?button\b', state_text)
