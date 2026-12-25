"""End-to-end checks for saving observations and typing a structured document."""

import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from browser_use.agent.jev.views import JevSettings
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_browser as _browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import finish, make_agent, planner_action, subgoal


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


async def test_malformed_page_text_can_be_archived_and_fingerprinted(jev_browser, httpserver):
	from browser_use.agent.jev import state
	from browser_use.benchmark.observation import READ_STATE
	from tests.ci.jev_support import browser_eval

	url = serve_page(
		httpserver,
		'/unicode',
		'<p id="text"></p><button>Inspect</button>'
		'<script>document.title=document.querySelector("button").textContent='
		'document.getElementById("text").textContent="A 😀 "+String.fromCharCode(0xd83d)+" B"</script>',
	)
	await jev_browser.navigate_to(url)
	page = await browser_eval(jev_browser, READ_STATE)
	assert 'A 😀 � B' in page['text'] and 'A 😀 � B' in page['content']
	json.dumps(page, ensure_ascii=False).encode('utf-8')
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False, include_screenshot=False)
	obs = await state.observe(jev_browser, summary, JevSettings(context_mode='aligned', jev_api_key='local-test'), 1)
	assert 'A 😀 � B' in obs.visible_text and obs.fingerprint and state.evidence_key(obs)


async def test_retain_before_navigation_and_finish(httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	first = serve_page(httpserver, '/one', '<h1>First record</h1><a href="/two">More</a>')
	second = serve_page(httpserver, '/two', '<h1>Second record</h1>')
	fake = FakeJev(httpserver, [{'operation': 'STEP_DONE'}])
	config = settings(httpserver, tmp_path)
	config.answer_llm = create_mock_llm(['{"text":"See [[p1.1]]"}'])
	agent = make_agent(
		f'Visit {first} and read the two records. Include the More link.',
		[
			subgoal('Reach the second record', 'Second record visible', start_url=second, save_current=True),
			planner_action('finish', success=True, reason='Both records', unverified_requirements=[], save_current=True),
		],
		config,
	)
	history = await agent.run(max_steps=5)
	assert not fake.errors and history.is_successful()
	assert len(fake.requests) == 1
	assert agent._jev is not None
	a, b = agent._jev.captures.records
	assert a.url == first and 'First record' in a.text and 'Second record' not in a.text
	assert history.final_result() == f'See More ({second})'
	assert b.url == second and 'Second record' in b.text
	assert all(r.summary_status == 'skipped' for r in (a, b))
	assert agent._jev.usage.roles['summary'].calls == 0
	assert agent._jev.final_browser_observation is not None


@pytest.mark.parametrize(('enabled', 'save_last'), [(False, True), (True, True), (True, False)])
async def test_scroll_evidence_reaches_decision_planner_and_answer(httpserver, tmp_path, monkeypatch, enabled, save_last):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	url = serve_page(
		httpserver,
		'/reading',
		'<div style="height:110vh">First article with an earlier fact</div><p>Second article</p><div style="height:75vh"></div>',
	)
	fake = FakeJev(httpserver, [{'operation': 'SCROLL_DOWN', 'target': 'whole page'}, {'operation': 'STEP_DONE'}])
	agent = make_agent(
		f'Read the two articles at {url}.',
		[
			subgoal('Read the articles', 'Both texts seen', read_across_scroll=enabled),
			planner_action('finish', success=True, reason='Two articles', unverified_requirements=[], save_current=save_last),
		],
		settings(httpserver, tmp_path),
	)
	predict = AsyncMock(wraps=agent.get_model_output)
	monkeypatch.setattr(agent, 'get_model_output', predict)
	assert agent._jev is not None
	answer = AsyncMock(wraps=agent._jev.helpers.answer)
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	history = await agent.run(max_steps=6)
	assert not fake.errors and history.is_successful()
	assert len(fake.requests) == 2 and predict.await_count == 2 and answer.await_count == 1
	assert agent._jev.usage.roles['summary'].calls == 0
	state = fake.requests[-1]['state']
	assert 'First article' not in state['page']['text'] and 'Second article' in state['page']['text']
	assert answer.await_args is not None
	pages = answer.await_args.args[0]['collected_pages']
	assert 'Second article' in pages[-1]['text']
	if enabled:
		assert 'First article' in state['research']['earlier_views'][0]['excerpt']
		assert 'First article' in pages[0]['text'] and pages[0]['url'] == url and pages[0]['run_id'] == 'sg1'
		assert len(pages) == 2
		assert predict.await_args is not None
		assert any('"scroll_start":' in str(m.content) for m in predict.await_args.args[0])
	else:
		assert 'earlier_views' not in state['research'] and len(pages) == 1


def test_scroll_previews_isolate_runs_and_preserve_explicit_collection(tmp_path):
	from browser_use.agent.jev.research import CaptureStore
	from tests.ci.test_jev_research import observation

	store = CaptureStore(tmp_path, 'test')
	a, b, c, d = (observation('https://example.org/', 'Heading\n' + value) for value in ('Alpha', 'Beta', 'Gamma', 'Delta'))
	a.step, b.step, c.step, d.step = range(1, 5)
	assert store.retain_scroll('sg1', 'page', a, b)
	assert store.available(a)
	state = store.research_state(b, 'sg2')
	assert state is not None
	assert 'earlier_views' not in state
	assert store.retain_scroll('sg1', 'region:other', b, c)
	state = store.research_state(c, 'sg1')
	assert state is not None
	assert [x['excerpt'] for x in state['earlier_views']] == ['Beta']
	assert store.retain_scroll('sg2', 'page', c, d)
	state = store.research_state(d, 'sg2')
	assert state is not None
	assert [x['excerpt'] for x in state['earlier_views']] == ['Gamma']
	assert store.retain_scroll('sg2', 'page', c, d) is None
	assert len(store.records) == 3
	other = d.model_copy(update={'url': 'https://example.org/other'})
	state = store.research_state(other, 'sg2')
	assert state is not None
	assert 'earlier_views' not in state
	assert store.retain_scroll('sg2', 'page', c, other) is None


def test_scroll_preview_keeps_recent_evidence_within_budget(tmp_path):
	from browser_use.agent.jev.research import CaptureStore
	from browser_use.agent.jev.views import NEW_TEXT_MAX_CHARS, PAGE_TEXT_LIMIT
	from tests.ci.test_jev_research import observation

	store = CaptureStore(tmp_path, 'test')
	url = 'https://example.org/'
	first = observation(url, '\n'.join(f'Article {n} ' + 'x' * 110 for n in range(10)))
	second = observation(url, 'Last entry').model_copy(update={'step': 4})
	third = observation(url, 'x' * PAGE_TEXT_LIMIT).model_copy(update={'step': 5})
	fourth = observation(url, 'Next').model_copy(update={'step': 6})
	assert store.retain_scroll('sg1', 'page', first, second)
	assert store.retain_scroll('sg1', 'page', second, third)
	state = store.research_state(third, 'sg1')
	assert state is not None
	views = state['earlier_views']
	assert sum(len(v['excerpt']) for v in views) <= NEW_TEXT_MAX_CHARS
	assert views[-1]['excerpt'] == 'Last entry'
	assert store.records[0].text == first.visible_text
	assert store.retain_scroll('sg1', 'page', third, fourth) is None
	state = store.research_state(fourth, 'sg1')
	assert state is not None
	assert state['scroll_storage_full']
	assert store.available(fourth)
	fifth = observation(url, 'Small').model_copy(update={'step': 7})
	assert store.retain_scroll('sg1', 'page', fourth, fifth) is None
	state = store.research_state(fifth, 'sg1')
	assert state is not None
	assert state['scroll_storage_full']
	assert store.retain_scroll('sg2', 'page', fourth, fifth)


def test_oversized_first_view_keeps_storage_status_on_empty_page(tmp_path):
	from browser_use.agent.jev.decision import build_state
	from browser_use.agent.jev.research import CaptureStore
	from browser_use.agent.jev.views import PAGE_TEXT_LIMIT, SourceDelegateParams, SubgoalRun
	from tests.ci.test_jev_research import observation

	store = CaptureStore(tmp_path, 'test')
	url = 'https://example.org/'
	a = observation(url, 'x' * (PAGE_TEXT_LIMIT + 1))
	b = observation(url, '').model_copy(update={'step': 4})
	run = SubgoalRun(
		id='sg1',
		params=SourceDelegateParams(objective='Read', completion='All seen', reason='Collect', read_across_scroll=True),
		identity='Read',
		max_actions=4,
		started_step=1,
		start_url=url,
		start_site='example.org',
	)
	assert store.retain_scroll(run.id, 'page', a, b) is None
	state = build_state(b, run, 'Read', [], store.research_state(b, run.id))
	assert state['research']['scroll_storage_full'] and not state['research']['collect_available']


def test_internal_collect_keeps_reading_but_a_different_view_does_not(tmp_path):
	from browser_use.agent.jev.research import CaptureStore
	from tests.ci.test_jev_research import observation

	store = CaptureStore(tmp_path, 'test')
	url = 'https://example.org/'
	a = observation(url, 'First')
	b = observation(url, 'Second').model_copy(update={'step': 4})
	c = b.model_copy(update={'step': 5})
	d = observation(url, 'Other object').model_copy(update={'step': 6})
	store.retain_scroll('sg1', 'page', a, b)
	store.continue_reading('sg1', b, c)
	state = store.research_state(c, 'sg1')
	assert state is not None
	assert state['earlier_views'][0]['excerpt'] == 'First'
	store.continue_reading('sg1', c, d)
	state = store.research_state(d, 'sg1')
	assert state is not None
	assert 'earlier_views' not in state


def test_answer_links_keep_full_urls_and_reject_ambiguity(tmp_path):
	from browser_use.agent.jev.helpers import AnswerReply
	from browser_use.agent.jev.research import CaptureStore

	url = 'https://example.org/'
	links = [{'text': f'Item {i}', 'url': f'{url}{i}'} for i in range(1, 18)]
	links.extend([{'text': 'Item 1', 'url': url + 'other'}, {'text': 'Other', 'url': url + 'hidden'}])
	links[16]['url'] += '?query=' + 'x' * 250
	store = CaptureStore(tmp_path, 'test')
	text = '\n'.join(link['text'] for link in links[:17]) + '\nItem 2\nOther things'
	record = store.add(None, 1, {'title': '', 'url': url, 'text': text, 'links': links})
	refs = record.answer_links()
	assert set(refs) == {f'p1.{i}' for i in range(3, 18)}
	assert AnswerReply(text='[[p1.17]]').with_links(refs) == f'Item 17 ({links[16]["url"]})'
	with pytest.raises(ValueError):
		AnswerReply(text='[[p2.17]]').with_links(refs)


@pytest.mark.parametrize('source', ['viewport', 'collect', 'scroll'])
async def test_saved_card_uses_same_reference_for_planner_and_answer(tmp_path, monkeypatch, source):
	from browser_use.agent.jev.context import PlannerContext
	from browser_use.agent.jev.helpers import AnswerReply
	from browser_use.agent.jev.research import Capture, CaptureStore
	from browser_use.agent.jev.snapshot import PageFrame
	from browser_use.agent.jev.trace import JevTrace
	from browser_use.agent.jev.views import Candidate
	from tests.ci.test_jev_research import observation

	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	url = 'https://example.org/catalog'
	dest = url + '/walnut'
	obs = observation(url, 'Home\nWalnut\nSolid wood')
	obs.links = [{'text': 'Home', 'url': url}, {'text': 'Walnut Solid wood', 'url': dest}]
	obs.candidates['CLICK'] = [Candidate(key='7', kind='element', role='link', name='Walnut', href=dest)]
	store = CaptureStore(tmp_path, 'test')
	page = {'title': 'Catalog', 'url': url, 'links': obs.links, 'text': obs.visible_text}
	if source == 'scroll':
		after = obs.model_copy(update={'step': obs.step + 1, 'visible_text': 'Next card'})
		saved = store.retain_scroll('sg1', 'page', obs, after)
		assert saved is not None
	elif source == 'collect':
		agent = make_agent(
			'Read',
			[],
			JevSettings(
				jev_api_key='local-test', context_mode='aligned', screenshot_policy='smart', trace_path=tmp_path / 'collect.jsonl'
			),
		)
		assert agent._jev is not None
		agent.state.n_steps = obs.step
		agent._jev.last_observation = obs
		agent._jev.captures = store
		monkeypatch.setattr(agent._jev.helpers, 'summary', AsyncMock(return_value='Walnut'))
		await agent._jev.collect(agent.browser_session)
		(saved,) = store.records
	else:
		saved = store.add(None, obs.step, page, summarize=False, observation=obs)
	record = Capture.model_validate_json(store.path(saved).read_text(encoding='utf-8'))
	assert record.links == obs.links
	assert record.link_titles == {'p1.2': 'Walnut'}
	assert record.answer_links()['p1.1'] == obs.links[0]
	assert AnswerReply(text='[[p1.2]]').with_links(record.answer_links()) == f'Walnut ({dest})'
	message = PlannerContext().render(
		'request',
		'state',
		PageFrame('browser', 'viewport', None),
		run=None,
		handback=None,
		captures=[record],
		trace=JevTrace(tmp_path / 'trace.jsonl', 'test'),
		step=obs.step + 1,
	)
	assert '"link_refs":' in message and '"p1.2":"Walnut"' in message


@pytest.mark.parametrize(
	'conflict',
	[
		'other_url',
		'other_title',
		'repeated',
		'previous_step',
		'changed_view',
		'no_candidate',
		'changed_links',
		'truncated_href',
		'duplicate_url',
	],
)
def test_saved_card_skips_unconfirmed_titles(tmp_path, conflict):
	from browser_use.agent.jev.research import CaptureStore
	from browser_use.agent.jev.views import Candidate
	from tests.ci.test_jev_research import observation

	url = 'https://example.org/catalog'
	dest = url + '/walnut'
	obs = observation(url, 'Walnut\nSolid wood' + ('\nWalnut' if conflict == 'repeated' else ''))
	obs.links = [{'text': 'Walnut Solid wood', 'url': dest}]
	if conflict == 'truncated_href':
		dest = dest.ljust(200, 'x')
		obs.links[0]['url'] = dest
	if conflict == 'duplicate_url':
		obs.links.append({'text': 'More details', 'url': dest})
	link = Candidate(key='7', kind='element', role='link', name='Walnut', href=dest)
	obs.candidates['CLICK'] = [] if conflict == 'no_candidate' else [link]
	if conflict == 'other_url':
		obs.candidates['CLICK'].append(link.model_copy(update={'key': '8', 'href': url + '/another'}))
	if conflict == 'other_title':
		obs.candidates['CLICK'].append(link.model_copy(update={'key': '8', 'name': 'Solid wood'}))
	page = {'title': 'Catalog', 'url': url, 'links': obs.links, 'text': obs.visible_text}
	if conflict == 'changed_links':
		obs.links = []
	if conflict == 'changed_view':
		obs.visible_text += '\nMore'
	step = obs.step + 1 if conflict == 'previous_step' else obs.step
	record = CaptureStore(tmp_path, 'test').add(None, step, page, summarize=False, observation=obs)
	assert not record.answer_links()
	assert 'link_titles' not in record.model_dump()


async def test_rich_body_uses_the_editor_paste_handler(httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'Rich')
	url = serve_page(
		httpserver,
		'/write',
		"""
		<div aria-label="Body" contenteditable="true" role="textbox" style="height:200px"></div>
		<script>
		document.querySelector('div').onpaste = function(event) {
			event.preventDefault();
			this.innerHTML = event.clipboardData.getData('text/html');
		};
		</script>""",
	)
	fake = FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': 'Body'}, {'operation': 'STEP_DONE'}])
	blocks = [
		{
			'spans': [
				{'text': 'Plain '},
				{'text': 'Strong', 'bold': True, 'italic': True, 'font_family': '楷体', 'font_size_pt': 15, 'color': '#ff6600'},
			]
		},
		{'kind': 'bullet', 'spans': [{'text': 'First'}]},
		{'kind': 'bullet', 'spans': [{'text': '<img src=x>'}]},
	]
	agent = make_agent(
		f'Visit {url} and type Plain Strong with emphasis, then a list.',
		[subgoal('Fill Body', 'Text present', formatted_body=blocks, requires_action=True), finish()],
		settings(httpserver, tmp_path),
	)
	history = await agent.run(max_steps=6)
	assert not fake.errors and history.is_successful()
	assert len(fake.requests) == 2
	assert agent._jev is not None
	assert 'paste_body' in agent._jev.task_actions[0].bu_action
	assert agent._jev.task_actions[0].verified is True
	assert '<img src=x>' in fake.requests[-1]['state']['page']['text']
	obs = agent._jev.last_observation
	assert obs is not None
	editor_format = obs.editor_format
	assert editor_format is not None
	assert all(t in editor_format for t in ('Strong', 'bold', 'italic', 'First', '楷体', '20px', 'orange'))
	assert 'formatted_body' in json.dumps(agent.PlannerAgentOutput.model_json_schema())


async def test_source_saves_viewports_without_unseen_dom_text(httpserver, tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_EXECUTION_FEEDBACK', '1')
	url = serve_page(
		httpserver,
		'/long-article',
		'<article><div style="height:110vh">Earlier introduction</div>'
		'<p>Visible continuation</p><div style="height:180vh"></div><p>Additional rendered detail</p></article>',
	)
	fake = FakeJev(httpserver, [{'operation': 'SCROLL_DOWN', 'target': 'whole page'}, {'operation': 'STEP_DONE'}])
	agent = make_agent(
		f'Read the article at {url}.',
		[
			subgoal('Read the article', 'The visible text is known', read_across_scroll=True),
			planner_action('finish', success=True, reason='Read', unverified_requirements=[]),
		],
		settings(httpserver, tmp_path),
	)
	assert agent._jev is not None
	answer = AsyncMock(wraps=agent._jev.helpers.answer)
	monkeypatch.setattr(agent._jev.helpers, 'answer', answer)
	history = await agent.run(max_steps=6)
	assert not fake.errors and history.is_successful()
	assert len(fake.requests) == 2 and agent._jev.usage.roles['summary'].calls == 0
	request = fake.requests[-1]
	assert 'Visible continuation' in request['state']['page']['text']
	assert 'Additional rendered detail' not in json.dumps(request, ensure_ascii=False)
	assert answer.await_args is not None
	pages = answer.await_args.args[0]['collected_pages']
	assert any('Earlier introduction' in page['text'] for page in pages)
	assert any('Visible continuation' in page['text'] for page in pages)
	assert all('Additional rendered detail' not in page['text'] for page in pages)


def test_rich_styles_accept_only_typed_values():
	from browser_use.agent.jev.views import TextSpan

	for invalid in ({'color': 'url(x)'}, {'font_size_pt': -1}, {'font_family': 'Arial"; background: url(x)'}):
		with pytest.raises(ValidationError):
			TextSpan.model_validate({'text': 'Hello', **invalid})


async def test_styled_readback_tracks_the_right_occurrence(jev_browser, httpserver):
	from browser_use.agent.jev import state
	from browser_use.agent.jev.views import TextBlock, TextSpan
	from tests.ci.jev_support import browser_eval

	url = serve_page(
		httpserver,
		'/styles',
		'<div id="ed" role="textbox" contenteditable="true">same<span style="color:#ff6600">sa<i>me</i></span></div>',
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	node = next(n for n in summary.dom_state.selector_map.values() if n.attributes.get('id') == 'ed')
	blocks = [TextBlock(spans=[TextSpan(text='same'), TextSpan(text='same', color='#ff6600')])]
	assert await state.read_formatted_input(jev_browser, node, blocks) == ('samesame', True)
	await browser_eval(jev_browser, """document.getElementById('ed').innerHTML='<span style="color:#ff6600">same</span>same'""")
	assert await state.read_formatted_input(jev_browser, node, blocks) == ('samesame', False)
	await browser_eval(jev_browser, """document.getElementById('ed').textContent='samesame'""")
	assert await state.read_formatted_input(jev_browser, node, blocks) == ('samesame', False)


async def test_paste_refuses_a_changed_editor_and_ignores_unhandled_paste(jev_browser, httpserver):
	from browser_use.agent.jev import state
	from browser_use.agent.jev.views import TextBlock, TextSpan
	from tests.ci.jev_support import browser_eval

	url = serve_page(
		httpserver,
		'/guard',
		"""
		<div id="ed" role="textbox" contenteditable="true" aria-label="Body" style="height:100px"></div>
		<script>window.pastes=0; document.addEventListener('paste', () => window.pastes++);</script>
	""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	node = next(n for n in summary.dom_state.selector_map.values() if n.attributes.get('id') == 'ed')
	blocks = [TextBlock(spans=[TextSpan(text='New content')])]
	assert not await state.paste_empty_editor(jev_browser, node, blocks)
	assert await browser_eval(jev_browser, 'window.pastes') == 1
	assert await browser_eval(jev_browser, "document.getElementById('ed').innerText") == ''
	await browser_eval(jev_browser, """document.getElementById('ed').textContent='Other draft'""")
	assert not await state.paste_empty_editor(jev_browser, node, blocks)
	assert await browser_eval(jev_browser, 'window.pastes') == 1
	assert await browser_eval(jev_browser, "document.getElementById('ed').innerText") == 'Other draft'


async def test_listener_ids_deep_and_legacy_paths_are_equivalent():
	from types import SimpleNamespace
	from unittest.mock import AsyncMock, Mock

	from browser_use.dom.service import DomService

	service = Mock(spec=DomService, logger=Mock())
	for deep in (True, False):
		if deep:
			result = {
				'result': {
					'objectId': 'array',
					'deepSerializedValue': {
						'value': [
							{'type': 'node', 'value': {'backendNodeId': 7}},
							{'type': 'node', 'value': {'backendNodeId': 11}},
						]
					},
				}
			}
			replies = [result]
		else:
			replies = [ValueError('Invalid parameters: serializationOptions'), {'result': {'objectId': 'array'}}]
		runtime = SimpleNamespace(
			evaluate=AsyncMock(side_effect=replies),
			getProperties=AsyncMock(
				return_value={'result': [{'name': '0', 'value': {'objectId': 'a'}}, {'name': '1', 'value': {'objectId': 'b'}}]}
			),
			releaseObject=AsyncMock(),
		)
		describe = AsyncMock(side_effect=[{'node': {'backendNodeId': i}} for i in (7, 11)])
		send = SimpleNamespace(Runtime=runtime, DOM=SimpleNamespace(describeNode=describe))
		session = SimpleNamespace(session_id='session', cdp_client=SimpleNamespace(send=send))
		ids, _ = await DomService._detect_js_click_listeners(service, session)
		assert ids == {7, 11}
		assert describe.await_count == (0 if deep else 2)
		runtime.releaseObject.assert_awaited_once()


def test_only_aligned_matching_viewports_can_be_saved(tmp_path):
	from types import SimpleNamespace
	from unittest.mock import Mock

	from browser_use.agent.jev.finish_evidence import FinishEvidence
	from browser_use.agent.jev.research import CaptureStore
	from browser_use.agent.jev.service import JevExecutor

	url = 'https://example.org/source'
	frame = SimpleNamespace(
		jev_viewport={'target_id': 'tab', 'url': url, 'document': 42.0, 'links': []},
		title='Source',
		url=url,
		state_error=None,
		jev_alignment_drift=None,
	)
	executor = Mock(
		spec=JevExecutor,
		_routed_observation=frame,
		last_observation=None,
		planner_context=SimpleNamespace(page=(url, 'Source material')),
		save_current=True,
		_routed_target=(1, 'tab'),
		step=2,
		_first_capture=0,
		_finish_evidence=FinishEvidence(),
		captures=CaptureStore(tmp_path, 'test'),
		trace=SimpleNamespace(write=lambda *args, **kwargs: None),
	)
	assert JevExecutor._retain_viewport(executor)
	executor._routed_target = (2, 'tab')
	frame.jev_alignment_drift = {'text': 'changed'}
	assert JevExecutor._retain_viewport(executor)
	frame.jev_alignment_drift = None
	frame.url = url + '/changed'
	assert JevExecutor._retain_viewport(executor)
	assert executor.captures.records == []
	assert executor._finish_evidence.retained is None
	frame.url = url
	assert JevExecutor._retain_viewport(executor) is None
	assert JevExecutor._retain_viewport(executor) is None
	assert len(executor.captures.records) == 1
	assert executor._finish_evidence.retained == (2, executor.captures.records[0].id)


def test_source_and_rich_body_schemas_stay_local_to_opted_in_agents(httpserver, tmp_path, monkeypatch):
	from tests.ci.test_jev_agent_integration import action_names

	opts = settings(httpserver, tmp_path)
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	reader = make_agent('Read', [], opts)
	assert action_names(reader._planner_output_format()) == {'delegate_subgoal', 'edit_rich_text', 'finish'}
	assert action_names(reader.PlannerDoneAgentOutput) == {'finish'}
	reader_schema = json.dumps(reader._planner_output_format().model_json_schema())
	assert 'read_across_scroll' in reader_schema and 'save_current' in reader_schema
	assert 'source_body' not in reader_schema

	monkeypatch.setenv('JEV_COST_PILOT', 'RichSource')
	writer = make_agent('Write', [], opts, tools=reader.tools)
	writer_schema = json.dumps(writer._planner_output_format().model_json_schema())
	assert 'source_body' in writer_schema
	assert 'save_current' not in writer_schema and 'read_across_scroll' not in writer_schema

	monkeypatch.delenv('JEV_COST_PILOT')
	ordinary = make_agent('Default', [], opts, tools=writer.tools)
	ordinary_schema = json.dumps(ordinary._planner_output_format().model_json_schema())
	assert all(field not in ordinary_schema for field in ('source_body', 'save_current', 'read_across_scroll'))
	assert 'paste_body' not in action_names(ordinary.AgentOutput)
	off = make_agent('Native', [], None, tools=writer.tools)
	assert not {'delegate_subgoal', 'edit_rich_text', 'finish', 'paste_body'} & action_names(off.AgentOutput)


@pytest.mark.parametrize(
	'pilot,mode,feedback,recovery,expected',
	[
		('Source', 'aligned', '1', '0', (True, False)),
		('Source', 'aligned', '0', '1', (False, True)),
		('Source', 'aligned', '1', '1', (True, True)),
		('RichSource', 'aligned', '1', '1', (True, False)),
		('Source', 'legacy', '1', '1', (False, False)),
		('Source', 'aligned', '0', '0', (False, False)),
	],
)
def test_execution_experiment_isolation(httpserver, tmp_path, monkeypatch, pilot, mode, feedback, recovery, expected):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	monkeypatch.setenv('JEV_EXECUTION_FEEDBACK', feedback)
	monkeypatch.setenv('JEV_FINISH_RECOVERY', recovery)
	opts = settings(httpserver, tmp_path).model_copy(update={'context_mode': mode})
	agent = make_agent('Check', [], opts)
	assert agent._jev is not None
	assert (agent._jev.execution_feedback, agent._jev.finish_recovery) == expected
	config = next(
		e
		for line in (tmp_path / 'trace.jsonl').read_text(encoding='utf-8').splitlines()
		if (e := json.loads(line))['event'] == 'run_config'
	)
	assert (config['execution_feedback'], config['finish_recovery']) == expected
