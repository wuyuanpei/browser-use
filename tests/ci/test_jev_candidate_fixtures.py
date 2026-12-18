from pathlib import Path
from types import SimpleNamespace

from browser_use.agent.jev.state import observe
from browser_use.agent.jev.views import JevSettings
from browser_use.benchmark import server
from browser_use.benchmark.tasks import VERSION, task_catalog
from tests.ci.jev_support import browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401


async def test_visual_cards_plain_names_are_only_in_the_illustrations(jev_browser, httpserver):
	fixture = Path(__file__).resolve().parents[2] / 'browser_use/benchmark/static/fixture.html'
	httpserver.expect_request('/fixture.html').respond_with_data(fixture.read_bytes(), content_type='text/html; charset=utf-8')
	await jev_browser.navigate_to(httpserver.url_for('/fixture.html') + '?scenario=visual-cards-plain')
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	observation = await observe(jev_browser, summary, JevSettings(), 1)
	buttons = observation.candidates['CLICK']
	assert len(buttons) == 3
	assert buttons[0].name == 'View stay' and buttons[0].role == 'button'
	assert all(
		(button.name, button.role, button.context) == (buttons[0].name, buttons[0].role, buttons[0].context) for button in buttons
	)

	text, title, attributes, pictures = await browser_eval(
		jev_browser,
		"""[
			document.body.textContent,
			document.title,
			[...document.querySelectorAll('*')].flatMap(element => [...element.attributes]
				.filter(attribute => /^(aria-|title$|alt$)/.test(attribute.name)).map(attribute => attribute.value)),
			[...document.querySelectorAll('main canvas')].map(canvas => canvas.toDataURL()),
		]""",
	)
	for name in ('Amber Cottage', 'Sage House', 'Harbor Loft'):
		assert name not in text and name not in title and name not in observation.visible_text
		assert not any(name in value for value in attributes)
	assert len(pictures) == len(set(pictures)) == 3
	await browser_eval(jev_browser, 'document.querySelectorAll("main button")[1].click()')
	assert await browser_eval(jev_browser, 'document.querySelector(".detail-copy h1").innerText') == 'Sage House'


async def test_hidden_textarea_duplicates_do_not_become_candidates(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/hidden-duplicates',
		"""
		<style>
			textarea { position: absolute; top: 30px; left: 30px; width: 250px; }
			#hidden-by-parent { left: 300px; }
			#clone { left: 570px; }
		</style>
		<textarea id="visible" aria-label="Search"></textarea>
		<div style="opacity: 0"><textarea id="hidden-by-parent" aria-label="Search"></textarea></div>
		<textarea id="clone" aria-label="Search" aria-hidden="true" tabindex="-1" style="opacity: 0.00001"></textarea>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	observation = await observe(jev_browser, summary, JevSettings(), 1)
	fields = observation.candidates['TYPE_TEXT']
	assert [summary.dom_state.selector_map[field.index].attributes['id'] for field in fields] == ['visible']


def test_candidate_fixture_tasks_are_available_in_baseline_and_free_modes(monkeypatch):
	expected = {
		'114_visual_cards_plain': ('visual-cards-plain', 'Open the Sage House stay.'),
		'115_scroll_panel': ('scroll-panel', 'Check the Rooftop terrace option in Filters and leave it checked.'),
		'116_dense': ('dense', 'Open the archive ledger and leave it open.'),
	}
	registered = {task['id']: task for task in task_catalog(server.ORIGIN) if task['id'] in expected}
	assert registered.keys() == expected.keys()
	monkeypatch.setattr(server, 'BASELINE', None)
	monkeypatch.setattr(server, 'CHROME', None)
	monkeypatch.setattr(server, 'AGENT', None)
	monkeypatch.setattr(server, 'runtime_settings', lambda *args, **kwargs: object())
	opened = []

	def open_run(url, goal, settings, *, scenario, **kwargs):
		opened.append((url, goal, scenario))
		return SimpleNamespace(snapshot=lambda: {}, close=lambda: None)

	monkeypatch.setattr(server, 'BrowserUseRun', open_run)
	for task_id, (scenario, goal) in expected.items():
		task = registered[task_id]
		assert task['version'] == VERSION
		assert task['url'] == f'{server.ORIGIN}/fixture.html?scenario={scenario}'
		assert task['goal'] == goal
		server.command('reset', {'scenario': scenario, 'goal': goal})
		assert opened[-1] == (task['url'], goal, scenario)


async def test_form_rows_and_unlabeled_toolbar_controls(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/form-context',
		"""
		<ul><li><label><input type="checkbox" id="decision"></label>
			<span>法规性决定</span><button type="button">展开</button></li></ul>
		<div class="el-form-item"><label>标题</label><div><button id="title">请选择</button></div></div>
		<div class="el-form-item"><label>全文</label><div><button id="body">请选择</button></div></div>
		<div role="toolbar"><button>字号</button>
			<button id="icon"><svg width="16" height="16"><path d="M0 0h16v16z"></path></svg></button>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	observation = await observe(jev_browser, summary, JevSettings(), 1)
	fields = {
		summary.dom_state.selector_map[field.index].attributes.get('id'): field
		for field in observation.candidates['CLICK']
		if field.index is not None
	}
	assert fields['decision'].name == '法规性决定'
	assert fields['title'].context['row'] == '标题'
	assert fields['body'].context['row'] == '全文'
	assert fields['icon'].context['unlabeled'] == 'icon'
	assert fields['icon'].context['item_position'] == '2 of 2'
