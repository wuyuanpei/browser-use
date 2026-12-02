import time
from unittest.mock import AsyncMock

import pytest
from werkzeug.wrappers import Response

from browser_use import Tools
from browser_use.agent.jev import state
from browser_use.agent.jev.views import JevChecks
from browser_use.browser.events import ScrollEvent
from browser_use.browser.views import BrowserError
from tests.ci.jev_support import FakeJev, browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_executor import _VisionJev, close_driver, routed, start_stage


async def indexed_nodes(browser):
	summary = await browser.get_browser_state_summary(include_screenshot=False)
	return {
		node.attributes['id']: (index, node) for index, node in summary.dom_state.selector_map.items() if 'id' in node.attributes
	}


async def test_spa_delegated_controls_remain_selectable_with_many_listeners(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/spa',
		"""
		<div id="react" style="width:100px">查看全部评价</div>
		<span id="pointer" style="display:inline-block;cursor:pointer;width:100px;height:24px">查看全部问答</span>
		<div id="background" style="width:100%;height:100vh;cursor:pointer">Background</div>
		<output id="output"></output>
		<script>
			const background = document.getElementById('background');
			for (let i=0; i<155; i++) background.appendChild(document.createElement('span')).addEventListener('click', () => {});
			const react = document.getElementById('react'), pointer = document.getElementById('pointer');
			react.__reactProps$test = {onClick() { output.textContent += 'React'; }};
			document.addEventListener('click', e => {
				if (e.target === pointer) output.textContent += 'Pointer';
				e.target.__reactProps$test?.onClick();
			});
		</script>""",
	)
	await jev_browser.navigate_to(url)
	nodes = await indexed_nodes(jev_browser)
	assert nodes['react'][1].has_js_click_listener and nodes['pointer'][1].has_js_click_listener
	assert 'background' not in nodes or not nodes['background'][1].has_js_click_listener
	for key in ('react', 'pointer'):
		result = await Tools().registry.execute_action('click', {'index': nodes[key][0]}, browser_session=jev_browser)
		assert not result.error
	assert await browser_eval(jev_browser, 'output.textContent') == 'ReactPointer'


async def test_inherited_contenteditable_keeps_cjk_and_clear_selection_in_cell(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/editor',
		"""
		<div id="editor" contenteditable="true">
		<p id="outside">写好故事的三个关键点</p>
		<table><tr><td id="cell" tabindex="0" style="min-width:200px;height:30px"><br></td><td>同一行</td></tr></table>
		</div>
		<script>
			editor.addEventListener('keydown', e => {
				if (e.keyCode === 0 || e.key === 'Backspace')
					setTimeout(() => document.getSelection().collapse(outside, outside.childNodes.length), 0);
			});
		</script>""",
	)
	await jev_browser.navigate_to(url)
	index, _ = (await indexed_nodes(jev_browser))['cell']
	for value, clear in [('人物要立住', True), ('人物立体', True), ('鲜明', False)]:
		result = await Tools().registry.execute_action(
			'input', {'index': index, 'text': value, 'clear': clear}, browser_session=jev_browser
		)
		assert not result.error
	assert await browser_eval(jev_browser, '[cell.textContent, outside.textContent]') == ['人物立体鲜明', '写好故事的三个关键点']


async def test_input_collects_phase_metadata_for_plain_and_rich_fields(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/input-diagnostics',
		'<input id="plain" aria-label="Plain" value="old">'
		'<div id="editor" role="textbox" aria-label="Rich" contenteditable="true">before</div>',
	)
	await jev_browser.navigate_to(url)
	jev_browser._record_action_diagnostics = True
	nodes = await indexed_nodes(jev_browser)
	tools = Tools()
	for key, before, clear_path, action_path in (
		('plain', 'old', 'value', 'keyboard_events'),
		('editor', 'before', 'keyboard_select_all', 'replace_selection'),
	):
		result = await tools.registry.execute_action(
			'input', {'index': nodes[key][0], 'text': 'new'}, browser_session=jev_browser
		)
		assert not result.error and result.metadata
		assert result.metadata['value_before'] == before
		assert result.metadata.get('value_after_clear') == ('' if key == 'plain' else None)
		assert result.metadata['value_after'] == 'new'
		assert result.metadata['clear_path'] == clear_path
		assert result.metadata['action_path'] == action_path
		assert result.metadata['focused_element']['id'] == key
		assert result.metadata['scroll_into_view_succeeded']
		if key == 'editor':
			assert result.metadata['selection_length'] == len(before)


async def test_controlled_editor_replaces_its_keyboard_selection(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/controlled-replacement',
		"""
		<div id="editor" contenteditable="true">原有正文</div>
		<script>
			const editor = document.getElementById('editor');
			let value = editor.textContent, start = value.length, end = value.length;
			editor.addEventListener('keydown', event => {
				if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'a') {
					start = 0;
					end = value.length;
				}
			});
			editor.addEventListener('beforeinput', event => {
				if (!['insertText', 'deleteContentBackward'].includes(event.inputType)) return;
				event.preventDefault();
				if (event.inputType === 'deleteContentBackward' && start === end) start = Math.max(0, start - 1);
				const incoming = event.data || '';
				value = value.slice(0, start) + incoming + value.slice(end);
				editor.textContent = value;
				start += incoming.length;
				end = start;
				document.getSelection().collapse(editor.firstChild || editor, start);
			});
		</script>
		""",
	)
	await jev_browser.navigate_to(url)
	index, _ = (await indexed_nodes(jev_browser))['editor']
	result = await Tools().registry.execute_action(
		'input', {'index': index, 'text': '新的正文', 'clear': True}, browser_session=jev_browser
	)
	assert not result.error
	assert await browser_eval(jev_browser, 'document.getElementById("editor").innerText') == '新的正文'


@pytest.mark.parametrize('commit', [True, False])
async def test_date_edit_commits_without_submitting_and_detects_rollback(jev_browser, httpserver, tmp_path, monkeypatch, commit):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<form><div class="el-date-editor"><input id="date" aria-label="公布日期" value="2020-01-01"></div>
			<button type="submit">保存</button></form>
		<button type="button" id="leave">离开</button>
		<script>
			const field = document.getElementById('date');
			window.commits = 0;
			window.submissions = 0;
			window.submitClicks = 0;
			field.value = '2020-02-02';
			let accepted = field.value;
			field.addEventListener('keydown', event => {
				if (event.key === 'Enter') { accepted = field.value; window.commits += 1; }
			});
			field.addEventListener('blur', () => field.value = accepted);
			field.form.addEventListener('submit', event => { event.preventDefault(); window.submissions += 1; });
			field.form.querySelector('button').addEventListener('click', () => { window.submitClicks += 1; });
		</script>
		""",
	)
	run = executor.runs[-1]
	run.params.may_submit = False
	run.params.inputs = '2025-08-11'
	fake = FakeJev(
		httpserver,
		[{'operation': 'TYPE_TEXT', 'target': '公布日期'}, {'operation': 'CLICK', 'target': '离开'}, {'operation': 'STEP_DONE'}],
	)
	if not commit:
		monkeypatch.setattr(state, 'commit_date_input', AsyncMock(return_value=True), raising=False)
	try:
		await routed(agent)
		await routed(agent)
		await routed(agent)
		assert not fake.errors
		evidence = await browser_eval(
			jev_browser, '[window.commits, window.submissions, window.submitClicks, document.getElementById("date").value]'
		)
		assert evidence == ([1, 0, 0, '2025-08-11'] if commit else [0, 0, 0, '2020-02-02'])
		assert run.actions[0].verified is commit
		assert run.handback and run.handback.reason == ('step_done' if commit else 'action_error')
		if not commit:
			assert run.handback.reverted_inputs == ['[公布日期]']
	finally:
		await close_driver(agent)


async def test_draft_editor_enter_adds_list_item_with_publish_button_on_page(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		goal='填写草稿中的无序列表，不要发布。',
		checks=JevChecks(risky_action='record', submit='record'),
		body="""
		<div id="editor" role="textbox" aria-label="正文" contenteditable="true"><ul><li><br></li></ul></div>
		<button type="button" onclick="window.published = true">发布</button>
		<script>editor.focus(); document.getSelection().collapse(editor.querySelector('li'), 0);</script>
		""",
	)
	executor.settings.poc_mode = True
	executor.helpers.text = AsyncMock(return_value='人物要立住')
	fake = FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': '正文'}, {'operation': 'PRESS_ENTER'}])
	try:
		assert (await routed(agent)).model_output is not None
		assert not fake.errors
		assert await browser_eval(jev_browser, "editor.querySelector('li').textContent") == '人物要立住'
		result = await routed(agent)
		assert not fake.errors
		assert result.model_output is not None, executor.runs[-1].handback
		assert await browser_eval(jev_browser, "editor.querySelectorAll('li').length") == 2
		assert await browser_eval(jev_browser, 'window.published === true') is False
		assert not fake.errors
	finally:
		await close_driver(agent)


@pytest.mark.parametrize('restore_old_text', [False, True])
async def test_replace_text_requires_the_entire_editor_value(jev_browser, httpserver, tmp_path, restore_old_text):
	restore = (
		"""
		<script>
			editor.addEventListener('beforeinput', event => {
				if (event.inputType !== 'insertText' || !event.data) return;
				event.preventDefault();
				editor.textContent = '旧正文' + event.data;
			});
		</script>
	"""
		if restore_old_text
		else ''
	)
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body='<div id="editor" role="textbox" aria-label="正文" contenteditable="true">旧正文</div>' + restore,
	)
	run = executor.runs[-1]
	run.params.text_mode = 'replace'
	executor.helpers.text = AsyncMock(return_value='写好故事的三个')
	fake = FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': '正文'}, {'operation': 'STEP_DONE'}])
	try:
		assert (await routed(agent)).model_output is not None
		await routed(agent)
		assert not fake.errors
		expected = '旧正文写好故事的三个' if restore_old_text else '写好故事的三个'
		assert await browser_eval(jev_browser, 'editor.innerText') == expected
		(record,) = run.executed_actions
		assert record.verified is not restore_old_text
		assert record.applied is not restore_old_text
		assert run.handback and run.handback.reason == ('action_error' if restore_old_text else 'step_done')
	finally:
		await close_driver(agent)


async def test_click_distinguishes_modal_sticky_bar_and_label_overlay(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/overlay',
		"""
		<style>body{height:2000px} #hidden{position:absolute;left:80px;top:120px}
		#sticky{position:fixed;top:0;height:60px;width:100%;z-index:8;background:#aaa}</style>
		<button id="hidden" onclick="window.hiddenClicked=true">Under modal</button>
		<div id="modal" role="dialog" style="display:none;position:fixed;left:0;top:70px;width:480px;height:420px;z-index:99;background:white">
		添加星标联系人</div>
		<div id="sticky"></div>
		<button id="below" style="position:absolute;top:320px" onclick="window.belowClicked=true">Under sticky bar</button>
		<label style="position:absolute;top:440px"><input type="checkbox" id="check">同意<span
		 style="position:absolute;inset:0"></span></label>
		<div id="ripple" style="display:none;position:absolute;top:440px;left:0;width:38px;height:26px;z-index:2;opacity:0"></div>""",
	)
	await jev_browser.navigate_to(url)
	nodes = await indexed_nodes(jev_browser)
	watchdog = jev_browser._default_action_watchdog
	await browser_eval(jev_browser, 'document.getElementById("modal").style.display = "block"')
	with pytest.raises(BrowserError, match='添加星标联系人'):
		await watchdog._click_element_node_impl(nodes['hidden'][1])
	assert await browser_eval(jev_browser, 'Boolean(window.hiddenClicked)') is False
	await browser_eval(jev_browser, 'document.getElementById("modal").remove(); window.scrollTo(0,300); true')
	await watchdog._click_element_node_impl(nodes['below'][1])
	assert await browser_eval(jev_browser, 'Boolean(window.belowClicked)') is True
	await browser_eval(
		jev_browser,
		"""ripple.style.display = 'block';
		check.addEventListener('click', e => window.trustedCheckboxClick = e.isTrusted); true""",
	)
	await watchdog._click_element_node_impl(nodes['check'][1])
	assert await browser_eval(jev_browser, '[check.checked, window.trustedCheckboxClick]') == [True, False]


async def test_scroll_timeout_checks_movement_before_fallback(jev_browser, httpserver, monkeypatch):
	url = serve_page(httpserver, '/scroll', '<div style="height:2400px"></div>')
	await jev_browser.navigate_to(url)
	cdp = await jev_browser.get_or_create_cdp_session()
	input_api = type(cdp.cdp_client.send.Input)

	async def lost_ack(*args, **kwargs):
		await browser_eval(jev_browser, 'window.scrollTo(0,600)')
		raise TimeoutError

	monkeypatch.setattr(input_api, 'synthesizeScrollGesture', lost_ack)
	event = ScrollEvent(direction='down', amount=600)
	await jev_browser._default_action_watchdog.on_ScrollEvent(event)
	assert await browser_eval(jev_browser, 'scrollY') == 600

	url = serve_page(
		httpserver,
		'/inner',
		"""
		<div id="panel" style="position:fixed;inset:20%;overflow:auto"><div style="height:2000px"></div></div>""",
	)
	await jev_browser.navigate_to(url)

	async def no_movement(*args, **kwargs):
		return {}

	monkeypatch.setattr(input_api, 'synthesizeScrollGesture', no_movement)
	await jev_browser._default_action_watchdog.on_ScrollEvent(event)
	assert await browser_eval(jev_browser, 'panel.scrollTop') == 600


async def test_slow_popup_is_ready_at_the_end_of_the_click(jev_browser, httpserver):
	def delayed(request):
		time.sleep(0.5)
		return Response('<body>Loaded form</body>', mimetype='text/html')

	httpserver.expect_request('/slow').respond_with_handler(delayed)
	url = serve_page(httpserver, '/link', '<a id="link" target="_blank" href="/slow">Open</a>')
	await jev_browser.navigate_to(url)
	index, _ = (await indexed_nodes(jev_browser))['link']
	result = await Tools().registry.execute_action('click', {'index': index}, browser_session=jev_browser)
	assert not result.error
	assert await browser_eval(jev_browser, 'document.body.innerText') == 'Loaded form'


async def test_dispatch_drops_recycled_label_and_allows_counter_change(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body='<button id="row">会议邮件</button><button id="inbox">收件箱 (3)</button>',
	)
	FakeJev(httpserver, [{'operation': 'CLICK', 'target': '会议邮件'}, {'operation': 'CLICK', 'target': '收件箱 (3)'}])
	try:
		assert (await routed(agent, execute=False)).model_output
		await browser_eval(jev_browser, "row.textContent = '广告推广'")
		blocked = await executor.on_dispatch(agent)
		assert blocked is not None and blocked.error is not None and blocked.error.startswith('The click target text changed')
		assert (await routed(agent, execute=False)).model_output
		await browser_eval(jev_browser, "inbox.textContent = '收件箱 (4)'")
		assert await executor.on_dispatch(agent) is None
		assert executor.pending_record is not None and executor.pending_record.status == 'dispatched'
	finally:
		await close_driver(agent)


async def test_later_http_413_degrades_only_the_failed_image_decision(jev_browser, httpserver, tmp_path):
	fake = _VisionJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': 'Enable'},
			{'operation': 'CLICK', 'target': 'Reset'},
			{'operation': 'STEP_DONE'},
		],
	)
	agent, executor, _ = await start_stage(jev_browser, httpserver, tmp_path, screenshot_policy='always')
	try:
		assert (await routed(agent)).model_output
		httpserver.expect_oneshot_request(
			'/v1/systemone', method='POST', headers={'TypeSafe-Danger-Zone-Images': 'true'}
		).respond_with_data(status=413)
		assert (await routed(agent)).model_output
		assert not (await routed(agent)).model_output
		assert executor.runs[-1].handback is not None and executor.runs[-1].handback.reason == 'step_done'
		assert not fake.errors
		assert [
			(request.mimetype, reply.status_code) for request, reply in httpserver.log if request.path == '/v1/systemone'
		] == [
			('multipart/form-data', 200),
			('multipart/form-data', 413),
			('application/json', 200),
			('multipart/form-data', 200),
		]
		usage = executor.usage_by_role()['system1']
		assert usage['vision_rejections'] == 1 and usage['vision_disabled'] is None
	finally:
		await close_driver(agent)


async def test_counter_changes_do_not_hide_a_stalled_control(jev_browser, httpserver, tmp_path):
	body = """<button onclick="document.querySelector('output').textContent = 'Online ' + (++n)">Refresh</button>
<output>Online 101</output><script>let n = 101;</script>"""
	agent, executor, _ = await start_stage(jev_browser, httpserver, tmp_path, body=body)
	fake = FakeJev(httpserver, [{'operation': 'CLICK', 'target': 'Refresh'}] * 2)
	try:
		for _ in range(2):
			assert (await routed(agent)).model_output is not None
		assert (await routed(agent)).model_output is None
		run = executor.runs[-1]
		assert run.handback and run.handback.reason == 'no_effect'
		assert len(run.executed_actions) == 2 and all(action.page_changed for action in run.executed_actions)
		assert await browser_eval(jev_browser, "document.querySelector('output').textContent") == 'Online 103'
		assert not fake.errors
	finally:
		await close_driver(agent)


@pytest.mark.parametrize(('operation', 'limit'), [('CLICK', 4), ('TYPE_TEXT', 3)])
async def test_poc_stops_consecutive_stalled_actions(jev_browser, httpserver, tmp_path, operation, limit):
	label = 'Refresh' if operation == 'CLICK' else 'Name'
	body = '<button>Refresh</button>' if operation == 'CLICK' else '<label>Name<input value="Alice"></label>'
	agent, executor, _ = await start_stage(jev_browser, httpserver, tmp_path, body=body)
	executor.settings.poc_mode = True
	executor.helpers.text = AsyncMock(return_value='Alice')
	fake = FakeJev(httpserver, [{'operation': operation, 'target': label}] * limit)
	try:
		for _ in range(limit):
			assert (await routed(agent)).model_output is not None
		assert (await routed(agent)).model_output is None
		run = executor.runs[-1]
		assert run.handback and run.handback.reason == 'loop_repeat'
		assert len(run.executed_actions) == limit and all(a.status == 'executed_ok' for a in run.executed_actions)
		assert not fake.errors
	finally:
		await close_driver(agent)
