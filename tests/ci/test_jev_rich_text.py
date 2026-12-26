"""Unit and real-Chromium E2E tests for V3.3 atomic rich-text editing, semantic readback, and selection."""

import html
import json
from pathlib import Path

from browser_use import Agent
from browser_use.agent.jev import state as jev_state
from browser_use.agent.jev.rich_text import execute_rich_text_edit, sanitize_rich_html
from browser_use.agent.jev.views import JevSettings
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401

_BASELINE_PROBE_JS = (Path(__file__).resolve().parents[2] / 'browser_use' / 'benchmark' / 'baseline_probe.js').read_text(
	encoding='utf-8'
)


def _subgoal(objective: str, completion: str, **extra) -> str:
	return json.dumps(
		{
			'thinking': 'delegate',
			'evaluation_previous_goal': 'ok',
			'memory': 'delegate',
			'next_goal': objective,
			'action': [{'delegate_subgoal': {'objective': objective, 'completion': completion, 'reason': 'proceed', **extra}}],
		},
		ensure_ascii=False,
	)


def _finish(reason: str = 'Done', success: bool = True) -> str:
	return json.dumps(
		{
			'thinking': 'done',
			'evaluation_previous_goal': 'ok',
			'memory': 'done',
			'next_goal': 'finish',
			'action': [{'finish': {'success': success, 'reason': reason}}],
		},
		ensure_ascii=False,
	)


def _make_agent(task: str, planner_replies: list[str], settings: JevSettings, *, browser_session) -> Agent:
	return Agent(
		task=task,
		llm=create_mock_llm(planner_replies),
		browser_session=browser_session,
		jev=settings,
		use_vision=False,
	)


def _planner_edit_rich_text(**params) -> str:
	return json.dumps(
		{
			'thinking': 'edit rich text',
			'evaluation_previous_goal': 'ok',
			'memory': 'edit',
			'next_goal': 'edit',
			'action': [{'edit_rich_text': {'reason': 'apply rich text', **params}}],
		},
		ensure_ascii=False,
	)


# ---------------------------------------------------------------------------
# 1. Pure-Python HTML sanitizer & semantic expectation extraction
# ---------------------------------------------------------------------------


def test_sanitize_rich_html_allows_safe_formatting_links_and_tables():
	raw = (
		"<div style='font-size:15pt; font-family: KaiTi; position: fixed' onclick='alert(1)'>"
		'<span>奥创</span><span>：这是一封</span>'
		"<span style='color:#ff9900; background:url(javascript:1)'>会议邮件</span> 2026-12-16"
		'</div>'
		'<ul><li><b>第一项</b></li><li><i>第二项</i></li></ul>'
		'<ol><li>步骤一</li></ol>'
		"<p><a href='https://www.zhihu.com/' onmouseover='evil()'>知乎网站</a> "
		"<a href='javascript:alert(1)'>恶意链接</a></p>"
		'<table><tr><td>人物要立住</td><td>冲突要抓人</td></tr></table>'
		"<script>window.pwned=1</script><svg><path d='M0 0'/></svg>"
	)
	san = sanitize_rich_html(raw)
	assert not san.is_plain_text
	assert 'script' not in san.html.lower()
	assert 'onclick' not in san.html.lower()
	assert 'onmouseover' not in san.html.lower()
	assert 'javascript:' not in san.html.lower()
	assert 'position' not in san.html.lower()
	assert 'url(' not in san.html.lower()
	assert '<svg' not in san.html.lower()
	assert 'href="https://www.zhihu.com/"' in san.html
	assert '<table>' in san.html and '<td>人物要立住</td>' in san.html
	# Adjacent CJK spans with identical styling merge without inserting a spurious space.
	assert any('奥创：这是一封' in r.text for r in san.runs)
	assert any(r.text == '会议邮件' and r.color == '#ff9900' and r.font_size == '15pt' for r in san.runs)
	assert any(r.text == '知乎网站' and r.href == 'https://www.zhihu.com/' for r in san.runs)
	assert san.ul_items == ['第一项', '第二项']
	assert san.ol_items == ['步骤一']
	assert san.table_cells == ['人物要立住', '冲突要抓人']


def test_sanitize_rich_html_plain_text_preserves_newlines():
	san = sanitize_rich_html('第一行\n第二行')
	assert san.is_plain_text
	assert san.html == '第一行<br>第二行'
	assert san.plain_text == '第一行\n第二行'


# ---------------------------------------------------------------------------
# 2. Real-Chromium E2E: atomic rich-HTML compose, local edits & style breakout
# ---------------------------------------------------------------------------


async def test_edit_rich_text_compose_and_local_edits_in_chromium(jev_browser, httpserver, tmp_path):
	url = serve_page(
		httpserver,
		'/compose',
		"""
		<input id="subject" aria-label="主题" value="会议邮件" />
		<div id="body" aria-label="输入正文" contenteditable="true"
		     style="width:520px;height:240px;border:1px solid #ccc;color:#000000;font-size:16px"></div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)

	# 1) One-shot formatted compose (QQ Mail style: 15pt, orange 会议邮件, black date, ul, ol, link, table)
	res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content=(
			"<div style='font-size:15pt'>奥创：这是一封"
			"<span style='color:#ff9900'>会议邮件</span> 2026-12-16</div>"
			'<ul><li>人物要立住</li><li>冲突要抓人</li></ul>'
			'<ol><li>张三</li><li>李四</li></ol>'
			"<p><a href='https://www.zhihu.com/'>知乎网站</a></p>"
			'<table><tr><td>列1</td><td>列2</td></tr></table>'
		),
	)
	assert res.ok, res.error
	assert res.text_verified and res.style_verified
	assert res.stripped_or_remapped == []
	assert res.write_path == 'tier1_insertHTML'
	assert res.rich_text_format and 'orange' in res.rich_text_format

	# Verify Subject input was NOT touched!
	subj_val = await browser_eval(jev_browser, "document.getElementById('subject').value")
	assert subj_val == '会议邮件'

	# 2) Atomic delete_text on full <li> cleans up the empty bullet
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	del_res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='delete_text',
		target_text='冲突要抓人',
	)
	assert del_res.ok, del_res.error
	ul_count = await browser_eval(jev_browser, "document.querySelectorAll('#body ul li').length")
	assert ul_count == 1

	# 3) Atomic replace_text with formatted HTML rewrites + bolds a substring in place
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	rep_res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace_text',
		target_text='人物要立住',
		html_content='<b>人物必须立住</b>',
	)
	assert rep_res.ok and rep_res.style_verified, rep_res.summary_text


async def test_edit_rich_text_insert_after_breaks_out_of_orange_span(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/style-breakout',
		"""
		<div id="body" aria-label="输入正文" contenteditable="true"
		     style="width:520px;height:180px;border:1px solid #ccc;color:rgb(0, 0, 0);font-size:20px">
			<span>奥创：这是一封</span><span style="color:rgb(255, 153, 0)">会议邮件</span>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)

	res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='insert_after',
		target_text='会议邮件',
		html_content=' 2026-12-16',
	)
	assert res.ok, res.error
	assert 'style_breakout' in res.write_path
	# Verify 会议邮件 is still orange while 2026-12-16 is black (rgb(0, 0, 0)), NOT orange!
	colors = await browser_eval(
		jev_browser,
		"""(() => {
			const root = document.getElementById('body');
			const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
			const out = {};
			let n;
			while ((n = walker.nextNode())) {
				const t = n.nodeValue.trim();
				if (t.includes('会议邮件')) out.orange = getComputedStyle(n.parentElement).color;
				if (t.includes('2026-12-16')) out.date = getComputedStyle(n.parentElement).color;
			}
			return out;
		})()""",
	)
	assert colors.get('orange') == 'rgb(255, 153, 0)'
	assert colors.get('date') == 'rgb(0, 0, 0)'


async def test_edit_rich_text_ambiguity_refusal_and_occurrence(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/dup',
		'<div id="body" contenteditable="true" style="width:400px;height:120px">第一项 测试 第二项 测试 第三项</div>',
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)

	# Without occurrence, ambiguous match must refuse clearly
	refused = await execute_rich_text_edit(
		jev_browser, summary, None, mode='replace_text', target_text='测试', html_content='已改'
	)
	assert not refused.ok and 'matched 2 times' in (refused.error or '')

	# With occurrence=-1 (last match), replaces only the second match
	ok_res = await execute_rich_text_edit(
		jev_browser, summary, None, mode='replace_text', target_text='测试', occurrence=-1, html_content='已改'
	)
	assert ok_res.ok, ok_res.error
	txt = await browser_eval(jev_browser, "document.getElementById('body').innerText")
	assert '第一项 测试 第二项 已改 第三项' in ' '.join(txt.split())


# ---------------------------------------------------------------------------
# 3. Same-origin designMode iframe + top-frame recipient chip blur-commit + baseline_probe.js
# ---------------------------------------------------------------------------


async def test_designmode_iframe_blur_commit_and_baseline_probe(jev_browser, httpserver):
	inner = "<body><p></p><script>document.designMode='on'</script></body>"
	url = serve_page(
		httpserver,
		'/webmail',
		f"""
		<input id="to" aria-label="收件人" value="alice@example.com"
		       onblur="document.getElementById('chip').textContent = 'chip:' + this.value" />
		<span id="chip"></span>
		<iframe id="mailframe" title="邮件正文" style="width:520px;height:220px;border:1px solid #888"
		        srcdoc="{html.escape(inner)}"></iframe>
		""",
	)
	await jev_browser.navigate_to(url)
	await browser_eval(jev_browser, "document.getElementById('to').focus()")
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)

	res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content=(
			"<div style='font-size:16pt;font-family:KaiTi'>正文 "
			"<span style='color:#ff9900'>重点</span></div>"
			'<ol><li>张三</li><li>李四</li></ol>'
		),
	)
	assert res.ok and res.text_verified and res.style_verified, res.summary_text
	chip = await browser_eval(jev_browser, "document.getElementById('chip').textContent")
	assert chip == 'chip:alice@example.com'

	# Verify upgraded baseline_probe.js reads iframe rich_text with color, font_size, font_family & ordered_lists!
	probe_result = await browser_eval(jev_browser, f"(() => {{ const page = {{text: ''}}; return {_BASELINE_PROBE_JS}; }})()")
	rt_list = probe_result.get('rich_text') or []
	assert len(rt_list) >= 1
	iframe_rt = next(item for item in rt_list if item.get('in_iframe'))
	assert '重点' in iframe_rt['text']
	assert iframe_rt['ordered_lists'] == [['张三', '李四']]
	assert any(f.get('color') == 'rgb(255, 153, 0)' for f in iframe_rt['format'])
	assert any(f.get('font_size') for f in iframe_rt['format'])


# ---------------------------------------------------------------------------
# 4. Framework paste stripping <a href> -> 50ms readback diff -> delegate_subgoal(select_text=...) -> Bubble Menu / toolbar
# ---------------------------------------------------------------------------


async def test_framework_paste_strip_detection_and_select_text_bridge_e2e(jev_browser, httpserver, tmp_path):
	# Simulated Draft.js-like editor: accepts synthetic paste for text + <b>, strips <a href>,
	# and reveals a Bubble Menu "插入链接" button on mouseup with a non-collapsed selection!
	url = serve_page(
		httpserver,
		'/draft-editor',
		"""
		<div class="DraftEditor-root">
			<div id="draft" class="public-DraftEditor-content" contenteditable="true" aria-label="文章正文"
			     style="width:520px;height:180px;border:1px solid #aaa">
				<div data-block="true" data-offset-key="b1-0-0"><span data-offset-key="b1-0-0">初始内容</span></div>
			</div>
		</div>
		<button id="bubble-link" style="display:none" onclick="applyLink()">插入链接</button>
		<script>
		const draft = document.getElementById('draft');
		const bubble = document.getElementById('bubble-link');
		draft.addEventListener('paste', (e) => {
			e.preventDefault();
			const htmlStr = e.clipboardData.getData('text/html') || '';
			// Simulate Zhihu Draft.js: preserve <b>, strip <a href> to plain text, keep data-block structure!
			const tmp = document.createElement('div');
			tmp.innerHTML = htmlStr;
			tmp.querySelectorAll('a').forEach(a => a.replaceWith(document.createTextNode(a.textContent)));
			draft.innerHTML = `<div data-block="true" data-offset-key="b2-0-0">${tmp.innerHTML}</div>`;
		});
		draft.addEventListener('mouseup', () => {
			const sel = window.getSelection();
			if (sel && !sel.isCollapsed && sel.toString().trim()) {
				window.__lastSelText = sel.toString().trim();
				bubble.style.display = 'inline-block';
			}
		});
		window.applyLink = () => {
			const sel = window.getSelection();
			if (sel && sel.rangeCount > 0 && !sel.isCollapsed) {
				const r = sel.getRangeAt(0);
				const a = document.createElement('a');
				a.href = 'https://www.zhihu.com/';
				a.textContent = r.toString();
				r.deleteContents();
				r.insertNode(a);
			}
		};
		</script>
		""",
	)
	fake = FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': '插入链接'},
			{'operation': 'STEP_DONE'},
		],
	)
	planner_replies = [
		_planner_edit_rich_text(
			mode='replace',
			html="<b>关键点</b> <a href='https://www.zhihu.com/'>知乎网站</a>",
		),
		_subgoal(
			'Click the link button for the selected text',
			'The link button converted the selection into a hyperlink',
			select_text='知乎网站',
			requires_action=True,
		),
		_finish(reason='Formatted body and applied link via toolbar fallback.'),
	]
	agent = _make_agent(
		f'Open {url} and write formatted content with a link.',
		planner_replies,
		JevSettings(
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local-test',
			trace_path=tmp_path / 'trace.jsonl',
			answer_llm=create_mock_llm(['{"text":"Done."}']),
		),
		browser_session=jev_browser,
	)
	await jev_browser.navigate_to(url)
	history = await agent.run(max_steps=8)
	assert history.is_successful() and not fake.errors

	# Verify trace recorded both planner_rich_text_edit (catching stripped href!) and planner_select_text!
	events = [json.loads(line) for line in (tmp_path / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
	edit_ev = next(e for e in events if e['event'] == 'planner_rich_text_edit')
	assert edit_ev['ok'] is True
	assert edit_ev['write_path'] == 'tier2a_synthetic_paste'
	assert edit_ev['style_verified'] is False
	assert any('link href=https://www.zhihu.com/ stripped' in s for s in edit_ev['stripped_or_remapped'])

	sel_ev = next(e for e in events if e['event'] == 'planner_select_text')
	assert sel_ev['ok'] is True and sel_ev['selected_length'] == len('知乎网站') and 'selected' not in sel_ev

	# Verify System1 request received selected_text in current_subgoal and saw the Bubble Menu button!
	assert fake.requests[0]['state']['current_subgoal']['selected_text'] == '知乎网站'

	# Verify final DOM has BOTH <b>关键点</b> AND real <a href="https://www.zhihu.com/">知乎网站</a>!
	final_href = await browser_eval(jev_browser, "document.querySelector('#draft a')?.getAttribute('href')")
	assert final_href == 'https://www.zhihu.com/'
	# Verify planner action was recorded in _planner_actions for AnswerHelper!
	assert agent._jev is not None
	assert any(a['operation'] == 'EDIT_RICH_TEXT(replace)' for a in agent._jev._planner_actions)


async def test_tier0_quill_api_and_framework_paste_ignored_safe_refusal(jev_browser, httpserver):
	# 1) Tier 0: Quill native clipboard.dangerouslyPasteHTML path (zero clipboard touch)
	quill_url = serve_page(
		httpserver,
		'/quill-mock',
		"""
		<div id="ql" class="ql-editor" contenteditable="true" style="width:400px;height:140px"><p>old</p></div>
		<script>
		const el = document.getElementById('ql');
		window.__quillCalls = [];
		el.__quill = {
			setText(t) { window.__quillCalls.push(['setText', t]); el.innerHTML = ''; },
			getLength() { return el.innerText.length + 1; },
			clipboard: {
				dangerouslyPasteHTML(index, htmlStr, source) {
					window.__quillCalls.push(['paste', index, source]);
					el.innerHTML = htmlStr;
				}
			}
		};
		</script>
		""",
	)
	await jev_browser.navigate_to(quill_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	q_res = await execute_rich_text_edit(jev_browser, summary, None, mode='replace', html_content='<p><b>Quill Native</b></p>')
	assert q_res.ok and q_res.write_path == 'tier0_quill' and q_res.style_verified
	calls = await browser_eval(jev_browser, 'window.__quillCalls')
	assert calls == [['setText', ''], ['paste', 0, 'user']]

	# 2) Strict framework editor that ignores untrusted synthetic paste MUST refuse cleanly without clobbering innerHTML!
	strict_url = serve_page(
		httpserver,
		'/strict-slate',
		"""
		<div id="slate" data-slate-editor="true" contenteditable="true" style="width:400px;height:140px">
			<div data-slate-node="element"><span data-slate-node="text">Keep intact</span></div>
		</div>
		""",
	)
	await jev_browser.navigate_to(strict_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	s_res = await execute_rich_text_edit(jev_browser, summary, None, mode='replace', html_content='<p>Should not clobber</p>')
	assert not s_res.ok
	assert s_res.write_path == 'paste_ignored'
	assert 'OS clipboard fallback is disabled' in (s_res.error or '')
	# Original Slate DOM node MUST remain untouched!
	preserved = await browser_eval(jev_browser, "document.querySelectorAll('#slate [data-slate-node]').length")
	assert preserved == 2


async def test_field_hint_accepts_single_unlabeled_editor(jev_browser, httpserver):
	"""A single unlabeled editor (e.g. Draft.js <div contenteditable='true'>) accepts natural hints like '正文'."""
	url = serve_page(
		httpserver,
		'/unlabeled-single',
		"""
		<div class="placeholder">请输入正文</div>
		<div contenteditable="true" style="width:420px;height:140px;border:1px solid #888"></div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content='<p><b>一次命中</b></p>',
		field_hint='正文',
	)
	assert res.ok and res.style_verified
	text = await browser_eval(jev_browser, 'document.querySelector("[contenteditable]").innerText.trim()')
	assert text == '一次命中'


async def test_cross_tab_delegate_select_text_never_clicks_stale_iframe(jev_browser, httpserver, tmp_path):
	"""Switching tabs via delegate_subgoal(start_tab=..., select_text=...) must refresh DOM and never click stale iframe coords."""
	import pytest

	from browser_use.agent.jev.views import DelegateSubgoalParams, EditRichTextParams

	with pytest.raises(ValueError):
		EditRichTextParams(mode='delete_text', target_text='x', occurrence=0, reason='invalid')
	with pytest.raises(ValueError):
		DelegateSubgoalParams(objective='o', completion='c', reason='r', select_text='x', select_occurrence=0)

	tab_a_url = serve_page(
		httpserver,
		'/tab-a',
		"""
		<body style="margin:0;padding:0">
		<iframe id="frame-a" title="Tab A iframe" style="position:fixed;left:20px;top:20px;width:300px;height:120px;border:1px solid #888"
			srcdoc="<body><p>Tab A initial</p><script>document.designMode='on'</script></body>"></iframe>
		</body>
		""",
	)
	tab_b_url = serve_page(
		httpserver,
		'/tab-b',
		"""
		<body style="margin:0;padding:0">
		<button id="trap-btn" style="position:fixed;left:20px;top:20px;width:300px;height:120px"
			onclick="window.__trapClicks = (window.__trapClicks || 0) + 1">Trap Button</button>
		<div id="ed-b" contenteditable="true" style="position:fixed;left:20px;top:180px;width:360px;height:100px;border:1px solid #888">
			Tab B target phrase
		</div>
		<button id="fmt-b" style="position:fixed;left:20px;top:300px"
			onclick="window.__fmtSelected = window.getSelection().toString()">Format</button>
		</body>
		""",
	)

	await jev_browser.navigate_to(tab_a_url)
	await jev_browser.navigate_to(tab_b_url, new_tab=True)
	tabs = await jev_browser.get_tabs()
	tab_a_id = next(t.target_id for t in tabs if '/tab-a' in t.url)
	tab_b_id = next(t.target_id for t in tabs if '/tab-b' in t.url)
	# Switch back to Tab A as the starting tab
	from browser_use.browser.events import SwitchTabEvent

	await jev_browser.event_bus.dispatch(SwitchTabEvent(target_id=tab_a_id))

	trace_path = tmp_path / 'cross_tab_trace.jsonl'
	fake = FakeJev(httpserver, [{'operation': 'STEP_DONE'}])
	planner_replies = [
		_planner_edit_rich_text(
			mode='replace',
			html='<p><b>Tab A updated</b></p>',
		),
		_subgoal(
			'Select target on Tab B',
			'Selected target on Tab B',
			start_tab=tab_b_id[-4:],
			select_text='target',
			requires_action=False,
		),
		_finish(reason='Verified cross-tab selection'),
	]
	agent = _make_agent(
		'Edit Tab A then select on Tab B.',
		planner_replies,
		JevSettings(
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local-test',
			screenshot_policy='off',
			trace_path=trace_path,
			answer_llm=create_mock_llm(['{"text":"Done."}']),
		),
		browser_session=jev_browser,
	)
	history = await agent.run(max_steps=8)
	assert history.is_done() and history.is_successful() and not fake.errors

	assert jev_browser.agent_focus_target_id == tab_b_id
	trap_clicks = await browser_eval(jev_browser, 'window.__trapClicks || 0')
	selected_b = await browser_eval(jev_browser, 'window.getSelection().toString()')
	assert trap_clicks == 0, f'Stale Tab A iframe blur click hit Tab B trap button ({trap_clicks} times)!'
	assert selected_b == 'target'

	# Verify trace logs selected_length rather than raw selected substring (both planner_select_text and subgoal_start)
	events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines() if line.strip()]
	sel_events = [e for e in events if e.get('event') == 'planner_select_text']
	assert len(sel_events) == 1
	assert sel_events[0]['ok'] is True
	assert sel_events[0]['selected_length'] == len('target')
	assert 'selected' not in sel_events[0]
	sg_events = [e for e in events if e.get('event') == 'subgoal_start']
	assert len(sg_events) == 1
	assert sg_events[0]['select_text_length'] == len('target')
	assert 'select_text' not in sg_events[0]


async def test_prosemirror_multiline_replace_and_insert_no_double_paragraphs(jev_browser, httpserver):
	"""Multiline plain replace_text & insert_after must create exactly one paragraph break per newline in ProseMirror."""
	url = serve_page(
		httpserver,
		'/prosemirror-enter',
		"""
		<div id="pm" class="ProseMirror" contenteditable="true" style="width:420px;height:180px;border:1px solid #888"><p>开头 旧内容 结尾</p></div>
		<script>
		const pm = document.getElementById('pm');
		pm.addEventListener('keydown', (e) => {
			if (e.key !== 'Enter') return;
			e.preventDefault();
			const sel = window.getSelection();
			if (!sel || !sel.rangeCount) return;
			const r = sel.getRangeAt(0);
			r.deleteContents();
			const p = (r.startContainer.nodeType === 1 ? r.startContainer : r.startContainer.parentElement).closest('p');
			if (!p) return;
			const afterRange = document.createRange();
			afterRange.setStart(r.startContainer, r.startOffset);
			afterRange.setEndAfter(p.lastChild || p);
			const tail = afterRange.extractContents();
			const nextP = document.createElement('p');
			nextP.appendChild(tail);
			p.after(nextP);
			const caret = document.createRange();
			caret.setStart(nextP, 0);
			caret.collapse(true);
			sel.removeAllRanges();
			sel.addRange(caret);
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)

	r1 = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace_text',
		target_text='旧内容',
		html_content='第一行\n第二行',
	)
	assert r1.ok and r1.text_verified
	paras1 = await browser_eval(jev_browser, "Array.from(document.querySelectorAll('#pm p')).map(p => p.innerText.trim())")
	assert len(paras1) == 2, f'Expected 2 paragraphs after 1 newline, got {paras1}'
	assert '第一行' in paras1[0] and '第二行' in paras1[1]

	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	r2 = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='insert_after',
		target_text='第二行',
		html_content='\n第三行',
	)
	assert r2.ok and r2.text_verified
	paras2 = await browser_eval(jev_browser, "Array.from(document.querySelectorAll('#pm p')).map(p => p.innerText.trim())")
	assert len(paras2) == 3, f'Expected 3 paragraphs after 2nd newline, got {paras2}'
	assert '第三行' in paras2[2]


async def test_replace_failure_preserves_original_content_ce_and_quill(jev_browser, httpserver):
	"""Failed replace on contenteditable or Quill must never wipe existing content."""
	ce_url = serve_page(
		httpserver,
		'/ce-fail-replace',
		"""
		<div id="ce" contenteditable="true" style="width:400px;height:120px">Preserve CE body</div>
		<script>
		document.execCommand = () => false;
		Range.prototype.createContextualFragment = () => { throw new Error('blocked fragment'); };
		</script>
		""",
	)
	await jev_browser.navigate_to(ce_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	ce_res = await execute_rich_text_edit(jev_browser, summary, None, mode='replace', html_content='<p>New body</p>')
	assert not ce_res.ok
	ce_after = await browser_eval(jev_browser, "document.getElementById('ce').innerText.trim()")
	assert ce_after == 'Preserve CE body'

	quill_url = serve_page(
		httpserver,
		'/quill-fail-replace',
		"""
		<div class="ql-container"><div id="q" class="ql-editor" contenteditable="true" style="width:400px;height:120px"><p>Preserve Quill body</p></div></div>
		<script>
		const el = document.getElementById('q');
		let delta = { ops: [{ insert: 'Preserve Quill body\\n' }] };
		el.__quill = {
			getContents() { return JSON.parse(JSON.stringify(delta)); },
			setContents(d) { delta = d; el.innerHTML = '<p>' + d.ops.map(o => o.insert).join('').trim() + '</p>'; },
			setText(t) { delta = { ops: [{ insert: t }] }; el.innerHTML = t ? '<p>' + t + '</p>' : ''; },
			clipboard: {
				dangerouslyPasteHTML() { throw new Error('quill paste rejected'); }
			}
		};
		</script>
		""",
	)
	await jev_browser.navigate_to(quill_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	q_res = await execute_rich_text_edit(jev_browser, summary, None, mode='replace', html_content='<p>New Quill</p>')
	assert not q_res.ok
	q_after = await browser_eval(jev_browser, "document.getElementById('q').innerText.trim()")
	assert q_after == 'Preserve Quill body'

	# Also verify Quill rollback falls back to innerHTML when setContents() itself throws
	await browser_eval(
		jev_browser,
		"document.getElementById('q').__quill.setContents = () => { throw new Error('setContents failed'); };",
	)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	q_res2 = await execute_rich_text_edit(jev_browser, summary, None, mode='replace', html_content='<p>New Quill 2</p>')
	assert not q_res2.ok and 'original content preserved' in (q_res2.error or '')
	q_after2 = await browser_eval(jev_browser, "document.getElementById('q').innerText.trim()")
	assert q_after2 == 'Preserve Quill body'


async def test_false_positive_guards_delete_prefix_truncation_and_zero_occurrence(jev_browser, httpserver):
	"""Guard against Backspace-blocked delete, pre-existing 24-char prefix paste_ignored, >60-char truncation, and occurrence=0."""
	# 1) Backspace blocked -> delete_text MUST fail
	blk_url = serve_page(
		httpserver,
		'/blocked-backspace',
		"""
		<div id="ed" contenteditable="true" style="width:400px;height:120px">Keep this sentence intact</div>
		<script>
		const ed = document.getElementById('ed');
		ed.addEventListener('keydown', (e) => { if (e.key === 'Backspace') e.preventDefault(); });
		ed.addEventListener('beforeinput', (e) => { if ((e.inputType || '').startsWith('delete')) e.preventDefault(); });
		</script>
		""",
	)
	await jev_browser.navigate_to(blk_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	zero_res = await execute_rich_text_edit(jev_browser, summary, None, mode='delete_text', target_text='sentence', occurrence=0)
	assert not zero_res.ok and 'invalid' in (zero_res.error or '').lower()

	del_res = await execute_rich_text_edit(jev_browser, summary, None, mode='delete_text', target_text='sentence')
	assert not del_res.ok and not del_res.text_verified
	assert await browser_eval(jev_browser, "document.getElementById('ed').innerText.trim()") == 'Keep this sentence intact'

	# 2) Pre-existing 24+ char prefix in strict framework editor ignoring paste -> MUST fail as paste_ignored
	prefix_text = 'Shared leading prefix more than twenty four characters long'
	pfx_url = serve_page(
		httpserver,
		'/prefix-ignored',
		f"""
		<div id="sl" data-slate-editor="true" contenteditable="true" style="width:420px;height:120px">
			<div data-slate-node="element"><span data-slate-node="text">{prefix_text} OLD_SUFFIX</span></div>
		</div>
		""",
	)
	await jev_browser.navigate_to(pfx_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	pfx_res = await execute_rich_text_edit(
		jev_browser, summary, None, mode='replace', html_content=f'<p>{prefix_text} NEW_SUFFIX_REQUIRED</p>'
	)
	assert not pfx_res.ok and pfx_res.write_path == 'paste_ignored'

	# 3) Truncating editor that keeps only first 70 chars of a 120-char write -> MUST fail text_verified
	long_payload = 'A' * 65 + ' MUST_KEEP_TAIL_TOKEN_9876543210'
	trunc_url = serve_page(
		httpserver,
		'/truncating-editor',
		"""
		<div id="tr" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:120px">
			<div data-block="true"><span data-offset-key="a-0-0">init</span></div>
		</div>
		<script>
		const tr = document.getElementById('tr');
		tr.addEventListener('paste', (e) => {
			e.preventDefault();
			const txt = (e.clipboardData.getData('text/plain') || '').slice(0, 70);
			tr.innerHTML = '<div data-block="true"><span data-offset-key="b-0-0">' + txt + '</span></div>';
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(trunc_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	trunc_res = await execute_rich_text_edit(jev_browser, summary, None, mode='replace', html_content=f'<p>{long_payload}</p>')
	assert not trunc_res.ok and not trunc_res.text_verified

	# 4) Editor that ignores select-all on replace and appends NEW onto OLD -> MUST fail mode-exact verification
	append_only_url = serve_page(
		httpserver,
		'/append-instead-of-replace',
		"""
		<div id="ao" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:120px">
			<div data-block="true"><span data-offset-key="a-0-0">OLD_BODY</span></div>
		</div>
		<script>
		const ao = document.getElementById('ao');
		ao.addEventListener('paste', (e) => {
			e.preventDefault();
			const txt = e.clipboardData.getData('text/plain') || '';
			ao.innerHTML += '<div data-block="true"><span data-offset-key="b-0-0">' + txt + '</span></div>';
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(append_only_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	ao_res = await execute_rich_text_edit(jev_browser, summary, None, mode='replace', html_content='<p>NEW_BODY</p>')
	assert not ao_res.ok and not ao_res.text_verified

	# 5) Editor that appends replacement text without removing target_text on replace_text -> MUST fail
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	rt_bad = await execute_rich_text_edit(
		jev_browser, summary, None, mode='replace_text', target_text='OLD_BODY', html_content='<b>REPLACED_BODY</b>'
	)
	assert not rt_bad.ok and not rt_bad.text_verified

	# 6) Swapped hrefs across two identical-text links -> MUST fail style_verified
	swapped_url = serve_page(
		httpserver,
		'/swapped-links',
		"""
		<div id="sw" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:120px">
			<div data-block="true">init</div>
		</div>
		<script>
		const sw = document.getElementById('sw');
		sw.addEventListener('paste', (e) => {
			e.preventDefault();
			sw.innerHTML = '<div data-block="true"><a href="https://b.example/">阅读</a> <a href="https://a.example/">阅读</a></div>';
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(swapped_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	sw_res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content='<p><a href="https://a.example/">阅读</a> <a href="https://b.example/">阅读</a></p>',
	)
	assert sw_res.text_verified and not sw_res.style_verified
	assert any('https://b.example/' in s for s in sw_res.stripped_or_remapped)

	# 7) Editor that prepends instead of appending on mode='append' -> MUST fail text_verified
	prepend_url = serve_page(
		httpserver,
		'/prepend-on-append',
		"""
		<div id="pr" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:120px">
			<div data-block="true">EXISTING_TAIL</div>
		</div>
		<script>
		const pr = document.getElementById('pr');
		pr.addEventListener('paste', (e) => {
			e.preventDefault();
			const txt = e.clipboardData.getData('text/plain') || '';
			pr.innerHTML = '<div data-block="true">' + txt + '</div>' + pr.innerHTML;
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(prepend_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	pr_res = await execute_rich_text_edit(jev_browser, summary, None, mode='append', html_content='<p>NEW_END</p>')
	assert not pr_res.ok and not pr_res.text_verified

	# 8) baseline_probe.js and read_rich_text_format must respect CSS font-weight:400 on <strong> and font-style:normal on <em>
	css_reset_url = serve_page(
		httpserver,
		'/css-reset-bold',
		"""
		<div id="ce" contenteditable="true" style="width:420px;height:120px">
			<strong style="font-weight:400">取消加粗</strong>
			<em style="font-style:normal">取消斜体</em>
			<strong>真正加粗</strong>
		</div>
		""",
	)
	await jev_browser.navigate_to(css_reset_url)
	probe_result = await browser_eval(jev_browser, f"(() => {{ const page = {{text: ''}}; return {_BASELINE_PROBE_JS}; }})()")
	formats = probe_result['rich_text'][0]['format']
	assert not any(f.get('bold') and any('取消加粗' in r for r in f.get('runs', [])) for f in formats)
	assert not any(f.get('italic') and any('取消斜体' in r for r in f.get('runs', [])) for f in formats)
	assert any(f.get('bold') and any('真正加粗' in r for r in f.get('runs', [])) for f in formats)
	summary_css = await jev_browser.get_browser_state_summary(include_screenshot=False)
	ce_node = next(n for n in summary_css.dom_state.selector_map.values() if n.attributes.get('id') == 'ce')
	rt_fmt = await jev_state.read_rich_text_format(jev_browser, ce_node)
	assert rt_fmt is not None
	assert 'bold="真正加粗"' in rt_fmt
	assert 'bold="取消加粗"' not in rt_fmt and 'italic="取消斜体"' not in rt_fmt
	assert 'plain="取消加粗' in rt_fmt and '取消斜体"' in rt_fmt

	# 9) Real Chromium Probe: append that overwrites existing content (OLD -> NEW) MUST fail text_verified
	overwrite_append_url = serve_page(
		httpserver,
		'/overwrite-on-append',
		"""
		<div id="oa" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:120px">
			<div data-block="true">OLD_KEEP</div>
		</div>
		<script>
		const oa = document.getElementById('oa');
		oa.addEventListener('paste', (e) => {
			e.preventDefault();
			const txt = e.clipboardData.getData('text/plain') || '';
			oa.innerHTML = '<div data-block="true">' + txt + '</div>';
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(overwrite_append_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	oa_res = await execute_rich_text_edit(jev_browser, summary, None, mode='append', html_content='<p>NEW_TAIL</p>')
	assert not oa_res.ok and not oa_res.text_verified

	# 10) Real Chromium Probe: split text nodes on duplicate-text links (A, B, A) MUST pass, while unrelated middle X carrying href or path case mismatch MUST fail
	split_ok_url = serve_page(
		httpserver,
		'/split-links-ok',
		"""
		<div id="sp" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:120px">
			<div data-block="true">init</div>
		</div>
		<script>
		const sp = document.getElementById('sp');
		sp.addEventListener('paste', (e) => {
			e.preventDefault();
			sp.innerHTML =
				'<div data-block="true">'
				+ '<a href="https://a.example/PathA"><span>foo</span><span>bar</span></a> '
				+ '<a href="https://b.example/PathB">foobar</a> '
				+ '<a href="https://a.example/PathA">foobar</a>'
				+ '</div>';
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(split_ok_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	sp_ok = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content=(
			'<p><a href="https://a.example/PathA">foobar</a> '
			'<a href="https://b.example/PathB">foobar</a> '
			'<a href="https://a.example/PathA">foobar</a></p>'
		),
	)
	assert sp_ok.ok and sp_ok.text_verified and sp_ok.style_verified

	# Case-sensitive path mismatch (/patha vs /PathA) MUST fail style_verified
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	sp_case = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content=(
			'<p><a href="https://a.example/patha">foobar</a> '
			'<a href="https://b.example/PathB">foobar</a> '
			'<a href="https://a.example/PathA">foobar</a></p>'
		),
	)
	assert sp_case.text_verified and not sp_case.style_verified

	# Unrelated middle node X carrying href between two unlinked split AB pairs MUST fail style_verified
	middle_x_url = serve_page(
		httpserver,
		'/middle-x-link',
		"""
		<div id="mx" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:120px">
			<div data-block="true">init</div>
		</div>
		<script>
		const mx = document.getElementById('mx');
		mx.addEventListener('paste', (e) => {
			e.preventDefault();
			mx.innerHTML =
				'<div data-block="true">'
				+ '<span>A</span><span>B</span> '
				+ '<a href="https://a.example/PathA">X</a> '
				+ '<span>A</span><span>B</span>'
				+ '</div>';
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(middle_x_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	mx_res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content='<p><a href="https://a.example/PathA">AB</a> X AB</p>',
	)
	assert mx_res.text_verified and not mx_res.style_verified

	# 11) Real Chromium Probe: selectionchange shifting selection to another duplicate occurrence MUST fail delete_text before Backspace
	sel_shift_url = serve_page(
		httpserver,
		'/sel-shift-local',
		"""
		<div id="ss" contenteditable="true" style="width:420px;height:120px">first <span id="d1">dup</span> middle <span id="d2">dup</span> end</div>
		<script>
		document.addEventListener('selectionchange', () => {
			const sel = window.getSelection();
			const d1 = document.getElementById('d1');
			const d2 = document.getElementById('d2');
			if (!sel || !sel.rangeCount || !d1 || !d2) return;
			const r = sel.getRangeAt(0);
			if (d1.contains(r.startContainer)) {
				const moved = document.createRange();
				moved.selectNodeContents(d2);
				sel.removeAllRanges();
				sel.addRange(moved);
			}
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(sel_shift_url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	ss_res = await execute_rich_text_edit(jev_browser, summary, None, mode='delete_text', target_text='dup', occurrence=1)
	assert not ss_res.ok and 'selection' in (ss_res.error or '').lower()
	ss_text = await browser_eval(jev_browser, "document.getElementById('ss').innerText")
	assert ss_text.count('dup') == 2


async def test_rich_text_generic_hint_ignores_auxiliary_iframe_and_warns_empty_link(jev_browser, httpserver):
	"""Multi-iframe mail pages (e.g. compose body + webaiIframe) resolve the main editor and warn on empty link href."""
	import html as html_mod

	from browser_use.agent.jev import prompts as jev_prompts
	from browser_use.agent.jev.views import DelegateSubgoalParams, Handback, SubgoalRun
	from browser_use.agent.prompts import SystemPrompt

	body_doc = "<body><p></p><script>document.designMode='on'</script></body>"
	aux_doc = "<body><p>AI助手</p><script>document.designMode='on'</script></body>"
	url = serve_page(
		httpserver,
		'/mail-139-aux',
		f"""
		<iframe id="main-editor" style="width:600px;height:280px;border:1px solid #888"
		        srcdoc="{html_mod.escape(body_doc)}"></iframe>
		<iframe id="webaiIframe" name="webaiIframe" title="webaiIframe"
		        style="width:360px;height:280px;border:1px solid #ccc"
		        srcdoc="{html_mod.escape(aux_doc)}"></iframe>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)

	res = await execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content="<p style='font-size:16pt'><b>主正文内容</b></p>",
		field_hint='正文',
	)
	assert res.ok and res.text_verified and res.style_verified, res.summary_text
	assert (
		await browser_eval(jev_browser, "document.getElementById('main-editor').contentDocument.body.innerText.trim()")
		== '主正文内容'
	)
	assert (
		await browser_eval(jev_browser, "document.getElementById('webaiIframe').contentDocument.body.innerText.trim()")
		== 'AI助手'
	)

	summary2 = await jev_browser.get_browser_state_summary(include_screenshot=False)
	res2 = await execute_rich_text_edit(jev_browser, summary2, None, mode='append', html_content='<p>追加行</p>')
	assert res2.ok and res2.text_verified, res2.summary_text

	summary3 = await jev_browser.get_browser_state_summary(include_screenshot=False)
	res3 = await execute_rich_text_edit(
		jev_browser,
		summary3,
		None,
		mode='replace',
		html_content='<p>定向改写AI</p>',
		field_hint='webai',
	)
	assert res3.ok and res3.text_verified, res3.summary_text
	assert (
		await browser_eval(jev_browser, "document.getElementById('webaiIframe').contentDocument.body.innerText.trim()")
		== '定向改写AI'
	)

	# Preferred node keeps explicit prior edit binding on webai even without field_hint
	summary4 = await jev_browser.get_browser_state_summary(include_screenshot=False)
	res4 = await execute_rich_text_edit(
		jev_browser,
		summary4,
		None,
		mode='append',
		html_content='<p>续写AI</p>',
		preferred_node=res3.node,
	)
	assert res4.ok and res4.text_verified, res4.summary_text
	assert '续写AI' in await browser_eval(jev_browser, "document.getElementById('webaiIframe').contentDocument.body.innerText")

	# System prompt enforces strong edit_rich_text routing while keeping Rich/RichSource template anchors intact
	default_sys = str(SystemPrompt(use_thinking=True, flash_mode=False, jev_mode='isolated').get_system_message().content)
	assert 'Enable the required rich-text formatting before entering' not in default_sys
	assert 'ALWAYS use edit_rich_text (not delegate_subgoal)' in default_sys
	assert 'Rich-text body item inside "action": {"edit_rich_text":' in default_sys
	assert 'delegate_subgoal, edit_rich_text, or finish' in default_sys
	rich_sys = str(
		SystemPrompt(use_thinking=True, flash_mode=False, jev_mode='isolated', jev_formatted_input=True)
		.get_system_message()
		.content
	)
	assert 'formatted_body' in rich_sys
	rich_source_sys = str(
		SystemPrompt(use_thinking=True, flash_mode=False, jev_mode='isolated', jev_rich_source=True).get_system_message().content
	)
	assert 'source_body' in rich_source_sys

	# Bare https:// rejected by _safe_href
	from browser_use.agent.jev.rich_text import _safe_href

	assert _safe_href('https://') is None
	assert _safe_href('http://') is None
	assert _safe_href('https://example.test/Path/') == 'https://example.test/Path/'

	# Pure-format replace_text on 1st of two identical occurrences verifies occurrence #1, not #2
	dup_fmt_url = serve_page(
		httpserver,
		'/dup-format',
		'<div id="df" contenteditable="true" style="width:420px;height:120px"><p>测试 中间 测试</p></div>',
	)
	await jev_browser.navigate_to(dup_fmt_url)
	summary_df = await jev_browser.get_browser_state_summary(include_screenshot=False)
	df_res = await execute_rich_text_edit(
		jev_browser,
		summary_df,
		None,
		mode='replace_text',
		target_text='测试',
		occurrence=1,
		html_content='<strong>测试</strong>',
	)
	assert df_res.ok and df_res.text_verified and df_res.style_verified, df_res.summary_text

	# Partial list flattening must fail style_verified (cannot pass just because 1 of 3 items survived in <ul>)
	partial_ul_url = serve_page(
		httpserver,
		'/partial-ul',
		"""
		<div id="pul" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:120px"></div>
		<script>
		const pul = document.getElementById('pul');
		pul.addEventListener('paste', (e) => {
			e.preventDefault();
			pul.innerHTML = '<ul><li data-block="true">Item One</li></ul><div data-block="true">Item Two</div><div data-block="true">Item Three</div>';
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(partial_ul_url)
	summary_pul = await jev_browser.get_browser_state_summary(include_screenshot=False)
	pul_res = await execute_rich_text_edit(
		jev_browser,
		summary_pul,
		None,
		mode='replace',
		html_content='<ul><li>Item One</li><li>Item Two</li><li>Item Three</li></ul>',
	)
	assert pul_res.text_verified and not pul_res.style_verified

	run = SubgoalRun(
		id='sg1',
		identity='sg1-id',
		started_step=1,
		start_url='https://mail.163.com/',
		start_site='163.com',
		max_actions=15,
		params=DelegateSubgoalParams(objective='insert link', completion='link inserted', reason='r'),
		handback=Handback(reason='step_done', detail='done', step=2),
	)
	hb_text = jev_prompts.render_handback(
		run,
		False,
		rich_text_format='caret=[size=48px]; underline+link=https://="https://www.deepseek.com/"',
	)
	assert 'empty destination (https:// or http://)' in hb_text


# ---------------------------------------------------------------------------
# 5. Clean-Room Recheck Regression Tests (25-B1, 25-B2, 25-B3, 25-B4, 25-7)
# ---------------------------------------------------------------------------


def test_auxiliary_editor_exclusion_and_safe_href_ports():
	"""25-B1 + 25-7: generic/empty hints reject sole or mixed aux editors; _safe_href rejects invalid ports."""
	from browser_use.agent.jev.rich_text import ResolvedEditor, _safe_href, resolve_rich_text_editor
	from browser_use.dom.views import DOMRect, EnhancedDOMTreeNode, NodeType

	def _ed(nid: int, label: str, attrs: dict[str, str] | None = None, *, focused: bool = False) -> ResolvedEditor:
		node = EnhancedDOMTreeNode(
			node_id=nid,
			backend_node_id=nid,
			node_type=NodeType.ELEMENT_NODE,
			node_name='DIV',
			node_value='',
			attributes={'contenteditable': 'true', **(attrs or {})},
			is_scrollable=False,
			is_visible=True,
			absolute_position=DOMRect(x=0, y=0, width=400, height=200),
			target_id='tab-1',
			frame_id=None,
			session_id=None,
			content_document=None,
			shadow_root_type=None,
			shadow_roots=None,
			parent_node=None,
			children_nodes=[],
			ax_node=None,
			snapshot_node=None,
		)
		return ResolvedEditor(node=node, label=label, focused=focused, area=80000.0)

	ai_body_helper = _ed(1, 'AI 正文助手', {'title': 'AI 正文助手'}, focused=True)
	webai = _ed(2, 'webaiIframe (iframe body)', {'id': 'webaiIframe'})
	sidebar = _ed(3, 'sidebar editor', {'aria-label': 'sidebar editor', 'id': 'sidebar-ed'})
	smart_helper = _ed(4, '智能助手', {'title': '写作助手'})
	primary = _ed(5, 'iframe body', {'id': 'mail-body'})

	# Sole auxiliary editors must NEVER be selected on empty or generic hints
	for solo in (ai_body_helper, webai, sidebar, smart_helper):
		for hint in (None, '', '正文', 'body', 'editor', '内容', 'content', 'text', '富文本', 'rich text'):
			chosen, err = resolve_rich_text_editor(None, None, field_hint=hint, extra_editors=[solo])
			assert chosen is None and err is not None, f'Expected None for solo={solo.label!r}, hint={hint!r}, got {chosen}'

	# Sole webaiIframe must also not be selected via unlabeled-single fallback on an unrelated explicit hint
	chosen_unrel, err_unrel = resolve_rich_text_editor(None, None, field_hint='摘要', extra_editors=[webai])
	assert chosen_unrel is None and err_unrel is not None

	# Generic hints filter auxiliary editors BEFORE substring matching even if aux label contains '正文' or 'editor'
	chosen_main, err_main = resolve_rich_text_editor(None, None, field_hint='正文', extra_editors=[ai_body_helper, primary])
	assert chosen_main is not None and chosen_main.node.backend_node_id == 5 and err_main is None

	# Generic hint rejects auxiliary preferred_node in favor of primary (or None when no primary exists)
	chosen_pref_override, _ = resolve_rich_text_editor(
		None, None, field_hint='正文', preferred_node=ai_body_helper.node, extra_editors=[ai_body_helper, primary]
	)
	assert chosen_pref_override is not None and chosen_pref_override.node.backend_node_id == 5
	chosen_pref_solo, _ = resolve_rich_text_editor(
		None, None, field_hint='正文', preferred_node=ai_body_helper.node, extra_editors=[ai_body_helper]
	)
	assert chosen_pref_solo is None

	chosen_ed, err_ed = resolve_rich_text_editor(None, None, field_hint='editor', extra_editors=[sidebar, primary])
	assert chosen_ed is not None and chosen_ed.node.backend_node_id == 5 and err_ed is None

	# Explicit non-generic hints still resolve auxiliary editors cleanly
	chosen_webai, err_webai = resolve_rich_text_editor(None, None, field_hint='webai', extra_editors=[primary, webai])
	assert chosen_webai is not None and chosen_webai.node.backend_node_id == 2 and err_webai is None

	chosen_sidebar, err_sidebar = resolve_rich_text_editor(None, None, field_hint='sidebar', extra_editors=[primary, sidebar])
	assert chosen_sidebar is not None and chosen_sidebar.node.backend_node_id == 3 and err_sidebar is None

	chosen_ai, err_ai = resolve_rich_text_editor(None, None, field_hint='AI 正文助手', extra_editors=[primary, ai_body_helper])
	assert chosen_ai is not None and chosen_ai.node.backend_node_id == 1 and err_ai is None

	# 25-7: _safe_href invalid port & protocol rejections
	assert _safe_href('https://example.com:bad/') is None
	assert _safe_href('https://example.com:99999/') is None
	assert _safe_href('https://example.com:0/') is None
	assert _safe_href('javascript:alert(1)') is None
	assert _safe_href('data:text/html,<b>x</b>') is None
	assert _safe_href('/relative/path') is None
	assert _safe_href('example.com/no-scheme') is None
	assert _safe_href('mailto:') is None
	assert _safe_href('https://example.com:8443/ok') == 'https://example.com:8443/ok'
	assert _safe_href('  HTTPS://XN--BCHER-KVA.EXAMPLE/Path  ') == 'HTTPS://XN--BCHER-KVA.EXAMPLE/Path'
	assert _safe_href('mailto:user@example.com') == 'mailto:user@example.com'


def test_sanitize_rich_html_extracts_blocks_lists_and_2d_table_grids():
	"""Verify structured extraction of block_lines, starts_with_block, ul_lists, ol_lists, and 2D tables."""
	san = sanitize_rich_html(
		'<p>写好故事的三个关键点</p>'
		'<ul><li>人物要立住</li><li>冲突要抓人</li><li>结尾要有力</li></ul>'
		'<ol><li>一步</li><li>二步</li></ol>'
		'<table><tr><td>人物要立住</td><td>冲突要抓人</td><td>结尾要有力</td></tr></table>'
	)
	assert san.starts_with_block is True
	assert san.block_lines == [
		'写好故事的三个关键点',
		'人物要立住',
		'冲突要抓人',
		'结尾要有力',
		'一步',
		'二步',
		'人物要立住 冲突要抓人 结尾要有力',
	]
	assert san.ul_lists == [['人物要立住', '冲突要抓人', '结尾要有力']]
	assert san.ol_lists == [['一步', '二步']]
	assert san.table_rows == [['人物要立住', '冲突要抓人', '结尾要有力']]
	assert san.tables == [[['人物要立住', '冲突要抓人', '结尾要有力']]]

	inline_san = sanitize_rich_html('<b>内联后缀</b>')
	assert inline_san.starts_with_block is False
	assert inline_san.has_block_markup is False


async def test_chromium_toctou_occurrence_append_block_and_ordered_list_table_guards(jev_browser, httpserver):
	"""Real-Chromium regressions for 25-B1, 25-B2 (TOCTOU drift), 25-B3 (append block boundary), and 25-B4 (list/table order & grid)."""
	from browser_use.agent.jev.rich_text import _VERIFY_RICH_TEXT_JS, _call_on_node

	# --- 25-B1 in real Chromium: sole AI 正文助手 / sidebar editor rejected on generic hint, accepted on explicit hint ---
	aux_only_url = serve_page(
		httpserver,
		'/aux-only',
		"""
		<div id="ai-helper" aria-label="AI 正文助手" contenteditable="true"
		     style="width:420px;height:140px;border:1px solid #888"><p>助手初始内容</p></div>
		""",
	)
	await jev_browser.navigate_to(aux_only_url)
	summary_aux = await jev_browser.get_browser_state_summary(include_screenshot=False)
	aux_generic = await execute_rich_text_edit(
		jev_browser, summary_aux, None, mode='replace', html_content='<p>误写内容</p>', field_hint='正文'
	)
	assert not aux_generic.ok
	assert await browser_eval(jev_browser, "document.getElementById('ai-helper').innerText.trim()") == '助手初始内容'

	aux_explicit = await execute_rich_text_edit(
		jev_browser, summary_aux, None, mode='replace', html_content='<p>明确写入助手</p>', field_hint='AI 正文助手'
	)
	assert aux_explicit.ok and aux_explicit.text_verified
	assert await browser_eval(jev_browser, "document.getElementById('ai-helper').innerText.trim()") == '明确写入助手'

	# --- 25-B2: TOCTOU occurrence drift on replace_text (and pure-format + delete_text) ---
	toctou_url = serve_page(
		httpserver,
		'/toctou-replace',
		'<div id="tc" contenteditable="true" style="width:460px;height:120px"><p>Alpha OLD Beta OLD Gamma</p></div>',
	)
	await jev_browser.navigate_to(toctou_url)
	summary_tc = await jev_browser.get_browser_state_summary(include_screenshot=False)
	tc_node = next(n for n in summary_tc.dom_state.selector_map.values() if n.attributes.get('id') == 'tc')

	# Simulate TOCTOU drift: requested occurrence #1 (OLD -> NEW), but DOM ended up with occurrence #2 replaced!
	await browser_eval(jev_browser, "document.getElementById('tc').innerHTML = '<p>Alpha OLD Beta NEW Gamma</p>';")
	ver_drift_raw = await _call_on_node(
		jev_browser,
		tc_node,
		_VERIFY_RICH_TEXT_JS,
		[
			json.dumps(
				{
					'mode': 'replace_text',
					'beforeNormText': 'Alpha OLD Beta OLD Gamma',
					'beforeTargetCount': 2,
					'chosenOccurrence': 1,
					'targetText': 'OLD',
					'plainText': 'NEW',
					'runs': [{'text': 'NEW'}],
				}
			)
		],
		await_promise=False,
	)
	ver_drift = json.loads(ver_drift_raw)
	assert ver_drift['textVerified'] is False and ver_drift['styleVerified'] is False

	# Correct occurrence #1 replaced (Alpha NEW Beta OLD Gamma) MUST pass!
	await browser_eval(jev_browser, "document.getElementById('tc').innerHTML = '<p>Alpha NEW Beta OLD Gamma</p>';")
	ver_ok_raw = await _call_on_node(
		jev_browser,
		tc_node,
		_VERIFY_RICH_TEXT_JS,
		[
			json.dumps(
				{
					'mode': 'replace_text',
					'beforeNormText': 'Alpha OLD Beta OLD Gamma',
					'beforeTargetCount': 2,
					'chosenOccurrence': 1,
					'targetText': 'OLD',
					'plainText': 'NEW',
					'runs': [{'text': 'NEW'}],
				}
			)
		],
		await_promise=False,
	)
	ver_ok = json.loads(ver_ok_raw)
	assert ver_ok['textVerified'] is True and ver_ok['styleVerified'] is True

	# Pure-format TOCTOU drift: bold applied to occurrence #2 instead of #1 MUST fail styleVerified!
	await browser_eval(jev_browser, "document.getElementById('tc').innerHTML = '<p>Alpha OLD Beta <b>OLD</b> Gamma</p>';")
	ver_fmt_drift = json.loads(
		await _call_on_node(
			jev_browser,
			tc_node,
			_VERIFY_RICH_TEXT_JS,
			[
				json.dumps(
					{
						'mode': 'replace_text',
						'beforeNormText': 'Alpha OLD Beta OLD Gamma',
						'beforeTargetCount': 2,
						'chosenOccurrence': 1,
						'targetText': 'OLD',
						'plainText': 'OLD',
						'runs': [{'text': 'OLD', 'bold': True}],
					}
				)
			],
			await_promise=False,
		)
	)
	assert ver_fmt_drift['styleVerified'] is False

	# delete_text TOCTOU drift: occurrence #2 deleted instead of #1 MUST fail textVerified!
	await browser_eval(jev_browser, "document.getElementById('tc').innerHTML = '<p>Alpha OLD Beta  Gamma</p>';")
	ver_del_drift = json.loads(
		await _call_on_node(
			jev_browser,
			tc_node,
			_VERIFY_RICH_TEXT_JS,
			[
				json.dumps(
					{
						'mode': 'delete_text',
						'beforeNormText': 'Alpha OLD Beta OLD Gamma',
						'chosenOccurrence': 1,
						'targetText': 'OLD',
					}
				)
			],
			await_promise=False,
		)
	)
	assert ver_del_drift['textVerified'] is False

	# --- 25-B3: append block/paragraph boundary preservation ---
	fused_append_url = serve_page(
		httpserver,
		'/fused-append',
		"""
		<div id="fa" class="public-DraftEditor-content" contenteditable="true" style="width:420px;height:140px">
			<div data-block="true">旧正文</div>
		</div>
		<script>
		const fa = document.getElementById('fa');
		fa.addEventListener('paste', (e) => {
			e.preventDefault();
			const txt = (e.clipboardData.getData('text/plain') || '').replace(/\\n+/g, '');
			// Buggy editor merges appended <p>新段</p> onto the same line!
			fa.innerHTML = '<div data-block="true">旧正文' + txt + '</div>';
		});
		</script>
		""",
	)
	await jev_browser.navigate_to(fused_append_url)
	summary_fa = await jev_browser.get_browser_state_summary(include_screenshot=False)
	fa_res = await execute_rich_text_edit(jev_browser, summary_fa, None, mode='append', html_content='<p>新段</p>')
	assert not fa_res.ok and not fa_res.text_verified

	# Real contenteditable editor appending <p>新段</p> onto <p>旧正文</p> creates a separate paragraph and PASSES,
	# and inline append (no block tags) still works on the same line!
	real_append_url = serve_page(
		httpserver,
		'/real-append',
		'<div id="ra" contenteditable="true" style="width:420px;height:140px"><p>旧正文</p></div>',
	)
	await jev_browser.navigate_to(real_append_url)
	summary_ra = await jev_browser.get_browser_state_summary(include_screenshot=False)
	ra_block = await execute_rich_text_edit(jev_browser, summary_ra, None, mode='append', html_content='<p>新段</p>')
	assert ra_block.ok and ra_block.text_verified and ra_block.style_verified, ra_block.summary_text
	ra_lines = await browser_eval(
		jev_browser, "document.getElementById('ra').innerText.split('\\n').map(s => s.trim()).filter(Boolean)"
	)
	assert ra_lines == ['旧正文', '新段']

	summary_ra2 = await jev_browser.get_browser_state_summary(include_screenshot=False)
	ra_inline = await execute_rich_text_edit(jev_browser, summary_ra2, None, mode='append', html_content=' <b>内联</b>')
	assert ra_inline.ok and ra_inline.text_verified and ra_inline.style_verified, ra_inline.summary_text

	# --- 25-B4: ordered <ul>/<ol> and exact 2D <table> row x col grid verification ---
	struct_url = serve_page(
		httpserver,
		'/struct-verify',
		'<div id="sv" contenteditable="true" style="width:520px;height:200px"></div>',
	)
	await jev_browser.navigate_to(struct_url)
	summary_sv = await jev_browser.get_browser_state_summary(include_screenshot=False)
	sv_node = next(n for n in summary_sv.dom_state.selector_map.values() if n.attributes.get('id') == 'sv')

	# 1) Task #26: Reversed <ul> items MUST fail; ordered <ul> items MUST pass
	ul_san = sanitize_rich_html('<ul><li>人物要立住</li><li>冲突要抓人</li><li>结尾要有力</li></ul>')
	await browser_eval(
		jev_browser,
		"document.getElementById('sv').innerHTML = '<ul><li>结尾要有力</li><li>冲突要抓人</li><li>人物要立住</li></ul>';",
	)
	ul_rev = json.loads(
		await _call_on_node(
			jev_browser,
			sv_node,
			_VERIFY_RICH_TEXT_JS,
			[json.dumps({'ulItems': ul_san.ul_items, 'ulLists': ul_san.ul_lists}, ensure_ascii=False)],
			await_promise=False,
		)
	)
	assert ul_rev['styleVerified'] is False

	# Split across two separate <ul>s MUST also fail!
	await browser_eval(
		jev_browser,
		"document.getElementById('sv').innerHTML = '<ul><li>人物要立住</li></ul><ul><li>冲突要抓人</li><li>结尾要有力</li></ul>';",
	)
	ul_split = json.loads(
		await _call_on_node(
			jev_browser,
			sv_node,
			_VERIFY_RICH_TEXT_JS,
			[json.dumps({'ulItems': ul_san.ul_items, 'ulLists': ul_san.ul_lists}, ensure_ascii=False)],
			await_promise=False,
		)
	)
	assert ul_split['styleVerified'] is False

	await browser_eval(
		jev_browser,
		"document.getElementById('sv').innerHTML = '<ul><li>人物要立住</li><li>冲突要抓人</li><li>结尾要有力</li></ul>';",
	)
	ul_ok = json.loads(
		await _call_on_node(
			jev_browser,
			sv_node,
			_VERIFY_RICH_TEXT_JS,
			[json.dumps({'ulItems': ul_san.ul_items, 'ulLists': ul_san.ul_lists}, ensure_ascii=False)],
			await_promise=False,
		)
	)
	assert ul_ok['styleVerified'] is True

	# 2) Reversed <ol> items MUST fail; ordered <ol> items MUST pass
	ol_san = sanitize_rich_html('<ol><li>步骤一</li><li>步骤二</li><li>步骤三</li></ol>')
	await browser_eval(
		jev_browser, "document.getElementById('sv').innerHTML = '<ol><li>步骤三</li><li>步骤二</li><li>步骤一</li></ol>';"
	)
	ol_rev = json.loads(
		await _call_on_node(
			jev_browser,
			sv_node,
			_VERIFY_RICH_TEXT_JS,
			[json.dumps({'olItems': ol_san.ol_items, 'olLists': ol_san.ol_lists}, ensure_ascii=False)],
			await_promise=False,
		)
	)
	assert ol_rev['styleVerified'] is False

	await browser_eval(
		jev_browser, "document.getElementById('sv').innerHTML = '<ol><li>步骤一</li><li>步骤二</li><li>步骤三</li></ol>';"
	)
	ol_ok = json.loads(
		await _call_on_node(
			jev_browser,
			sv_node,
			_VERIFY_RICH_TEXT_JS,
			[json.dumps({'olItems': ol_san.ol_items, 'olLists': ol_san.ol_lists}, ensure_ascii=False)],
			await_promise=False,
		)
	)
	assert ol_ok['styleVerified'] is True

	# 3) Task #27: Swapped 1x3 table cells AND transposed 3x1 table MUST fail; ordered 1x3 MUST pass
	tbl_san = sanitize_rich_html('<table><tr><td>人物要立住</td><td>冲突要抓人</td><td>结尾要有力</td></tr></table>')
	tbl_exp = json.dumps(
		{'tables': tbl_san.tables, 'tableRows': tbl_san.table_rows, 'tableCells': tbl_san.table_cells}, ensure_ascii=False
	)
	await browser_eval(
		jev_browser,
		"document.getElementById('sv').innerHTML = '<table><tr><td>结尾要有力</td><td>冲突要抓人</td><td>人物要立住</td></tr></table>';",
	)
	tbl_swapped = json.loads(await _call_on_node(jev_browser, sv_node, _VERIFY_RICH_TEXT_JS, [tbl_exp], await_promise=False))
	assert tbl_swapped['styleVerified'] is False

	await browser_eval(
		jev_browser,
		"document.getElementById('sv').innerHTML = '<table><tr><td>人物要立住</td></tr><tr><td>冲突要抓人</td></tr><tr><td>结尾要有力</td></tr></table>';",
	)
	tbl_transposed = json.loads(await _call_on_node(jev_browser, sv_node, _VERIFY_RICH_TEXT_JS, [tbl_exp], await_promise=False))
	assert tbl_transposed['styleVerified'] is False

	await browser_eval(
		jev_browser,
		"document.getElementById('sv').innerHTML = '<table><tr><td>人物要立住</td><td>冲突要抓人</td><td>结尾要有力</td></tr></table>';",
	)
	tbl_ok = json.loads(await _call_on_node(jev_browser, sv_node, _VERIFY_RICH_TEXT_JS, [tbl_exp], await_promise=False))
	assert tbl_ok['styleVerified'] is True

	# 4) 2x2 table with swapped rows MUST fail; ordered 2x2 MUST pass
	tbl2_san = sanitize_rich_html('<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>')
	tbl2_exp = json.dumps(
		{'tables': tbl2_san.tables, 'tableRows': tbl2_san.table_rows, 'tableCells': tbl2_san.table_cells}, ensure_ascii=False
	)
	await browser_eval(
		jev_browser,
		"document.getElementById('sv').innerHTML = '<table><tr><td>C</td><td>D</td></tr><tr><td>A</td><td>B</td></tr></table>';",
	)
	tbl2_swap_rows = json.loads(await _call_on_node(jev_browser, sv_node, _VERIFY_RICH_TEXT_JS, [tbl2_exp], await_promise=False))
	assert tbl2_swap_rows['styleVerified'] is False

	await browser_eval(
		jev_browser,
		"document.getElementById('sv').innerHTML = '<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>';",
	)
	tbl2_ok = json.loads(await _call_on_node(jev_browser, sv_node, _VERIFY_RICH_TEXT_JS, [tbl2_exp], await_promise=False))
	assert tbl2_ok['styleVerified'] is True
