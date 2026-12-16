"""Unit and real-Chromium E2E tests for V3.3 atomic rich-text editing, semantic readback, and selection."""

import html
import json
from pathlib import Path

from browser_use import Agent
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
			'action': [
				{'delegate_subgoal': {'objective': objective, 'completion': completion, 'reason': 'proceed', **extra}}
			],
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
		"<span>奥创</span><span>：这是一封</span>"
		"<span style='color:#ff9900; background:url(javascript:1)'>会议邮件</span> 2026-12-16"
		"</div>"
		"<ul><li><b>第一项</b></li><li><i>第二项</i></li></ul>"
		"<ol><li>步骤一</li></ol>"
		"<p><a href='https://www.zhihu.com/' onmouseover='evil()'>知乎网站</a> "
		"<a href='javascript:alert(1)'>恶意链接</a></p>"
		"<table><tr><td>人物要立住</td><td>冲突要抓人</td></tr></table>"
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
			"<ul><li>人物要立住</li><li>冲突要抓人</li></ul>"
			"<ol><li>张三</li><li>李四</li></ol>"
			"<p><a href='https://www.zhihu.com/'>知乎网站</a></p>"
			"<table><tr><td>列1</td><td>列2</td></tr></table>"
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
			"<ol><li>张三</li><li>李四</li></ol>"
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
	assert sel_ev['ok'] is True and sel_ev['selected'] == '知乎网站'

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
	q_res = await execute_rich_text_edit(
		jev_browser, summary, None, mode='replace', html_content='<p><b>Quill Native</b></p>'
	)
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
	s_res = await execute_rich_text_edit(
		jev_browser, summary, None, mode='replace', html_content='<p>Should not clobber</p>'
	)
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

