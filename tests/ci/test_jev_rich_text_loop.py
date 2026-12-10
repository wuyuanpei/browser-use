"""Regression tests for Jev rich-text editing, caret preservation, toolbar/swatch/grid perception, and editor_format loop."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from browser_use.agent.jev import helpers as jev_helpers
from browser_use.agent.jev import state
from browser_use.agent.jev.views import (
	Candidate,
	DelegateSubgoalParams,
	JevSettings,
	Observation,
	SubgoalRun,
)
from browser_use.browser.events import TypeTextEvent
from browser_use.dom.views import DOMRect, EnhancedDOMTreeNode, EnhancedSnapshotNode, NodeType
from browser_use.llm.base import BaseChatModel
from browser_use.llm.views import ChatInvokeCompletion
from tests.ci.jev_support import browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401


def _make_node(
	tag: str,
	*,
	node_id: int,
	attrs: dict[str, str] | None = None,
	rect: tuple[float, float, float, float] = (0, 0, 20, 20),
	clickable: bool = False,
	listener: bool = False,
	styles: dict[str, str] | None = None,
	children: list[EnhancedDOMTreeNode] | None = None,
	text: str = '',
) -> EnhancedDOMTreeNode:
	dom_rect = DOMRect(x=rect[0], y=rect[1], width=rect[2], height=rect[3])
	snap = EnhancedSnapshotNode(
		is_clickable=clickable,
		cursor_style='pointer' if clickable else None,
		bounds=dom_rect,
		clientRects=dom_rect,
		scrollRects=None,
		computed_styles=styles or {},
		paint_order=None,
		stacking_contexts=None,
	)
	node = EnhancedDOMTreeNode(
		node_id=node_id,
		backend_node_id=node_id,
		node_type=NodeType.ELEMENT_NODE,
		node_name=tag.upper(),
		node_value='',
		attributes=dict(attrs or {}),
		is_scrollable=False,
		is_visible=True,
		absolute_position=dom_rect,
		target_id='t1',
		frame_id=None,
		session_id=None,
		content_document=None,
		shadow_root_type=None,
		shadow_roots=None,
		parent_node=None,
		children_nodes=[],
		ax_node=None,
		snapshot_node=snap,
		has_js_click_listener=listener,
	)
	kids: list[EnhancedDOMTreeNode] = []
	if text:
		txt_node = EnhancedDOMTreeNode(
			node_id=node_id * 100 + 1,
			backend_node_id=node_id * 100 + 1,
			node_type=NodeType.TEXT_NODE,
			node_name='#text',
			node_value=text,
			attributes={},
			is_scrollable=False,
			is_visible=True,
			absolute_position=dom_rect,
			target_id='t1',
			frame_id=None,
			session_id=None,
			content_document=None,
			shadow_root_type=None,
			shadow_roots=None,
			parent_node=node,
			children_nodes=[],
			ax_node=None,
			snapshot_node=None,
		)
		kids.append(txt_node)
	for child in children or []:
		child.parent_node = node
		kids.append(child)
	node.children_nodes = kids
	return node


def _cand(node: EnhancedDOMTreeNode, *, name: str = '', role: str | None = None, editable: bool = False) -> Candidate:
	r = node.absolute_position
	return Candidate(
		key=str(node.backend_node_id),
		kind='element',
		index=node.backend_node_id,
		role=role or node.tag_name,
		name=name,
		tag=node.tag_name,
		editable=editable,
		rect={'x': int(r.x), 'y': int(r.y), 'w': int(r.width), 'h': int(r.height)} if r else None,
	)


async def test_rich_text_caret_formatting_tag_void_safety_and_multiparagraph_replace(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/rt-caret',
		"""
		<div id="ed-fmt" role="textbox" aria-label="格式正文" contenteditable="true" style="width:400px;height:120px;border:1px solid #ccc"><p>前文</p><p><strong id="b"><br></strong></p></div>
		<div id="ed-zwsp" role="textbox" aria-label="零宽格式" contenteditable="true" style="width:400px;height:120px;border:1px solid #ccc"><p>前文<span id="red" style="color:rgb(255,0,0)">&#8203;</span></p></div>
		<div id="ed-void" role="textbox" aria-label="组件正文" contenteditable="true" style="width:400px;height:120px;border:1px solid #ccc"><p>起点<span id="void-pill" contenteditable="false" data-slate-void="true">[附件]</span></p></div>
		<div id="ed-multi" role="textbox" aria-label="多段正文" contenteditable="true" style="width:400px;height:140px;border:1px solid #ccc"><p>旧第一段</p><p>旧第二段</p></div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	by_id = {node.attributes.get('id'): node for node in summary.dom_state.selector_map.values()}

	event = await jev_browser.event_bus.dispatch(TypeTextEvent(node=by_id['ed-fmt'], text='加粗字', clear=False))
	await event.event_result(raise_if_any=True)
	assert await browser_eval(jev_browser, "document.getElementById('b').textContent") == '加粗字'
	event = await jev_browser.event_bus.dispatch(TypeTextEvent(node=by_id['ed-zwsp'], text='红字', clear=False))
	await event.event_result(raise_if_any=True)
	assert '红字' in await browser_eval(jev_browser, "document.getElementById('red').textContent")

	event = await jev_browser.event_bus.dispatch(TypeTextEvent(node=by_id['ed-void'], text='后缀', clear=False))
	await event.event_result(raise_if_any=True)
	assert await browser_eval(jev_browser, "document.getElementById('void-pill').textContent") == '[附件]'
	assert '后缀' in await browser_eval(jev_browser, "document.getElementById('ed-void').innerText")

	event = await jev_browser.event_bus.dispatch(TypeTextEvent(node=by_id['ed-multi'], text='全新替换内容', clear=True))
	await event.event_result(raise_if_any=True)
	assert await browser_eval(jev_browser, "document.getElementById('ed-multi').innerText.trim()") == '全新替换内容'


async def test_rich_text_value_format_and_non_editable_combobox(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/rt-obs',
		"""
		<div id="ed" role="textbox" aria-label="邮件正文" contenteditable="true" style="width:400px;height:160px;font-family:sans-serif">
			<span class="ql-placeholder" aria-hidden="true">请输入正文</span>
			<p><span style="font-family:Georgia">引用段落</span> <a href="https://example.org/ref">参考链接</a></p>
		</div>
		<div id="custom-combo" role="combobox" tabindex="0" onclick="window.opened=true" style="width:160px;height:32px;border:1px solid #999">选择分类</div>
		<input id="input-combo" role="combobox" type="text" aria-label="搜索城市" style="width:160px;height:32px">
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)

	ed_cand = next(c for c in obs.candidates['TYPE_TEXT'] if c.name == '邮件正文')
	assert ed_cand.value is not None
	assert '引用段落' in ed_cand.value and '请输入正文' not in ed_cand.value

	assert ed_cand.index is not None
	ed_node = summary.dom_state.selector_map[ed_cand.index]
	fmt = await state.read_rich_text_format(jev_browser, ed_node)
	assert fmt is not None and 'font=Georgia' in fmt and 'link=https://example.org/ref' in fmt
	assert obs.editor_format == fmt

	type_ids = {
		summary.dom_state.selector_map[c.index].attributes.get('id') for c in obs.candidates['TYPE_TEXT'] if c.index is not None
	}
	click_ids = {
		summary.dom_state.selector_map[c.index].attributes.get('id') for c in obs.candidates['CLICK'] if c.index is not None
	}
	assert 'custom-combo' not in type_ids and 'custom-combo' in click_ids
	assert 'input-combo' in type_ids


@pytest.mark.parametrize(
	('raw', 'req_mode', 'rich_text', 'tag', 'expected'),
	[
		(' 2026-12-07', 'auto', True, 'div', ' 2026-12-07'),
		('\n张三\n李四\n', 'append', True, 'div', '\n张三\n李四'),
		(' 2026-12-07\n', 'append', False, 'input', ' 2026-12-07'),
		('  hello  ', 'replace', False, 'input', 'hello'),
		('   ', 'append', True, 'div', None),
	],
)
async def test_text_helper_append_whitespace_guardrails(raw, req_mode, rich_text, tag, expected):
	settings = JevSettings(jev_api_key='test')
	fake_llm = SimpleNamespace(model='mock')

	async def fake_invoke(role, llm, messages, **kwargs):
		return ChatInvokeCompletion(completion=jev_helpers.TextReply(text=raw), usage=None)

	helper = jev_helpers.ModelHelpers(settings, cast(BaseChatModel, fake_llm), fake_invoke, 5.0)
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective='Append date', completion='Date visible', reason='ok', text_mode=req_mode),
		identity='id',
		max_actions=5,
		started_step=1,
		start_url='https://example.org',
		start_site='example.org',
	)
	field = Candidate(
		key='10', kind='element', index=10, role='textbox', name='正文', tag=tag, editable=True, rich_text=rich_text, value='Hi'
	)
	obs = Observation(
		step=1,
		url='https://example.org',
		title='T',
		scroll={'y': 0, 'viewport_height': 700, 'page_height': 700, 'pixels_above': 0, 'pixels_below': 0},
		visible_text='Hi',
		links=[],
		candidates={'TYPE_TEXT': [field]},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='fp',
	)
	out = await helper.text('Goal', run, obs, field, [])
	assert out == expected


def test_toolbar_v2_swatches_v2_and_table_grid_cells():
	bar_span = _make_node('span', node_id=101, attrs={'style': 'background-color: #ff9900'}, rect=(50, 20, 14, 3))
	color_apply = _make_node(
		'div',
		node_id=102,
		attrs={'class': 'ui-split-btn-left'},
		rect=(50, 10, 24, 24),
		clickable=True,
		children=[bar_span],
	)
	color_drop = _make_node('div', node_id=103, attrs={'class': 'ui-split-btn-right'}, rect=(74, 10, 12, 24), clickable=True)
	split_wrap = _make_node(
		'div',
		node_id=104,
		attrs={'class': 'xmail-ui-split-btn ui-split-btn-selected', 'title': '字体颜色'},
		rect=(50, 10, 36, 24),
		children=[color_apply, color_drop],
	)
	bold_div = _make_node(
		'div', node_id=105, attrs={'class': 'qm-btn is-active'}, rect=(10, 10, 24, 24), clickable=True, text='B'
	)
	toolbar = _make_node(
		'div', node_id=106, attrs={'class': 'editor-toolbar'}, rect=(0, 0, 400, 40), children=[bold_div, split_wrap]
	)
	nodes = {n.backend_node_id: n for n in (color_apply, color_drop, bold_div, toolbar)}
	c_apply = _cand(color_apply, name='', role='div')
	c_apply.context['icon_hint'] = 'color'
	c_drop = _cand(color_drop, name='', role='div')
	c_drop.context['icon_hint'] = 'dropdown'
	c_bold = _cand(bold_div, name='B', role='div')
	state._describe_toolbar_toggles([c_bold, c_apply, c_drop], nodes)
	assert c_bold.states.get('pressed') is True
	assert c_apply.context.get('current_color') == 'orange (#ff9900)'
	assert c_drop.context.get('toolbar_control') == '字体颜色'

	check_svg = _make_node('svg', node_id=200, rect=(10, 10, 12, 12))
	sw_nodes = [
		_make_node('div', node_id=201, attrs={'style': 'background:#000000'}, rect=(0, 0, 20, 20), clickable=True),
		_make_node(
			'div',
			node_id=202,
			attrs={'style': 'background:#ff9900'},
			rect=(24, 0, 20, 20),
			clickable=True,
			children=[check_svg],
		),
		_make_node('div', node_id=203, attrs={'style': 'background:#00ff00'}, rect=(48, 0, 20, 20), clickable=True),
		_make_node('div', node_id=204, attrs={'style': 'background:#0000ff'}, rect=(72, 0, 20, 20), clickable=True),
	]
	pal = _make_node('div', node_id=205, attrs={'class': 'color-palette'}, rect=(0, 0, 120, 40), children=sw_nodes)
	sw_map = {n.backend_node_id: n for n in (*sw_nodes, pal)}
	sw_cands = [
		_cand(sw_nodes[0], name='', role='div'),
		_cand(sw_nodes[1], name='#ff9900', role='div'),
		_cand(sw_nodes[2], name='', role='div'),
		_cand(sw_nodes[3], name='', role='div'),
	]
	state._describe_color_swatches(sw_cands, sw_map)
	assert sw_cands[1].context.get('color') == 'orange (#ff9900)'
	assert sw_cands[1].states.get('selected') is True
	assert 'selected' not in sw_cands[0].states

	grid_nodes = []
	grid_cands = []
	nid = 300
	for r in range(3):
		for c in range(3):
			nid += 1
			cell = _make_node('div', node_id=nid, rect=(c * 22, r * 22, 20, 20), clickable=True)
			grid_nodes.append(cell)
			grid_cands.append(_cand(cell, name='', role='div'))
	grid_parent = _make_node('div', node_id=350, rect=(0, 0, 80, 80), children=grid_nodes)
	g_map = {n.backend_node_id: n for n in (*grid_nodes, grid_parent)}
	state._describe_table_grid_cells(grid_cands, g_map)
	assert grid_cands[0].context.get('grid_cell') == '1x1'
	assert grid_cands[2].context.get('grid_cell') == '1x3'
	assert grid_cands[8].context.get('grid_cell') == '3x3'


def test_editor_format_updates_fingerprints_only_when_present():
	base = Observation(
		step=1,
		url='https://mail.example.com/compose',
		title='Compose',
		scroll={'y': 0, 'viewport_height': 700, 'page_height': 700, 'pixels_above': 0, 'pixels_below': 0},
		visible_text='Hello',
		links=[],
		candidates={'CLICK': [], 'TYPE_TEXT': [], 'SELECT': [], 'SCROLL_UP': [], 'SCROLL_DOWN': []},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		editor_format=None,
		fingerprint='',
	)
	orange = base.model_copy(update={'editor_format': 'caret=[color=orange]'})
	black = base.model_copy(update={'editor_format': 'caret=[bold]'})
	assert state.fingerprint(base) != state.fingerprint(orange)
	assert state.meaningful_fingerprint(base) != state.meaningful_fingerprint(orange)
	assert state.meaningful_fingerprint(orange) != state.meaningful_fingerprint(black)

	# Quoted text digits inside editor_format are masked in meaningful_fingerprint while style sizes/tables stay exact.
	tick1 = base.model_copy(update={'editor_format': 'bold="Saved 15:01:02" | size=14px="Body" | tables=[2x3]'})
	tick2 = base.model_copy(update={'editor_format': 'bold="Saved 15:01:09" | size=14px="Body" | tables=[2x3]'})
	size_chg = base.model_copy(update={'editor_format': 'bold="Saved 15:01:09" | size=18px="Body" | tables=[2x3]'})
	assert state.meaningful_fingerprint(tick1) == state.meaningful_fingerprint(tick2)
	assert state.meaningful_fingerprint(tick2) != state.meaningful_fingerprint(size_chg)


async def test_plain_to_bold_and_bold_to_plain_both_count_as_handback_progress(jev_browser, httpserver, tmp_path):
	from tests.ci.jev_support import FakeJev
	from tests.ci.test_jev_executor import close_driver, routed, start_stage

	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<button id="toggle-bold" type="button" onclick="ed.innerHTML = ed.querySelector('strong') ? 'Hello' : '<strong>Hello</strong>'">切换加粗</button>
		<div id="ed" role="textbox" aria-label="正文" contenteditable="true" style="width:300px;height:100px">Hello<span contenteditable="false">15:01:02</span></div>
		""",
	)
	FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': '切换加粗'},
			{'operation': 'STEP_DONE'},
		],
	)
	try:
		# Seed URL as already visited so progress must come from editor_format plain('') -> bold.
		executor._progress_urls.add(f'{httpserver.url_for("/stage")}')
		assert (await routed(agent)).model_output is not None
		assert executor.runs[-1].start_editor_format == ''
		assert (await routed(agent)).model_output is None
		assert executor._no_progress_runs == 0
		assert executor._last_rich_text_format and 'bold="Hello"' in executor._last_rich_text_format
		# Non-editable span inside editor must not leak into editor_format.
		assert '15:01:02' not in executor._last_rich_text_format
	finally:
		await close_driver(agent)


async def test_embedded_iframe_directional_headroom_and_shadow_host_safety(jev_browser, httpserver):
	serve_page(
		httpserver,
		'/scroll-inner',
		'<style>html,body{margin:0;height:260vh}</style><p>Top</p><div style="height:200vh"></div><p>Bottom</p>',
	)
	url = serve_page(
		httpserver,
		'/scroll-outer',
		"""
		<style>html{overflow:hidden} body{margin:0;height:210vh} iframe{position:fixed;inset:0;width:100%;height:100%;border:0}</style>
		<iframe id="f" src="/scroll-inner"></iframe>
		""",
	)
	await jev_browser.navigate_to(url)
	s1 = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	o1 = await state.observe(jev_browser, s1, JevSettings(), 1)
	assert o1.scroll_observation is not None
	assert o1.scroll_observation.center_embedded is True
	assert o1.scroll_observation.center_embedded_can_scroll_down is True
	assert o1.scroll_observation.center_embedded_can_scroll_up is False
	assert any(c.key == 'page' for c in o1.candidates['SCROLL_DOWN'])

	# Scroll iframe all the way to the bottom: downward headroom becomes False, upward becomes True.
	await browser_eval(jev_browser, 'f.contentWindow.scrollTo(0, f.contentDocument.documentElement.scrollHeight)')
	s2 = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	o2 = await state.observe(jev_browser, s2, JevSettings(), 2)
	assert o2.scroll_observation is not None
	assert o2.scroll_observation.center_embedded_can_scroll_down is False
	assert o2.scroll_observation.center_embedded_can_scroll_up is True
	assert not any(c.key == 'page' for c in o2.candidates['SCROLL_DOWN'])


def test_can_check_scroll_content_breaks_at_bottom_bare_iframe_while_protecting_scrollable_and_opaque():
	from browser_use.agent.jev import service
	from browser_use.agent.jev.views import ScrollEffect, ScrollObservation

	def _obs_with(so: ScrollObservation) -> Observation:
		return Observation(
			step=1,
			url='https://example.org/doc',
			title='Doc',
			scroll={'y': 0},
			visible_text='Opening',
			links=[],
			candidates={},
			tabs=[],
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			scroll_observation=so,
			fingerprint='fp',
		)

	effect = ScrollEffect(target_key='page', root_delta_y=0, center_delta_y=None, measurable=False)
	at_bottom = _obs_with(
		ScrollObservation(
			target_id='t1',
			document=1.0,
			root_y=0,
			center_embedded=True,
			center_embedded_opaque=False,
			center_embedded_scrollable=True,
			center_embedded_can_scroll_down=False,
			center_embedded_can_scroll_up=True,
		)
	)
	assert service._can_check_scroll_content(effect, at_bottom, at_bottom, down=True) is True
	assert service._can_check_scroll_content(effect, at_bottom, at_bottom, down=False) is False

	scrollable = _obs_with(
		ScrollObservation(
			target_id='t1',
			document=1.0,
			root_y=0,
			center_embedded=True,
			center_embedded_opaque=False,
			center_embedded_scrollable=True,
			center_embedded_can_scroll_down=True,
			center_embedded_can_scroll_up=False,
		)
	)
	assert service._can_check_scroll_content(effect, scrollable, at_bottom, down=True) is False

	opaque = _obs_with(
		ScrollObservation(
			target_id='t1',
			document=1.0,
			root_y=0,
			center_embedded=True,
			center_embedded_opaque=True,
			center_embedded_scrollable=False,
			center_embedded_can_scroll_down=False,
			center_embedded_can_scroll_up=False,
		)
	)
	assert service._can_check_scroll_content(effect, opaque, opaque, down=True) is False
	assert service._can_check_scroll_content(effect, opaque, opaque, down=False) is False


def test_progress_state_key_tracks_editor_format_and_current_color_while_masking_quoted_digits():
	def _obs(*, editor_format: str | None = None, color: str | None = None) -> Observation:
		btn = Candidate(
			key='1',
			kind='element',
			index=1,
			role='button',
			name='字体颜色',
			tag='button',
			context={'current_color': color} if color else {},
		)
		return Observation(
			step=1,
			url='https://example.org/compose',
			title='Compose',
			scroll={'y': 0},
			visible_text='Body',
			links=[],
			candidates={'CLICK': [btn]},
			tabs=[],
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			editor_format=editor_format,
			fingerprint='fp',
		)

	assert state.progress_state_key(_obs(editor_format='')) != state.progress_state_key(_obs(editor_format='bold="Hello"'))
	assert state.progress_state_key(_obs(editor_format='color(rgb(255,0,0))="Hello"')) != state.progress_state_key(
		_obs(editor_format='color(rgb(0,128,0))="Hello"')
	)
	assert state.progress_state_key(_obs(editor_format='bold="12:00"')) == state.progress_state_key(
		_obs(editor_format='bold="12:01"')
	)
	assert state.progress_state_key(_obs(color='red')) != state.progress_state_key(_obs(color='blue'))


async def test_smart_omitted_screenshot_stays_text_only_and_resets_rich_text_on_hash_route(tmp_path, monkeypatch):
	from unittest.mock import AsyncMock

	from browser_use import Agent
	from browser_use.agent.jev import service
	from browser_use.agent.jev.views import Handback
	from browser_use.browser import BrowserSession
	from tests.ci.conftest import create_mock_llm

	assert service._rich_text_url_key('HTTPS://EXAMPLE.ORG/editor#/draft/1') == 'https://example.org/editor#/draft/1'
	assert service._rich_text_url_key('https://example.org/editor#/draft/1') != service._rich_text_url_key(
		'https://example.org/editor#/draft/2'
	)

	current_url = {'value': 'https://example.org/editor#/draft/1'}
	monkeypatch.setattr(BrowserSession, 'get_current_page_url', AsyncMock(side_effect=lambda: current_url['value']))
	monkeypatch.setattr(BrowserSession, 'cdp_client', property(lambda _session: None))

	agent = Agent(
		task='Edit rich-text drafts',
		llm=create_mock_llm(),
		jev=JevSettings(
			jev_api_key='test-only',
			trace_path=tmp_path / 'trace.jsonl',
			screenshot_policy='smart',
		),
		use_judge=False,
		use_vision=False,
		enable_signal_handler=False,
		file_system_path=str(tmp_path / 'agent'),
	)
	executor = agent._jev
	assert executor is not None
	try:
		res1 = await agent.tools.registry.execute_action(
			'delegate_subgoal',
			{
				'objective': '编辑草稿一正文',
				'completion': '草稿一正文已写入',
				'reason': '首阶段需识别富文本工具栏',
				'screenshot_required': True,
				'screenshot_reason': 'Identify unlabeled toolbar icons.',
			},
			browser_session=agent.browser_session,
		)
		assert not res1.error
		run1 = executor.runs[-1]
		assert run1.vision is True and run1.vision_source == 'planner'

		ed_node = _make_node('div', node_id=501, attrs={'contenteditable': 'true'}, rect=(10, 50, 300, 120))
		icon_cands = [
			Candidate(
				key=str(600 + i),
				kind='element',
				index=600 + i,
				role='button',
				name='',
				context={'unlabeled': 'icon'},
			)
			for i in range(3)
		]
		executor._last_rich_text_field = service._TypedField(('t1', 1.0, current_url['value']), ed_node)
		executor._last_rich_text_format = 'bold="Draft1"'
		executor.last_observation = Observation(
			step=1,
			url=current_url['value'],
			title='Draft 1',
			scroll={'y': 0},
			visible_text='Draft 1',
			links=[],
			candidates={
				'TYPE_TEXT': [
					Candidate(key='501', kind='element', index=501, role='textbox', name='正文', editable=True, rich_text=True)
				],
				'CLICK': icon_cands,
			},
			tabs=[],
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			fingerprint='draft1',
		)
		run1.status = 'handed_back'
		run1.handback = Handback(reason='step_done', detail='done', step=1, fingerprint='draft1')

		# Same hash route with omitted screenshot_required: must stay text-only (no carryover) while keeping draft state.
		res2 = await agent.tools.registry.execute_action(
			'delegate_subgoal',
			{
				'objective': '给草稿一追加落款',
				'completion': '落款已追加',
				'reason': '继续在当前草稿追加文字',
			},
			browser_session=agent.browser_session,
		)
		assert not res2.error
		run2 = executor.runs[-1]
		assert run2.vision is False and run2.vision_source is None
		assert executor._last_rich_text_field is not None
		assert executor._last_rich_text_format == 'bold="Draft1"'

		run2.status = 'handed_back'
		run2.handback = Handback(reason='step_done', detail='done', step=2, fingerprint='draft1b')

		# Switching SPA hash route (#/draft/1 -> #/draft/2): must stay text-only AND reset prior draft's rich-text cache.
		current_url['value'] = 'https://example.org/editor#/draft/2'
		res3 = await agent.tools.registry.execute_action(
			'delegate_subgoal',
			{
				'objective': '查看草稿二正文',
				'completion': '已读取草稿二内容',
				'reason': '切换到另一份草稿',
			},
			browser_session=agent.browser_session,
		)
		assert not res3.error
		run3 = executor.runs[-1]
		assert run3.vision is False and run3.vision_source is None
		assert executor._last_rich_text_field is None
		assert executor._last_rich_text_format is None
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await executor.aclose()


@pytest.mark.parametrize(
	('replacement', 'dom_values', 'should_succeed'),
	[
		('第一行\n第二行', ['第一行 第二行', '第一行 第二行'], False),
		('第一行\n第二行', ['第一行第二行', '第一行第二行'], False),
		('第一行\n第二行', ['第一行第二行', '第一行\n\n第二行\n'], True),
		('a b\nc d', ['\u200ba\xa0b\nc d', 'a\xa0b\n\nc  d'], True),
		('', ['\u200b', '\n'], True),
		('   ', ['', ''], False),
	],
	ids=[
		'newline-collapsed-to-space-rejected',
		'newline-dropped-rejected',
		'paragraph-block-newlines-accepted',
		'zwsp-and-nbsp-within-lines-accepted',
		'empty-clear-with-empty-paragraph-accepted',
		'whitespace-only-cleared-to-empty-rejected',
	],
)
async def test_replace_rich_text_preserves_line_breaks_and_rejects_collapsed_lines(replacement, dom_values, should_succeed):
	from unittest.mock import AsyncMock

	from browser_use.browser import BrowserSession
	from browser_use.browser.views import BrowserError
	from browser_use.browser.watchdogs.default_action_watchdog import DefaultActionWatchdog

	send = SimpleNamespace(
		Input=SimpleNamespace(dispatchKeyEvent=AsyncMock(), insertText=AsyncMock()),
		Runtime=SimpleNamespace(
			callFunctionOn=AsyncMock(
				side_effect=[
					{'result': {'value': 8}},
					{'result': {'value': dom_values}},
				]
			)
		),
	)
	cdp = SimpleNamespace(cdp_client=SimpleNamespace(send=send), session_id='sid')
	browser = BrowserSession()
	watchdog = DefaultActionWatchdog(browser_session=browser, event_bus=browser.event_bus)

	if should_succeed:
		assert await watchdog._replace_rich_text('obj-1', cdp, replacement, 2) == 8
	else:
		with pytest.raises(BrowserError, match='complete replacement text'):
			await watchdog._replace_rich_text('obj-1', cdp, replacement, 2)
