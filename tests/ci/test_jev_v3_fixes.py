"""Unit tests locking V3.1 & V3.2 fixes: COLLECT applied, text_helper append whitespace,
missing tool_calls salvage/retry, [4032] container dedup, toolbar/swatch/grid perception,
JPEG screenshot passthrough, media-stub metadata, and rich-text smart vision carryover.
"""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from pydantic import BaseModel

from browser_use.agent.jev import helpers as jev_helpers
from browser_use.agent.jev import prompts as jev_prompts
from browser_use.agent.jev import state as jev_state
from browser_use.agent.jev.service import JevExecutor
from browser_use.agent.jev.views import (
	Candidate,
	DelegateSubgoalParams,
	JevSettings,
	Observation,
	SubgoalRun,
)
from browser_use.agent.jev.vision import prepare_screenshot
from browser_use.agent.service import Agent
from browser_use.browser.views import BrowserStateSummary
from browser_use.dom.views import DOMRect, EnhancedDOMTreeNode, EnhancedSnapshotNode, NodeType
from browser_use.llm.base import BaseChatModel
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.llm.exceptions import ModelOutputFormatError, ModelProviderError
from browser_use.llm.views import ChatInvokeCompletion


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


# 1. [4032] QQ Mail scroll-body container dedup regression
def test_drop_click_wrappers_drops_tabindex_scroll_popup_wrapping_default_color_and_swatches():
	btn_text = _make_node('div', node_id=4035, rect=(758, 288, 52, 18), text='默认颜色')
	btn = _make_node('div', node_id=4033, rect=(700, 285, 168, 24), clickable=True, children=[btn_text])
	swatch1 = _make_node(
		'div', node_id=4038, attrs={'style': 'background-color: #2e3033'}, rect=(700, 315, 20, 20), clickable=True
	)
	swatch2 = _make_node(
		'div', node_id=4044, attrs={'style': 'background-color: #ff9900'}, rect=(740, 315, 20, 20), clickable=True
	)
	container = _make_node(
		'div',
		node_id=4032,
		attrs={'class': 'ui-float-scroll-body', 'tabindex': '0'},
		rect=(697, 283, 174, 138),
		clickable=False,
		children=[btn, swatch1, swatch2],
	)
	nodes = {n.backend_node_id: n for n in (container, btn, swatch1, swatch2)}
	clicks = [
		_cand(container, name='默认颜色', role='div'),
		_cand(btn, name='默认颜色', role='div'),
		_cand(swatch1, name='', role='div'),
		_cand(swatch2, name='', role='div'),
	]
	kept = jev_state._drop_click_wrappers(clicks, nodes, viewport=(1280, 720), for_targets={})
	kept_keys = [c.key for c in kept]
	assert '4032' not in kept_keys
	assert '4033' in kept_keys and '4038' in kept_keys and '4044' in kept_keys


# 2. text_helper append whitespace preservation vs single-line & replace mode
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


# 3. DeepSeek missing tool_calls: JSON salvage vs prose ModelOutputFormatError vs empty ModelProviderError
class _SimpleOut(BaseModel):
	text: str


async def test_deepseek_missing_tool_calls_salvage_and_format_error(monkeypatch):
	usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, prompt_tokens_details=None, model_extra={})

	def make_resp(content: str | None):
		return SimpleNamespace(
			choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None, content=content), finish_reason='stop')],
			usage=usage,
		)

	llm = ChatDeepSeek(model='deepseek-v4-flash', api_key='k')

	# (a) JSON inside prose -> salvaged cleanly
	fake_client = SimpleNamespace(
		chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=make_resp('Here: {"text": "ok"}'))))
	)
	monkeypatch.setattr(llm, '_client', lambda: fake_client)
	res = await llm.ainvoke([], output_format=_SimpleOut)
	assert res.completion == _SimpleOut(text='ok')
	assert res.usage is not None and res.usage.total_tokens == 15

	# (b) Non-empty non-JSON text -> ModelOutputFormatError with usage preserved + retryable by Planner & AnswerHelper
	fake_client.chat.completions.create = AsyncMock(return_value=make_resp('Sorry I forgot the tool'))
	with pytest.raises(ModelOutputFormatError) as exc_info:
		await llm.ainvoke([], output_format=_SimpleOut)
	assert exc_info.value.usage is not None and exc_info.value.usage.total_tokens == 15
	assert Agent._planner_format_error(exc_info.value) is not None

	# (c) Empty / None content -> preserves ModelProviderError contract
	fake_client.chat.completions.create = AsyncMock(return_value=make_resp(None))
	with pytest.raises(ModelProviderError) as err_info:
		await llm.ainvoke([], output_format=_SimpleOut)
	assert type(err_info.value) is ModelProviderError
	assert str(err_info.value) == 'Expected tool_calls in response but got none'


# 4. AnswerHelper retries on ModelOutputFormatError
async def test_answer_helper_retries_on_model_output_format_error():
	settings = JevSettings(jev_api_key='test')
	calls = 0

	async def fake_invoke(role, llm, messages, **kwargs):
		nonlocal calls
		calls += 1
		if calls == 1:
			raise ModelOutputFormatError('Expected tool_calls in response but got text content', model='deepseek')
		return ChatInvokeCompletion(completion=jev_helpers.AnswerReply(text='Recovered answer'), usage=None)

	helper = jev_helpers.ModelHelpers(settings, cast(BaseChatModel, SimpleNamespace(model='mock')), fake_invoke, 5.0)
	assert await helper.answer({'task': 'test'}) == 'Recovered answer'
	assert calls == 2


# 5. Toolbar v2 (div toggles + color indicator + split-button), swatch selected svg, table grid cells
def test_toolbar_v2_swatches_v2_and_table_grid_cells():
	# Div-based toolbar with active token, color indicator, and split-button label propagation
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
	jev_state._describe_toolbar_toggles([c_bold, c_apply, c_drop], nodes)
	assert c_bold.states.get('pressed') is True
	assert c_apply.context.get('current_color') == 'orange (#ff9900)'
	assert c_drop.context.get('toolbar_control') == '字体颜色'

	# Color palette with hex-named swatch and inner checkmark SVG marking selected=True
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
	jev_state._describe_color_swatches(sw_cands, sw_map)
	assert sw_cands[1].context.get('color') == 'orange (#ff9900)'
	assert sw_cands[1].states.get('selected') is True
	assert 'selected' not in sw_cands[0].states

	# Table 3x3 grid picker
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
	jev_state._describe_table_grid_cells(grid_cands, g_map)
	assert grid_cands[0].context.get('grid_cell') == '1x1'
	assert grid_cands[2].context.get('grid_cell') == '1x3'
	assert grid_cands[8].context.get('grid_cell') == '3x3'


# 6. Direct JPEG passthrough in vision.prepare_screenshot
def test_prepare_screenshot_accepts_jpeg_directly_without_reencode():
	buf = io.BytesIO()
	Image.new('RGB', (800, 600), color=(255, 153, 0)).save(buf, format='JPEG', quality=72)
	raw_b64 = base64.b64encode(buf.getvalue()).decode('ascii')
	prepared = prepare_screenshot(raw_b64, 800, 600, max_side=1600, quality=72)
	assert prepared is not None
	assert prepared.jpeg_b64 == raw_b64
	assert (prepared.width, prepared.height) == (800, 600)


# 7. Zero-cost DOM media-stub detection for SummaryHelper
def test_detect_media_stub_flags_video_and_carousel_without_touching_visible_text():
	vid = _make_node('video', node_id=501, rect=(0, 0, 400, 300))
	root = _make_node('div', node_id=500, rect=(0, 0, 800, 600), children=[vid])
	summary = cast(BrowserStateSummary, SimpleNamespace(dom_state=SimpleNamespace(_root=root)))
	stub = JevExecutor._detect_media_stub(summary, '笔记标题 1/10 #好物')
	assert stub is not None
	assert stub['has_video'] is True
	assert stub['carousel_indicator'] == '1/10'
	assert (
		JevExecutor._detect_media_stub(
			cast(BrowserStateSummary, SimpleNamespace(dom_state=SimpleNamespace(_root=_make_node('div', node_id=502)))),
			'普通正文',
		)
		is None
	)


# 8. Prompt grounding checks & exact count wording
def test_unlocked_prompts_include_exact_count_and_provenance_rules():
	assert 'at most N qualifying items' in jev_prompts.ANSWER_PROMPT
	assert 'search-page aggregate' in jev_prompts.SUMMARY_PROMPT
	assert 'search-page aggregate' in jev_prompts.COLLECTION_EVIDENCE_PROMPT


# 9. editor_format changes fingerprint & meaningful_fingerprint (closes rich-text loop without touching non-editor pages)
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
	assert jev_state.fingerprint(base) != jev_state.fingerprint(orange)
	assert jev_state.meaningful_fingerprint(base) != jev_state.meaningful_fingerprint(orange)
	assert jev_state.meaningful_fingerprint(orange) != jev_state.meaningful_fingerprint(black)
