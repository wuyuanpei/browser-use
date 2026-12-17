"""Offline mock unit tests for Jev DOM primitives: select_text, read_structure, and hover."""

from __future__ import annotations

import asyncio
import inspect
import json
import shutil
import subprocess
import sys
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest

from browser_use.agent.jev import skill_dom
from browser_use.agent.jev.skill_dom import (
	MAX_ANCHOR_HREF_CHARS,
	MAX_ANCHORS,
	MAX_CELL_TEXT_CHARS,
	MAX_HTML_CHARS,
	MAX_TABLE_COLS,
	MAX_TABLE_ROWS,
	MAX_TABLES,
	hover,
	read_structure,
	select_text,
)
from browser_use.browser.session import BrowserSession
from browser_use.dom.views import DOMRect, EnhancedDOMTreeNode, EnhancedSnapshotNode, NodeType


def _make_node(
	tag: str = 'div',
	*,
	backend_node_id: int = 42,
	attrs: dict[str, str] | None = None,
	rect: tuple[float, float, float, float] | None = (20.0, 40.0, 120.0, 36.0),
	styles: dict[str, str] | None = None,
) -> EnhancedDOMTreeNode:
	dom_rect = DOMRect(x=rect[0], y=rect[1], width=rect[2], height=rect[3]) if rect is not None else None
	snap = EnhancedSnapshotNode(
		is_clickable=True,
		cursor_style='pointer',
		bounds=dom_rect,
		clientRects=dom_rect,
		scrollRects=None,
		computed_styles=dict(styles or {}),
		paint_order=None,
		stacking_contexts=None,
	)
	return EnhancedDOMTreeNode(
		node_id=backend_node_id,
		backend_node_id=backend_node_id,
		node_type=NodeType.ELEMENT_NODE,
		node_name=tag.upper(),
		node_value='',
		attributes=dict(attrs or {}),
		is_scrollable=False,
		is_visible=True,
		absolute_position=dom_rect,
		target_id='target-1',
		frame_id=None,
		session_id='session-1',
		content_document=None,
		shadow_root_type=None,
		shadow_roots=None,
		parent_node=None,
		children_nodes=[],
		ax_node=None,
		snapshot_node=snap,
		has_js_click_listener=False,
	)


class _CdpHarness:
	"""Offline mock harness capturing exact CDP calls on BrowserSession without launching a browser."""

	def __init__(
		self,
		*,
		session_id: str = 'session-1',
		object_id: str | None = 'obj-42',
		viewport: tuple[int, int] | None = (1280, 720),
		coordinates: list[DOMRect | None] | DOMRect | None = None,
	) -> None:
		self.session_id = session_id
		self.send = Mock()
		self.send.DOM = Mock()
		self.send.Runtime = Mock()
		self.send.Input = Mock()
		self.send.Page = Mock()

		resolved_payload: dict[str, Any] = {'object': {'objectId': object_id} if object_id else {}}
		self.send.DOM.resolveNode = AsyncMock(return_value=resolved_payload)
		self.send.DOM.scrollIntoViewIfNeeded = AsyncMock(return_value={})
		self.send.DOM.getDocument = AsyncMock(side_effect=AssertionError('Full-page DOM.getDocument is forbidden'))

		self.send.Runtime.callFunctionOn = AsyncMock(return_value={'result': {'value': {'ok': True}}})
		self.send.Runtime.releaseObject = AsyncMock(return_value={})
		self.send.Runtime.evaluate = AsyncMock(side_effect=AssertionError('Global Runtime.evaluate is forbidden'))

		self.send.Input.dispatchMouseEvent = AsyncMock(return_value={})

		if viewport is not None:
			self.send.Page.getLayoutMetrics = AsyncMock(
				return_value={'cssLayoutViewport': {'clientWidth': viewport[0], 'clientHeight': viewport[1]}}
			)
		else:
			self.send.Page.getLayoutMetrics = AsyncMock(side_effect=RuntimeError('layout metrics unavailable'))

		cdp_session = Mock()
		cdp_session.session_id = session_id
		cdp_session.cdp_client = Mock()
		cdp_session.cdp_client.send = self.send
		self.cdp_session = cdp_session

		browser = Mock()
		browser.cdp_client_for_node = AsyncMock(return_value=cdp_session)
		if isinstance(coordinates, list):
			browser.get_element_coordinates = AsyncMock(side_effect=coordinates)
		else:
			browser.get_element_coordinates = AsyncMock(return_value=coordinates)
		self.browser = cast(BrowserSession, browser)


def _simulate_text_selection(
	segments: list[str],
	*,
	kind: str = 'contenteditable',
) -> Any:
	"""Realistic multi-node selection simulator invoked via `Runtime.callFunctionOn`."""

	async def _handler(*, params: dict[str, Any], session_id: str) -> dict[str, Any]:
		assert params['returnByValue'] is True
		assert params['functionDeclaration'] == skill_dom._SELECT_TEXT_JS
		args = [item['value'] for item in params['arguments']]
		phrase, collapse, _max_scan = args
		full_text = ''.join(segments)

		hits: list[int] = []
		pos = 0
		while pos <= len(full_text) - len(phrase):
			idx = full_text.find(phrase, pos)
			if idx == -1:
				break
			hits.append(idx)
			pos = idx + 1

		if not hits:
			return {'result': {'value': {'ok': False, 'error': 'Phrase not found in target', 'matches': 0}}}
		if len(hits) > 1:
			return {
				'result': {
					'value': {
						'ok': False,
						'error': 'Ambiguous phrase: multiple matches in target',
						'matches': len(hits),
					}
				}
			}

		start = hits[0]
		end = start + len(phrase)

		node_for_offset: list[int] = []
		for seg_idx, seg in enumerate(segments):
			node_for_offset.extend([seg_idx] * len(seg))
		cross_node = kind == 'contenteditable' and len(segments) > 1 and node_for_offset[start] != node_for_offset[end - 1]

		sel_start = end if collapse == 'end' else start
		sel_end = start if collapse == 'start' else end
		return {
			'result': {
				'value': {
					'ok': True,
					'kind': kind,
					'selected_text': '' if collapse else full_text[sel_start:sel_end],
					'matched_text': phrase,
					'collapsed': bool(collapse),
					'collapse': collapse,
					'start': sel_start,
					'end': sel_end,
					'cross_node': cross_node,
				}
			}
		}

	return _handler


def test_public_signatures_and_static_js_boundaries() -> None:
	sig_select = inspect.signature(select_text)
	assert list(sig_select.parameters) == ['browser', 'node', 'phrase', 'collapse']
	assert sig_select.parameters['collapse'].default == ''

	sig_read = inspect.signature(read_structure)
	assert list(sig_read.parameters) == ['browser', 'node']

	sig_hover = inspect.signature(hover)
	assert list(sig_hover.parameters) == ['browser', 'node']

	assert inspect.iscoroutinefunction(select_text)
	assert inspect.iscoroutinefunction(read_structure)
	assert inspect.iscoroutinefunction(hover)

	for js_source in (skill_dom._SELECT_TEXT_JS, skill_dom._READ_STRUCTURE_JS, skill_dom._HOVER_POINT_JS):
		assert 'eval(' not in js_source
		assert 'new Function' not in js_source
		assert 'document.querySelectorAll' not in js_source
		assert 'document.links' not in js_source

	for forbidden_os_mod in ('pyautogui', 'win32api', 'pynput'):
		assert forbidden_os_mod not in sys.modules


@pytest.mark.parametrize(
	('kind', 'tag', 'segments', 'phrase', 'collapse', 'expected_start', 'expected_end', 'expected_cross'),
	[
		('input', 'input', ['Order #2026-ALPHA confirmed'], '2026-ALPHA', '', 7, 17, False),
		('textarea', 'textarea', ['First paragraph\nSecond line'], 'Second', 'start', 16, 16, False),
		('textarea', 'textarea', ['First paragraph\nSecond line'], 'Second', 'end', 22, 22, False),
		('contenteditable', 'div', ['Hello ', 'bold ', 'italic', ' world'], 'bold italic', '', 6, 17, True),
		('contenteditable', 'div', ['Hello ', 'bold ', 'italic', ' world'], 'bold italic', 'end', 17, 17, True),
		('contenteditable', 'div', ['写好故事的', '三个', '关键点'], '三个关键点', 'start', 5, 5, True),
	],
)
async def test_select_text_supports_input_textarea_and_multinode_contenteditable(
	kind: str,
	tag: str,
	segments: list[str],
	phrase: str,
	collapse: str,
	expected_start: int,
	expected_end: int,
	expected_cross: bool,
) -> None:
	attrs = {'contenteditable': 'true'} if kind == 'contenteditable' else {'type': 'text'}
	node = _make_node(tag, backend_node_id=101, attrs=attrs)
	harness = _CdpHarness()
	harness.send.Runtime.callFunctionOn.side_effect = _simulate_text_selection(segments, kind=kind)

	result = await select_text(harness.browser, node, phrase, collapse=collapse)

	assert result['ok'] is True
	assert result['kind'] == kind
	assert result['matched_text'] == phrase
	assert result['collapse'] == collapse
	assert result['collapsed'] is bool(collapse)
	assert result['selected_text'] == ('' if collapse else phrase)
	assert result['start'] == expected_start
	assert result['end'] == expected_end
	assert result['cross_node'] is expected_cross
	harness.send.DOM.resolveNode.assert_awaited_once_with(params={'backendNodeId': 101}, session_id='session-1')
	harness.send.Runtime.releaseObject.assert_awaited_once_with(params={'objectId': 'obj-42'}, session_id='session-1')


@pytest.mark.parametrize(
	('segments', 'phrase', 'expected_matches'),
	[
		(['repeat word and repeat word'], 'repeat word', 2),
		(['aaaa'], 'aa', 3),
		(['Hello ', 'world'], 'missing', 0),
	],
)
async def test_select_text_rejects_ambiguous_or_missing_phrases(
	segments: list[str],
	phrase: str,
	expected_matches: int,
) -> None:
	node = _make_node('div', attrs={'contenteditable': 'true'})
	harness = _CdpHarness()
	harness.send.Runtime.callFunctionOn.side_effect = _simulate_text_selection(segments, kind='contenteditable')

	result = await select_text(harness.browser, node, phrase)

	assert result['ok'] is False
	assert result['matches'] == expected_matches
	assert ('Ambiguous' in result['error']) if expected_matches > 1 else ('not found' in result['error'])
	harness.send.Runtime.releaseObject.assert_awaited_once()


async def test_select_text_never_injects_script_and_releases_object_on_error() -> None:
	adversarial_phrase = '"); window.__injected = true; `${alert(1)}` //'
	node = _make_node('textarea', backend_node_id=77)
	harness = _CdpHarness()
	harness.send.Runtime.callFunctionOn.side_effect = _simulate_text_selection(
		[f'Prefix {adversarial_phrase} Suffix'],
		kind='textarea',
	)

	result = await select_text(harness.browser, node, adversarial_phrase)

	assert result['ok'] is True
	assert result['selected_text'] == adversarial_phrase
	call_kwargs = harness.send.Runtime.callFunctionOn.await_args
	assert call_kwargs is not None
	params = call_kwargs.kwargs['params']
	assert adversarial_phrase not in params['functionDeclaration']
	assert params['arguments'][0] == {'value': adversarial_phrase}
	harness.send.Runtime.evaluate.assert_not_awaited()

	# Also verify releaseObject runs when callFunctionOn returns exceptionDetails.
	err_harness = _CdpHarness()
	err_harness.send.Runtime.callFunctionOn = AsyncMock(
		return_value={'exceptionDetails': {'text': 'ReferenceError'}, 'result': {}}
	)
	err_res = await select_text(err_harness.browser, node, 'anything')
	assert err_res['ok'] is False
	assert 'ReferenceError' in err_res['error']
	err_harness.send.Runtime.releaseObject.assert_awaited_once_with(params={'objectId': 'obj-42'}, session_id='session-1')


@pytest.mark.parametrize(
	('collapse', 'tampered_payload'),
	[
		('', {'ok': True, 'kind': 'input', 'selected_text': 'wrong text', 'collapsed': False, 'start': 0, 'end': 10}),
		('', {'ok': True, 'kind': 'contenteditable', 'selected_text': 'target', 'collapsed': True, 'start': 4, 'end': 4}),
		('start', {'ok': True, 'kind': 'input', 'selected_text': 'target', 'collapsed': True, 'start': 0, 'end': 0}),
		('end', {'ok': True, 'kind': 'textarea', 'selected_text': '', 'collapsed': False, 'start': 6, 'end': 6}),
		('end', {'ok': True, 'kind': 'textarea', 'selected_text': '', 'collapsed': True, 'start': 0, 'end': 6}),
	],
)
async def test_select_text_rejects_inconsistent_verification_payload(
	collapse: str,
	tampered_payload: dict[str, Any],
) -> None:
	node = _make_node('input', attrs={'type': 'text'})
	harness = _CdpHarness()
	harness.send.Runtime.callFunctionOn = AsyncMock(return_value={'result': {'value': tampered_payload}})

	result = await select_text(harness.browser, node, 'target', collapse=collapse)

	assert result['ok'] is False
	assert 'verification failed' in result['error'].lower()


async def test_select_text_accepts_nbsp_and_zero_width_normalized_live_selection() -> None:
	node = _make_node('div', attrs={'contenteditable': 'true'})
	harness = _CdpHarness()
	harness.send.Runtime.callFunctionOn = AsyncMock(
		return_value={
			'result': {
				'value': {
					'ok': True,
					'kind': 'contenteditable',
					'selected_text': 'Hello\u00a0\u200bworld',
					'collapsed': False,
					'start': 0,
					'end': 11,
					'cross_node': True,
				}
			}
		}
	)

	result = await select_text(harness.browser, node, 'Hello world')
	assert result['ok'] is True
	assert result['cross_node'] is True


@pytest.mark.parametrize(
	('phrase', 'collapse', 'node'),
	[
		('', '', _make_node('input')),
		('valid', 'middle', _make_node('input')),
		('valid', '', _make_node('input', backend_node_id=0)),
		('secret', '', _make_node('input', attrs={'type': 'password'})),
		('code', '', _make_node('input', attrs={'autocomplete': 'one-time-code'})),
		('card', '', _make_node('input', attrs={'autocomplete': 'section-pay cc-number'})),
	],
)
async def test_select_text_precheck_blocks_invalid_and_sensitive_inputs_without_cdp(
	phrase: str,
	collapse: str,
	node: EnhancedDOMTreeNode,
) -> None:
	harness = _CdpHarness()
	result = await select_text(harness.browser, node, phrase, collapse=collapse)
	assert result['ok'] is False
	harness.send.DOM.resolveNode.assert_not_awaited()
	harness.send.Runtime.callFunctionOn.assert_not_awaited()


async def test_read_structure_returns_html_full_anchors_and_formatted_tables() -> None:
	long_href = 'https://docs.example.org/portal/guide?section=rich-editor&ref=' + ('a' * 140)
	node = _make_node('section', backend_node_id=303)
	harness = _CdpHarness()
	mock_payload: dict[str, Any] = {
		'ok': True,
		'tag': 'section',
		'html': '<section><a href="/portal/guide">Guide</a><table><tr><th>Dept</th><th>Q1</th></tr></table></section>',
		'html_truncated': False,
		'anchors': [
			{
				'text': 'Guide Documentation',
				'href': long_href,
				'raw_href': '/portal/guide?section=rich-editor',
				'title': 'Open full guide',
			}
		],
		'anchors_truncated': False,
		'tables': [
			{
				'caption': 'Quarterly Revenue',
				'row_count': 2,
				'col_count': 3,
				'rows': [['Dept', 'Revenue'], ['North', '$120k', 'Details']],
				'cells': [
					{
						'row': 0,
						'col': 0,
						'rowspan': 1,
						'colspan': 1,
						'tag': 'th',
						'header': True,
						'text': 'Dept',
						'format': {'bold': True},
					},
					{
						'row': 0,
						'col': 1,
						'rowspan': 1,
						'colspan': 2,
						'tag': 'th',
						'header': True,
						'text': 'Revenue',
						'format': {'bold': True, 'align': 'center', 'background_color': 'rgb(238, 238, 255)'},
					},
					{
						'row': 1,
						'col': 1,
						'rowspan': 1,
						'colspan': 1,
						'tag': 'td',
						'header': False,
						'text': '$120k',
						'format': {'bold': True, 'color': 'rgb(220, 0, 0)'},
					},
					{
						'row': 1,
						'col': 2,
						'rowspan': 1,
						'colspan': 1,
						'tag': 'td',
						'header': False,
						'text': 'Details',
						'format': {'italic': True, 'links': [{'text': 'Details', 'href': 'https://docs.example.org/q1'}]},
					},
				],
				'rows_truncated': False,
				'cols_truncated': False,
			}
		],
		'tables_truncated': False,
		'truncated': False,
		'redacted_sensitive': False,
	}
	harness.send.Runtime.callFunctionOn = AsyncMock(return_value={'result': {'value': mock_payload}})

	result = await read_structure(harness.browser, node)

	assert result['ok'] is True
	assert result['tag'] == 'section'
	assert result['truncated'] is False
	assert result['html_truncated'] is False
	assert result['anchors_truncated'] is False
	assert result['tables_truncated'] is False
	assert len(result['anchors']) == 1
	assert result['anchors'][0]['href'] == long_href
	assert result['anchors'][0]['raw_href'] == '/portal/guide?section=rich-editor'
	assert result['anchors'][0]['title'] == 'Open full guide'

	table = result['tables'][0]
	assert table['caption'] == 'Quarterly Revenue'
	assert table['row_count'] == 2
	assert table['col_count'] == 3
	assert table['cells'][1]['colspan'] == 2
	assert table['cells'][1]['format']['align'] == 'center'
	assert table['cells'][2]['format'] == {'bold': True, 'color': 'rgb(220, 0, 0)'}
	assert table['cells'][3]['format']['links'][0]['href'] == 'https://docs.example.org/q1'
	harness.send.DOM.resolveNode.assert_awaited_once_with(params={'backendNodeId': 303}, session_id='session-1')
	harness.send.Runtime.evaluate.assert_not_awaited()
	harness.send.Runtime.releaseObject.assert_awaited_once()


async def test_read_structure_enforces_truncation_markers_across_sections() -> None:
	node = _make_node('div', backend_node_id=304)
	harness = _CdpHarness()
	oversized_payload: dict[str, Any] = {
		'ok': True,
		'tag': 'div',
		'html': '<div>' + ('x' * (MAX_HTML_CHARS + 500)) + '</div>',
		'html_truncated': False,
		'anchors': [
			{'text': f'Link {i}', 'href': 'https://example.org/' + ('p' * (MAX_ANCHOR_HREF_CHARS + 50))}
			for i in range(MAX_ANCHORS + 5)
		],
		'anchors_truncated': False,
		'tables': [
			{
				'row_count': MAX_TABLE_ROWS + 3,
				'col_count': MAX_TABLE_COLS + 4,
				'rows': [
					['c' * (MAX_CELL_TEXT_CHARS + 20) for _ in range(MAX_TABLE_COLS + 4)] for _ in range(MAX_TABLE_ROWS + 3)
				],
				'cells': [
					{'row': 0, 'col': 0, 'tag': 'td', 'header': False, 'text': 'z' * (MAX_CELL_TEXT_CHARS + 40), 'format': {}},
					{'row': MAX_TABLE_ROWS + 1, 'col': 0, 'tag': 'td', 'header': False, 'text': 'dropped row', 'format': {}},
				],
			}
			for _ in range(MAX_TABLES + 2)
		],
		'tables_truncated': False,
	}
	harness.send.Runtime.callFunctionOn = AsyncMock(return_value={'result': {'value': oversized_payload}})

	result = await read_structure(harness.browser, node)

	assert result['ok'] is True
	assert result['truncated'] is True
	assert result['html_truncated'] is True
	assert len(result['html']) == MAX_HTML_CHARS
	assert result['anchors_truncated'] is True
	assert len(result['anchors']) == MAX_ANCHORS
	assert len(result['anchors'][0]['href']) == MAX_ANCHOR_HREF_CHARS
	assert result['tables_truncated'] is True
	assert len(result['tables']) == MAX_TABLES
	first_table = result['tables'][0]
	assert first_table['rows_truncated'] is True
	assert first_table['cols_truncated'] is True
	assert len(first_table['rows']) == MAX_TABLE_ROWS
	assert len(first_table['rows'][0]) == MAX_TABLE_COLS
	assert first_table['cells'][0]['text_truncated'] is True
	assert len(first_table['cells'][0]['text']) == MAX_CELL_TEXT_CHARS


@pytest.mark.parametrize(
	'sensitive_node',
	[
		_make_node('input', attrs={'type': 'password', 'value': 'TopSecret!'}),
		_make_node('input', attrs={'type': 'hidden', 'value': 'csrf-secret'}),
		_make_node('input', attrs={'type': 'file'}),
		_make_node('input', attrs={'type': 'text', 'autocomplete': 'current-password'}),
		_make_node('input', attrs={'type': 'text', 'name': 'login_password'}),
		_make_node('input', attrs={'type': 'text', 'placeholder': '请输入登录密码'}),
		_make_node('div', styles={'-webkit-text-security': 'disc'}),
	],
)
async def test_read_structure_blocks_sensitive_target_nodes_without_cdp(
	sensitive_node: EnhancedDOMTreeNode,
) -> None:
	harness = _CdpHarness()
	result = await read_structure(harness.browser, sensitive_node)
	assert result['ok'] is False
	assert 'sensitive' in result['error'].lower() or 'password' in result['error'].lower()
	harness.send.DOM.resolveNode.assert_not_awaited()
	harness.send.Runtime.callFunctionOn.assert_not_awaited()


async def test_read_structure_scrubs_descendant_sensitive_html_and_allows_password_help_link() -> None:
	# A normal <a> or container mentioning "password" in href/id is NOT a sensitive value input.
	link_node = _make_node('a', attrs={'href': '/forgot-password', 'id': 'forgot-password-link'})
	link_harness = _CdpHarness()
	link_harness.send.Runtime.callFunctionOn = AsyncMock(
		return_value={
			'result': {
				'value': {
					'ok': True,
					'tag': 'a',
					'html': '<a href="/forgot-password">Forgot password?</a>',
					'anchors': [
						{
							'text': 'Forgot password?',
							'href': 'https://example.org/forgot-password',
							'raw_href': '/forgot-password',
						}
					],
					'tables': [],
				}
			}
		}
	)
	link_res = await read_structure(link_harness.browser, link_node)
	assert link_res['ok'] is True
	assert link_res['anchors'][0]['href'] == 'https://example.org/forgot-password'

	# Container HTML with an unredacted password input value is scrubbed by defense-in-depth regex.
	form_node = _make_node('form')
	form_harness = _CdpHarness()
	form_harness.send.Runtime.callFunctionOn = AsyncMock(
		return_value={
			'result': {
				'value': {
					'ok': True,
					'tag': 'form',
					'html': '<form><input name="u" value="alice"><input type="password" value="Hunter2Secret"></form>',
					'anchors': [],
					'tables': [],
					'redacted_sensitive': False,
				}
			}
		}
	)
	form_res = await read_structure(form_harness.browser, form_node)
	assert form_res['ok'] is True
	assert 'Hunter2Secret' not in form_res['html']
	assert '[REDACTED]' in form_res['html']
	assert form_res['redacted_sensitive'] is True


# Run the same JS passed to CDP. Only model the DOM methods used by these two fixtures.
_DOM_FIXTURE = r"""
const doc = {
    defaultView: {getComputedStyle: el => ({visibility:'visible', display:'inline', ...el.css})},
    createTreeWalker(root, mask) {
        const nodes = root.all().filter(n => n.nodeType === (mask === 4 ? 3 : 1));
        return {nextNode: () => nodes.shift() || null};
    }
};
function el(tag, attrs = {}, children = [], css = {}) {
    const node = {
        tagName:tag.toUpperCase(), nodeType:1, isConnected:true, ownerDocument:doc, css,
        href:attrs.href && new URL(attrs.href,'https://example.org').href,
        attributes:Object.entries(attrs).map(([name,value]) => ({name,value})),
        hasAttribute:k => k in attrs, getAttribute:k => attrs[k] ?? null,
        get textContent() {return this.childNodes.map(n => n.textContent).join('')},
        get innerText() {return this.textContent},
        all() {return this.childNodes.flatMap(n => [n,...(n.all ? n.all() : [])])},
        matches(q) {
            return q.split(',').some(s =>
                (s.trim() === tag || (s.trim() === 'a[href]' && tag === 'a' && 'href' in attrs) ||
                 (s.trim() === 'img[alt]' && tag === 'img' && 'alt' in attrs)));
        },
        closest(q) {return this.matches(q) ? this : this.parentElement?.closest(q)},
        querySelectorAll(q) {return this.all().filter(n => n.matches?.(q))},
        querySelector(q) {return this.querySelectorAll(q.replace(':scope > ',''))[0] || null}
    };
    node.childNodes = children.map(n => typeof n === 'string' ? {nodeType:3,nodeValue:n,textContent:n} : n);
    node.firstChild = node.childNodes[0] || null;
    node.childNodes.forEach((n,i) => {
        n.parentNode = n.parentElement = node;
        n.nextSibling = node.childNodes[i+1] || null;
    });
    return node;
}
const a = (href, children, attrs={}, style={}) => el('a',{href,...attrs},children,style);
const hidden = {display:'none'};
"""


async def _probe_structure(fixture: str) -> dict[str, Any]:
	node_bin = shutil.which('node')
	if not node_bin:
		pytest.skip('Offline DOM probe requires Node.js')
	harness = _CdpHarness()

	async def execute(*, params, session_id):
		args = [item['value'] for item in params['arguments']]
		source = _DOM_FIXTURE + fixture + '\nconst read = (' + params['functionDeclaration'] + ');\n'
		source += 'console.log(JSON.stringify(read.apply(root,' + json.dumps(args) + ')));'
		proc = await asyncio.to_thread(
			subprocess.run, [node_bin, '-'], input=source, encoding='utf-8', capture_output=True, timeout=10
		)
		assert proc.returncode == 0, proc.stderr
		return {'result': {'value': json.loads(proc.stdout)}}

	harness.send.Runtime.callFunctionOn.side_effect = execute
	return await read_structure(harness.browser, _make_node('div'))


async def test_read_structure_node_dom_probe_separates_visible_text_from_a11y_and_omits_hidden_anchors():
	res = await _probe_structure("""
	const root = el('div',{},[
	    '官网', a('/empty',[],{title:'官网'}), a('/aria',[],{'aria-label':'Label'}),
	    a('/img',[el('img',{alt:'Banner'})]), a('/hidden-child',[
	        el('span',{},['ghost'],hidden), el('span',{hidden:''},['ghost']),
	        el('span',{},['ghost'],{visibility:'hidden'}), el('span',{},['ghost'],{fontSize:'0px'}),
	        el('span',{},['ghost'],{clip:'rect(0, 0, 0, 0)'})]),
	    a('/gone',['hidden'],{},hidden),a('/skip',['ghost'],{},{contentVisibility:'hidden'}), a('/transparent',['hidden'],{},{opacity:'0'}),
	    el('div',{},[a('/nested',['hidden'])],hidden),
	    a('/guide',[el('b',{},[el('em',{},['深蓝']),'报告']),el('span',{},['noise'],hidden)],{title:'Guide'}),
	    el('div',{},[a('/override',['Shown'],{},{visibility:'visible'})],{visibility:'hidden'})
	]);
	""")
	links = res['anchors']
	assert [(x['raw_href'], x['text']) for x in links] == [
		('/empty', ''),
		('/aria', ''),
		('/img', ''),
		('/hidden-child', ''),
		('/guide', '深蓝报告'),
		('/override', 'Shown'),
	]
	assert [x['accessible_name'] for x in links[:3]] == ['官网', 'Label', 'Banner']
	assert links[4]['href'] == 'https://example.org/guide'


async def test_read_structure_node_dom_probe_handles_table_links_formatting_and_sensitive_inputs():
	res = await _probe_structure("""
	const root=el('div',{},[el('table',{},[
	    el('caption',{},['核验表']),
	    el('tr',{},[el('th',{},['项目']),el('th',{colspan:'2'},['详情'])]),
	    el('tr',{},[
	        el('td',{},['官网',a('/empty',[],{title:'官网'})]),
	        el('td',{},[a('/ghost',['Ghost'],{},hidden),
	            a('/aria',[el('span',{},['Hidden'],hidden)],{'aria-label':'Label'}),
	            a('/report',[el('b',{},[el('em',{},['季度报告'])]),el('span',{hidden:''},['Noise'])])]),
	        el('td',{},[el('input',{type:'password',value:'UltraSecret42'})])
	    ])
	])]);
	""")
	assert res['redacted_sensitive'] and 'UltraSecret42' not in json.dumps(res)
	tb = res['tables'][0]
	assert (tb['caption'], tb['row_count'], tb['col_count']) == ('核验表', 2, 3)
	assert tb['rows'] == [['项目', '详情'], ['官网', '季度报告', '[REDACTED]']]
	assert tb['cells'][2]['format']['links'][0]['text'] == ''
	fmt = tb['cells'][3]['format']
	assert fmt['bold'] and fmt['italic']
	assert [(a['raw_href'], a['text']) for a in fmt['links']] == [('/aria', ''), ('/report', '季度报告')]
	assert fmt['links'][0]['accessible_name'] == 'Label'


async def test_hover_dispatches_real_cdp_mouse_moved_without_scrolling_in_viewport_node() -> None:
	node = _make_node('button', backend_node_id=501)
	harness = _CdpHarness(
		viewport=(1280, 720),
		coordinates=DOMRect(x=100.0, y=200.0, width=80.0, height=40.0),
	)
	harness.send.Runtime.callFunctionOn = AsyncMock(return_value={'result': {'value': {'ok': True, 'point': [140.0, 220.0]}}})

	result = await hover(harness.browser, node)

	assert result == {'ok': True, 'x': 140.0, 'y': 220.0, 'scrolled': False, 'tag': 'button'}
	harness.send.DOM.scrollIntoViewIfNeeded.assert_not_awaited()
	harness.send.Input.dispatchMouseEvent.assert_awaited_once_with(
		params={'type': 'mouseMoved', 'x': 140.0, 'y': 220.0},
		session_id='session-1',
	)
	harness.send.Runtime.releaseObject.assert_awaited_once_with(params={'objectId': 'obj-42'}, session_id='session-1')


async def test_hover_scrolls_offscreen_node_into_view_and_uses_unoccluded_quadrant_point() -> None:
	node = _make_node('div', backend_node_id=502)
	harness = _CdpHarness(
		viewport=(1000, 600),
		coordinates=[
			DOMRect(x=100.0, y=950.0, width=100.0, height=40.0),
			DOMRect(x=100.0, y=300.0, width=100.0, height=40.0),
		],
	)
	# Center (150, 320) was covered by badge; JS probe selected quadrant point (125, 310).
	harness.send.Runtime.callFunctionOn = AsyncMock(return_value={'result': {'value': {'ok': True, 'point': [125.0, 310.0]}}})

	result = await hover(harness.browser, node)

	assert result == {'ok': True, 'x': 125.0, 'y': 310.0, 'scrolled': True, 'tag': 'div'}
	harness.send.DOM.scrollIntoViewIfNeeded.assert_awaited_once_with(params={'backendNodeId': 502}, session_id='session-1')
	harness.send.Input.dispatchMouseEvent.assert_awaited_once_with(
		params={'type': 'mouseMoved', 'x': 125.0, 'y': 310.0},
		session_id='session-1',
	)


async def test_hover_works_when_layout_metrics_unavailable() -> None:
	node = _make_node('span', backend_node_id=503)
	harness = _CdpHarness(
		viewport=None,
		coordinates=DOMRect(x=50.0, y=60.0, width=30.0, height=20.0),
	)
	harness.send.Runtime.callFunctionOn = AsyncMock(return_value={'result': {'value': {'ok': True, 'point': None}}})

	result = await hover(harness.browser, node)

	assert result == {'ok': True, 'x': 65.0, 'y': 70.0, 'scrolled': False, 'tag': 'span'}
	harness.send.Input.dispatchMouseEvent.assert_awaited_once_with(
		params={'type': 'mouseMoved', 'x': 65.0, 'y': 70.0},
		session_id='session-1',
	)


@pytest.mark.parametrize(
	('coords', 'probe_response', 'expected_substring'),
	[
		(None, {'ok': True, 'point': [10.0, 10.0]}, 'bounds'),
		(DOMRect(x=10.0, y=10.0, width=0.0, height=20.0), {'ok': True, 'point': [10.0, 10.0]}, 'bounds'),
		(DOMRect(x=10.0, y=1800.0, width=40.0, height=20.0), {'ok': True, 'point': [30.0, 1810.0]}, 'outside viewport'),
		(DOMRect(x=20.0, y=20.0, width=60.0, height=30.0), {'ok': False, 'error': 'Target node is occluded'}, 'occluded'),
		(
			DOMRect(x=20.0, y=20.0, width=60.0, height=30.0),
			{'ok': False, 'error': 'Target node is disconnected'},
			'disconnected',
		),
	],
)
async def test_hover_rejects_invisible_offscreen_occluded_or_disconnected_nodes(
	coords: DOMRect | None,
	probe_response: dict[str, Any],
	expected_substring: str,
) -> None:
	node = _make_node('button', backend_node_id=504)
	harness = _CdpHarness(viewport=(1280, 720), coordinates=[coords, coords])
	harness.send.Runtime.callFunctionOn = AsyncMock(return_value={'result': {'value': probe_response}})

	result = await hover(harness.browser, node)

	assert result['ok'] is False
	assert expected_substring in result['error'].lower()
	harness.send.Input.dispatchMouseEvent.assert_not_awaited()
