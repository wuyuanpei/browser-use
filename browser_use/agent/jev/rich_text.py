"""Atomic rich-text editing, HTML sanitization, semantic readback, and Range selection for Jev.

Design principles (V3.3 edge-side rich-text architecture):
- Zero OS clipboard pollution: Tier 0 (native editor API) -> Tier 1 (execCommand insertHTML on DOM-owned
  contenteditable/designMode) -> Tier 2a (in-memory synthetic ClipboardEvent('paste') on framework editors).
  Never fall back to raw innerHTML/textContent on framework editors (Draft/ProseMirror/Slate/Lexical/Quill/CKEditor5).
- Strict whitelist HTML sanitizer (rebuilt from scratch, allowing safe <a href> and <table>).
- Deterministic 50ms semantic post-write readback with offscreen CSS normalization and CJK font aliases,
  surfacing any stripped/remapped styles so Planner can bridge surgically to delegate_subgoal(select_text=...).
- Unified Range-Prefix (TextNode, UTF-16 offset) locator for local edits and paired synthetic mousedown/mouseup
  selection (no CDP pixel drag-select).
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from browser_use.agent.jev import state as jev_state
from browser_use.dom.views import EnhancedDOMTreeNode

if TYPE_CHECKING:
	from browser_use.agent.jev.views import Observation
	from browser_use.browser.session import BrowserSession
	from browser_use.browser.views import BrowserStateSummary

logger = logging.getLogger(__name__)

RichTextMode = Literal['replace', 'append', 'replace_text', 'delete_text', 'insert_before', 'insert_after']

ALLOWED_TAGS: frozenset[str] = frozenset(
	{
		'b',
		'strong',
		'i',
		'em',
		'u',
		's',
		'strike',
		'span',
		'font',
		'p',
		'div',
		'br',
		'h1',
		'h2',
		'h3',
		'h4',
		'h5',
		'h6',
		'ul',
		'ol',
		'li',
		'blockquote',
		'code',
		'pre',
		'sub',
		'sup',
		'mark',
		'a',
		'table',
		'thead',
		'tbody',
		'tr',
		'th',
		'td',
	}
)
VOID_TAGS: frozenset[str] = frozenset({'br'})
BLOCK_TAGS: frozenset[str] = frozenset(
	{'p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'ul', 'ol', 'li', 'blockquote', 'pre', 'table', 'tr'}
)
DROP_SUBTREE_TAGS: frozenset[str] = frozenset(
	{
		'script',
		'style',
		'iframe',
		'svg',
		'object',
		'embed',
		'noscript',
		'template',
		'form',
		'input',
		'textarea',
		'button',
		'select',
		'meta',
		'link',
	}
)
ALLOWED_STYLE_PROPS: frozenset[str] = frozenset(
	{
		'color',
		'background-color',
		'font-size',
		'font-family',
		'font-weight',
		'font-style',
		'text-decoration',
		'text-align',
	}
)
_UNSAFE_CSS_RE = re.compile(r'(?:url\s*\(|expression\s*\(|var\s*\(|@import|behavior\s*:|javascript\s*:|\\|[<>])', re.IGNORECASE)
_SAFE_FONT_SIZE_RE = re.compile(
	r'^(?:\d+(?:\.\d+)?(?:px|pt|em|rem|%)|xx-small|x-small|small|medium|large|x-large|xx-large|smaller|larger)$', re.IGNORECASE
)
_SAFE_FONT_WEIGHT_RE = re.compile(r'^(?:normal|bold|bolder|lighter|[1-9]00)$', re.IGNORECASE)
_SAFE_FONT_STYLE_RE = re.compile(r'^(?:normal|italic|oblique)$', re.IGNORECASE)
_SAFE_TEXT_ALIGN_RE = re.compile(r'^(?:left|right|center|justify|start|end)$', re.IGNORECASE)
_SAFE_TEXT_DECORATION_RE = re.compile(
	r'^(?:none|underline|line-through|underline\s+line-through|line-through\s+underline)$', re.IGNORECASE
)
_SAFE_COLOR_RE = re.compile(
	r'^(?:#[0-9a-f]{3,8}|rgba?\(\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?(?:\s*,\s*\d*\.?\d+)?\s*\)|[a-z]{3,20})$',
	re.IGNORECASE,
)
_SAFE_FONT_FAMILY_RE = re.compile(r'^[\w\s,"\'\u3400-\u9fff-]+$')
_SAFE_FONT_TAG_SIZE_RE = re.compile(r'^[+-]?[1-7]$')
_HTML_TAG_PROBE_RE = re.compile(r'<\s*/?\s*([a-z][a-z0-9]*)\b[^>]*>', re.IGNORECASE)

_LEGACY_FONT_SIZE_MAP = {
	'1': '10px',
	'2': '13px',
	'3': '16px',
	'4': '18px',
	'5': '24px',
	'6': '32px',
	'7': '48px',
}


def _safe_href(raw: str | None) -> str | None:
	if not raw:
		return None
	cleaned = raw.strip()
	if not cleaned or any(ord(ch) < 32 for ch in cleaned):
		return None
	try:
		parsed = urlsplit(cleaned)
		port = parsed.port
	except ValueError:
		return None
	if port is not None and port == 0:
		return None
	scheme = parsed.scheme.lower()
	if scheme in {'http', 'https'}:
		return cleaned if parsed.hostname else None
	if scheme == 'mailto':
		return cleaned if parsed.path.strip() else None
	return None


def _sanitize_style_declaration(prop: str, value: str) -> str | None:
	prop = prop.strip().lower()
	value = ' '.join(value.strip().split())
	if not prop or not value or prop not in ALLOWED_STYLE_PROPS or _UNSAFE_CSS_RE.search(value):
		return None
	if prop in {'color', 'background-color'}:
		return value if _SAFE_COLOR_RE.match(value) else None
	if prop == 'font-size':
		return value if _SAFE_FONT_SIZE_RE.match(value) else None
	if prop == 'font-weight':
		return value if _SAFE_FONT_WEIGHT_RE.match(value) else None
	if prop == 'font-style':
		return value if _SAFE_FONT_STYLE_RE.match(value) else None
	if prop == 'text-align':
		return value if _SAFE_TEXT_ALIGN_RE.match(value) else None
	if prop == 'text-decoration':
		return value if _SAFE_TEXT_DECORATION_RE.match(value) else None
	if prop == 'font-family':
		return value[:120] if _SAFE_FONT_FAMILY_RE.match(value) else None
	return None


def _sanitize_style_attr(raw: str | None) -> dict[str, str]:
	if not raw:
		return {}
	kept: dict[str, str] = {}
	for decl in raw.split(';'):
		if ':' not in decl:
			continue
		prop, val = decl.split(':', 1)
		clean = _sanitize_style_declaration(prop, val)
		if clean is not None:
			kept[prop.strip().lower()] = clean
	return kept


@dataclass
class ExpectedRun:
	text: str
	bold: bool = False
	italic: bool = False
	underline: bool = False
	strike: bool = False
	color: str | None = None
	background_color: str | None = None
	font_size: str | None = None
	font_family: str | None = None
	href: str | None = None

	def has_style_or_link(self) -> bool:
		return any(
			(
				self.bold,
				self.italic,
				self.underline,
				self.strike,
				self.color,
				self.background_color,
				self.font_size,
				self.font_family,
				self.href,
			)
		)

	def to_js_dict(self) -> dict[str, Any]:
		return {
			'text': self.text,
			'bold': self.bold,
			'italic': self.italic,
			'underline': self.underline,
			'strike': self.strike,
			'color': self.color,
			'bg': self.background_color,
			'fontSize': self.font_size,
			'fontFamily': self.font_family,
			'href': self.href,
		}


@dataclass
class SanitizedHtml:
	html: str
	plain_text: str
	is_plain_text: bool
	has_block_markup: bool
	starts_with_block: bool = False
	block_lines: list[str] = field(default_factory=list)
	runs: list[ExpectedRun] = field(default_factory=list)
	ul_items: list[str] = field(default_factory=list)
	ol_items: list[str] = field(default_factory=list)
	ul_lists: list[list[str]] = field(default_factory=list)
	ol_lists: list[list[str]] = field(default_factory=list)
	table_cells: list[str] = field(default_factory=list)
	table_rows: list[list[str]] = field(default_factory=list)
	tables: list[list[list[str]]] = field(default_factory=list)


class _WhitelistSanitizer(HTMLParser):
	def __init__(self) -> None:
		super().__init__(convert_charrefs=True)
		self.out: list[str] = []
		self.plain_parts: list[str] = []
		self.drop_depth: int = 0
		self.tag_stack: list[tuple[str, dict[str, Any]]] = []
		self.runs: list[ExpectedRun] = []
		self.ul_items: list[str] = []
		self.ol_items: list[str] = []
		self.ul_lists: list[list[str]] = []
		self.ol_lists: list[list[str]] = []
		self.table_cells: list[str] = []
		self.table_rows: list[list[str]] = []
		self.tables: list[list[list[str]]] = []
		self._li_stack: list[tuple[str, list[str]]] = []
		self._list_stack: list[tuple[str, list[str]]] = []
		self._cell_stack: list[list[str]] = []
		self._row_stack: list[list[str]] = []
		self._table_stack: list[list[list[str]]] = []
		self.has_block_markup: bool = False
		self.starts_with_block: bool = False
		self._saw_leading_token: bool = False
		self.block_lines: list[str] = []
		self._cur_block_parts: list[str] = []
		self.saw_allowed_tag: bool = False
		self._last_ended_space: bool = False
		self._run_break: bool = False

	def _flush_block_line(self) -> None:
		if not self._cur_block_parts:
			return
		line = ' '.join(''.join(self._cur_block_parts).split())
		self._cur_block_parts.clear()
		if line:
			self.block_lines.append(line)

	def _in_pre(self) -> bool:
		return any(tag == 'pre' for tag, _ in self.tag_stack)

	def _active_style(self) -> dict[str, Any]:
		acc: dict[str, Any] = {
			'bold': False,
			'italic': False,
			'underline': False,
			'strike': False,
			'color': None,
			'background_color': None,
			'font_size': None,
			'font_family': None,
			'href': None,
		}
		for _, delta in self.tag_stack:
			for k, v in delta.items():
				if v is not None:
					acc[k] = v
		return acc

	def _current_list_kind(self) -> str | None:
		for tag, _ in reversed(self.tag_stack):
			if tag in {'ul', 'ol'}:
				return tag
		return None

	def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
		tag = tag.lower()
		if self.drop_depth > 0:
			if tag not in VOID_TAGS:
				self.drop_depth += 1
			return
		if tag in DROP_SUBTREE_TAGS:
			self.drop_depth = 1
			return
		if tag not in ALLOWED_TAGS:
			return
		if tag not in VOID_TAGS and len(self.tag_stack) >= 64:
			return
		self.saw_allowed_tag = True
		if not self._saw_leading_token and tag in (BLOCK_TAGS | {'br'}):
			self.starts_with_block = True
			self._saw_leading_token = True
		if tag in BLOCK_TAGS:
			self.has_block_markup = True
			self._flush_block_line()
		elif tag == 'br':
			self._flush_block_line()
		elif tag in {'td', 'th'} and self._cur_block_parts:
			self._cur_block_parts.append(' ')
		if tag in (BLOCK_TAGS | {'td', 'th', 'br'}):
			self._run_break = True
		attr_map = {k.lower(): v for k, v in attrs if k}
		clean_attrs: list[str] = []
		delta: dict[str, Any] = {}
		if tag in {'b', 'strong'}:
			delta['bold'] = True
		elif tag in {'i', 'em'}:
			delta['italic'] = True
		elif tag == 'u':
			delta['underline'] = True
		elif tag in {'s', 'strike'}:
			delta['strike'] = True
		elif tag == 'a':
			href = _safe_href(attr_map.get('href'))
			if href is not None:
				clean_attrs.append(f'href="{html.escape(href, quote=True)}"')
				delta['href'] = href
		elif tag == 'font':
			if color := _sanitize_style_declaration('color', attr_map.get('color') or ''):
				clean_attrs.append(f'color="{html.escape(color, quote=True)}"')
				delta['color'] = color
			raw_size = (attr_map.get('size') or '').strip()
			if _SAFE_FONT_TAG_SIZE_RE.match(raw_size):
				clean_attrs.append(f'size="{html.escape(raw_size, quote=True)}"')
				if raw_size in _LEGACY_FONT_SIZE_MAP:
					delta['font_size'] = _LEGACY_FONT_SIZE_MAP[raw_size]
			if face := _sanitize_style_declaration('font-family', attr_map.get('face') or ''):
				clean_attrs.append(f'face="{html.escape(face, quote=True)}"')
				delta['font_family'] = face

		styles = _sanitize_style_attr(attr_map.get('style'))
		if styles:
			style_str = '; '.join(f'{k}: {v}' for k, v in styles.items())
			clean_attrs.append(f'style="{html.escape(style_str, quote=True)}"')
			if 'color' in styles:
				delta['color'] = styles['color']
			if 'background-color' in styles:
				delta['background_color'] = styles['background-color']
			if 'font-size' in styles:
				delta['font_size'] = styles['font-size']
			if 'font-family' in styles:
				delta['font_family'] = styles['font-family']
			fw = styles.get('font-weight', '').lower()
			if fw in {'bold', 'bolder'} or (fw.isdigit() and int(fw) >= 600):
				delta['bold'] = True
			elif fw in {'normal', 'lighter'} or (fw.isdigit() and int(fw) < 600):
				delta['bold'] = False
			fs = styles.get('font-style', '').lower()
			if fs in {'italic', 'oblique'}:
				delta['italic'] = True
			elif fs == 'normal':
				delta['italic'] = False
			td = styles.get('text-decoration', '').lower()
			if 'underline' in td:
				delta['underline'] = True
			if 'line-through' in td:
				delta['strike'] = True
			if td == 'none':
				delta['underline'] = False
				delta['strike'] = False

		attr_suffix = (' ' + ' '.join(clean_attrs)) if clean_attrs else ''
		self.out.append(f'<{tag}{attr_suffix}>')
		if tag == 'br':
			self.plain_parts.append('\n')
			return
		self.tag_stack.append((tag, delta))
		if tag in {'ul', 'ol'}:
			self._list_stack.append((tag, []))
		elif tag == 'li':
			kind = self._current_list_kind() or 'ul'
			self._li_stack.append((kind, []))
		elif tag == 'table':
			self._table_stack.append([])
		elif tag == 'tr':
			self._row_stack.append([])
		elif tag in {'td', 'th'}:
			self._cell_stack.append([])

	def _close_popped_tag(self, popped: str) -> None:
		self.out.append(f'</{popped}>')
		if popped in (BLOCK_TAGS | {'td', 'th'}) and self.plain_parts and not self.plain_parts[-1].endswith('\n'):
			self.plain_parts.append('\n')
		if popped in BLOCK_TAGS:
			self._flush_block_line()
		if popped in (BLOCK_TAGS | {'td', 'th'}):
			self._run_break = True
		if popped == 'li' and self._li_stack:
			kind, parts = self._li_stack.pop()
			item_text = ' '.join(''.join(parts).split())
			if item_text:
				(self.ol_items if kind == 'ol' else self.ul_items).append(item_text)
				for list_kind, list_items in reversed(self._list_stack):
					if list_kind == kind:
						list_items.append(item_text)
						break
		elif popped in {'ul', 'ol'} and self._list_stack:
			list_kind, list_items = self._list_stack.pop()
			if list_items:
				(self.ol_lists if list_kind == 'ol' else self.ul_lists).append(list_items)
		elif popped in {'td', 'th'} and self._cell_stack:
			cell_text = ' '.join(''.join(self._cell_stack.pop()).split())
			if cell_text:
				self.table_cells.append(cell_text)
			if self._row_stack:
				self._row_stack[-1].append(cell_text)
		elif popped == 'tr' and self._row_stack:
			row = self._row_stack.pop()
			if any(row):
				self.table_rows.append(row)
				if self._table_stack:
					self._table_stack[-1].append(row)
		elif popped == 'table' and self._table_stack:
			tbl = self._table_stack.pop()
			if tbl:
				self.tables.append(tbl)

	def handle_endtag(self, tag: str) -> None:
		tag = tag.lower()
		if self.drop_depth > 0:
			if tag not in VOID_TAGS:
				self.drop_depth -= 1
			return
		if tag not in ALLOWED_TAGS or tag in VOID_TAGS:
			return
		# Close matching open tag cleanly even on slightly malformed HTML.
		match_idx = next((i for i in range(len(self.tag_stack) - 1, -1, -1) if self.tag_stack[i][0] == tag), None)
		if match_idx is None:
			return
		while len(self.tag_stack) > match_idx:
			popped, _ = self.tag_stack.pop()
			self._close_popped_tag(popped)

	def handle_data(self, data: str) -> None:
		if self.drop_depth > 0 or not data:
			return
		if not self._saw_leading_token and data.strip():
			self._saw_leading_token = True
		self.out.append(html.escape(data, quote=False))
		self.plain_parts.append(data)
		if self._in_pre() and '\n' in data:
			parts = data.replace('\r\n', '\n').replace('\r', '\n').split('\n')
			for idx, part in enumerate(parts):
				if idx > 0:
					self._flush_block_line()
				if part:
					self._cur_block_parts.append(part)
		else:
			self._cur_block_parts.append(data)
		if self._li_stack:
			self._li_stack[-1][1].append(data)
		if self._cell_stack:
			self._cell_stack[-1].append(data)
		cleaned = ' '.join(data.split())
		if not cleaned:
			return
		st = self._active_style()
		run = ExpectedRun(
			text=cleaned,
			bold=st['bold'],
			italic=st['italic'],
			underline=st['underline'],
			strike=st['strike'],
			color=st['color'],
			background_color=st['background_color'],
			font_size=st['font_size'],
			font_family=st['font_family'],
			href=st['href'],
		)
		if (
			self.runs
			and not self._run_break
			and (
				self.runs[-1].bold,
				self.runs[-1].italic,
				self.runs[-1].underline,
				self.runs[-1].strike,
				self.runs[-1].color,
				self.runs[-1].background_color,
				self.runs[-1].font_size,
				self.runs[-1].font_family,
				self.runs[-1].href,
			)
			== (
				run.bold,
				run.italic,
				run.underline,
				run.strike,
				run.color,
				run.background_color,
				run.font_size,
				run.font_family,
				run.href,
			)
		):
			sep = ' ' if (data[0].isspace() or self._last_ended_space) else ''
			self.runs[-1].text = f'{self.runs[-1].text}{sep}{run.text}'
		else:
			self.runs.append(run)
		self._last_ended_space = data[-1].isspace()
		self._run_break = False

	def finalize(self) -> None:
		while self.tag_stack:
			popped, _ = self.tag_stack.pop()
			self._close_popped_tag(popped)
		self._flush_block_line()


MAX_RICH_HTML_CHARS = 100_000


def sanitize_rich_html(raw: str) -> SanitizedHtml:
	"""Rebuild HTML strictly from the allowed whitelist and extract semantic style expectations."""
	raw = (raw or '')[:MAX_RICH_HTML_CHARS]
	has_html_tags = any(m.group(1).lower() in (ALLOWED_TAGS | DROP_SUBTREE_TAGS) for m in _HTML_TAG_PROBE_RE.finditer(raw))
	if not has_html_tags:
		escaped = html.escape(raw, quote=False).replace('\r\n', '\n').replace('\r', '\n')
		rendered = escaped.replace('\n', '<br>')
		plain = raw.replace('\r\n', '\n').replace('\r', '\n')
		runs = [ExpectedRun(text=' '.join(plain.split()))] if plain.strip() else []
		block_lines = [' '.join(line.split()) for line in plain.split('\n') if line.strip()]
		return SanitizedHtml(
			html=rendered,
			plain_text=plain,
			is_plain_text=True,
			has_block_markup=False,
			starts_with_block=bool(re.match(r'^[ \t]*\n', plain)),
			block_lines=block_lines[:60],
			runs=runs,
		)
	parser = _WhitelistSanitizer()
	parser.feed(raw)
	parser.close()
	parser.finalize()
	plain = ''.join(parser.plain_parts).strip()
	is_plain = not any(r.has_style_or_link() for r in parser.runs) and not (
		parser.ul_items or parser.ol_items or parser.table_cells or parser.has_block_markup
	)
	return SanitizedHtml(
		html=''.join(parser.out),
		plain_text=plain,
		is_plain_text=is_plain,
		has_block_markup=parser.has_block_markup,
		starts_with_block=parser.starts_with_block,
		block_lines=parser.block_lines[:60],
		runs=parser.runs[:40],
		ul_items=parser.ul_items[:24],
		ol_items=parser.ol_items[:24],
		ul_lists=[lst[:24] for lst in parser.ul_lists[:12]],
		ol_lists=[lst[:24] for lst in parser.ol_lists[:12]],
		table_cells=parser.table_cells[:36],
		table_rows=[row[:16] for row in parser.table_rows[:24]],
		tables=[[row[:16] for row in tbl[:24]] for tbl in parser.tables[:8]],
	)


@dataclass
class ResolvedEditor:
	node: EnhancedDOMTreeNode
	label: str
	focused: bool = False
	area: float = 0.0
	is_iframe: bool = False
	iframe_node: EnhancedDOMTreeNode | None = None


def _ax_has_prop(node: EnhancedDOMTreeNode | None, prop_name: str) -> bool:
	ax = node.ax_node if node is not None else None
	if ax and ax.properties:
		for prop in ax.properties:
			if prop.name == prop_name and prop.value:
				return True
	return False


def _node_is_rich_text(node: EnhancedDOMTreeNode) -> bool:
	attrs = node.attributes or {}
	tag = (node.tag_name or '').lower()
	if tag in {'input', 'textarea', 'select', 'option'}:
		return False
	ce = attrs.get('contenteditable')
	if ce is not None and ce.lower() != 'false':
		return True
	return _ax_has_prop(node, 'editable')


def _node_is_focused(node: EnhancedDOMTreeNode) -> bool:
	return _ax_has_prop(node, 'focused')


def _enclosing_iframe(node: EnhancedDOMTreeNode) -> EnhancedDOMTreeNode | None:
	parent = node.parent
	while parent is not None:
		if (parent.tag_name or '').lower() == 'iframe':
			return parent
		parent = parent.parent
	return None


def _node_editor_label(node: EnhancedDOMTreeNode, *, iframe_node: EnhancedDOMTreeNode | None = None) -> str:
	attrs = node.attributes or {}
	for key in ('aria-label', 'placeholder', 'title', 'name', 'id'):
		if val := (attrs.get(key) or '').strip():
			return val[:80]
	if node.ax_node and node.ax_node.name:
		return node.ax_node.name.strip()[:80]
	frame = iframe_node or _enclosing_iframe(node)
	if frame is not None:
		for key in ('title', 'aria-label', 'name', 'id'):
			if val := ((frame.attributes or {}).get(key) or '').strip():
				return f'{val[:60]} (iframe body)'
		return 'iframe body'
	if (node.tag_name or '').lower() in {'body', 'html'}:
		return 'iframe body'
	return f'{node.tag_name or "editor"}'


def _node_inside_iframe(node: EnhancedDOMTreeNode, *, iframe_node: EnhancedDOMTreeNode | None = None) -> bool:
	if iframe_node is not None or _enclosing_iframe(node) is not None:
		return True
	return (node.tag_name or '').lower() in {'body', 'html'}


def _walk_dom_with_iframe(
	root: EnhancedDOMTreeNode | None,
	current_iframe: EnhancedDOMTreeNode | None = None,
) -> list[tuple[EnhancedDOMTreeNode, EnhancedDOMTreeNode | None]]:
	if root is None:
		return []
	out: list[tuple[EnhancedDOMTreeNode, EnhancedDOMTreeNode | None]] = []
	stack: list[tuple[EnhancedDOMTreeNode, EnhancedDOMTreeNode | None]] = [(root, current_iframe)]
	visited: set[int] = set()
	while stack:
		cur, frame = stack.pop()
		oid = id(cur)
		if oid in visited:
			continue
		visited.add(oid)
		out.append((cur, frame))
		if cur.content_document is not None:
			next_frame = cur if (cur.tag_name or '').lower() == 'iframe' else frame
			stack.append((cur.content_document, next_frame))
		for child in reversed(cur.children_and_shadow_roots):
			stack.append((child, frame))
	return out


def _effective_rect(node: EnhancedDOMTreeNode, iframe_node: EnhancedDOMTreeNode | None = None) -> Any:
	rect = node.absolute_position
	if rect is not None and rect.width > 0 and rect.height > 0:
		return rect
	frame = iframe_node or _enclosing_iframe(node)
	if frame is not None and (node.tag_name or '').lower() in {'body', 'html'}:
		frect = frame.absolute_position
		if frect is not None and frect.width > 0 and frect.height > 0:
			return frect
	return rect


def _iframe_body_candidates(dom_tree: EnhancedDOMTreeNode | None) -> list[tuple[EnhancedDOMTreeNode, EnhancedDOMTreeNode, bool]]:
	"""Return (body_or_editor_node, iframe_node, confirmed_editable) tuples from visible iframes in dom_tree."""
	if dom_tree is None:
		return []
	results: list[tuple[EnhancedDOMTreeNode, EnhancedDOMTreeNode, bool]] = []
	for node, _ in _walk_dom_with_iframe(dom_tree):
		if (node.tag_name or '').lower() != 'iframe' or node.content_document is None:
			continue
		if node.is_visible is False:
			continue
		frect = node.absolute_position
		if frect is not None and (frect.width <= 4 or frect.height <= 4):
			continue
		doc = node.content_document
		doc_editable = _ax_has_prop(doc, 'editable')
		body_node: EnhancedDOMTreeNode | None = None
		found_rich_in_frame = False
		for inner, _ in _walk_dom_with_iframe(doc, node):
			tag = (inner.tag_name or '').lower()
			if tag == 'body' and body_node is None:
				body_node = inner
			if tag != 'iframe' and _node_is_rich_text(inner):
				results.append((inner, node, True))
				found_rich_in_frame = True
		if body_node is not None and not found_rich_in_frame:
			results.append((body_node, node, doc_editable))
	return results


_GENERIC_EDITOR_LABELS = frozenset({'div', 'body', 'html', 'p', 'section', 'article', 'editor', 'iframe body'})
_AUXILIARY_EDITOR_TOKENS = (
	'webai',
	'copilot',
	'assistant',
	'chatbot',
	'aiassistant',
	'aichat',
	'ai助手',
	'智能助手',
	'写作助手',
	'正文助手',
	'sidebar',
)
_GENERIC_EDITOR_HINTS = frozenset(
	{
		'正文',
		'邮件正文',
		'文章正文',
		'文档正文',
		'内容',
		'正文内容',
		'文本',
		'编辑器',
		'富文本',
		'富文本编辑器',
		'body',
		'content',
		'editor',
		'text',
		'rich text',
		'rich-text',
		'richtext',
		'rich text editor',
		'main',
		'main editor',
		'message',
		'compose',
		'article',
		'email body',
		'mail body',
		'document body',
	}
)
_GENERIC_EDITOR_HINTS_COMPACT = frozenset(re.sub(r'[\s_-]+', '', h) for h in _GENERIC_EDITOR_HINTS)


def resolve_rich_text_editor(
	summary: BrowserStateSummary | None,
	obs: Observation | None,
	*,
	field_hint: str | None = None,
	preferred_node: EnhancedDOMTreeNode | None = None,
	dom_tree: EnhancedDOMTreeNode | None = None,
	extra_editors: list[ResolvedEditor] | None = None,
	active_target_id: str | None = None,
) -> tuple[ResolvedEditor | None, str | None]:
	"""Zero-index resolution of the target rich-text editor from live selector_map / Observation / DOM tree."""
	selector_map = summary.dom_state.selector_map if (summary is not None and summary.dom_state) else {}
	if not selector_map and dom_tree is None and not extra_editors:
		return None, 'No DOM snapshot is available to locate a rich-text editor.'

	def _belongs_to_active_tab(node: EnhancedDOMTreeNode, frame: EnhancedDOMTreeNode | None) -> bool:
		if not active_target_id:
			return True
		if frame is not None:
			return bool(frame.target_id) and frame.target_id == active_target_id
		if _node_inside_iframe(node):
			return True
		return bool(node.target_id) and node.target_id == active_target_id

	raw_editors: list[ResolvedEditor] = []
	seen_keys: set[tuple[str | None, int]] = set()

	# Build a lookup from (target_id, backend_node_id) -> enclosing iframe from dom_tree when available.
	node_to_iframe: dict[tuple[str | None, int], EnhancedDOMTreeNode] = {}
	if dom_tree is not None:
		for n, frame in _walk_dom_with_iframe(dom_tree):
			if frame is not None:
				node_to_iframe[(n.target_id, n.backend_node_id)] = frame

	# Prefer candidates already identified by Jev's observation when available.
	if obs is not None:
		for cand in obs.candidates.get('TYPE_TEXT', ()):
			if not cand.rich_text or cand.index is None:
				continue
			node = selector_map.get(cand.index)
			if node is None:
				continue
			key = (node.target_id, node.backend_node_id)
			frame = node_to_iframe.get(key) or _enclosing_iframe(node)
			if not _belongs_to_active_tab(node, frame):
				continue
			if key in seen_keys:
				continue
			seen_keys.add(key)
			rect = _effective_rect(node, frame)
			area = float(cand.rect['w'] * cand.rect['h']) if cand.rect else (float(rect.width * rect.height) if rect else 0.0)
			label = cand.name or cand.placeholder or _node_editor_label(node, iframe_node=frame)
			raw_editors.append(
				ResolvedEditor(
					node=node,
					label=label,
					focused=bool(cand.states.get('focused') or _node_is_focused(node)),
					area=area,
					is_iframe=_node_inside_iframe(node, iframe_node=frame),
					iframe_node=frame,
				)
			)

	# Also scan selector_map directly (essential on Planner turns before any System1 observation ran).
	for node in selector_map.values():
		if not _node_is_rich_text(node):
			continue
		key = (node.target_id, node.backend_node_id)
		frame = node_to_iframe.get(key) or _enclosing_iframe(node)
		if not _belongs_to_active_tab(node, frame):
			continue
		if node.is_visible is False and frame is None:
			continue
		rect = _effective_rect(node, frame)
		if rect is not None and (rect.width <= 0 or rect.height <= 0):
			continue
		if key in seen_keys:
			continue
		seen_keys.add(key)
		area = float(rect.width * rect.height) if rect else 0.0
		raw_editors.append(
			ResolvedEditor(
				node=node,
				label=_node_editor_label(node, iframe_node=frame),
				focused=_node_is_focused(node),
				area=area,
				is_iframe=_node_inside_iframe(node, iframe_node=frame),
				iframe_node=frame,
			)
		)

	# Scan dom_tree for iframe editors whose empty <body> (e.g. designMode="on") was omitted from selector_map.
	for inner_node, frame, confirmed in _iframe_body_candidates(dom_tree):
		if not confirmed or not _belongs_to_active_tab(inner_node, frame):
			continue
		key = (inner_node.target_id, inner_node.backend_node_id)
		if key in seen_keys:
			continue
		seen_keys.add(key)
		rect = _effective_rect(inner_node, frame)
		area = float(rect.width * rect.height) if (rect is not None and rect.width > 0 and rect.height > 0) else 0.0
		raw_editors.append(
			ResolvedEditor(
				node=inner_node,
				label=_node_editor_label(inner_node, iframe_node=frame),
				focused=_node_is_focused(inner_node) or _node_is_focused(frame),
				area=area,
				is_iframe=True,
				iframe_node=frame,
			)
		)

	if extra_editors:
		for ed in extra_editors:
			if not _belongs_to_active_tab(ed.node, ed.iframe_node):
				continue
			key = (ed.node.target_id, ed.node.backend_node_id)
			if key not in seen_keys:
				seen_keys.add(key)
				raw_editors.append(ed)

	if not raw_editors:
		return None, 'No visible rich-text editor (contenteditable or designMode iframe) was found on this page.'

	# Deduplicate nested editable descendants whose ancestor is also in raw_editors (unless separated by contenteditable="false").
	by_obj_id = {id(ed.node): ed for ed in raw_editors}
	editors: list[ResolvedEditor] = []
	for ed in raw_editors:
		parent = ed.node.parent
		nested_in_host = False
		while parent is not None:
			ce_attr = (parent.attributes or {}).get('contenteditable')
			if ce_attr is not None and ce_attr.lower() == 'false':
				# Isolated nested editable cell (e.g. table cell inside figure[contenteditable="false"]).
				break
			if id(parent) in by_obj_id:
				nested_in_host = True
				break
			parent = parent.parent
		if not nested_in_host:
			editors.append(ed)
	if not editors:
		editors = raw_editors

	def _editor_attr_blob(ed: ResolvedEditor) -> str:
		blob = ' '.join(
			(ed.node.attributes or {}).get(k, '') for k in ('aria-label', 'placeholder', 'title', 'name', 'id', 'class')
		)
		if ed.iframe_node is not None:
			blob += ' ' + ' '.join(
				(ed.iframe_node.attributes or {}).get(k, '') for k in ('aria-label', 'title', 'name', 'id', 'class')
			)
		return blob

	def _is_auxiliary_editor(ed: ResolvedEditor) -> bool:
		haystack = re.sub(r'[\s_-]+', '', f'{ed.label} {_editor_attr_blob(ed)}'.casefold())
		return any(tok in haystack for tok in _AUXILIARY_EDITOR_TOKENS) or bool(re.search(r'ai.{0,4}助手', haystack))

	if field_hint and field_hint.strip():
		hint = ' '.join(field_hint.casefold().split())
		compact_hint = re.sub(r'[\s_-]+', '', hint)
		if hint in _GENERIC_EDITOR_HINTS or compact_hint in _GENERIC_EDITOR_HINTS_COMPACT:
			# Generic body/editor hint (e.g. "正文", "body", "editor"): exclude auxiliary AI/chat/sidebar
			# editors FIRST and NEVER fall back to them when no primary editor remains.
			non_aux = [ed for ed in editors if not _is_auxiliary_editor(ed)]
			if not non_aux:
				labels = ', '.join(f'"{ed.label}"' for ed in editors[:6])
				return (
					None,
					f'Only auxiliary rich-text editor(s) are visible ({labels}); pass an explicit field_hint to target one.',
				)
			editors = non_aux
			if len(editors) == 1:
				return editors[0], None
			matched = [ed for ed in editors if hint in ed.label.casefold() or hint in _editor_attr_blob(ed).casefold()]
			if len(matched) == 1:
				return matched[0], None
			if len(matched) > 1:
				editors = matched
		else:
			matched = []
			for ed in editors:
				attr_blob = _editor_attr_blob(ed)
				if hint in ed.label.casefold() or hint in attr_blob.casefold():
					matched.append(ed)
			if not matched and len(compact_hint) >= 2:
				for ed in editors:
					compact_hay = re.sub(r'[\s_-]+', '', f'{ed.label} {_editor_attr_blob(ed)}'.casefold())
					if compact_hint in compact_hay:
						matched.append(ed)
			if len(matched) == 1:
				return matched[0], None
			if len(matched) > 1:
				editors = matched
			elif (
				len(editors) == 1
				and not _is_auxiliary_editor(editors[0])
				and (
					editors[0].label.casefold() in _GENERIC_EDITOR_LABELS or editors[0].label.casefold().endswith('(iframe body)')
				)
			):
				return editors[0], None
			else:
				labels = ', '.join(f'"{ed.label}"' for ed in editors[:6])
				return None, f'No rich-text editor matched field_hint="{field_hint}". Visible editors: {labels}.'
	else:
		# No explicit hint: honor an explicit preferred_node binding first (e.g. follow-up select_text on the
		# exact editor just edited), before filtering auxiliary editors out of automatic selection.
		if preferred_node is not None:
			pref_key = (preferred_node.target_id, preferred_node.backend_node_id)
			for ed in editors:
				if (ed.node.target_id, ed.node.backend_node_id) == pref_key:
					return ed, None
		non_aux = [ed for ed in editors if not _is_auxiliary_editor(ed)]
		if not non_aux:
			labels = ', '.join(f'"{ed.label}"' for ed in editors[:6])
			return (
				None,
				f'Only auxiliary rich-text editor(s) are visible ({labels}); pass an explicit field_hint to target one.',
			)
		editors = non_aux

	if len(editors) == 1:
		return editors[0], None

	focused = [ed for ed in editors if ed.focused]
	if len(focused) == 1:
		return focused[0], None

	if preferred_node is not None:
		pref_key = (preferred_node.target_id, preferred_node.backend_node_id)
		for ed in editors:
			if (ed.node.target_id, ed.node.backend_node_id) == pref_key:
				return ed, None

	# Prefer a clearly dominant main editor body (>= 3x larger than the runner-up).
	ranked = sorted(editors, key=lambda e: e.area, reverse=True)
	if ranked[0].area > 0 and ranked[0].area >= 3.0 * max(1.0, ranked[1].area):
		return ranked[0], None

	labels = ', '.join(f'"{ed.label}"' for ed in editors[:6])
	return None, f'Multiple rich-text editors are visible ({labels}). Pass field_hint to specify which editor to edit.'


# ---------------------------------------------------------------------------
# Browser-side JS helpers (run inside the CDP session owning the target node)
# ---------------------------------------------------------------------------

_JS_SHARED_HELPERS = r"""
const resolveHost = (el) => {
	let cur = el;
	if (!cur || !cur.isConnected) return null;
	const doc = cur.ownerDocument || document;
	if (doc.designMode === 'on') {
		return doc.body || cur;
	}
	if (cur.tagName === 'HTML' && doc.body && doc.body.isContentEditable) {
		return doc.body;
	}
	while (cur.parentElement && cur.parentElement.isContentEditable) {
		const parent = cur.parentElement;
		const ce = parent.getAttribute && parent.getAttribute('contenteditable');
		if (ce && ce.toLowerCase() === 'false') break;
		cur = parent;
	}
	return cur;
};

const detectEngine = (host) => {
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	const isDraft = Boolean(
		host.closest('.DraftEditor-root, .public-DraftEditor-content') ||
		host.querySelector('[data-offset-key], [data-block="true"]')
	);
	if (isDraft) return 'draft';
	if (host.classList.contains('ProseMirror') || host.closest('.ProseMirror') || host.pmViewDesc) return 'prosemirror';
	if (host.hasAttribute('data-slate-editor') || host.closest('[data-slate-editor]')) return 'slate';
	if (host.hasAttribute('data-lexical-editor') || host.closest('[data-lexical-editor]')) return 'lexical';
	if (host.classList.contains('ql-editor') || host.closest('.ql-container') || host.__quill || (host.parentElement && host.parentElement.__quill)) return 'quill';
	if (host.classList.contains('ck-editor__editable') || host.ckeditorInstance) return 'ckeditor5';
	if (host.classList.contains('cke_editable') || (win.CKEDITOR && win.CKEDITOR.instances)) return 'ckeditor4';
	if (host.classList.contains('mce-content-body') || (win.tinymce && win.tinymce.activeEditor)) return 'tinymce';
	return doc.designMode === 'on' ? 'designmode' : 'contenteditable';
};

const isFrameworkEngine = (engine) => (
	engine === 'draft' || engine === 'prosemirror' || engine === 'slate' ||
	engine === 'lexical' || engine === 'quill' || engine === 'ckeditor5'
);

const frameworkHealth = (host, engine) => {
	if (engine === 'draft') {
		const blocks = host.querySelectorAll('[data-block="true"], [data-offset-key]').length;
		const bareText = Array.from(host.childNodes).some(n => n.nodeType === 3 && (n.nodeValue || '').trim().length > 0);
		return { ok: blocks > 0 && !bareText, detail: blocks === 0 ? 'draft_blocks_missing' : (bareText ? 'draft_bare_text' : 'ok'), blocks };
	}
	if (engine === 'slate') {
		const nodes = host.querySelectorAll('[data-slate-node]').length;
		return { ok: nodes > 0, detail: nodes > 0 ? 'ok' : 'slate_nodes_missing', nodes };
	}
	return { ok: true, detail: 'ok' };
};

const waitFrames = async (win, n) => {
	for (let i = 0; i < n; i++) {
		await new Promise(resolve => (win.requestAnimationFrame || setTimeout)(resolve, 16));
	}
};

const saveScrollState = (host) => {
	const saved = [];
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	saved.push([win, win.scrollX || 0, win.scrollY || 0, true]);
	let cur = host;
	while (cur && cur.nodeType === 1) {
		if (cur.scrollHeight > cur.clientHeight + 1 || cur.scrollWidth > cur.clientWidth + 1) {
			saved.push([cur, cur.scrollLeft || 0, cur.scrollTop || 0, false]);
		}
		cur = cur.parentElement;
	}
	return saved;
};

const restoreScrollState = (saved) => {
	for (const [el, x, y, isWin] of saved) {
		try {
			if (isWin) el.scrollTo(x, y);
			else { el.scrollLeft = x; el.scrollTop = y; }
		} catch (_) {}
	}
};

const focusHostSafe = (host) => {
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	try {
		if (win.frameElement && typeof win.frameElement.focus === 'function') {
			win.frameElement.focus({ preventScroll: true });
		}
	} catch (_) {}
	try { win.focus(); } catch (_) {}
	try {
		host.focus({ preventScroll: true });
	} catch (_) {
		try { host.focus(); } catch (__) {}
	}
};

const isVoidOrReadOnly = (node, host) => {
	let cur = node.nodeType === 1 ? node : node.parentElement;
	while (cur && cur !== host) {
		const tag = (cur.tagName || '').toLowerCase();
		if (tag === 'script' || tag === 'style' || tag === 'noscript') return true;
		const ce = cur.getAttribute && cur.getAttribute('contenteditable');
		if (ce && ce.toLowerCase() === 'false') return true;
		if (cur.hasAttribute && (cur.hasAttribute('data-slate-void') || cur.classList.contains('ProseMirror-widget') || cur.classList.contains('ql-ui'))) {
			return true;
		}
		cur = cur.parentElement;
	}
	return false;
};

const BLOCK_SET = new Set(['P', 'DIV', 'LI', 'TR', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'BLOCKQUOTE', 'PRE']);
const INLINE_STYLE_SET = new Set(['B', 'STRONG', 'I', 'EM', 'U', 'S', 'STRIKE', 'A', 'FONT', 'MARK', 'SUB', 'SUP']);

const normalizeSearchStr = (s) => (s || '')
	.replace(/[\u200b-\u200d\ufeff]/g, '')
	.replace(/\r\n?/g, '\n')
	.replace(/\u00a0/g, ' ')
	.replace(/[ \t]+/g, ' ');

const buildRangeIndex = (host) => {
	const doc = host.ownerDocument || document;
	const chars = [];
	const locs = [];
	let lastBlock = null;
	const nearestBlock = (el) => {
		let cur = el;
		while (cur && cur !== host) {
			if (BLOCK_SET.has(cur.tagName)) return cur;
			cur = cur.parentElement;
		}
		return host;
	};
	const walker = doc.createTreeWalker(host, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
	let node;
	while ((node = walker.nextNode())) {
		if (node.nodeType === 1) {
			if (node.tagName === 'BR' && !isVoidOrReadOnly(node, host)) {
				if (chars.length > 0 && chars[chars.length - 1] !== '\n') {
					chars.push('\n');
					locs.push(null);
				}
			}
			continue;
		}
		if (isVoidOrReadOnly(node, host)) continue;
		const raw = node.nodeValue || '';
		if (!raw) continue;
		const blk = nearestBlock(node.parentElement);
		if (lastBlock !== null && blk !== lastBlock && chars.length > 0 && chars[chars.length - 1] !== '\n') {
			chars.push('\n');
			locs.push(null);
		}
		lastBlock = blk;
		for (let i = 0; i < raw.length; i++) {
			const ch = raw[i];
			if (ch === '\u200b' || ch === '\u200c' || ch === '\u200d' || ch === '\ufeff') continue;
			const mapped = (ch === '\u00a0' || ch === '\t') ? ' ' : (ch === '\r' ? '\n' : ch);
			if (mapped === ' ' && chars.length > 0 && chars[chars.length - 1] === ' ') continue;
			chars.push(mapped);
			locs.push([node, i]);
		}
	}
	return { text: chars.join(''), locs };
};

const findAllMatches = (haystack, needle) => {
	const out = [];
	if (!needle) return out;
	let pos = 0;
	while (true) {
		const idx = haystack.indexOf(needle, pos);
		if (idx === -1) break;
		out.push([idx, idx + needle.length]);
		pos = idx + 1;
	}
	return out;
};

const locateTargetRange = (host, targetText, occurrence) => {
	const doc = host.ownerDocument || document;
	const needle = normalizeSearchStr(targetText).trim();
	if (!needle) return { ok: false, error: 'target_text must be non-empty.' };
	const idx = buildRangeIndex(host);
	let matches = findAllMatches(idx.text, needle);
	// Fallback: collapse newlines to spaces if caller omitted line breaks.
	if (!matches.length && needle.includes(' ')) {
		const flatHay = idx.text.replace(/\n/g, ' ');
		matches = findAllMatches(flatHay, needle.replace(/\n/g, ' '));
	}
	if (!matches.length) {
		const bodyLen = (host.innerText || '').trim().length;
		return { ok: false, error: `Target text not found in editor (editor_chars=${bodyLen}).` };
	}
	if (occurrence === 0 || (typeof occurrence === 'number' && occurrence < -1)) {
		return { ok: false, error: `occurrence=${occurrence} is invalid; pass >= 1 or -1 for last.` };
	}
	if (matches.length > 1 && (occurrence === null || occurrence === undefined)) {
		return {
			ok: false,
			error: `Target text "${targetText.slice(0, 60)}" matched ${matches.length} times. Pass occurrence (1..${matches.length}, or -1 for last) to disambiguate.`,
			matchCount: matches.length,
		};
	}
	const chosenIdx = (occurrence === -1) ? matches.length - 1 : ((occurrence === null || occurrence === undefined ? 1 : occurrence) - 1);
	if (chosenIdx < 0 || chosenIdx >= matches.length) {
		return { ok: false, error: `occurrence=${occurrence} out of range; found ${matches.length} match(es).` };
	}
	const [startPos, endPos] = matches[chosenIdx];
	let startLoc = null;
	for (let p = startPos; p < endPos; p++) {
		if (idx.locs[p]) { startLoc = idx.locs[p]; break; }
	}
	let endLoc = null;
	for (let p = endPos - 1; p >= startPos; p--) {
		if (idx.locs[p]) { endLoc = idx.locs[p]; break; }
	}
	if (!startLoc || !endLoc) {
		return { ok: false, error: 'Matched text did not map to editable text nodes.' };
	}
	const range = doc.createRange();
	range.setStart(startLoc[0], startLoc[1]);
	range.setEnd(endLoc[0], Math.min(endLoc[0].nodeValue.length, endLoc[1] + 1));
	return {
		ok: true,
		range,
		startLoc,
		endLoc,
		matchCount: matches.length,
		chosenOccurrence: chosenIdx + 1,
		beforePrefix: idx.text.slice(0, startPos),
		beforeSuffix: idx.text.slice(endPos),
	};
};

const checkPlaceholderVisible = (host) => {
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	const hRect = host.getBoundingClientRect();
	if (hRect.width <= 0 || hRect.height <= 0) return false;
	const scope = host.parentElement || doc.body;
	if (!scope) return false;
	const candidates = scope.querySelectorAll('[class*="placeholder" i], [data-placeholder]');
	for (const el of candidates) {
		if (el === host || host.contains(el)) continue;
		const cs = win.getComputedStyle(el);
		if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.05) continue;
		const r = el.getBoundingClientRect();
		if (r.width <= 0 || r.height <= 0) continue;
		const overlaps = r.left < hRect.right && r.right > hRect.left && r.top < hRect.bottom && r.bottom > hRect.top;
		if (overlaps && (el.innerText || '').trim()) return true;
	}
	return false;
};
"""

_WRITE_HTML_JS = (
	'async function(mode, sanitizedHtml, plainText, isPlainText, startsWithBlock) {'
	+ _JS_SHARED_HELPERS
	+ r"""
	const host = resolveHost(this);
	if (!host) return JSON.stringify({ ok: false, error: 'Rich-text host is detached.' });
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	const engine = detectEngine(host);
	const isFw = isFrameworkEngine(engine);
	const beforeText = (host.innerText || '').replace(/\u200b/g, '').trim();
	const beforeNormText = normalizeSearchStr(host.innerText || '');
	const beforeHtml = host.innerHTML;
	const savedScroll = saveScrollState(host);

	const moveCaretEnd = () => {
		const sel = win.getSelection();
		if (!sel) return;
		const range = doc.createRange();
		range.selectNodeContents(host);
		range.collapse(false);
		sel.removeAllRanges();
		sel.addRange(range);
	};

	const selectAllHost = () => {
		const sel = win.getSelection();
		if (!sel) return;
		const range = doc.createRange();
		range.selectNodeContents(host);
		sel.removeAllRanges();
		sel.addRange(range);
	};

	let tier0Error = null;
	const tryTier0Native = () => {
		try {
			if (engine === 'tinymce' && win.tinymce && win.tinymce.activeEditor) {
				const ed = win.tinymce.activeEditor;
				if (ed.getBody && (ed.getBody() === host || ed.getBody().contains(host))) {
					if (mode === 'replace') ed.setContent(sanitizedHtml);
					else {
						ed.selection.select(ed.getBody(), true);
						ed.selection.collapse(false);
						ed.execCommand('mceInsertContent', false, sanitizedHtml);
					}
					return 'tier0_tinymce';
				}
			}
			const quill = host.__quill || (host.parentElement && host.parentElement.__quill);
			if (quill && quill.clipboard && typeof quill.clipboard.dangerouslyPasteHTML === 'function') {
				const prevDelta = typeof quill.getContents === 'function' ? quill.getContents() : null;
				const prevQuillHtml = host.innerHTML;
				try {
					if (mode === 'replace') {
						quill.setText('');
						quill.clipboard.dangerouslyPasteHTML(0, sanitizedHtml, 'user');
					} else {
						const len = typeof quill.getLength === 'function' ? Math.max(0, quill.getLength() - 1) : 0;
						quill.clipboard.dangerouslyPasteHTML(len, sanitizedHtml, 'user');
					}
					return 'tier0_quill';
				} catch (qErr) {
					let restored = false;
					if (mode === 'replace') {
						if (prevDelta && typeof quill.setContents === 'function') {
							try {
								quill.setContents(prevDelta, 'silent');
								restored = normalizeSearchStr(host.innerText || '').trim() === normalizeSearchStr(beforeText).trim();
							} catch (_) {
								restored = false;
							}
						}
						if (!restored && prevQuillHtml && host.innerHTML !== prevQuillHtml) {
							try {
								host.innerHTML = prevQuillHtml;
								restored = normalizeSearchStr(host.innerText || '').trim() === normalizeSearchStr(beforeText).trim();
							} catch (_) {
								restored = false;
							}
						}
					}
					const statusNote = mode === 'replace'
						? (restored ? 'original content preserved' : 'rollback failed; verify editor content')
						: 'append failed';
					tier0Error = `Quill ${mode} failed (${statusNote}): ${qErr && qErr.message ? qErr.message : String(qErr)}`;
					return null;
				}
			}
			if (host.ckeditorInstance && typeof host.ckeditorInstance.setData === 'function') {
				if (mode === 'replace') {
					host.ckeditorInstance.setData(sanitizedHtml);
					return 'tier0_ckeditor5';
				}
			}
			if (engine === 'ckeditor4' && win.CKEDITOR && win.CKEDITOR.instances) {
				for (const inst of Object.values(win.CKEDITOR.instances)) {
					if (inst && inst.editable && inst.editable() && inst.editable().$ === host) {
						if (mode === 'replace') inst.setData(sanitizedHtml);
						else inst.insertHtml(sanitizedHtml);
						return 'tier0_ckeditor4';
					}
				}
			}
			const pmView = host.pmViewDesc && host.pmViewDesc.view;
			if (pmView && typeof pmView.pasteHTML === 'function') {
				focusHostSafe(host);
				if (mode === 'replace') selectAllHost();
				else moveCaretEnd();
				if (pmView.pasteHTML(sanitizedHtml)) {
					return 'tier0_prosemirror';
				}
			}
		} catch (t0Err) {
			tier0Error = t0Err && t0Err.message ? t0Err.message : String(t0Err);
		}
		return null;
	};

	focusHostSafe(host);
	let writePath = tryTier0Native();
	if (!writePath && tier0Error) {
		restoreScrollState(savedScroll);
		return JSON.stringify({ ok: false, engine, writePath: 'tier0_failed', error: tier0Error });
	}

	if (!writePath && !isFw) {
		// Tier 1: DOM-owned contenteditable / designMode iframe -> atomic execCommand('insertHTML') without destructive pre-delete.
		if (mode === 'replace') {
			selectAllHost();
		} else {
			moveCaretEnd();
		}
		let inserted = false;
		if (mode === 'append' && startsWithBlock && beforeText) {
			// Blink's execCommand('insertHTML', '<p>...') merges a single block into the trailing <p>.
			// Insert block markup cleanly as sibling nodes at the end of host to preserve paragraph boundaries.
			try {
				const r = doc.createRange();
				r.selectNodeContents(host);
				r.collapse(false);
				const frag = r.createContextualFragment(sanitizedHtml);
				r.insertNode(frag);
				moveCaretEnd();
				inserted = true;
			} catch (_) {
				try { host.innerHTML = beforeHtml; } catch (__) {}
			}
		}
		if (!inserted) {
			try {
				inserted = Boolean(doc.execCommand('insertHTML', false, sanitizedHtml));
			} catch (_) {}
		}
		if (!inserted) {
			try {
				const sel = win.getSelection();
				if (sel && sel.rangeCount > 0) {
					const r = sel.getRangeAt(0);
					const frag = r.createContextualFragment(sanitizedHtml);
					r.deleteContents();
					r.insertNode(frag);
					r.collapse(false);
					inserted = true;
				}
			} catch (_) {
				// Restore original HTML on failed Range replacement so content is never lost.
				try { host.innerHTML = beforeHtml; } catch (__) {}
			}
		}
		if (!inserted && host.innerHTML !== beforeHtml) {
			try { host.innerHTML = beforeHtml; } catch (_) {}
		}
		if (inserted) {
			writePath = 'tier1_insertHTML';
			// Non-framework editors (e.g. 139 Mail) need an InputEvent to dismiss empty-state placeholder overlays.
			try {
				host.dispatchEvent(new win.InputEvent('input', { bubbles: true, inputType: 'insertFromPaste', data: plainText }));
			} catch (_) {
				try { host.dispatchEvent(new win.Event('input', { bubbles: true })); } catch (__) {}
			}
		}
	}

	if (!writePath && isFw) {
		// Tier 2a: Framework editor -> in-memory synthetic ClipboardEvent('paste') (0 OS clipboard touch).
		if (mode === 'replace') selectAllHost();
		else moveCaretEnd();
		await waitFrames(win, 2);
		try {
			const dt = new win.DataTransfer();
			dt.setData('text/html', sanitizedHtml);
			dt.setData('text/plain', plainText);
			const pasteEv = new win.ClipboardEvent('paste', {
				clipboardData: dt,
				bubbles: true,
				cancelable: true,
			});
			host.dispatchEvent(pasteEv);
		} catch (_) {}
		await waitFrames(win, 2);
		const afterPaste = (host.innerText || '').replace(/\u200b/g, '').trim();
		const afterHtml = host.innerHTML;
		const normAfter = normalizeSearchStr(afterPaste).trim();
		const normBefore = normalizeSearchStr(beforeText).trim();
		const normPlain = normalizeSearchStr(plainText).trim();
		const domChanged = (afterHtml !== beforeHtml) || (normAfter !== normBefore);
		const exactIdempotentReplace = (mode === 'replace') && normPlain.length > 0 && normAfter === normPlain;
		if (domChanged || exactIdempotentReplace) {
			writePath = 'tier2a_synthetic_paste';
		} else {
			restoreScrollState(savedScroll);
			return JSON.stringify({
				ok: false,
				engine,
				writePath: 'paste_ignored',
				error: `Framework editor (${engine}) ignored synthetic paste (OS clipboard fallback is disabled). Use delegate_subgoal with plain text and toolbar controls.`,
			});
		}
	}

	if (!writePath) {
		restoreScrollState(savedScroll);
		return JSON.stringify({ ok: false, engine, error: 'Failed to insert rich-text content into editor.' });
	}

	await waitFrames(win, 2);
	const health = frameworkHealth(host, engine);
	const placeholderVisible = checkPlaceholderVisible(host);
	return JSON.stringify({
		ok: health.ok,
		engine,
		writePath,
		health,
		placeholderVisible,
		beforeNormText,
		htmlChanged: host.innerHTML !== beforeHtml,
		afterText: (host.innerText || '').trim().slice(0, 600),
		error: health.ok ? null : `Framework structure check failed after write (${health.detail}).`,
	});
}"""
)

_PREP_LOCAL_RANGE_JS = (
	'async function(mode, targetText, occurrence) {'
	+ _JS_SHARED_HELPERS
	+ r"""
	const host = resolveHost(this);
	if (!host) return JSON.stringify({ ok: false, error: 'Rich-text host is detached.' });
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	const engine = detectEngine(host);
	const isFw = isFrameworkEngine(engine);

	const loc = locateTargetRange(host, targetText, occurrence);
	if (!loc.ok) return JSON.stringify(loc);

	focusHostSafe(host);
	const sel = win.getSelection();
	if (!sel) return JSON.stringify({ ok: false, error: 'Selection API unavailable.' });

	const range = loc.range;
	const startLi = loc.startLoc[0].parentElement && loc.startLoc[0].parentElement.closest('li');
	const endLi = loc.endLoc[0].parentElement && loc.endLoc[0].parentElement.closest('li');
	const spansFullLi = Boolean(
		mode === 'delete_text' &&
		startLi && startLi === endLi &&
		normalizeSearchStr(startLi.innerText || '').trim() === normalizeSearchStr(targetText).trim()
	);

	// Detect if insert_before/insert_after touches a styled inline ancestor (Blink Position::upstream/downstream trap).
	let touchesStyledInline = false;
	const anchorEl = (mode === 'insert_before' ? loc.startLoc[0] : loc.endLoc[0]).parentElement;
	if ((mode === 'insert_before' || mode === 'insert_after') && anchorEl) {
		const rootStyle = win.getComputedStyle(host);
		const cs = win.getComputedStyle(anchorEl);
		let cur = anchorEl;
		while (cur && cur !== host && !BLOCK_SET.has(cur.tagName)) {
			if (INLINE_STYLE_SET.has(cur.tagName) || (cur.tagName === 'SPAN' && cur.getAttribute('style'))) {
				touchesStyledInline = true;
				break;
			}
			cur = cur.parentElement;
		}
		if (!touchesStyledInline) {
			const fw = parseInt(cs.fontWeight, 10);
			if (
				cs.color !== rootStyle.color ||
				(!isNaN(fw) && fw >= 600 && cs.fontWeight !== rootStyle.fontWeight) ||
				cs.fontStyle !== rootStyle.fontStyle
			) {
				touchesStyledInline = true;
			}
		}
	}

	if (mode === 'insert_before') {
		range.collapse(true);
	} else if (mode === 'insert_after') {
		range.collapse(false);
	}
	const expectedRange = range.cloneRange();
	sel.removeAllRanges();
	sel.addRange(range);
	try { doc.dispatchEvent(new win.Event('selectionchange')); } catch (_) {}
	await waitFrames(win, 2);

	const getDeepActiveElement = (root) => {
		let cur = root && root.activeElement;
		while (cur && cur.shadowRoot && cur.shadowRoot.activeElement) {
			cur = cur.shadowRoot.activeElement;
		}
		return cur || null;
	};
	const rootNode = typeof host.getRootNode === 'function' ? host.getRootNode() : doc;
	const localActive = (rootNode && rootNode.activeElement) || null;
	const deepActive = getDeepActiveElement(doc);
	const hasFocus =
		localActive === host || (Boolean(localActive) && host.contains(localActive)) ||
		deepActive === host || (Boolean(deepActive) && host.contains(deepActive));

	const postSel = (rootNode && typeof rootNode.getSelection === 'function' ? rootNode.getSelection() : null) || win.getSelection();
	let selectionValid = false;
	if (postSel && postSel.rangeCount > 0) {
		const postRange = postSel.getRangeAt(0);
		const inHost = host.contains(postRange.startContainer) && host.contains(postRange.endContainer);
		if (inHost) {
			if (mode === 'insert_before' || mode === 'insert_after') {
				if (postRange.collapsed) {
					let exactBoundary = false;
					try {
						if (expectedRange.startContainer.isConnected) {
							exactBoundary = postRange.compareBoundaryPoints(win.Range.START_TO_START, expectedRange) === 0;
						}
					} catch (_) {}
					if (exactBoundary) {
						selectionValid = true;
					} else {
						const wantNorm = normalizeSearchStr(targetText || '').trim();
						if (wantNorm) {
							try {
								const prefixRange = doc.createRange();
								prefixRange.selectNodeContents(host);
								prefixRange.setEnd(postRange.startContainer, postRange.startOffset);
								const prefixNorm = normalizeSearchStr(prefixRange.toString());
								const priorCount = findAllMatches(prefixNorm, wantNorm).length;
								if (mode === 'insert_before') {
									selectionValid = priorCount === (loc.chosenOccurrence - 1);
								} else {
									selectionValid = priorCount === loc.chosenOccurrence && prefixNorm.trimEnd().endsWith(wantNorm);
								}
							} catch (_) {
								selectionValid = false;
							}
						}
					}
				}
			} else if (!postRange.collapsed) {
				let exactBoundaries = false;
				try {
					if (expectedRange.startContainer.isConnected && expectedRange.endContainer.isConnected) {
						exactBoundaries =
							postRange.compareBoundaryPoints(win.Range.START_TO_START, expectedRange) === 0 &&
							postRange.compareBoundaryPoints(win.Range.END_TO_END, expectedRange) === 0;
					}
				} catch (_) {}
				if (exactBoundaries) {
					selectionValid = true;
				} else {
					const wantNorm = normalizeSearchStr(targetText || '').trim();
					const gotNorm = normalizeSearchStr(postRange.toString()).trim();
					if (wantNorm && gotNorm === wantNorm) {
						try {
							const prefixRange = doc.createRange();
							prefixRange.selectNodeContents(host);
							prefixRange.setEnd(postRange.startContainer, postRange.startOffset);
							const priorCount = findAllMatches(normalizeSearchStr(prefixRange.toString()), wantNorm).length;
							selectionValid = priorCount === (loc.chosenOccurrence - 1);
						} catch (_) {
							selectionValid = false;
						}
					}
				}
			}
		}
	}

	const rootStyle = win.getComputedStyle(host);
	return JSON.stringify({
		ok: true,
		engine,
		isFramework: isFw,
		matchCount: loc.matchCount,
		chosenOccurrence: loc.chosenOccurrence,
		beforePrefix: loc.beforePrefix,
		beforeSuffix: loc.beforeSuffix,
		spansFullLi,
		touchesStyledInline,
		beforeNormText: normalizeSearchStr(host.innerText || ''),
		beforeHtmlLen: (host.innerHTML || '').length,
		rootStyle: {
			color: rootStyle.color || 'rgb(0, 0, 0)',
			fontSize: rootStyle.fontSize || '',
			fontFamily: rootStyle.fontFamily || '',
		},
		hasFocus,
		selectionValid,
	});
}"""
)

_APPLY_AT_SELECTION_HTML_JS = (
	'async function(sanitizedHtml, plainText, resetRootStyle, rootStyle) {'
	+ _JS_SHARED_HELPERS
	+ r"""
	const host = resolveHost(this);
	if (!host) return JSON.stringify({ ok: false, error: 'Rich-text host is detached.' });
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	const engine = detectEngine(host);
	const isFw = isFrameworkEngine(engine);

	let payloadHtml = sanitizedHtml;
	if (resetRootStyle && rootStyle) {
		const parts = [
			`color: ${rootStyle.color || 'rgb(0, 0, 0)'}`,
			'font-weight: normal',
			'font-style: normal',
			'text-decoration: none',
		];
		if (rootStyle.fontSize) parts.push(`font-size: ${rootStyle.fontSize}`);
		if (rootStyle.fontFamily) parts.push(`font-family: ${rootStyle.fontFamily}`);
		payloadHtml = `<span style="${parts.join('; ')}">${sanitizedHtml}</span>`;
	}

	const beforeHtml = host.innerHTML;
	let writePath = null;
	if (!isFw) {
		// On non-framework CE with resetRootStyle, move collapsed range outside trailing styled inline wrappers first.
		if (resetRootStyle) {
			try {
				const sel = win.getSelection();
				if (sel && sel.rangeCount > 0 && sel.isCollapsed) {
					const r = sel.getRangeAt(0);
					let inlineTop = null;
					let cur = r.endContainer.nodeType === 1 ? r.endContainer : r.endContainer.parentElement;
					while (cur && cur !== host && !BLOCK_SET.has(cur.tagName)) {
						if (INLINE_STYLE_SET.has(cur.tagName) || (cur.tagName === 'SPAN' && cur.getAttribute('style'))) {
							inlineTop = cur;
						}
						cur = cur.parentElement;
					}
					if (inlineTop && inlineTop.parentNode) {
						const atStart = r.startOffset === 0 && r.startContainer === inlineTop.firstChild;
						const afterRange = doc.createRange();
						if (atStart) afterRange.setStartBefore(inlineTop);
						else afterRange.setStartAfter(inlineTop);
						afterRange.collapse(true);
						sel.removeAllRanges();
						sel.addRange(afterRange);
					}
				}
			} catch (_) {}
		}
		try {
			if (doc.execCommand('insertHTML', false, payloadHtml)) {
				writePath = 'tier1_insertHTML_at_selection';
			}
		} catch (_) {}
		if (writePath) {
			try { host.dispatchEvent(new win.Event('input', { bubbles: true })); } catch (_) {}
		}
	} else {
		const beforeText = (host.innerText || '').replace(/\u200b/g, '');
		try {
			const dt = new win.DataTransfer();
			dt.setData('text/html', payloadHtml);
			dt.setData('text/plain', plainText);
			host.dispatchEvent(new win.ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true }));
		} catch (_) {}
		await waitFrames(win, 2);
		const afterText = (host.innerText || '').replace(/\u200b/g, '');
		if (afterText !== beforeText || host.innerHTML !== beforeHtml) {
			writePath = 'tier2a_synthetic_paste_at_selection';
		}
	}

	await waitFrames(win, 2);
	return JSON.stringify({
		ok: Boolean(writePath),
		engine,
		writePath: writePath || 'failed',
		htmlChanged: host.innerHTML !== beforeHtml,
		health: frameworkHealth(host, engine),
	});
}"""
)

_CHECK_EMPTY_LI_JS = (
	'function() {'
	+ _JS_SHARED_HELPERS
	+ r"""
	const host = resolveHost(this);
	if (!host) return false;
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	const sel = win.getSelection();
	if (!sel || !sel.rangeCount) return false;
	const anchor = sel.anchorNode;
	const el = anchor && (anchor.nodeType === 1 ? anchor : anchor.parentElement);
	const li = el && el.closest && el.closest('li');
	if (!li || !host.contains(li)) return false;
	return normalizeSearchStr(li.innerText || '').trim() === '';
}"""
)

_SELECT_TEXT_JS = (
	'async function(targetText, occurrence) {'
	+ _JS_SHARED_HELPERS
	+ r"""
	const host = resolveHost(this);
	if (!host) return JSON.stringify({ ok: false, error: 'Rich-text host is detached.' });
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	const engine = detectEngine(host);

	const loc = locateTargetRange(host, targetText, occurrence);
	if (!loc.ok) return JSON.stringify(loc);

	const savedScroll = saveScrollState(host);
	focusHostSafe(host);
	await Promise.resolve();

	const sel = win.getSelection();
	if (!sel) return JSON.stringify({ ok: false, error: 'Selection API unavailable.' });

	const range = loc.range;
	const rects = Array.from(range.getClientRects());
	const firstRect = rects[0] || range.getBoundingClientRect();
	const lastRect = rects[rects.length - 1] || firstRect;
	const offscreen = !firstRect || firstRect.bottom <= 0 || firstRect.top >= win.innerHeight;

	const dispatchPointer = (type, rect, isEnd) => {
		if (!rect) return;
		const cx = isEnd ? Math.max(rect.left, rect.right - 1) : rect.left + 1;
		const cy = rect.top + rect.height / 2;
		const init = { bubbles: true, cancelable: true, view: win, clientX: cx, clientY: cy, button: 0, buttons: isEnd ? 0 : 1 };
		try {
			if (type.startsWith('pointer') && typeof win.PointerEvent === 'function') {
				host.dispatchEvent(new win.PointerEvent(type, { ...init, pointerId: 1, pointerType: 'mouse', isPrimary: true }));
			} else if (typeof win.MouseEvent === 'function') {
				host.dispatchEvent(new win.MouseEvent(type, init));
			}
		} catch (_) {}
	};

	dispatchPointer('pointerdown', firstRect, false);
	dispatchPointer('mousedown', firstRect, false);
	sel.removeAllRanges();
	sel.addRange(range);
	try { doc.dispatchEvent(new win.Event('selectionchange')); } catch (_) {}
	dispatchPointer('pointerup', lastRect, true);
	dispatchPointer('mouseup', lastRect, true);

	await waitFrames(win, 1);
	const expectedNorm = normalizeSearchStr(targetText).trim();
	const selectedNow = () => normalizeSearchStr(sel.toString()).trim();
	if (sel.isCollapsed || !host.contains(sel.anchorNode) || selectedNow() !== expectedNorm) {
		try {
			sel.setBaseAndExtent(loc.startLoc[0], loc.startLoc[1], loc.endLoc[0], Math.min(loc.endLoc[0].nodeValue.length, loc.endLoc[1] + 1));
			doc.dispatchEvent(new win.Event('selectionchange'));
		} catch (_) {}
		await waitFrames(win, 1);
	}

	if (!offscreen) restoreScrollState(savedScroll);
	const finalSel = selectedNow();
	const ok = !sel.isCollapsed && host.contains(sel.anchorNode) && finalSel === expectedNorm;
	return JSON.stringify({
		ok,
		engine,
		selected: finalSel,
		matchCount: loc.matchCount,
		chosenOccurrence: loc.chosenOccurrence,
		error: ok ? null : `Selection did not stick (expected "${expectedNorm.slice(0, 40)}", got "${finalSel.slice(0, 40)}").`,
	});
}"""
)

_VERIFY_RICH_TEXT_JS = (
	'function(expectationsJson) {'
	+ _JS_SHARED_HELPERS
	+ r"""
	const host = resolveHost(this);
	if (!host) return JSON.stringify({ ok: false, error: 'Rich-text host is detached.' });
	const doc = host.ownerDocument || document;
	const win = doc.defaultView || window;
	const engine = detectEngine(host);
	const exp = JSON.parse(expectationsJson);

	// Offscreen probe in the same document to normalize CSS values identically to Blink.
	const probe = doc.createElement('span');
	probe.style.cssText = 'position:fixed;left:-9999px;top:-9999px;visibility:hidden;pointer-events:none;';
	(doc.body || doc.documentElement).appendChild(probe);

	const parseRgb = (raw) => {
		if (!raw) return null;
		const m = raw.match(/rgba?\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)(?:\s*,\s*(\d*\.?\d+))?\s*\)/i);
		if (!m) return null;
		const a = m[4] !== undefined ? parseFloat(m[4]) : 1;
		if (a <= 0.05) return null;
		return [Math.round(parseFloat(m[1])), Math.round(parseFloat(m[2])), Math.round(parseFloat(m[3]))];
	};
	const normColor = (cssVal) => {
		probe.style.color = '';
		probe.style.color = cssVal;
		return parseRgb(win.getComputedStyle(probe).color);
	};
	const normSizePx = (cssVal) => {
		probe.style.fontSize = '';
		probe.style.fontSize = cssVal;
		const px = parseFloat(win.getComputedStyle(probe).fontSize);
		return isNaN(px) ? null : px;
	};
	const rgbClose = (a, b) => {
		if (!a || !b) return false;
		const dr = a[0] - b[0], dg = a[1] - b[1], db = a[2] - b[2];
		return Math.sqrt(dr * dr + dg * dg + db * db) <= 22;
	};
	const FONT_GROUPS = [
		['kaiti', '楷体', 'stkaiti', 'kaiti sc', 'dfkai-sb', 'biaukai'],
		['simsun', '宋体', 'songti sc', 'nsimsun', 'stsong'],
		['microsoft yahei', '微软雅黑', 'pingfang sc', 'yahei'],
		['simhei', '黑体', 'heiti sc', 'stheiti'],
		['fangsong', '仿宋', 'stfangsong', 'fangsong_gb2312'],
	];
	const fontGroupOf = (raw) => {
		const first = (raw || '').split(',')[0].replace(/['"]/g, '').trim().toLowerCase();
		for (let i = 0; i < FONT_GROUPS.length; i++) {
			if (FONT_GROUPS[i].some(alias => first.includes(alias))) return 'group:' + i;
		}
		return first;
	};
	const normUrl = (u) => {
		const raw = (u || '').trim();
		if (!raw) return '';
		try {
			const baseHref = (win && win.location && /^https?:\/\//i.test(win.location.href || ''))
				? win.location.href
				: 'https://placeholder.local/';
			const parsed = new URL(raw, baseHref);
			const proto = parsed.protocol.toLowerCase();
			if (proto === 'http:' || proto === 'https:') {
				const hostPart = parsed.hostname.toLowerCase() + (parsed.port ? ':' + parsed.port : '');
				const pathPart = parsed.pathname === '/' ? '' : parsed.pathname;
				return `${proto}//${hostPart}${pathPart}${parsed.search}${parsed.hash}`;
			}
			return proto + raw.slice(parsed.protocol.length);
		} catch (_) {
			return raw;
		}
	};

	// Collect all live text nodes + computed styles with exact compact character offsets.
	const liveNodes = [];
	const walker = doc.createTreeWalker(host, NodeFilter.SHOW_TEXT);
	let tn;
	let compactCursor = 0;
	while ((tn = walker.nextNode())) {
		if (isVoidOrReadOnly(tn, host)) continue;
		const txt = normalizeSearchStr(tn.nodeValue || '').trim();
		if (!txt) continue;
		const el = tn.parentElement;
		if (!el) continue;
		const cs = win.getComputedStyle(el);
		const fw = parseInt(cs.fontWeight, 10);
		const td = (cs.textDecorationLine || cs.textDecoration || '').toLowerCase();
		const anchor = el.closest('a[href]');
		const compactPiece = txt.replace(/\s+/g, '');
		const cStart = compactCursor;
		const cEnd = cStart + compactPiece.length;
		compactCursor = cEnd;
		liveNodes.push({
			idx: liveNodes.length,
			text: txt,
			compact: compactPiece,
			cStart,
			cEnd,
			bold: !isNaN(fw) ? fw >= 600 : (cs.fontWeight === 'bold' || (cs.fontWeight !== 'normal' && Boolean(el.closest('b, strong')))),
			italic: cs.fontStyle ? /^(italic|oblique)/i.test(cs.fontStyle) : Boolean(el.closest('i, em')),
			underline: td.includes('underline') || Boolean(el.closest('u')),
			strike: td.includes('line-through') || Boolean(el.closest('s, strike, del')),
			color: parseRgb(cs.color),
			bg: parseRgb(cs.backgroundColor),
			fontSize: parseFloat(cs.fontSize) || null,
			fontFamily: cs.fontFamily || '',
			href: anchor ? (anchor.getAttribute('href') || '') : '',
			anchorEl: anchor || null,
		});
	}
	const docCompact = liveNodes.map(ln => ln.compact).join('');

	const fullLiveText = normalizeSearchStr(host.innerText || '');
	const flatLiveText = fullLiveText.replace(/\n/g, ' ').replace(/\s+/g, ' ').trim();
	const compactStr = (s) => normalizeSearchStr(s || '').replace(/\s+/g, '');
	const compactLive = compactStr(fullLiveText);
	const stripped = [];
	let textVerified = true;

	const nodesOverlappingSpan = (start, end) => liveNodes.filter(ln => ln.cEnd > start && ln.cStart < end);

	const containsFull = (needle) => {
		const norm = normalizeSearchStr(needle).trim();
		if (!norm) return true;
		if (fullLiveText.includes(norm)) return true;
		const flatNeedle = norm.replace(/\n/g, ' ').replace(/\s+/g, ' ').trim();
		return Boolean(flatNeedle && flatLiveText.includes(flatNeedle));
	};

	// Verify full plain-text lines are present (prevents truncation false positives beyond 60 chars or run caps).
	if (exp.plainText) {
		const expectedLines = normalizeSearchStr(exp.plainText).split('\n').map(l => l.trim()).filter(Boolean);
		for (const line of expectedLines) {
			if (!containsFull(line)) {
				textVerified = false;
				stripped.push(`text missing or truncated: "${line.slice(0, 80)}"`);
				break;
			}
		}
	}

	// Verify mode-specific full-text relationships (prevents leftover old text on replace, or wrong-position local edits).
	const mode = exp.mode || '';
	const beforeNormText = typeof exp.beforeNormText === 'string' ? exp.beforeNormText : null;
	const beforeCompact = beforeNormText !== null ? compactStr(beforeNormText) : '';
	const expectedCompact = compactStr(exp.plainText || '');
	const targetCompact = compactStr(exp.targetText || '');
	const chosenOcc = typeof exp.chosenOccurrence === 'number' && exp.chosenOccurrence >= 1 ? exp.chosenOccurrence : 1;
	const toCompactLines = (s) => normalizeSearchStr(s || '').split('\n').map(l => compactStr(l)).filter(Boolean);

	const resolveLocalSplice = () => {
		if (typeof exp.beforePrefix === 'string' && typeof exp.beforeSuffix === 'string') {
			return {
				pfx: compactStr(exp.beforePrefix),
				sfx: compactStr(exp.beforeSuffix),
				actual: docCompact,
			};
		}
		if (beforeNormText !== null && targetCompact) {
			const normBefore = normalizeSearchStr(beforeNormText);
			const normTgt = normalizeSearchStr(exp.targetText || '').trim();
			let matches = normTgt ? findAllMatches(normBefore, normTgt) : [];
			if (!matches.length && normTgt && normTgt.includes(' ')) {
				matches = findAllMatches(normBefore.replace(/\n/g, ' '), normTgt.replace(/\n/g, ' '));
			}
			if (matches.length >= chosenOcc) {
				const [mStart, mEnd] = matches[chosenOcc - 1];
				return {
					pfx: compactStr(normBefore.slice(0, mStart)),
					sfx: compactStr(normBefore.slice(mEnd)),
					actual: compactLive,
				};
			}
			const compactMatches = findAllMatches(beforeCompact, targetCompact);
			if (compactMatches.length >= chosenOcc) {
				const [mStart, mEnd] = compactMatches[chosenOcc - 1];
				return {
					pfx: beforeCompact.slice(0, mStart),
					sfx: beforeCompact.slice(mEnd),
					actual: compactLive,
				};
			}
		}
		return null;
	};
	const localSplice = (mode === 'insert_before' || mode === 'insert_after' || mode === 'replace_text' || mode === 'delete_text')
		? resolveLocalSplice()
		: null;

	if (textVerified && mode === 'replace' && expectedCompact) {
		if (compactLive !== expectedCompact) {
			textVerified = false;
			stripped.push('editor body does not match full expected replacement text (leftover or extra text present)');
		}
	} else if (textVerified && mode === 'append' && beforeNormText !== null) {
		const expectedNorm = normalizeSearchStr(exp.plainText || '').trim();
		if (expectedNorm) {
			const beforeLines = toCompactLines(beforeNormText);
			const liveLines = toCompactLines(fullLiveText);
			const expBlockLines = Array.isArray(exp.expectedBlocks) && exp.expectedBlocks.length > 0
				? exp.expectedBlocks.map(compactStr).filter(Boolean)
				: toCompactLines(exp.plainText || '');
			const hasStructuralBlocks = Boolean(
				exp.hasBlockMarkup
				|| (exp.ulLists || []).length > 0
				|| (exp.olLists || []).length > 0
				|| (exp.ulItems || []).length > 0
				|| (exp.olItems || []).length > 0
				|| (exp.tables || []).length > 0
				|| (exp.tableRows || []).length > 0
				|| (exp.tableCells || []).length > 0
			);
			const requiresLeadingBreak = typeof exp.startsWithBlock === 'boolean'
				? exp.startsWithBlock
				: Boolean(hasStructuralBlocks || /^[ \t]*\n/.test(normalizeSearchStr(exp.plainText || '')));
			const arraysEqual = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

			if (beforeCompact) {
				if (!compactLive.startsWith(beforeCompact)) {
					textVerified = false;
					stripped.push('append overwrote or dropped existing editor content');
				} else {
					const appendedTail = compactLive.slice(beforeCompact.length);
					if (expectedCompact && appendedTail !== expectedCompact) {
						textVerified = false;
						stripped.push('appended text did not match expected content at the end after existing content');
					} else if (beforeLines.length > 0 && expBlockLines.length > 0) {
						if (requiresLeadingBreak) {
							const separateOk =
								liveLines.length === beforeLines.length + expBlockLines.length
								&& arraysEqual(liveLines.slice(0, beforeLines.length), beforeLines)
								&& arraysEqual(liveLines.slice(beforeLines.length), expBlockLines);
							if (!separateOk) {
								textVerified = false;
								stripped.push('append lost paragraph/block boundary (new block merged into existing line or blocks collapsed)');
							}
						} else if (expBlockLines.length > 1) {
							const separateOk =
								liveLines.length === beforeLines.length + expBlockLines.length
								&& arraysEqual(liveLines.slice(0, beforeLines.length), beforeLines)
								&& arraysEqual(liveLines.slice(beforeLines.length), expBlockLines);
							const inlineJoinedOk =
								liveLines.length === beforeLines.length + expBlockLines.length - 1
								&& arraysEqual(liveLines.slice(0, beforeLines.length - 1), beforeLines.slice(0, -1))
								&& liveLines[beforeLines.length - 1] === (beforeLines[beforeLines.length - 1] + expBlockLines[0])
								&& arraysEqual(liveLines.slice(beforeLines.length), expBlockLines.slice(1));
							if (!separateOk && !inlineJoinedOk) {
								textVerified = false;
								stripped.push('append lost line/paragraph boundary within appended content');
							}
						}
					}
				}
			} else {
				const beforeCount = findAllMatches(beforeNormText, expectedNorm).length;
				const afterCount = findAllMatches(fullLiveText, expectedNorm).length;
				if (fullLiveText === beforeNormText && afterCount <= beforeCount && !exp.htmlChanged) {
					textVerified = false;
					stripped.push('editor text unchanged after append (write may have been ignored)');
				} else if (expectedCompact && !compactLive.endsWith(expectedCompact)) {
					textVerified = false;
					stripped.push('appended text was not placed at the end of the editor');
				} else if (expBlockLines.length > 1 && !arraysEqual(liveLines, expBlockLines)) {
					textVerified = false;
					stripped.push('append lost paragraph/block boundaries across appended paragraphs');
				}
			}
		}
	} else if (textVerified && (mode === 'insert_before' || mode === 'insert_after')) {
		if (beforeNormText !== null) {
			const expectedNorm = normalizeSearchStr(exp.plainText || '').trim();
			if (expectedNorm) {
				const beforeCount = findAllMatches(beforeNormText, expectedNorm).length;
				const afterCount = findAllMatches(fullLiveText, expectedNorm).length;
				if (fullLiveText === beforeNormText && afterCount <= beforeCount && !exp.htmlChanged) {
					textVerified = false;
					stripped.push(`editor text unchanged after ${mode} (write may have been ignored)`);
				}
			}
		}
		if (textVerified && targetCompact && expectedCompact) {
			let placedAtOccurrence = false;
			if (localSplice) {
				const spliced = mode === 'insert_before'
					? (localSplice.pfx + expectedCompact + targetCompact + localSplice.sfx)
					: (localSplice.pfx + targetCompact + expectedCompact + localSplice.sfx);
				placedAtOccurrence = localSplice.actual === spliced;
			}
			if (!placedAtOccurrence) {
				if (localSplice || beforeCompact) {
					textVerified = false;
					stripped.push(`inserted text was not placed at occurrence #${chosenOcc} ${mode === 'insert_before' ? 'before' : 'after'} target_text`);
				} else {
					const orderedPair = mode === 'insert_before' ? (expectedCompact + targetCompact) : (targetCompact + expectedCompact);
					if (!compactLive.includes(orderedPair)) {
						textVerified = false;
						stripped.push(`inserted text was not placed immediately ${mode === 'insert_before' ? 'before' : 'after'} target_text`);
					}
				}
			}
		}
	} else if (textVerified && mode === 'replace_text') {
		const tgtNorm = normalizeSearchStr(exp.targetText || '').trim();
		const newNorm = normalizeSearchStr(exp.plainText || '').trim();
		if (beforeNormText !== null && tgtNorm && newNorm && tgtNorm !== newNorm && fullLiveText === beforeNormText && !exp.htmlChanged) {
			textVerified = false;
			stripped.push('editor text unchanged after replace_text (write may have been ignored)');
		}
		if (textVerified && localSplice && expectedCompact) {
			const spliced = localSplice.pfx + expectedCompact + localSplice.sfx;
			if (localSplice.actual !== spliced) {
				textVerified = false;
				stripped.push(`replace_text did not replace occurrence #${chosenOcc} of target_text with expected text`);
			}
		} else if (textVerified && beforeCompact && targetCompact && !localSplice) {
			textVerified = false;
			stripped.push(`replace_text could not verify occurrence #${chosenOcc} of target_text against pre-edit content`);
		} else if (textVerified && typeof exp.beforeTargetCount === 'number' && exp.beforeTargetCount > 0 && targetCompact && expectedCompact && !expectedCompact.includes(targetCompact)) {
			const afterTargetMatches = findAllMatches(fullLiveText, tgtNorm).length || findAllMatches(compactLive, targetCompact).length;
			if (afterTargetMatches >= exp.beforeTargetCount) {
				textVerified = false;
				stripped.push('replace_text left target_text unreplaced (target match count did not decrease)');
			}
		}
	} else if (textVerified && mode === 'delete_text') {
		if (localSplice) {
			const spliced = localSplice.pfx + localSplice.sfx;
			if (localSplice.actual !== spliced) {
				textVerified = false;
				stripped.push(`delete_text did not remove occurrence #${chosenOcc} of target_text`);
			}
		}
	}

	// Anchor sequential run matching at the written block's start offset in docCompact.
	let blockStart = 0;
	if (mode === 'append' && beforeCompact && docCompact.startsWith(beforeCompact)) {
		blockStart = beforeCompact.length;
	} else if ((mode === 'insert_before' || mode === 'insert_after') && targetCompact && expectedCompact) {
		if (localSplice) {
			blockStart = mode === 'insert_before' ? localSplice.pfx.length : (localSplice.pfx.length + targetCompact.length);
		} else {
			const pair = mode === 'insert_before' ? (expectedCompact + targetCompact) : (targetCompact + expectedCompact);
			const p = docCompact.indexOf(pair);
			if (p >= 0) blockStart = mode === 'insert_before' ? p : p + targetCompact.length;
		}
	} else if (mode === 'replace_text' && expectedCompact) {
		if (localSplice) {
			blockStart = localSplice.pfx.length;
		} else if (beforeCompact && beforeCompact === docCompact) {
			const occMatches = findAllMatches(docCompact, expectedCompact);
			if (chosenOcc <= occMatches.length) {
				blockStart = occMatches[chosenOcc - 1][0];
			}
		} else {
			let diffIdx = 0;
			if (beforeCompact) {
				const lim = Math.min(beforeCompact.length, docCompact.length);
				while (diffIdx < lim && beforeCompact[diffIdx] === docCompact[diffIdx]) diffIdx++;
			}
			const p = docCompact.indexOf(expectedCompact, Math.max(0, diffIdx - expectedCompact.length));
			blockStart = p >= 0 ? p : Math.max(0, docCompact.indexOf(expectedCompact));
		}
	} else if (mode !== 'replace' && expectedCompact) {
		const p = docCompact.indexOf(expectedCompact);
		if (p >= 0) blockStart = p;
	}

	let runCursor = blockStart;
	for (const run of (exp.runs || [])) {
		const needle = normalizeSearchStr(run.text || '').trim();
		if (!needle) continue;
		const label = needle.slice(0, 60);
		if (!containsFull(needle)) {
			textVerified = false;
			stripped.push(`text missing: "${label}"`);
			continue;
		}
		const tightNeedle = needle.replace(/\s+/g, '');
		if (!tightNeedle) continue;
		const pos = docCompact.indexOf(tightNeedle, runCursor);
		if (pos < 0) {
			if (run.href) {
				stripped.push(`link href=${run.href} stripped on "${label}" — use delegate_subgoal(select_text="${label}") with toolbar link button`);
			} else if (run.bold || run.italic || run.underline || run.strike || run.color || run.bg || run.fontSize || run.fontFamily) {
				stripped.push(`formatting out of order or missing on "${label}"`);
			}
			continue;
		}
		const matchEnd = pos + tightNeedle.length;
		const covering = nodesOverlappingSpan(pos, matchEnd);
		runCursor = matchEnd;
		if (!covering.length) continue;

		if (run.bold && !covering.every(c => c.bold)) {
			stripped.push(`bold stripped on "${label}" — use delegate_subgoal(select_text="${label}") with Bold toolbar button`);
		}
		if (run.italic && !covering.every(c => c.italic)) {
			stripped.push(`italic stripped on "${label}" — use delegate_subgoal(select_text="${label}") with Italic toolbar button`);
		}
		if (run.underline && !covering.every(c => c.underline)) {
			stripped.push(`underline stripped on "${label}" — use delegate_subgoal(select_text="${label}") with Underline toolbar button`);
		}
		if (run.strike && !covering.every(c => c.strike)) {
			stripped.push(`strikethrough stripped on "${label}"`);
		}
		if (run.color) {
			const wantRgb = normColor(run.color);
			if (wantRgb && !covering.every(c => rgbClose(c.color, wantRgb))) {
				stripped.push(`color ${run.color} stripped/remapped on "${label}" — use delegate_subgoal(select_text="${label}") with toolbar color control`);
			}
		}
		if (run.bg) {
			const wantBg = normColor(run.bg);
			if (wantBg && !covering.every(c => rgbClose(c.bg, wantBg))) {
				stripped.push(`background-color ${run.bg} stripped on "${label}"`);
			}
		}
		if (run.fontSize) {
			const wantPx = normSizePx(run.fontSize);
			if (wantPx && !covering.every(c => c.fontSize !== null && Math.abs(c.fontSize - wantPx) <= Math.max(1.5, wantPx * 0.1))) {
				stripped.push(`font-size ${run.fontSize} stripped/remapped on "${label}" — use delegate_subgoal(select_text="${label}") with toolbar font-size dropdown`);
			}
		}
		if (run.fontFamily) {
			const wantFam = fontGroupOf(run.fontFamily);
			if (wantFam && !covering.every(c => fontGroupOf(c.fontFamily) === wantFam)) {
				stripped.push(`font-family ${run.fontFamily} stripped/remapped on "${label}" — use delegate_subgoal(select_text="${label}") with toolbar font dropdown`);
			}
		}
		if (run.href) {
			const wantHref = normUrl(run.href);
			if (!covering.every(c => c.href && normUrl(c.href) === wantHref)) {
				stripped.push(`link href=${run.href} stripped on "${label}" — use delegate_subgoal(select_text="${label}") with toolbar link button`);
			}
		}
	}

	const orderedItemsMatch = (expectedItems, liveItems) => {
		let cursor = 0;
		for (const item of expectedItems) {
			const want = compactStr(item);
			if (!want) continue;
			let found = -1;
			for (let i = cursor; i < liveItems.length; i++) {
				const entry = liveItems[i];
				const text = typeof entry === 'string' ? entry : entry.text;
				const nested = typeof entry === 'string' ? false : Boolean(entry.nested);
				if (text === want || (nested && text.includes(want))) {
					found = i;
					break;
				}
			}
			if (found < 0) return false;
			cursor = found + 1;
		}
		return true;
	};

	const extractLiveListGroups = (tagName) => {
		const lists = Array.from(host.querySelectorAll(tagName) || []);
		const groups = [];
		for (const lst of lists) {
			const rawLis = Array.from(lst.querySelectorAll('li') || []).filter(
				li => !li.closest || li.closest('ul, ol') === lst
			);
			const items = rawLis
				.map(li => ({
					text: compactStr(li.innerText || ''),
					nested: Boolean(li.querySelector && li.querySelector('ul, ol')),
				}))
				.filter(it => Boolean(it.text));
			if (items.length > 0) groups.push(items);
		}
		return groups;
	};

	const listGroupsMatch = (expectedLists, liveGroups) => {
		let cursor = 0;
		for (const expList of expectedLists) {
			const cleanList = (expList || []).filter(it => Boolean(compactStr(it)));
			if (!cleanList.length) continue;
			let found = -1;
			for (let i = cursor; i < liveGroups.length; i++) {
				if (orderedItemsMatch(cleanList, liveGroups[i])) {
					found = i;
					break;
				}
			}
			if (found < 0) return false;
			cursor = found + 1;
		}
		return true;
	};

	const ulLiveLists = extractLiveListGroups('ul');
	const olLiveLists = extractLiveListGroups('ol');
	const ulLiveFlat = Array.from(host.querySelectorAll('ul li') || [])
		.map(li => ({
			text: compactStr(li.innerText || ''),
			nested: Boolean(li.querySelector && li.querySelector('ul, ol')),
		}))
		.filter(it => Boolean(it.text));
	const olLiveFlat = Array.from(host.querySelectorAll('ol li') || [])
		.map(li => ({
			text: compactStr(li.innerText || ''),
			nested: Boolean(li.querySelector && li.querySelector('ul, ol')),
		}))
		.filter(it => Boolean(it.text));

	if ((exp.ulLists || []).length > 0) {
		if (!listGroupsMatch(exp.ulLists, ulLiveLists)) {
			stripped.push('unordered list (<ul>) was flattened, incomplete, or out of order — use toolbar bullet-list control');
		}
	} else if ((exp.ulItems || []).length > 0 && !orderedItemsMatch(exp.ulItems, ulLiveFlat)) {
		stripped.push('unordered list (<ul>) was flattened, incomplete, or out of order — use toolbar bullet-list control');
	}

	if ((exp.olLists || []).length > 0) {
		if (!listGroupsMatch(exp.olLists, olLiveLists)) {
			stripped.push('ordered list (<ol>) was flattened, incomplete, or out of order — use toolbar numbered-list control');
		}
	} else if ((exp.olItems || []).length > 0 && !orderedItemsMatch(exp.olItems, olLiveFlat)) {
		stripped.push('ordered list (<ol>) was flattened, incomplete, or out of order — use toolbar numbered-list control');
	}

	const extractLiveTables = () => {
		const tblEls = Array.from(host.querySelectorAll('table') || []);
		const grids = [];
		for (const tbl of tblEls) {
			const trs = Array.from(tbl.querySelectorAll('tr') || []).filter(tr => !tr.closest || tr.closest('table') === tbl);
			const rows = [];
			for (const tr of trs) {
				const cells = Array.from(tr.querySelectorAll('td, th') || []).filter(c => !c.closest || c.closest('tr') === tr);
				const cellTexts = cells.map(c => compactStr(c.innerText || ''));
				if (cellTexts.length > 0 && cellTexts.some(Boolean)) {
					rows.push(cellTexts);
				}
			}
			if (rows.length > 0) grids.push(rows);
		}
		return grids;
	};

	const tableRowMatches = (expRow, liveRow) => {
		const expCells = (expRow || []).map(compactStr);
		if (liveRow.length !== expCells.length) return false;
		for (let c = 0; c < expCells.length; c++) {
			if (liveRow[c] !== expCells[c]) return false;
		}
		return true;
	};

	const tableGridMatches = (expRows, liveRows) => {
		let rowCursor = 0;
		for (const expRow of expRows) {
			if (!(expRow || []).some(c => Boolean(compactStr(c)))) continue;
			let found = -1;
			for (let r = rowCursor; r < liveRows.length; r++) {
				if (tableRowMatches(expRow, liveRows[r])) {
					found = r;
					break;
				}
			}
			if (found < 0) return false;
			rowCursor = found + 1;
		}
		return true;
	};

	const liveTables = extractLiveTables();
	const tdLiveFlat = Array.from(host.querySelectorAll('table td, table th') || [])
		.map(td => compactStr(td.innerText || ''))
		.filter(Boolean);

	if ((exp.tables || []).length > 0) {
		let tblCursor = 0;
		let allTablesOk = true;
		for (const expTbl of exp.tables) {
			if (!(expTbl || []).length) continue;
			let found = -1;
			for (let t = tblCursor; t < liveTables.length; t++) {
				if (tableGridMatches(expTbl, liveTables[t])) {
					found = t;
					break;
				}
			}
			if (found < 0) {
				allTablesOk = false;
				break;
			}
			tblCursor = found + 1;
		}
		if (!allTablesOk) {
			stripped.push('table (<table>) was stripped, incomplete, or had wrong row/column cell layout — use toolbar insert-table control');
		}
	} else if ((exp.tableRows || []).length > 0) {
		if (!liveTables.some(lt => tableGridMatches(exp.tableRows, lt))) {
			stripped.push('table (<table>) was stripped, incomplete, or had wrong row/column cell layout — use toolbar insert-table control');
		}
	} else if ((exp.tableCells || []).length > 0 && !orderedItemsMatch(exp.tableCells, tdLiveFlat)) {
		stripped.push('table (<table>) was stripped, incomplete, or out of order — use toolbar insert-table control');
	}

	probe.remove();
	const health = frameworkHealth(host, engine);
	const placeholderVisible = checkPlaceholderVisible(host);
	if (placeholderVisible) {
		stripped.push('placeholder overlay is still visible over the editor');
	}
	if (!health.ok) {
		stripped.push(`framework health warning: ${health.detail}`);
	}

	return JSON.stringify({
		ok: true,
		engine,
		textVerified,
		styleVerified: textVerified && stripped.length === 0,
		strippedOrRemapped: stripped.slice(0, 8),
		health,
		placeholderVisible,
		textLength: fullLiveText.trim().length,
	});
}"""
)

_COUNT_TARGET_MATCHES_JS = (
	'function(targetText) {'
	+ _JS_SHARED_HELPERS
	+ r"""
	const host = resolveHost(this);
	if (!host) return -1;
	const needle = normalizeSearchStr(targetText).trim();
	if (!needle) return 0;
	const idx = buildRangeIndex(host);
	let matches = findAllMatches(idx.text, needle);
	if (!matches.length && needle.includes(' ')) {
		matches = findAllMatches(idx.text.replace(/\n/g, ' '), needle.replace(/\n/g, ' '));
	}
	return matches.length;
}"""
)


async def _call_on_node(
	browser: BrowserSession,
	node: EnhancedDOMTreeNode,
	function_decl: str,
	arguments: list[Any] | None = None,
	*,
	await_promise: bool = True,
) -> Any:
	cdp = await browser.cdp_client_for_node(node)
	send, session_id = cdp.cdp_client.send, cdp.session_id
	resolved = await send.DOM.resolveNode(params={'backendNodeId': node.backend_node_id}, session_id=session_id)
	object_id = resolved.get('object', {}).get('objectId')
	if not object_id:
		raise RuntimeError('Could not resolve editor DOM node.')
	try:
		result = await send.Runtime.callFunctionOn(
			params={
				'objectId': object_id,
				'functionDeclaration': function_decl,
				'arguments': [{'value': a} for a in (arguments or [])],
				'awaitPromise': await_promise,
				'returnByValue': True,
			},
			session_id=session_id,
		)
		if 'exceptionDetails' in result:
			desc = result['exceptionDetails'].get('exception', {}).get('description') or result['exceptionDetails'].get('text')
			raise RuntimeError(f'Editor script failed: {desc}')
		return result.get('result', {}).get('value')
	finally:
		try:
			await send.Runtime.releaseObject(params={'objectId': object_id}, session_id=session_id)
		except Exception:
			pass


async def _dispatch_iframe_blur_click(
	browser: BrowserSession,
	node: EnhancedDOMTreeNode,
	*,
	iframe_node: EnhancedDOMTreeNode | None = None,
) -> None:
	"""Click the iframe's top-viewport bounds once so previously focused top-frame inputs (e.g. recipient chips) blur & commit."""
	frame_node = iframe_node or _enclosing_iframe(node)
	if frame_node is None or frame_node.absolute_position is None:
		return
	rect = frame_node.absolute_position
	if rect.width <= 4 or rect.height <= 4:
		return
	try:
		target_id = browser.agent_focus_target_id
		if not target_id:
			return
		if not frame_node.target_id or frame_node.target_id != target_id:
			logger.debug(
				'Iframe blur-commit click skipped: iframe target %s != active tab %s',
				frame_node.target_id,
				target_id,
			)
			return
		cdp = await browser.get_or_create_cdp_session(target_id, focus=False)
		x = rect.x + min(rect.width / 2, 40.0)
		y = rect.y + min(rect.height / 2, 24.0)
		await cdp.cdp_client.send.Input.dispatchMouseEvent(
			params={'type': 'mouseMoved', 'x': x, 'y': y},
			session_id=cdp.session_id,
		)
		await cdp.cdp_client.send.Input.dispatchMouseEvent(
			params={'type': 'mousePressed', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1},
			session_id=cdp.session_id,
		)
		await cdp.cdp_client.send.Input.dispatchMouseEvent(
			params={'type': 'mouseReleased', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1},
			session_id=cdp.session_id,
		)
		await asyncio.sleep(0.04)
	except Exception as exc:
		logger.debug('Iframe blur-commit click skipped: %s', exc)


async def _resolve_rich_text_editor_async(
	browser: BrowserSession,
	summary: BrowserStateSummary | None,
	obs: Observation | None,
	*,
	field_hint: str | None = None,
	preferred_node: EnhancedDOMTreeNode | None = None,
) -> tuple[ResolvedEditor | None, str | None]:
	watchdog = getattr(browser, '_dom_watchdog', None)
	dom_tree = getattr(watchdog, 'enhanced_dom_tree', None)
	active_target_id = browser.agent_focus_target_id
	editor, resolve_err = resolve_rich_text_editor(
		summary,
		obs,
		field_hint=field_hint,
		preferred_node=preferred_node,
		dom_tree=dom_tree,
		active_target_id=active_target_id,
	)
	if editor is not None or dom_tree is None:
		return editor, resolve_err

	# Fallback CDP probe for visible iframes whose empty designMode="on" body was not flagged editable in AXTree.
	probed: list[ResolvedEditor] = []
	for body_node, frame, confirmed in _iframe_body_candidates(dom_tree):
		if confirmed:
			continue
		if active_target_id and frame.target_id and frame.target_id != active_target_id:
			continue
		try:
			is_editable = await _call_on_node(
				browser,
				body_node,
				"function() { const d = this.ownerDocument; return Boolean((d && d.designMode === 'on') || this.isContentEditable); }",
				[],
				await_promise=False,
			)
		except Exception:
			is_editable = False
		if is_editable:
			rect = _effective_rect(body_node, frame)
			area = float(rect.width * rect.height) if (rect is not None and rect.width > 0 and rect.height > 0) else 0.0
			probed.append(
				ResolvedEditor(
					node=body_node,
					label=_node_editor_label(body_node, iframe_node=frame),
					focused=_node_is_focused(body_node) or _node_is_focused(frame),
					area=area,
					is_iframe=True,
					iframe_node=frame,
				)
			)
	if not probed:
		return None, resolve_err
	return resolve_rich_text_editor(
		summary,
		obs,
		field_hint=field_hint,
		preferred_node=preferred_node,
		dom_tree=dom_tree,
		extra_editors=probed,
		active_target_id=active_target_id,
	)


async def _cdp_focus_node(browser: BrowserSession, node: EnhancedDOMTreeNode) -> None:
	cdp = await browser.cdp_client_for_node(node)
	try:
		await cdp.cdp_client.send.DOM.focus(params={'backendNodeId': node.backend_node_id}, session_id=cdp.session_id)
	except Exception as exc:
		logger.debug('DOM.focus skipped on node %s: %s', node.backend_node_id, exc)


async def _cdp_press_backspace(browser: BrowserSession, node: EnhancedDOMTreeNode) -> None:
	cdp = await browser.cdp_client_for_node(node)
	send, session_id = cdp.cdp_client.send, cdp.session_id
	await send.Input.dispatchKeyEvent(
		params={
			'type': 'rawKeyDown',
			'key': 'Backspace',
			'code': 'Backspace',
			'windowsVirtualKeyCode': 8,
			'nativeVirtualKeyCode': 8,
		},
		session_id=session_id,
	)
	await send.Input.dispatchKeyEvent(
		params={'type': 'keyUp', 'key': 'Backspace', 'code': 'Backspace', 'windowsVirtualKeyCode': 8, 'nativeVirtualKeyCode': 8},
		session_id=session_id,
	)
	await asyncio.sleep(0.03)


async def _cdp_insert_text(browser: BrowserSession, node: EnhancedDOMTreeNode, text: str) -> None:
	cdp = await browser.cdp_client_for_node(node)
	send, session_id = cdp.cdp_client.send, cdp.session_id
	lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
	for idx, segment in enumerate(lines):
		if idx > 0:
			# Use a single linked keyDown(Enter, text='\r') + keyUp(Enter) without a separate 'char' event
			# so frameworks (ProseMirror/Draft/Slate) that preventDefault() on keydown do not split paragraphs twice.
			await send.Input.dispatchKeyEvent(
				params={
					'type': 'keyDown',
					'key': 'Enter',
					'code': 'Enter',
					'windowsVirtualKeyCode': 13,
					'nativeVirtualKeyCode': 13,
					'text': '\r',
					'unmodifiedText': '\r',
				},
				session_id=session_id,
			)
			await send.Input.dispatchKeyEvent(
				params={
					'type': 'keyUp',
					'key': 'Enter',
					'code': 'Enter',
					'windowsVirtualKeyCode': 13,
					'nativeVirtualKeyCode': 13,
				},
				session_id=session_id,
			)
		if segment:
			await send.Input.insertText(params={'text': segment}, session_id=session_id)
	await asyncio.sleep(0.03)


@dataclass
class RichTextEditResult:
	ok: bool
	editor_label: str = ''
	node: EnhancedDOMTreeNode | None = None
	engine: str = ''
	write_path: str = ''
	text_verified: bool = False
	style_verified: bool = False
	stripped_or_remapped: list[str] = field(default_factory=list)
	rich_text_format: str | None = None
	error: str | None = None
	summary_text: str = ''


async def execute_rich_text_edit(
	browser: BrowserSession,
	summary: BrowserStateSummary | None,
	obs: Observation | None,
	*,
	mode: RichTextMode,
	html_content: str | None = None,
	target_text: str | None = None,
	occurrence: int | None = None,
	field_hint: str | None = None,
	preferred_node: EnhancedDOMTreeNode | None = None,
) -> RichTextEditResult:
	"""Execute an atomic rich-text write or local edit with immediate 50ms semantic verification."""
	editor, resolve_err = await _resolve_rich_text_editor_async(
		browser, summary, obs, field_hint=field_hint, preferred_node=preferred_node
	)
	if resolve_err or editor is None:
		return RichTextEditResult(ok=False, error=resolve_err or 'Rich-text editor not found.')

	node = editor.node
	if occurrence is not None and (occurrence == 0 or occurrence < -1):
		return RichTextEditResult(
			ok=False,
			editor_label=editor.label,
			node=node,
			error=f'occurrence={occurrence} is invalid; pass >= 1 or -1 for last.',
		)
	if html_content is not None and len(html_content) > MAX_RICH_HTML_CHARS:
		return RichTextEditResult(
			ok=False,
			editor_label=editor.label,
			node=node,
			error=f'html content exceeds maximum length ({MAX_RICH_HTML_CHARS} chars).',
		)
	if mode in {'replace', 'append', 'replace_text', 'insert_before', 'insert_after'}:
		if html_content is None or html_content == '':
			return RichTextEditResult(
				ok=False, editor_label=editor.label, node=node, error=f'mode="{mode}" requires non-empty html content.'
			)
	if mode in {'replace_text', 'delete_text', 'insert_before', 'insert_after'}:
		if not (target_text or '').strip():
			return RichTextEditResult(
				ok=False, editor_label=editor.label, node=node, error=f'mode="{mode}" requires non-empty target_text.'
			)

	if editor.is_iframe:
		await _dispatch_iframe_blur_click(browser, node, iframe_node=editor.iframe_node)

	sanitized = sanitize_rich_html(html_content or '') if html_content is not None else None
	if sanitized is not None and not sanitized.html and not sanitized.plain_text:
		return RichTextEditResult(
			ok=False,
			editor_label=editor.label,
			node=node,
			error='HTML content was empty after security sanitization (unsafe tags/attributes stripped).',
		)

	engine = ''
	write_path = ''
	before_norm_text: str | None = None
	before_prefix: str | None = None
	before_suffix: str | None = None
	before_match_count = 0
	chosen_occurrence = 1
	html_changed = False

	try:
		if mode in {'replace', 'append'}:
			assert sanitized is not None
			await _cdp_focus_node(browser, node)
			raw_res = await _call_on_node(
				browser,
				node,
				_WRITE_HTML_JS,
				[mode, sanitized.html, sanitized.plain_text, sanitized.is_plain_text, sanitized.starts_with_block],
			)
			data = json.loads(raw_res) if isinstance(raw_res, str) else {}
			engine = str(data.get('engine') or '')
			write_path = str(data.get('writePath') or '')
			before_norm_text = data.get('beforeNormText') if isinstance(data.get('beforeNormText'), str) else None
			html_changed = bool(data.get('htmlChanged'))
			if not data.get('ok'):
				return RichTextEditResult(
					ok=False,
					editor_label=editor.label,
					node=node,
					engine=engine,
					write_path=write_path,
					error=str(data.get('error') or 'Rich-text write failed.'),
				)
		else:
			# Local atomic edit: replace_text | delete_text | insert_before | insert_after
			await _cdp_focus_node(browser, node)
			prep_raw = await _call_on_node(browser, node, _PREP_LOCAL_RANGE_JS, [mode, target_text, occurrence])
			prep = json.loads(prep_raw) if isinstance(prep_raw, str) else {}
			if not prep.get('ok'):
				return RichTextEditResult(
					ok=False,
					editor_label=editor.label,
					node=node,
					error=str(prep.get('error') or 'Could not locate target_text in rich-text editor.'),
				)
			engine = str(prep.get('engine') or '')
			is_fw = bool(prep.get('isFramework'))
			touches_styled = bool(prep.get('touchesStyledInline'))
			root_style = prep.get('rootStyle') or {}
			before_norm_text = prep.get('beforeNormText') if isinstance(prep.get('beforeNormText'), str) else None
			before_prefix = prep.get('beforePrefix') if isinstance(prep.get('beforePrefix'), str) else None
			before_suffix = prep.get('beforeSuffix') if isinstance(prep.get('beforeSuffix'), str) else None
			before_match_count = int(prep.get('matchCount') or 0)
			chosen_occurrence = int(prep.get('chosenOccurrence') or 1)
			if prep.get('hasFocus') is False:
				return RichTextEditResult(
					ok=False,
					editor_label=editor.label,
					node=node,
					engine=engine,
					error='Rich-text editor did not retain focus before local edit.',
				)
			if prep.get('selectionValid') is False:
				return RichTextEditResult(
					ok=False,
					editor_label=editor.label,
					node=node,
					engine=engine,
					error='Rich-text editor selection shifted or was lost before local edit.',
				)

			if mode == 'delete_text':
				await _cdp_press_backspace(browser, node)
				if prep.get('spansFullLi'):
					empty_li = await _call_on_node(browser, node, _CHECK_EMPTY_LI_JS, [], await_promise=False)
					if empty_li:
						await _cdp_press_backspace(browser, node)
				write_path = 'cdp_backspace'
			elif mode == 'replace_text':
				assert sanitized is not None
				if sanitized.is_plain_text:
					# Atomic selection replacement: Input.insertText / Enter replaces the active range without destructive pre-delete.
					await _cdp_insert_text(browser, node, sanitized.plain_text)
					write_path = 'cdp_replace_plain'
				else:
					apply_raw = await _call_on_node(
						browser, node, _APPLY_AT_SELECTION_HTML_JS, [sanitized.html, sanitized.plain_text, False, root_style]
					)
					apply_data = json.loads(apply_raw) if isinstance(apply_raw, str) else {}
					write_path = str(apply_data.get('writePath') or '')
					html_changed = bool(apply_data.get('htmlChanged'))
					if not apply_data.get('ok'):
						return RichTextEditResult(
							ok=False,
							editor_label=editor.label,
							node=node,
							engine=engine,
							write_path=write_path,
							error=f'Editor ({engine}) ignored formatted replacement. Use delegate_subgoal(select_text=...) with toolbar controls.',
						)
			else:
				# insert_before | insert_after
				assert sanitized is not None
				if sanitized.is_plain_text and not touches_styled:
					await _cdp_insert_text(browser, node, sanitized.plain_text)
					write_path = 'cdp_insert_plain'
				elif sanitized.is_plain_text and touches_styled:
					# Breakout from adjacent styled inline <span>/<b> so Blink Position::upstream/downstream does not trap plain text.
					apply_raw = await _call_on_node(
						browser, node, _APPLY_AT_SELECTION_HTML_JS, [sanitized.html, sanitized.plain_text, True, root_style]
					)
					apply_data = json.loads(apply_raw) if isinstance(apply_raw, str) else {}
					html_changed = bool(apply_data.get('htmlChanged'))
					if apply_data.get('ok'):
						write_path = f'{apply_data.get("writePath")}_style_breakout'
					elif is_fw:
						await _cdp_insert_text(browser, node, sanitized.plain_text)
						write_path = 'cdp_insert_plain_fallback'
					else:
						return RichTextEditResult(
							ok=False,
							editor_label=editor.label,
							node=node,
							engine=engine,
							error='Failed to insert plain text outside styled span.',
						)
				else:
					apply_raw = await _call_on_node(
						browser, node, _APPLY_AT_SELECTION_HTML_JS, [sanitized.html, sanitized.plain_text, False, root_style]
					)
					apply_data = json.loads(apply_raw) if isinstance(apply_raw, str) else {}
					write_path = str(apply_data.get('writePath') or '')
					html_changed = bool(apply_data.get('htmlChanged'))
					if not apply_data.get('ok'):
						return RichTextEditResult(
							ok=False,
							editor_label=editor.label,
							node=node,
							engine=engine,
							write_path=write_path,
							error=f'Editor ({engine}) ignored formatted insert. Use delegate_subgoal with plain text and toolbar controls.',
						)

		# 50ms semantic post-write verification
		stripped: list[str] = []
		text_verified = True
		style_verified = True
		if sanitized is not None and mode != 'delete_text':
			expectations = {
				'mode': mode,
				'beforeNormText': before_norm_text,
				'beforePrefix': before_prefix,
				'beforeSuffix': before_suffix,
				'beforeTargetCount': before_match_count,
				'chosenOccurrence': chosen_occurrence,
				'htmlChanged': html_changed,
				'plainText': sanitized.plain_text,
				'hasBlockMarkup': sanitized.has_block_markup,
				'startsWithBlock': sanitized.starts_with_block,
				'expectedBlocks': sanitized.block_lines,
				'targetText': target_text or '',
				'runs': [r.to_js_dict() for r in sanitized.runs],
				'ulItems': sanitized.ul_items,
				'olItems': sanitized.ol_items,
				'ulLists': sanitized.ul_lists,
				'olLists': sanitized.ol_lists,
				'tableCells': sanitized.table_cells,
				'tableRows': sanitized.table_rows,
				'tables': sanitized.tables,
			}
			ver_raw = await _call_on_node(
				browser,
				node,
				_VERIFY_RICH_TEXT_JS,
				[json.dumps(expectations, ensure_ascii=False)],
				await_promise=False,
			)
			ver = json.loads(ver_raw) if isinstance(ver_raw, str) else {}
			if not isinstance(ver, dict) or not ver.get('ok') or 'textVerified' not in ver:
				text_verified = False
				style_verified = False
				err_msg = (ver.get('error') if isinstance(ver, dict) else None) or 'Rich-text verification failed.'
				stripped = [str(err_msg)]
			else:
				text_verified = bool(ver['textVerified'])
				style_verified = bool(ver.get('styleVerified', False))
				stripped = list(ver.get('strippedOrRemapped') or [])
			if isinstance(ver, dict) and ver.get('engine'):
				engine = str(ver['engine'])
		elif mode == 'delete_text':
			# Verify target_text match count decreased AND exact chosen occurrence was removed (TOCTOU guard).
			after_count = await _call_on_node(
				browser,
				node,
				_COUNT_TARGET_MATCHES_JS,
				[target_text or ''],
				await_promise=False,
			)
			count_ok = (
				isinstance(after_count, int) and after_count >= 0 and before_match_count > 0 and after_count < before_match_count
			)
			del_expectations = {
				'mode': 'delete_text',
				'beforeNormText': before_norm_text,
				'beforePrefix': before_prefix,
				'beforeSuffix': before_suffix,
				'chosenOccurrence': chosen_occurrence,
				'targetText': target_text or '',
			}
			ver_raw = await _call_on_node(
				browser,
				node,
				_VERIFY_RICH_TEXT_JS,
				[json.dumps(del_expectations, ensure_ascii=False)],
				await_promise=False,
			)
			ver = json.loads(ver_raw) if isinstance(ver_raw, str) else {}
			splice_ok = isinstance(ver, dict) and bool(ver.get('ok')) and bool(ver.get('textVerified'))
			text_verified = count_ok and splice_ok
			style_verified = text_verified
			if not text_verified:
				if isinstance(ver, dict) and ver.get('strippedOrRemapped'):
					stripped.extend(list(ver['strippedOrRemapped']))
				if not count_ok:
					stripped.append(
						f'delete_text did not remove "{(target_text or "")[:60]}" '
						f'(match count stayed {after_count}/{before_match_count})'
					)

		rt_format = await jev_state.read_rich_text_format(browser, node)
		parts = [
			f'edit_rich_text({mode}) on "{editor.label}" [{engine}/{write_path}]: '
			f'text_verified={text_verified}, style_verified={style_verified}.'
		]
		if stripped:
			parts.append('Stripped/remapped: ' + '; '.join(stripped))
		if rt_format:
			parts.append(f'Editor format: {rt_format}')
		summary_text = ' '.join(parts)
		return RichTextEditResult(
			ok=text_verified,
			editor_label=editor.label,
			node=node,
			engine=engine,
			write_path=write_path,
			text_verified=text_verified,
			style_verified=style_verified,
			stripped_or_remapped=stripped,
			rich_text_format=rt_format,
			error=None if text_verified else '; '.join(stripped) or 'Written text was not observed in editor.',
			summary_text=summary_text,
		)
	except Exception as exc:
		logger.debug('edit_rich_text failed on "%s": %s', editor.label, exc, exc_info=True)
		return RichTextEditResult(
			ok=False,
			editor_label=editor.label,
			node=node,
			engine=engine,
			write_path=write_path,
			error=f'edit_rich_text error: {type(exc).__name__}: {str(exc)[:200]}',
		)


@dataclass
class RichTextSelectResult:
	ok: bool
	editor_label: str = ''
	node: EnhancedDOMTreeNode | None = None
	selected_text: str = ''
	engine: str = ''
	error: str | None = None


async def select_rich_text_substring(
	browser: BrowserSession,
	summary: BrowserStateSummary | None,
	obs: Observation | None,
	target_text: str,
	*,
	occurrence: int | None = None,
	field_hint: str | None = None,
	preferred_node: EnhancedDOMTreeNode | None = None,
) -> RichTextSelectResult:
	"""Select an exact substring inside a rich-text editor using Range-Prefix + paired synthetic mouse events."""
	if occurrence is not None and (occurrence == 0 or occurrence < -1):
		return RichTextSelectResult(ok=False, error=f'occurrence={occurrence} is invalid; pass >= 1 or -1 for last.')
	editor, resolve_err = await _resolve_rich_text_editor_async(
		browser, summary, obs, field_hint=field_hint, preferred_node=preferred_node
	)
	if resolve_err or editor is None:
		return RichTextSelectResult(ok=False, error=resolve_err or 'Rich-text editor not found.')

	node = editor.node
	if editor.is_iframe:
		await _dispatch_iframe_blur_click(browser, node, iframe_node=editor.iframe_node)
	try:
		await _cdp_focus_node(browser, node)
		raw = await _call_on_node(browser, node, _SELECT_TEXT_JS, [target_text, occurrence])
		data = json.loads(raw) if isinstance(raw, str) else {}
		if not data.get('ok'):
			return RichTextSelectResult(
				ok=False,
				editor_label=editor.label,
				node=node,
				engine=str(data.get('engine') or ''),
				error=str(data.get('error') or 'Failed to select requested text.'),
			)
		return RichTextSelectResult(
			ok=True,
			editor_label=editor.label,
			node=node,
			selected_text=str(data.get('selected') or target_text),
			engine=str(data.get('engine') or ''),
		)
	except Exception as exc:
		logger.debug('select_rich_text_substring failed: %s', exc, exc_info=True)
		return RichTextSelectResult(
			ok=False,
			editor_label=editor.label,
			node=node,
			error=f'select_text error: {type(exc).__name__}: {str(exc)[:200]}',
		)
