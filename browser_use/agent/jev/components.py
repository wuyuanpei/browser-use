"""Observation-local structural evidence and the two isolated model views."""

import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from browser_use.agent.jev import decision, skill_dom, state
from browser_use.agent.jev.views import Candidate, Observation, SubgoalRun
from browser_use.dom.serializer.serializer import ComponentRendering, DOMTreeSerializer
from browser_use.dom.views import DEFAULT_INCLUDE_ATTRIBUTES, EnhancedDOMTreeNode, SerializedDOMState, SimplifiedNode

_AUTO_ELEMENT_ID_RE = re.compile(r'^el-id-\d+(?:-\d+)*$')


@dataclass(frozen=True)
class InputViews:
	planner: bool = False
	jev: bool = False
	compact_rows: bool = False
	purify_planner_dom: bool = False

	@classmethod
	def configured(cls, isolated: bool) -> 'InputViews':
		if not isolated:
			return cls()
		mode = os.getenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'both')
		if mode not in ('off', 'planner', 'jev', 'both'):
			raise ValueError('Invalid BROWSER_USE_JEV_COMPONENT_VIEW')
		planner = mode in ('planner', 'both')
		rows = os.getenv('BROWSER_USE_JEV_PLANNER_ROWS', 'on')
		if rows not in ('off', 'on'):
			raise ValueError('Invalid BROWSER_USE_JEV_PLANNER_ROWS')
		purify = os.getenv('BROWSER_USE_JEV_PLANNER_DOM_PURIFY', 'on').strip().lower()
		if purify not in ('off', 'on'):
			raise ValueError('Invalid BROWSER_USE_JEV_PLANNER_DOM_PURIFY')
		return cls(
			planner=planner,
			jev=mode in ('jev', 'both'),
			compact_rows=planner and rows == 'on',
			purify_planner_dom=planner and purify == 'on',
		)


def _role(node: EnhancedDOMTreeNode) -> str:
	return node.attributes.get('role') or node.tag_name


def _columns(grid: EnhancedDOMTreeNode) -> list[str]:
	headers = []
	for node in state._same_tree_descendants(grid):
		if _role(node) in ('grid', 'treegrid', 'table'):
			return []
		if _role(node) == 'columnheader':
			if node.attributes.get('aria-colspan', '1') != '1' or node.attributes.get('aria-colindex'):
				return []
			headers.append(state._scope_text(node))
	return headers


def skill_indices(nodes: dict[int, EnhancedDOMTreeNode]) -> set[int]:
	"""Identify actual editor or table roots supported by the indexed skill tools."""
	result: set[int] = set()
	for index, node in nodes.items():
		tag, attrs = node.tag_name, node.attributes
		if not (
			tag in {'table', 'textarea'}
			or _role(node) in {'grid', 'table', 'treegrid'}
			or (tag == 'input' and attrs.get('type', 'text').lower() in {'text', 'search', 'tel', 'url'})
			or attrs.get('contenteditable', 'false').strip().lower() in {'', 'true', 'plaintext-only'}
			or (tag in {'html', 'body'} and state._states(node).get('editable'))
		):
			continue
		if not skill_dom._has_valid_backend_id(node) or skill_dom._is_sensitive_node(node):
			continue
		states = state._states(node)
		if node.is_visible and not (states.get('disabled') or states.get('readonly') or attrs.get('aria-disabled') == 'true'):
			result.add(index)
	return result


def _icon_context(node: EnhancedDOMTreeNode) -> dict[str, str]:
	attrs = node.attributes
	info = {}
	expanded = attrs.get('aria-expanded', '').lower()
	if expanded in {'true', 'false'}:
		info['expanded'] = expanded
	elif 'expanded' in (states := state._states(node)):
		info['expanded'] = str(states['expanded']).lower()
	child = node
	for parent in state._control_ancestors(node, limit=5):
		if (
			parent.tag_name in ('iframe', 'frame')
			or parent.shadow_root_type
			or parent.frame_id != node.frame_id
			or parent.target_id != node.target_id
		):
			break
		if label := parent.attributes.get('aria-label'):
			info.setdefault('icon_region', state._short(label, 48))
		siblings = parent.children
		if len(siblings) > 40:
			break
		for other in siblings:
			if state._heading(other) and (heading := state._scope_text(other)):
				info.setdefault('icon_region', heading[:48])
			if other.attributes.get('id') and other.attributes['id'] in attrs.get('aria-controls', '').split():
				if name := other.attributes.get('aria-label') or state._scope_text(other):
					info['icon_controls'] = state._short(name, 48)
		if 'icon_near' not in info:
			pos = next((n for n, s in enumerate(siblings) if s is child), 0)
			for sibling in (*reversed(siblings[max(0, pos - 3) : pos]), *siblings[pos + 1 : pos + 3]):
				if (
					_role(sibling) in ('li', 'row', 'listitem', 'section', 'article', 'tr', 'frame', 'iframe')
					or sibling.shadow_root_type
					or state._heading(sibling)
				):
					break
				if text := state._scope_text(sibling, skip_controls=True):
					info['icon_near'] = text[:48]
					break
		if _role(parent) in ('li', 'row', 'listitem', 'section', 'article', 'tr', 'region'):
			break
		child = parent
	return info


_CARD_ROOTS = {'section', 'article', 'listitem', 'li'}
_ROW_ROLES = {'listitem', 'li', 'row', 'option'}
_CARD_BOUNDARIES = _CARD_ROOTS | {'nav', 'aside', 'frame', 'iframe', 'list', 'ul', 'ol'}
_COLLECTION_ITEMS = _CARD_ROOTS | _ROW_ROLES
_COUNTER = re.compile(r'\d+(?:[,.]\d+)*\s*(?:[万亿千kKmM])?\+?')
_OPTION = re.compile(rf'[^\d\s][^，。！？\n]{{0,18}}?\s*[(（]?{_COUNTER.pattern}[)）]?')


@dataclass
class _Card:
	first: int
	links: dict[int, str]
	authors: set[int]
	titled: set[int]
	has_heading: bool
	confirmed: bool
	primary: str | None


def _link_shape(href: str) -> tuple[str, str] | None:
	try:
		url = urlsplit(href)
	except ValueError:
		return None
	if url.scheme not in ('', 'http', 'https') or url.username is not None:
		return None
	segment = url.path.lstrip('/').partition('/')[0]
	if not re.fullmatch(r'[a-zA-Z][\w-]*', segment):
		return None
	return url.netloc.lower(), segment


def _card_facts(card: EnhancedDOMTreeNode, indexed: dict[int, int]) -> _Card | None:
	"""Keep each boundary and its link roles within one item of a repeated group."""
	pending: list[tuple[EnhancedDOMTreeNode, int | None]] = [(child, None) for child in reversed(card.children)]
	links: dict[int, str] = {}
	authors: set[int] = set()
	titled: set[int] = set()
	first = None
	has_heading = has_counter = has_metadata = False
	while pending:
		child, owner = pending.pop()
		attrs = child.attributes
		if (
			_role(child) in _CARD_BOUNDARIES
			or child.shadow_root_type
			or child.frame_id != card.frame_id
			or child.target_id != card.target_id
			or 'hidden' in attrs
			or attrs.get('aria-hidden') == 'true'
			or (child.is_visible is False and child.absolute_position is not None)
		):
			continue
		if child.is_visible:
			if first is None:
				first = indexed.get(id(child))
			if state._heading(child):
				has_heading |= bool(state._scope_text(child))
			if child.tag_name == 'a' and attrs.get('href'):
				owner = id(child)
				links[owner] = attrs['href']
				if 'author' in attrs.get('rel', '').split() or attrs.get('itemprop') == 'author':
					authors.add(owner)
			if child.tag_name == '#text' and (text := child.node_value.strip()):
				if owner is not None:
					titled.add(owner)
				else:
					has_metadata = True
					has_counter |= bool(_COUNTER.fullmatch(text))
		pending.extend((descendant, owner) for descendant in reversed(child.children))
	if first is None or not (links or has_heading):
		return None
	confirmed = bool(authors or has_counter)
	if not confirmed and not has_metadata and len(set(links.values())) < 2:
		return None
	counts = Counter(href for node, href in links.items() if node not in authors)
	primary = [href for href, count in counts.items() if count > 1 or (authors and len(counts) == 1)]
	return _Card(first, links, authors, titled, has_heading, confirmed, primary[0] if len(primary) == 1 else None)


def _mark_cards(cards: list[_Card], indexed: dict[int, int], facts: dict[int, dict[str, str]]) -> None:
	if sum(card.confirmed for card in cards) < 2:
		return
	seeds = [card for card in cards if card.primary]
	shapes = {_link_shape(card.primary) for card in seeds if card.primary}
	shape = next(iter(shapes)) if len(shapes) == 1 and any(card.confirmed for card in seeds) else None
	if shape and any(
		_link_shape(href) == shape
		for card in seeds
		for node, href in card.links.items()
		if href != card.primary or node in card.authors
	):
		shape = None

	for card in cards:
		primary = card.primary if card.confirmed else None
		if shape and not primary:
			matches = {href for node, href in card.links.items() if node not in card.authors and _link_shape(href) == shape}
			primary = next(iter(matches)) if len(matches) == 1 else None
		if not card.confirmed and not primary:
			continue
		if not shape and not card.has_heading and not card.authors and len(card.links) == 1:
			(primary,) = card.links.values()
		start = facts.setdefault(card.first, {})
		start['card'] = 'start'
		if primary:
			details = {node for node, href in card.links.items() if href == primary and node not in card.authors}
			if not card.has_heading and details.isdisjoint(card.titled):
				start['card_title'] = 'missing'
			for node in details:
				if node in indexed:
					facts.setdefault(indexed[node], {})['link_role'] = 'detail'
		for node in card.authors:
			if node in indexed:
				facts.setdefault(indexed[node], {})['link_role'] = 'author'


def _row_state(node: EnhancedDOMTreeNode) -> str:
	attrs = node.attributes
	if attrs.get('aria-current', '').strip().lower() not in ('', 'false'):
		return 'current'
	selected = attrs.get('aria-selected', '').lower()
	if selected in ('true', 'false'):
		return 'selected' if selected == 'true' else 'unselected'
	if attrs.get('aria-current', '').lower() == 'false':
		return 'not_current'
	if 'selected' in attrs:
		return 'selected'
	if 'selected' in (states := state._states(node)):
		return 'selected' if states['selected'] else 'unselected'
	return ''


def _row_detail_matches(row: EnhancedDOMTreeNode, siblings: list[tuple[EnhancedDOMTreeNode, int]]) -> bool:
	"""A reading pane may repeat a stable object key from exactly one sibling row."""
	parent = row.parent
	if not parent or not parent.parent:
		return False
	for name, value in row.attributes.items():
		if not value or not re.fullmatch(r'(?:data-)?(?:[a-z]+-?)?id', name) or name == 'id':
			continue
		if any(other is not row and other.attributes.get(name) == value for other, _ in siblings):
			continue
		for pane in parent.parent.children:
			if pane is parent or not pane.is_visible or pane.frame_id != row.frame_id or pane.shadow_root_type:
				continue
			if _role(pane) in {'article', 'region', 'document', 'tabpanel'} and pane.attributes.get(name) == value:
				return True
	return False


def _mark_rows(rows: list[tuple[EnhancedDOMTreeNode, int]], facts: dict[int, dict[str, str]]) -> None:
	explicit = [_row_state(row) for row, _ in rows]
	if any(explicit):
		for (_, key), status in zip(rows, explicit, strict=True):
			if status:
				facts.setdefault(key, {})['row_state'] = status
		return
	classes = [set(row.attributes.get('class', '').split()) for row, _ in rows]
	common = set.intersection(*classes)
	if not common and all(classes):
		return
	marked = [
		i
		for i, tokens in enumerate(classes)
		if any(re.search(r'(?:^|[-_])(?:current|active|selected|focused)(?:$|[-_])', name, re.I) for name in tokens - common)
	]
	if len(marked) == 1:
		row, key = rows[marked[0]]
		info = facts.setdefault(key, {})
		info['row_state'] = 'suspected_current'
		if _row_detail_matches(row, rows):
			info['row_evidence'] = 'matching_detail'


def _collection_relations(nodes: dict[int, EnhancedDOMTreeNode], facts: dict[int, dict[str, str]]) -> None:
	indexed = {id(node): key for key, node in nodes.items() if node.is_visible}
	groups: dict[tuple[int, str], dict[int, tuple[EnhancedDOMTreeNode, int]]] = defaultdict(dict)
	options: dict[int, dict[int, str]] = defaultdict(dict)
	for key, node in nodes.items():
		if id(node) not in indexed:
			continue
		parent = node.parent
		if parent and node.tag_name in ('div', 'span') and len(node.children) <= 6 and len(parent.children) > 1:
			if _OPTION.fullmatch(label := state._scope_text(node)):
				options[id(parent)][key] = label
		for scope in (node, *state._control_ancestors(node)):
			if (
				scope.tag_name in {'iframe', 'frame', 'aside', 'nav'}
				or scope.shadow_root_type
				or scope.frame_id != node.frame_id
				or scope.target_id != node.target_id
			):
				break
			role = _role(scope)
			if scope.parent and role in _COLLECTION_ITEMS:
				groups[id(scope.parent), role].setdefault(id(scope), (scope, indexed.get(id(scope), key)))
				break
	for labels in options.values():
		if len(labels) >= 2:
			for key, label in labels.items():
				facts.setdefault(key, {})['clickable_option'] = label
	for (_, role), items in groups.items():
		if len(items) < 2:
			continue
		if role in _ROW_ROLES:
			_mark_rows(list(items.values()), facts)
		if role in _CARD_ROOTS:
			cards = [card for node, _ in items.values() if (card := _card_facts(node, indexed))]
			_mark_cards(cards, indexed, facts)


def relations(
	nodes: dict[int, EnhancedDOMTreeNode], *, controls: Iterable[Candidate] = (), collection: bool = False
) -> dict[int, dict[str, str]]:
	"""Resolve facts inside this document, never by joining labels across pages."""
	columns: dict[int, list[str]] = {}
	facts: dict[int, dict[str, str]] = {}
	resolved = {} if collection else {c.index: c for c in controls if c.index is not None and c.kind == 'element'}
	for key, node in nodes.items():
		control = resolved.get(key)
		role = control.role if control else node.attributes.get('role') or state._role(node)
		if control:
			for field in ('table_row', 'table_column', 'field_hint', 'icon_hint'):
				if field in control.context:
					facts.setdefault(key, {})[field] = control.context[field]
		else:
			# Derive field_hint and icon_hint deterministically on non-delegation turns too so
			# aligned DOM snapshots do not flip-flop attributes between System1 and Planner turns.
			attrs = node.attributes
			tag = node.tag_name
			kind = attrs.get('type', 'text').lower() if tag == 'input' else None
			content_editable = 'contenteditable' in attrs and attrs['contenteditable'].lower() != 'false'
			node_states = state._states(node)
			editable = (
				kind != 'password'
				and not (node_states.get('disabled') or node_states.get('readonly'))
				and (
					tag == 'textarea'
					or kind in state._TEXT_INPUTS
					or node_states.get('editable')
					or content_editable
					or (tag != 'select' and role in {'textbox', 'searchbox'})
				)
			)
			label, _ = state.describe_name(node)
			placeholder = state._short(attrs.get('placeholder'), 80) or None
			if (editable or tag == 'select') and (field_hint := state._field_hint(node, label, placeholder)):
				facts.setdefault(key, {})['field_hint'] = field_hint
			elif not label and not editable:
				descendants = list(state._same_tree_descendants(node) if collection else state._descendants(node))
				icon = state._has_icon_indicator(node, descendants)
				if collection and (icon or node.tag_name in ('svg', 'i') or any(c.tag_name == 'i' for c in descendants[:4])):
					if details := _icon_context(node):
						facts.setdefault(key, {}).update(details)
				if icon and (icon_hint := state._extract_semantic_icon_hint(node, descendants)):
					facts.setdefault(key, {})['icon_hint'] = icon_hint
		if role not in (
			'radio',
			'checkbox',
			'button',
			'textbox',
			'combobox',
			'searchbox',
			'link',
			'switch',
		) and node.tag_name not in ('textarea', 'input', 'a'):
			continue
		path = []
		for ancestor in state._control_ancestors(node):
			if ancestor.tag_name in ('frame', 'iframe') or ancestor.shadow_root_type:
				break
			path.append(ancestor)
		info = {}
		# The first Planner turn has a DOM but no Jev candidates yet.
		if control is None and any(a.tag_name in ('td', 'th') for a in path):
			context, _, _ = state._context(node)
			info.update({k: context[k] for k in ('table_row', 'table_column') if k in context})
		group = next((a for a in path if _role(a) in ('group', 'fieldset', 'form')), None)
		if group is not None:
			legend = next((a for a in group.children if a.tag_name == 'legend'), None)
			title = state._scope_text(legend) if legend else group.attributes.get('aria-label')
			if title:
				info['group'] = title[:70]
		if role in ('checkbox', 'radio'):
			row = next((a for a in path if _role(a) == 'row'), None)
			cell = next((a for a in path if _role(a) in ('cell', 'gridcell')), None)
			grid = next((a for a in path if _role(a) in ('grid', 'table', 'treegrid')), None)
			if row and cell and grid and cell.parent is row and not (control and 'table_column' in control.context):
				if id(grid) not in columns:
					columns[id(grid)] = _columns(grid)
				headers = columns[id(grid)]
				cells = [x for x in row.children if _role(x) in ('gridcell', 'cell', 'rowheader')]
				rows = [x for x in cells if _role(x) == 'rowheader']
				if (
					len(rows) == 1
					and len(cells) == len(headers)
					and all(x.attributes.get('aria-colspan', '1') == '1' and not x.attributes.get('aria-colindex') for x in cells)
				):
					pos = next(i for i, x in enumerate(cells) if x is cell)
					name = state._scope_text(rows[0])
					if name and headers[pos]:
						info.update(table_row=name, table_column=headers[pos])
		item = next((a for a in path if _role(a) in ('listitem', 'li', 'article')), None)
		if item is not None and 'table_row' not in info:
			if title := state._scope_text(item, exclude=node, skip_controls=True):
				info['item'] = title[:70]
		if info:
			facts.setdefault(key, {}).update(info)
	if collection:
		_collection_relations(nodes, facts)
	return facts


def _quote(value: Any) -> str:
	return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _covered_value(item: SimplifiedNode) -> tuple[str, Any] | None:
	node = item.original_node
	snapshot = node.snapshot_node
	attrs = node.attributes
	if not snapshot or not node.is_visible or not item.should_display or item.excluded_by_parent or item.is_interactive:
		return None
	if any(
		part.startswith(('cc-', 'one-time-code', 'current-password', 'new-password'))
		for part in attrs.get('autocomplete', '').lower().split()
	):
		return None
	if node.tag_name == 'select':
		selected = [
			opt
			for opt in state._same_tree_descendants(node)
			if opt.tag_name == 'option' and opt.snapshot_node and opt.snapshot_node.option_selected
		]
		if len(selected) == 1 and 'multiple' not in attrs:
			label = selected[0].attributes.get('label') or selected[0].get_all_children_text()
			if label:
				return 'selected', label
		return None
	kind = attrs.get('type', 'text').lower() if node.tag_name == 'input' else 'textarea'
	if kind in ('checkbox', 'radio'):
		if state._states(node).get('indeterminate'):
			return 'checked', 'mixed'
		return ('checked', snapshot.input_checked) if snapshot.input_checked is not None else None
	if node.tag_name == 'textarea' or kind in state._TEXT_INPUTS or kind in ('date', 'datetime-local', 'time', 'week', 'month'):
		# A missing live value must never be replaced by an HTML default or an assumed empty string.
		if snapshot.input_value is not None:
			return 'value', snapshot.input_value
	return None


def _near_label(branch: SimplifiedNode) -> str:
	"""Only use a short visible label, never the hidden text of an entire container."""
	while branch.original_node.tag_name in ('div', 'span', 'label', 'th') and len(branch.children) == 1:
		if (
			branch.ignored_by_paint_order
			or 'hidden' in branch.original_node.attributes
			or branch.original_node.attributes.get('aria-hidden') == 'true'
		):
			return ''
		branch = branch.children[0]
	if branch.original_node.tag_name == '#text' and not branch.ignored_by_paint_order:
		text = DOMTreeSerializer._visible_text(branch.original_node)
		if len(text) <= 60 and any(ch.isalnum() for ch in text):
			return text
	return ''


def covered_fields(dom: SerializedDOMState, secrets: dict[str, str] | None = None) -> dict[int, str]:
	"""Read the current paint-filtered tree only. Object ids never leave this observation."""
	result = {}
	pending: list[tuple[SimplifiedNode, tuple[SimplifiedNode, ...]]] = [(dom._root, ())] if dom._root else []
	while pending:
		item, siblings = pending.pop()
		node = item.original_node
		if 'hidden' in node.attributes or node.attributes.get('aria-hidden') == 'true':
			continue
		if item.ignored_by_paint_order and node.tag_name in ('input', 'textarea', 'select'):
			if (fact := _covered_value(item)) is None:
				continue
			name = (
				(node.ax_node.name if node.ax_node else None)
				or node.attributes.get('aria-label')
				or node.attributes.get('placeholder')
			)
			key, value = fact
			if not name or len(name) > 120 or (isinstance(value, str) and len(value) > 120):
				continue
			near = next((text for sib in reversed(siblings) if (text := _near_label(sib))), '')
			if secrets and any(s and any(s in t for t in (name, str(value), near)) for s in secrets.values()):
				continue
			context = f'near={_quote(near)} ' if near and near != name else ''
			line = f'{context}name={_quote(name)} {key}={_quote(value)} actionable=false'
			result[id(item)] = line.replace('<', r'\u003c').replace('>', r'\u003e')
			continue
		# A visible sibling label can distinguish identically named inputs in different rows.
		if node.tag_name in ('iframe', 'frame') or node.shadow_root_type:
			siblings = ()
		for i in reversed(range(len(item.children))):
			child = item.children[i]
			if child.original_node.tag_name != '#text':
				prev = (item.children[i - 1],) if i else ()
				pending.append((child, (siblings + prev)[-3:]))
	return result


def add_covered_state(shared: dict, questions: dict, model: str | None, image: bool, fields: dict[int, str], limit: int) -> None:
	"""Optional evidence never displaces actionable candidates from a size-limited request."""
	if fields:
		shared['page']['covered_fields'] = list(fields.values())
		if decision.request_size(shared, questions, model, with_image=image) > limit:
			del shared['page']['covered_fields']


_SCROLL_NOTE_SUFFIX_RE = re.compile(
	r'(?: (?:remaining_px=\d+|center_(?:below|above)_px=\d+|can_scroll=(?:true|false)|last=scroll_not_moved|owns_offscreen=\[[^\]]*\]))+$'
)


def fit_request(shared: dict, questions: dict, model: str | None, image: bool, limit: int) -> tuple[dict, dict, int]:
	"""Drop optional summaries before reducing the target set. A retry must not mutate the first recorded request."""
	size = decision.request_size(shared, questions, model, with_image=image)
	if size <= limit:
		return shared, questions, size
	page = shared['page']
	operation = questions['operation']
	options = operation['criteria']
	click = options.get('CLICK')
	scroll = page.get('scroll')
	has_optional_scroll = isinstance(scroll, dict) and ('viewports_above' in scroll or 'viewports_below' in scroll)
	if 'covered_fields' in page or 'observed_values' in page or 'scroll_targets' in page or has_optional_scroll:
		page = dict(page)
		page.pop('covered_fields', None)
		page.pop('observed_values', None)
		page.pop('scroll_targets', None)
		if has_optional_scroll:
			trimmed_scroll = dict(scroll)
			trimmed_scroll.pop('viewports_above', None)
			trimmed_scroll.pop('viewports_below', None)
			page['scroll'] = trimmed_scroll
		shared = {**shared, 'page': page}
	updated_questions: dict[str, Any] | None = None
	for q_name in ('scroll_down_target', 'scroll_up_target'):
		q_obj = questions.get(q_name)
		if not isinstance(q_obj, dict) or not isinstance(q_obj.get('criteria'), dict):
			continue
		crit = q_obj['criteria']
		trimmed_crit = None
		for k, v in crit.items():
			if isinstance(v, str):
				cleaned = _SCROLL_NOTE_SUFFIX_RE.sub('', v)
				if cleaned != v:
					if trimmed_crit is None:
						trimmed_crit = dict(crit)
					trimmed_crit[k] = cleaned
		if trimmed_crit is not None:
			if updated_questions is None:
				updated_questions = dict(questions)
			updated_questions[q_name] = {**q_obj, 'criteria': trimmed_crit}
	if updated_questions is not None:
		questions = updated_questions
	if isinstance(click, dict) and 'item_states' in click:
		click = dict(click)
		del click['item_states']
		options = {**options, 'CLICK': click}
		questions = {**questions, 'operation': {**operation, 'criteria': options}}
	return shared, questions, decision.request_size(shared, questions, model, with_image=image)


# Match only complete cell renderings after visibility, attribute filtering and hints.
# Extra evidence (disabled, new nodes, nested controls, etc.) keeps the ordinary tree.
_GRID_CELL = re.compile(
	r'(?P<indent>\t*)<td(?P<role> role=gridcell)? selected=(?P<state>true|false)>\n'
	r'(?P=indent)\t<div(?: table_row="(?P<div_row>[^"\\\n]+)")? table_column="(?P<column>[^"\\\n]+)">\n'
	r'(?P=indent)\t\t<span(?: table_row="(?P<span_row>[^"\\\n]+)")? table_column="(?P=column)">'
	r'(?:\n(?P=indent)\t\t\t(?P<value>[^\t\n<>]+))?'
)
_CHOICE_CELL = re.compile(
	r'(?P<indent>\t*)<td>\n'
	r'(?P=indent)\t<span table_row="(?P<row>[^"\\\n]+)" table_column="(?P<column>[^"\\\n]+)">\n'
	r'(?P=indent)\t\t<input type=(?P<kind>radio|checkbox) name=(?P<name>[^\s<>"]+) '
	r'(?:checked=(?P<first>true|false) value=(?P<value1>[^\s<>"]+)|value=(?P<value2>[^\s<>"]+) checked=(?P<last>true|false)) '
	r'table_row="(?P=row)" table_column="(?P=column)">'
)


def _compact_row(row: SimplifiedNode, blocks: list[str]) -> str | None:
	"""Only share the row structure; every column retains its value and explicit state."""
	if len(blocks) < 3 or len(blocks) != len(row.children):
		return None
	grid = _GRID_CELL.fullmatch(blocks[0])
	offset = 0 if grid else 1
	if len(blocks) - offset < 3:
		return None
	pattern = _GRID_CELL if grid else _CHOICE_CELL
	columns: dict[str, tuple[str, bool]] = {}
	header = ''
	grid_row_label: str | None = None
	for pos, (node, block) in enumerate(zip(row.children[offset:], blocks[offset:], strict=True)):
		if node.original_node.tag_name != 'td' or not (cell := pattern.fullmatch(block)):
			return None
		attrs = node.original_node.attributes
		if any(attrs.get(k, '1') != '1' for k in ('rowspan', 'colspan', 'aria-rowspan', 'aria-colspan')):
			return None
		column = cell['column']
		if column in columns:
			return None
		if grid:
			div_row, span_row = cell['div_row'], cell['span_row']
			if div_row != span_row:
				return None
			if div_row is not None:
				if grid_row_label is None:
					grid_row_label = div_row
				elif grid_row_label != div_row:
					return None
			elif pos > 0 and grid_row_label is not None:
				return None
			current = f'{cell["indent"]}<grid-cells{cell["role"] or ""} fields=[column,text,selected]>'
			columns[column] = (cell['value'] or '', cell['state'] == 'true')
		else:
			current = (
				f'{cell["indent"]}<choices type={cell["kind"]} name={_quote(cell["name"])} '
				f'table_row={_quote(cell["row"])} fields=[column,value,checked]>'
			)
			columns[column] = (cell['value1'] or cell['value2'], (cell['first'] or cell['last']) == 'true')
		if header and current != header:
			return None
		header = current
	if grid and grid_row_label is not None:
		header = header.replace(
			' fields=[column,text,selected]>', f' table_row={_quote(grid_row_label)} fields=[column,text,selected]>', 1
		)
	data = _quote([[column, value, flag] for column, (value, flag) in columns.items()])
	return '\n'.join([*blocks[:offset], f'{header} {data}'])


def planner_dom(
	dom: SerializedDOMState, attrs: list[str] | None, image_src: bool, hints: ComponentRendering | dict[int, str]
) -> str:
	if not dom._root:
		return dom.llm_representation(include_attributes=attrs, include_image_src=image_src)
	attributes = DEFAULT_INCLUDE_ATTRIBUTES if attrs is None else attrs
	rendering = hints if isinstance(hints, ComponentRendering) else ComponentRendering(hints, {})
	if rendering.covered and 'value' not in attributes:
		rendering = ComponentRendering(
			rendering.hints,
			{},
			keep_indices=rendering.keep_indices,
			render_row=rendering.render_row,
			purify=rendering.purify,
			omit_new_marker=rendering.omit_new_marker,
		)
	return DOMTreeSerializer.serialize_tree(dom._root, attributes, include_image_src=image_src, component_hints=rendering)


def planner_hints(
	facts: dict[int, dict[str, str]],
	covered: dict[int, str] | None = None,
	*,
	compact_rows: bool = False,
	keep_indices: bool = False,
	purify: bool = False,
	omit_new_marker: bool = False,
) -> ComponentRendering:
	hints: dict[int, str] = {}
	for i, fields in facts.items():
		parts = [
			f'{name}={_quote(value)}'
			for name, value in fields.items()
			if not (purify and name == 'field_hint' and _AUTO_ELEMENT_ID_RE.fullmatch(value))
		]
		if parts:
			hints[i] = ' '.join(parts)
	return ComponentRendering(
		hints,
		covered or {},
		keep_indices=keep_indices,
		render_row=_compact_row if compact_rows and not keep_indices else None,
		purify=purify,
		omit_new_marker=omit_new_marker,
	)


def _detail(key: str, detail: dict, ctx: dict, section: str | None) -> str:
	role = detail['role']
	text = detail['element']
	prefix = f'[{key}] {role} '
	if text.startswith(prefix):
		suffix = text[len(prefix) :]
		if role in ('radio', 'checkbox'):
			suffix = suffix.removesuffix(' type=' + role)
		text = role if suffix == '""' else f'{role} {suffix}'
	parts = [text]
	if section and ctx.get('section') == section:
		ctx['section'] = '@'
	if 'table_row' in ctx and 'table_column' in ctx:
		parts.append(f'row={_quote(ctx.pop("table_row"))} col={_quote(ctx.pop("table_column"))}')
	if 'current_value' in detail:
		parts.append('value=' + _quote(detail['current_value']))
	for group in (detail.get('states', {}), ctx):
		parts.extend(f'{k}={_quote(v)}' for k, v in group.items())
	if 'rect' in detail:
		parts.append('xywh=' + ','.join(str(detail['rect'][axis]) for axis in 'xywh'))
	return ' '.join(parts)


def _operation_summary(op: str, label: str, questions: dict) -> str:
	# Identical labels can belong to different fields. Keep their keys across CLICK and TYPE_TEXT.
	prefix, sep, text = label.partition('] ')
	if not sep or not prefix.startswith('[') or op in ('TYPE_TEXT', 'SELECT'):
		return label
	key = prefix[1:]
	if key in questions.get('type_text_target', {}).get('criteria', {}):
		return label
	role = questions.get('click_target', {}).get('criteria', {}).get(key, {}).get('role')
	return label if role in ('textbox', 'combobox', 'searchbox', 'spinbutton') else text


def _align_scroll_containers(
	shared: dict,
	questions: dict,
	obs: Observation | None,
	run: SubgoalRun | None,
) -> None:
	"""Copy scroll state for the wire view and expose physical scroll remaining space when disambiguation helps."""
	page = shared.get('page')
	if not isinstance(page, dict):
		return
	raw_scroll = page.get('scroll')
	if isinstance(raw_scroll, dict):
		scroll = dict(raw_scroll)
		vh = obs.viewport_height if obs is not None and obs.viewport_height > 0 else 0
		if vh > 0:
			if isinstance(scroll.get('pixels_above'), (int, float)):
				scroll['viewports_above'] = round(scroll['pixels_above'] / vh, 2)
			if isinstance(scroll.get('pixels_below'), (int, float)):
				scroll['viewports_below'] = round(scroll['pixels_below'] / vh, 2)
		page['scroll'] = scroll
	if obs is None:
		return
	down_crit = questions.get('scroll_down_target', {}).get('criteria', {})
	up_crit = questions.get('scroll_up_target', {}).get('criteria', {})
	if not down_crit and not up_crit:
		return
	# Detect whether the immediately preceding executed action was a failed scroll on a specific (direction, target) of this page.
	failed_scroll: tuple[str, str] | None = None
	if run is not None and run.executed_actions:
		last = run.executed_actions[-1]
		same_page = not (last.url_after and obs.url and last.url_after != obs.url)
		if same_page and last.operation in ('SCROLL_DOWN', 'SCROLL_UP'):
			moved: bool | None = None
			if last.scroll_effect and last.scroll_effect.measurable and last.scroll_effect.url_changed is False:
				deltas = (
					(last.scroll_effect.root_delta_y, last.scroll_effect.center_delta_y)
					if last.scroll_effect.target_delta_y is None
					else (last.scroll_effect.target_delta_y,)
				)
				moved = any(d is not None and d != 0 for d in deltas)
			elif last.page_changed is False:
				moved = False
			if moved is False:
				failed_scroll = (last.operation, last.target_key or 'page')
	raw_page_scroll = page.get('scroll')
	page_scroll: dict[str, Any] = raw_page_scroll if isinstance(raw_page_scroll, dict) else {}
	px_below = int(page_scroll.get('pixels_below') or 0)
	px_above = int(page_scroll.get('pixels_above') or 0)
	center_below = int(page_scroll.get('center_pixels_below') or 0)
	center_above = int(page_scroll.get('center_pixels_above') or 0)
	owned_by_dir_key: dict[tuple[str, str], list[str]] = defaultdict(list)
	if obs.scroll_bindings:
		relevant_offscreen = decision.matching_offscreen_clicks(obs, run) if run is not None else list(obs.offscreen_clicks)
		matched_names = {c.key: c.name for c in relevant_offscreen if c.name}
		for binding in obs.scroll_bindings:
			raw_name = matched_names.get(binding.target_key)
			if not raw_name:
				continue
			clean_label = raw_name.replace('[', '').replace(']', '').replace('\n', ' ').strip()[:32]
			if not clean_label:
				continue
			bucket = owned_by_dir_key[(binding.direction, binding.scroll_key)]
			if clean_label not in bucket and len(bucket) < 3:
				bucket.append(clean_label)
	all_keys = list(dict.fromkeys([*down_crit.keys(), *up_crit.keys()]))
	multi_containers = len(all_keys) > 1
	center_mismatch = (px_below == 0 and center_below > 0) or (px_above == 0 and center_above > 0)
	if not (multi_containers or failed_scroll is not None or center_mismatch or owned_by_dir_key):
		return
	regions_by_key = {r.key: r for r in obs.scroll_regions}
	targets_summary: list[dict[str, Any]] = []
	for key in all_keys:
		info: dict[str, Any] = {'key': key}
		if key == 'page':
			info['remaining_down_px'] = px_below
			info['remaining_up_px'] = px_above
			if center_below:
				info['center_below_px'] = center_below
			if center_above:
				info['center_above_px'] = center_above
			info['can_scroll_down'] = px_below > 0 or center_below > 0
			info['can_scroll_up'] = px_above > 0 or center_above > 0
		elif (region := regions_by_key.get(key)) is not None:
			rem_down = max(0, int(region.scroll_height - region.client_height - region.scroll_top))
			rem_up = max(0, int(region.scroll_top))
			info['remaining_down_px'] = rem_down
			info['remaining_up_px'] = rem_up
			info['can_scroll_down'] = rem_down > 0
			info['can_scroll_up'] = rem_up > 0
		if failed_scroll is not None and failed_scroll[1] == key:
			info['last_not_moved'] = failed_scroll[0].lower()
		owned_combined = list(dict.fromkeys([*owned_by_dir_key.get(('down', key), ()), *owned_by_dir_key.get(('up', key), ())]))[
			:3
		]
		if owned_combined:
			info['owns_offscreen'] = owned_combined
		targets_summary.append(info)
	if targets_summary:
		page['scroll_targets'] = targets_summary
	by_key = {item['key']: item for item in targets_summary}
	for q_name, op_name, dir_name, rem_field, can_field, center_field in (
		('scroll_down_target', 'SCROLL_DOWN', 'down', 'remaining_down_px', 'can_scroll_down', 'center_below_px'),
		('scroll_up_target', 'SCROLL_UP', 'up', 'remaining_up_px', 'can_scroll_up', 'center_above_px'),
	):
		crit = questions.get(q_name, {}).get('criteria')
		if not isinstance(crit, dict):
			continue
		for key, rendered in list(crit.items()):
			item = by_key.get(key)
			if not item or not isinstance(rendered, str):
				continue
			notes: list[str] = []
			if rem_field in item:
				notes.append(f'remaining_px={item[rem_field]}')
			if center_field in item:
				notes.append(f'{center_field}={item[center_field]}')
			if can_field in item:
				notes.append(f'can_scroll={"true" if item[can_field] else "false"}')
			if failed_scroll == (op_name, key):
				notes.append('last=scroll_not_moved')
			if owned := owned_by_dir_key.get((dir_name, key)):
				notes.append('owns_offscreen=' + json.dumps(owned, ensure_ascii=False, separators=(',', ':')))
			if notes:
				crit[key] = rendered + ' ' + ' '.join(notes)


def _structured_field_name(key: str, field_crit: dict[str, Any], field_names: dict[str, str]) -> str:
	"""Return a field's authoritative name without mistaking placeholder=... or attributes for its label."""
	if key in field_names:
		return field_names[key]
	elem = str(field_crit.get('element', ''))
	role = str(field_crit.get('role', ''))
	prefix = f'[{key}] {role} '
	if elem.startswith(prefix) and elem[len(prefix) : len(prefix) + 1] == '"':
		try:
			decoded, _ = json.JSONDecoder().raw_decode(elem, len(prefix))
			if isinstance(decoded, str):
				return decoded.strip()
		except json.JSONDecodeError:
			pass
	return ''


def compact_questions(
	shared: dict,
	original: dict,
	facts: dict[int, dict[str, str]],
	*,
	obs: Observation | None = None,
	run: SubgoalRun | None = None,
) -> dict:
	"""Only change the wire view. Keep full structured criteria for review and action validation."""
	goal = shared['current_subgoal']
	questions = {}
	for name, q in original.items():
		text = q['instructions']
		for attr, title in (
			('objective', 'Current objective'),
			('completion', 'Completion'),
			('inputs', 'Inputs'),
			('review_note', 'Review note'),
		):
			if goal.get(attr):
				text = text.replace(f'{title}: {goal[attr]}\n', '', 1)
		questions[name] = {**q, 'instructions': 'Use state.current_subgoal.\n' + text, 'criteria': dict(q['criteria'])}
	operation = questions['operation']
	options = operation['criteria']
	for op, v in options.items():
		if isinstance(v, dict) and 'current_targets' in v:
			counts = Counter(_operation_summary(op, s, original) for s in v['current_targets'])
			options[op] = {**v, 'current_targets': [s if n == 1 else f'{s} ×{n}' for s, n in counts.items()]}
	operation['instructions'] += '\n×N = count in current_targets.'
	sections = Counter(
		v['context']['section']
		for name, q in original.items()
		if name.endswith('_target')
		for v in q['criteria'].values()
		if 'section' in v.get('context', {})
	)
	section = None
	if sections:
		top, count = sections.most_common(1)[0]
		if count >= 6:
			section = top
			shared['page']['section=@'] = top
	status = []
	items = []
	seen = set()
	fields = original.get('type_text_target', {}).get('criteria', {})
	field_names = (
		{c.key: '' if c.name_source == 'placeholder' else (c.name or '').strip() for c in obs.candidates.get('TYPE_TEXT', [])}
		if obs is not None
		else {}
	)
	for name, q in questions.items():
		if not name.endswith('_target'):
			continue
		for key, v in q['criteria'].items():
			ctx = dict(v.get('context', {}))
			# Native SELECT keys are <field index>:<option number>; only the field owns DOM relations.
			owner = key.partition(':')[0] if name == 'select_target' else key
			for k, value in facts.get(int(owner) if owner.isdecimal() else -1, {}).items():
				if k == 'item' and ('nearby_text' in ctx or 'table_row' in ctx):
					continue
				ctx.setdefault(k, value)
			q['criteria'][key] = _detail(key, v, ctx.copy(), section)
			if key in seen:
				continue
			seen.add(key)
			st = v.get('states', {})
			if v['role'] in ('radio', 'checkbox') and 'table_row' in ctx and 'table_column' in ctx:
				if st.get('checked'):
					status.append(_quote(ctx['table_row']) + '=' + _quote(ctx['table_column']))
			elif key in fields:
				if v.get('current_value'):
					field_label = (
						ctx.get('nearby_text')
						or ctx.get('table_row')
						or ctx.get('row')
						or _structured_field_name(key, fields[key], field_names)
					)
					if field_label:
						status.append(f'[{key}] {_quote(field_label)} value=' + _quote(v['current_value']))
			elif desc := ctx.get('item') or ctx.get('nearby_text'):
				if st.get('checked') or st.get('pressed'):
					status.append(_quote(desc) + ' ' + v['element'])
				if name == 'click_target' and ctx.get('item_position'):
					flags = ' '.join(f'{f}={_quote(st[f])}' for f in ('pressed', 'checked', 'selected') if f in st)
					if flags:
						items.append(_quote(desc) + ' ' + v['element'].split('] ', 1)[-1] + ' ' + flags)
	if items:
		options['CLICK']['item_states'] = items
	if status:
		shared['page']['observed_values'] = status
	_align_scroll_containers(shared, questions, obs, run)
	return questions
