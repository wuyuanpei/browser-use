"""Observation-local structural evidence and the two isolated model views."""

import json
import os
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from browser_use.agent.jev import decision, state
from browser_use.agent.jev.views import Candidate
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


def relations(nodes: dict[int, EnhancedDOMTreeNode], *, controls: Iterable[Candidate] = ()) -> dict[int, dict[str, str]]:
	"""Resolve facts inside this document, never by joining labels across pages."""
	columns: dict[int, list[str]] = {}
	facts: dict[int, dict[str, str]] = {}
	resolved = {c.index: c for c in controls if c.index is not None and c.kind == 'element'}
	for key, node in nodes.items():
		control = resolved.get(key)
		role = control.role if control else node.attributes.get('role') or state._role(node)
		if control:
			for field in ('table_row', 'table_column', 'field_hint', 'icon_hint'):
				if field in control.context:
					facts.setdefault(key, {})[field] = control.context[field]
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


def fit_request(shared: dict, questions: dict, model: str | None, image: bool, limit: int) -> tuple[dict, dict, int]:
	"""Drop optional summaries before reducing the target set. A retry must not mutate the first recorded request."""
	size = decision.request_size(shared, questions, model, with_image=image)
	if size <= limit:
		return shared, questions, size
	page = shared['page']
	operation = questions['operation']
	options = operation['criteria']
	click = options.get('CLICK')
	if 'covered_fields' in page or 'observed_values' in page:
		page = dict(page)
		page.pop('covered_fields', None)
		page.pop('observed_values', None)
		shared = {**shared, 'page': page}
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
			rendering.hints, {}, rendering.render_row, rendering.keep_indices, rendering.preserve_href, rendering.purify
		)
	return DOMTreeSerializer.serialize_tree(dom._root, attributes, include_image_src=image_src, component_hints=rendering)


def planner_hints(
	facts: dict[int, dict[str, str]],
	covered: dict[int, str] | None = None,
	*,
	compact_rows: bool = False,
	keep_indices: bool = False,
	preserve_href: bool = False,
	purify: bool = False,
) -> ComponentRendering:
	effective_purify = purify and not keep_indices
	hints: dict[int, str] = {}
	for i, fields in facts.items():
		parts = [
			f'{name}={_quote(value)}'
			for name, value in fields.items()
			if not (effective_purify and name == 'field_hint' and _AUTO_ELEMENT_ID_RE.fullmatch(value))
		]
		if parts:
			hints[i] = ' '.join(parts)
	return ComponentRendering(
		hints,
		covered or {},
		_compact_row if compact_rows and not keep_indices else None,
		keep_indices,
		preserve_href,
		effective_purify,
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


def compact_questions(shared: dict, original: dict, facts: dict[int, dict[str, str]]) -> dict:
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
					status.append(f'[{key}] value=' + _quote(v['current_value']))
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
	return questions
