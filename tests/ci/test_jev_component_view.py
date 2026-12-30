"""Component views must preserve executable keys and visible evidence."""

from copy import deepcopy

import pytest

from browser_use.agent.jev import components
from browser_use.agent.jev.views import Candidate
from browser_use.dom.views import NodeType, SerializedDOMState, SimplifiedNode
from tests.ci.jev_support import FakeJev, browser_eval
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_executor import close_driver, routed, start_stage
from tests.ci.test_jev_latency_phase1 import _make_node, _sample_dom_state


@pytest.mark.parametrize(
	('mode', 'backend', 'view', 'planner', 'jev'),
	[
		('isolated', 'jev', None, True, True),
		('isolated', 'jev', 'off', False, False),
		('isolated', 'jev', 'planner', True, False),
		('isolated', 'jev', 'jev', False, True),
		('isolated', 'jev', 'both', True, True),
		('collaborative', 'jev', 'both', False, False),
		('isolated', 'llm', 'both', False, False),
	],
)
async def test_agent_component_modes(monkeypatch, tmp_path, mode, backend, view, planner, jev):
	from browser_use import Agent
	from browser_use.agent.jev.views import JevSettings
	from tests.ci.conftest import create_mock_llm

	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_OPTIONS', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_CONTEXT', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_ROWS', raising=False)
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_DOM_PURIFY', raising=False)
	if view is None:
		monkeypatch.delenv('BROWSER_USE_JEV_COMPONENT_VIEW', raising=False)
	else:
		monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', view)
	settings = JevSettings(
		mode=mode,
		system1=backend,
		jev_api_key='local-test',
		system1_llm=create_mock_llm() if backend == 'llm' else None,
		trace_path=tmp_path / 'trace.jsonl',
	)
	agent = Agent(task='Check the form', llm=create_mock_llm(), jev=settings)
	assert agent._jev is not None
	try:
		assert agent._jev.input_views == components.InputViews(
			planner=planner, jev=jev, compact_rows=planner, purify_planner_dom=planner
		)
		assert agent._jev.planner_options.layout is planner
		assert ('an indented tree of page components' in str(agent._message_manager.system_prompt.content)) is planner
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await agent._jev.aclose()


def test_compact_planner_preserves_attributes_and_does_not_mutate_selector_map():
	dom = _sample_dom_state()
	raw = dom.llm_representation()
	text = components.planner_dom(dom, None, False, {2: 'group="Contact"'})
	assert 'placeholder=Enter email' in text and 'image_alt=Product Hero' in text
	assert 'image_src' not in text and 'group="Contact"' in text
	assert '[2]' not in text and '[1]' not in text
	assert raw == dom.llm_representation() and sorted(dom.selector_map) == [1, 2]


def test_repeated_items_keep_all_keys_false_state_and_rect():
	details = {}
	for k, checked in [('1', False), ('2', True)]:
		c = Candidate(
			key=k,
			index=int(k),
			kind='element',
			name='Save',
			role='button',
			states={'pressed': checked},
			context={'nearby_text': 'Book ' + k, 'item_position': k + ' of 2'},
			rect={'x': 0, 'y': 8, 'w': 9, 'h': 10},
		)
		details[k] = c.criterion(include_rect=True)
	state = {'page': {}, 'current_subgoal': {'objective': 'Save book 1', 'completion': 'Book 1 saved'}}
	instructions = 'Current objective: Save book 1\nCompletion: Book 1 saved\nPreserve other entries.'
	qs = {
		'operation': {
			'instructions': instructions,
			'criteria': {'CLICK': {'current_targets': [v['element'] for v in details.values()]}},
		},
		'click_target': {'instructions': instructions, 'criteria': details},
	}
	before = deepcopy(qs)
	wire = components.compact_questions(state, qs, {})
	assert qs == before and list(wire['click_target']['criteria']) == ['1', '2']
	assert 'xywh=0,8,9,10' in wire['click_target']['criteria']['1']
	items = wire['operation']['criteria']['CLICK']['item_states']
	assert 'Book 1' in items[0] and 'pressed=false' in items[0] and 'pressed=true' in items[1]
	assert 'Preserve other entries.' in wire['click_target']['instructions']


def test_operation_summaries_keep_distinct_form_fields_and_option_keys():
	fields = [
		Candidate(key=str(i), index=i, kind='element', name='Start', role=role)
		for i, role in enumerate(['textbox', 'textbox', 'combobox', 'combobox', 'searchbox', 'spinbutton'], 1)
	]
	buttons = [Candidate(key=str(i), index=i, kind='element', name='Save', role='button') for i in (7, 8)]
	options = [Candidate(key=f'{i}:0', index=i, kind='option', name='North', role='option') for i in (3, 4)]
	qs = {'operation': {'instructions': 'Choose', 'criteria': {}}}
	for op, items in [('CLICK', fields + buttons), ('TYPE_TEXT', fields[:2]), ('SELECT', options)]:
		qs['operation']['criteria'][op] = {'current_targets': [c.element() for c in items]}
		qs[op.lower() + '_target'] = {'instructions': 'Choose', 'criteria': {c.key: c.criterion() for c in items}}
	before = deepcopy(qs)
	wire = components.compact_questions({'page': {}, 'current_subgoal': {}}, qs, {})
	choices = wire['operation']['criteria']
	assert choices['CLICK']['current_targets'] == [c.element() for c in fields] + ['button "Save" ×2']
	assert choices['TYPE_TEXT']['current_targets'] == [c.element() for c in fields[:2]]
	assert choices['SELECT']['current_targets'] == [c.element() for c in options]
	assert qs == before


def _obscured(name, value, kind='text'):
	from tests.ci.test_dom_paint_order_serialization import _make_snapshot

	node = _make_node(node_id=7, tag_name='input', attributes={'type': kind, 'placeholder': name, 'value': 'stale'})
	assert node.absolute_position
	node.snapshot_node = _make_snapshot(1, node.absolute_position)
	node.snapshot_node.input_value = value
	return SimplifiedNode(original_node=node, children=[], ignored_by_paint_order=True)


def test_covered_state_is_not_an_action_or_a_previous_value():
	first = _obscured('Start', '2026-01-01')
	second = _obscured('Start', '')
	box = _obscured('Terms', None, 'checkbox')
	assert box.original_node.snapshot_node is not None
	assert first.original_node.snapshot_node is not None
	box.original_node.snapshot_node.input_checked = False
	root = SimplifiedNode(original_node=_make_node(node_id=5, tag_name='form'), children=[first, second, box])
	dom = SerializedDOMState(_root=root, selector_map={})
	evidence = components.covered_fields(dom)
	assert len(evidence) == 3
	text = components.planner_dom(dom, None, False, components.planner_hints({}, evidence))
	assert 'name="Start" value="2026-01-01" actionable=false' in text
	assert 'name="Start" value="" actionable=false' in text
	assert 'name="Terms" checked=false actionable=false' in text
	assert 'stale' not in text and dom.selector_map == {}
	assert 'covered-field' not in dom.llm_representation()
	first.original_node.snapshot_node.input_value = None
	assert len(components.covered_fields(dom)) == 2
	first.original_node.snapshot_node.input_value = 'new'
	first.ignored_by_paint_order = False
	assert len(components.covered_fields(dom)) == 2


@pytest.mark.parametrize('kind', ['password', 'hidden', 'file', 'submit'])
def test_no_sensitive_or_non_field_state(kind):
	field = _obscured('Example', 'never expose', kind)
	dom = SerializedDOMState(_root=field, selector_map={})
	assert components.covered_fields(dom) == {}
	field.original_node.attributes.update(type='text', autocomplete='section-checkout cc-number')
	assert components.covered_fields(dom) == {}
	field.original_node.attributes.pop('autocomplete')
	assert not components.covered_fields(dom, {'api': 'never expose'})
	field.original_node.is_visible = False
	assert not components.covered_fields(dom)


def test_jev_covered_values_never_add_targets_or_exceed_budget():
	questions = {'operation': {'instructions': 'Choose', 'criteria': {'WAIT': 'Wait'}}}
	before = deepcopy(questions)
	state = {'page': {}}
	evidence = components.covered_fields(SerializedDOMState(_root=_obscured('Account', '12'), selector_map={}))
	components.add_covered_state(state, questions, 'jev-latest', False, evidence, 2)
	assert state == {'page': {}}
	components.add_covered_state(state, questions, 'jev-latest', False, evidence, 1000)
	assert 'value="12"' in state['page']['covered_fields'][0]
	assert questions == before


def test_covered_fields_keep_local_labels_and_do_not_leak_markup_or_cross_frames():
	from tests.ci.test_dom_paint_order_serialization import _make_snapshot

	label = _make_node(node_id=1, tag_name='#text', node_type=NodeType.TEXT_NODE, node_value='Billing')
	assert label.absolute_position
	label.snapshot_node = _make_snapshot(1, label.absolute_position)
	field = _obscured('City', 'A<test>')
	wrapper = _make_node(node_id=4, tag_name='div')
	block = SimplifiedNode(original_node=wrapper, children=[field])
	root = SimplifiedNode(
		original_node=_make_node(node_id=3, tag_name='form'), children=[SimplifiedNode(original_node=label, children=[]), block]
	)
	dom = SerializedDOMState(_root=root, selector_map={})
	fields = components.covered_fields(dom)
	assert 'near="Billing"' in fields[id(field)] and '<test>' not in fields[id(field)]
	assert 'covered-field' not in components.planner_dom(dom, ['placeholder'], False, components.planner_hints({}, fields))
	wrapper.node_name = 'IFRAME'
	assert 'Billing' not in components.covered_fields(dom)[id(field)]
	wrapper.attributes['aria-hidden'] = 'true'
	assert not components.covered_fields(dom)


def test_covered_native_select_uses_only_observed_selection():
	from tests.ci.test_dom_paint_order_serialization import _make_snapshot

	option = _make_node(node_id=1, tag_name='option', attributes={'label': 'North', 'selected': ''})
	assert option.absolute_position
	option.snapshot_node = _make_snapshot(1, option.absolute_position)
	select = _make_node(node_id=2, tag_name='select', attributes={'aria-label': 'Region'}, children=[option])
	assert select.absolute_position
	select.snapshot_node = _make_snapshot(1, select.absolute_position)
	field = SimplifiedNode(original_node=select, children=[], ignored_by_paint_order=True)
	dom = SerializedDOMState(_root=field, selector_map={})
	assert not components.covered_fields(dom)
	option.snapshot_node.option_selected = True
	assert 'selected="North"' in components.covered_fields(dom)[id(field)]
	select.attributes['multiple'] = ''
	assert not components.covered_fields(dom)


def test_native_table_and_select_preserve_field_identity_without_matrix_answer():
	def node(tag, *children, text=''):
		items = list(children)
		if text:
			items.append(_make_node(node_id=8, tag_name='#text', node_type=NodeType.TEXT_NODE, node_value=text))
		parent = _make_node(node_id=5, tag_name=tag, children=items)
		for child in items:
			child.parent_node = parent
		return parent

	field = node('select')
	node(
		'table',
		node('tr', node('th', text='Employee'), node('th', text='Dept')),
		node('tr', node('th', text='Lee'), node('td', field)),
	)
	context = {'table_row': 'Lee', 'table_column': 'Dept'}
	assert components.relations({21: field})[21] == context
	option = Candidate(key='21:2', index=21, kind='option', name='Sales', role='option', value='Sales', states={'selected': True})
	other = option.model_copy(update={'key': '22:1', 'index': 22, 'context': context})
	questions = {
		'operation': {'instructions': 'Choose', 'criteria': {'SELECT': {'current_targets': [option.element(), other.element()]}}},
		'select_target': {'instructions': 'Choose', 'criteria': {c.key: c.criterion() for c in (option, other)}},
	}
	state = {'page': {}, 'current_subgoal': {}}
	wire = components.compact_questions(state, questions, {21: {'item': 'Employee Sam'}})
	details = wire['select_target']['criteria']
	assert 'item="Employee Sam"' in details['21:2'] and 'item=' not in details['22:1']
	assert 'row="Lee" col="Dept" value="Sales" selected=true' in details['22:1']
	assert '"Lee"="Dept"' not in state['page'].get('observed_values', [])


def test_optional_summaries_do_not_displace_candidates_or_change_the_previous_request():
	from browser_use.agent.jev import decision

	control = Candidate(
		key='1',
		index=1,
		kind='element',
		role='button',
		name='Save',
		states={'pressed': True},
		context={'item_position': '1 of 2', 'nearby_text': 'Book A'},
	)
	questions = {
		'operation': {'instructions': 'Choose', 'criteria': {'CLICK': {'current_targets': [control.element()]}}},
		'click_target': {'instructions': 'Choose', 'criteria': {'1': control.criterion()}},
	}
	shared = {'page': {}, 'current_subgoal': {}}
	wire = components.compact_questions(shared, questions, {})
	shared['page']['covered_fields'] = ['name="Example" value="abc" actionable=false']
	before = deepcopy((shared, wire))
	trimmed = deepcopy(wire)
	del trimmed['operation']['criteria']['CLICK']['item_states']
	limit = decision.request_size({'page': {}, 'current_subgoal': {}}, trimmed, 'jev-latest')
	state, request, size = components.fit_request(shared, wire, 'jev-latest', False, limit)
	assert size == limit and request == trimmed and state['page'] == {}
	assert (shared, wire) == before
	assert components.fit_request(shared, wire, 'jev-latest', False, 10_000)[:2] == before


def test_grid_with_explicit_columns_preserves_dates_and_rejects_ambiguity():
	# Exercise the row encoder independently of how each page exposes single-digit dates.
	nodes = [SimplifiedNode(original_node=_make_node(node_id=i, tag_name='td'), children=[]) for i in range(3)]
	row = SimplifiedNode(original_node=_make_node(node_id=5, tag_name='tr'), children=nodes)
	blocks = [
		f'<td selected={selected}>\n\t<div table_column="{col}">\n\t\t<span table_column="{col}">\n\t\t\t{day}'
		for col, day, selected in [('日', '29', 'false'), ('一', '30', 'false'), ('二', '1', 'true')]
	]
	expected = '<grid-cells fields=[column,text,selected]> [["日","29",false],["一","30",false],["二","1",true]]'
	assert components._compact_row(row, blocks) == expected
	assert components._compact_row(row, [blocks[0], blocks[0], blocks[2]]) is None
	assert components._compact_row(row, [*blocks[:2], blocks[2].removesuffix('1')]) is None
	assert components._compact_row(row, blocks[:2]) is None
	nodes[0].original_node.attributes['rowspan'] = '2'
	assert components._compact_row(row, blocks) is None


def test_grid_row_preserves_table_row_and_empty_cells_and_rejects_extra_evidence():
	nodes = [SimplifiedNode(original_node=_make_node(node_id=i, tag_name='td'), children=[]) for i in range(4)]
	row = SimplifiedNode(original_node=_make_node(node_id=9, tag_name='tr'), children=nodes)
	# ElementUI-style calendar row: first cell omits table_row, remaining cells share table_row="6", some cells empty.
	calendar_blocks = [
		'<td selected=false>\n\t<div table_column="日">\n\t\t<span table_column="日">',
		'<td selected=false>\n\t<div table_row="6" table_column="一">\n\t\t<span table_row="6" table_column="一">',
		'<td selected=false>\n\t<div table_row="6" table_column="二">\n\t\t<span table_row="6" table_column="二">\n\t\t\t8',
		'<td selected=true>\n\t<div table_row="6" table_column="三">\n\t\t<span table_row="6" table_column="三">\n\t\t\t9',
	]
	expected = (
		'<grid-cells table_row="6" fields=[column,text,selected]> '
		'[["日","",false],["一","",false],["二","8",false],["三","9",true]]'
	)
	assert components._compact_row(row, calendar_blocks) == expected

	# Mismatched table_row between div and span must fall back.
	mismatched_inner = [
		*calendar_blocks[:3],
		'<td selected=true>\n\t<div table_row="6" table_column="三">\n\t\t<span table_row="7" table_column="三">\n\t\t\t9',
	]
	assert components._compact_row(row, mismatched_inner) is None

	# Conflicting table_row across columns must fall back.
	conflicting_rows = [
		*calendar_blocks[:3],
		'<td selected=true>\n\t<div table_row="7" table_column="三">\n\t\t<span table_row="7" table_column="三">\n\t\t\t9',
	]
	assert components._compact_row(row, conflicting_rows) is None

	# Extra attribute on td or nested control inside span must fall back.
	extra_attr = [
		*calendar_blocks[:3],
		'<td selected=true disabled=true>\n\t<div table_row="6" table_column="三">\n\t\t<span table_row="6" table_column="三">\n\t\t\t9',
	]
	assert components._compact_row(row, extra_attr) is None

	nested_control = [
		*calendar_blocks[:3],
		'<td selected=true>\n\t<div table_row="6" table_column="三">\n\t\t<span table_row="6" table_column="三">\n\t\t\t<button>\n\t\t\t\t9',
	]
	assert components._compact_row(row, nested_control) is None


@pytest.mark.parametrize('kind', ['radio', 'checkbox'])
async def test_planner_rows_preserve_explicit_states_and_fall_back(jev_browser, httpserver, kind):
	from browser_use.agent.jev import state
	from browser_use.agent.jev.views import JevSettings
	from tests.ci.jev_support import serve_page

	grid = ''.join(
		f'<td aria-selected="{selected}" tabindex="0"><div onclick="void(0)"><span onclick="void(0)">{day}</span></div></td>'
		for day, selected in [('29', 'false'), ('30', 'false'), ('1', 'true')]
	)
	choices = ''.join(
		f'<td onclick="void(0)"><span onclick="void(0)"><input type="{kind}" name="grade" value="{i}" {checked}></span></td>'
		for i, checked in enumerate(['', 'checked', ''])
	)
	page = f"""
	<table role="grid"><tr><th>日</th><th>一</th><th>二</th></tr><tr>{grid}</tr></table>
	<table><tr><th>Skill</th><th>Low</th><th>Medium</th><th>High</th></tr>
	<tr><td>Writing</td>{choices}</tr></table>"""
	await jev_browser.navigate_to(serve_page(httpserver, '/compact-rows', page))

	async def views():
		summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
		dom = summary.dom_state
		obs = await state.observe(jev_browser, summary, JevSettings(), 1)
		facts = components.relations(dom.selector_map, controls=obs.candidates['CLICK'])
		before = dom.llm_representation()
		original = components.planner_dom(dom, None, False, components.planner_hints(facts))
		compact = components.planner_dom(dom, None, False, components.planner_hints(facts, compact_rows=True))
		indexed = components.planner_dom(dom, None, False, components.planner_hints(facts, compact_rows=True, keep_indices=True))
		assert dom.llm_representation() == before
		return original, compact, indexed

	original, compact, indexed = await views()
	# Preserve row hints without discarding them when compacting both date grids and choice matrices.
	assert 'table_row="29"' in original and 'table_row="Writing"' in original
	assert '<grid-cells' not in original and '<choices' not in original
	assert (
		'<grid-cells table_row="29" fields=[column,text,selected]> [["日","29",false],["一","30",false],["二","",true]]'
		in compact
	)
	assert f'<choices type={kind} name="grade" table_row="Writing"' in compact
	assert '["Low","0",false]' in compact and '["Medium","1",true]' in compact and '["High","2",false]' in compact
	assert len(compact) < len(original)
	# keep_indices=True skips row compaction and preserves element indices for skill tools.
	assert '<grid-cells' not in indexed and '<choices' not in indexed
	assert ']<input' in indexed

	# A control with extra evidence must fall back to the ordinary tree.
	await browser_eval(
		jev_browser,
		"""(() => {
		document.querySelector('td[aria-selected] span').textContent = '';
		document.querySelector('input').setAttribute('title', 'Help with this choice');
	})()""",
	)
	original, fallback, _ = await views()
	assert 'Help with this choice' in original
	assert '<choices' not in fallback
	assert 'Help with this choice' in fallback


def test_row_switch_defaults_on_and_requires_planner_components(monkeypatch):
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_ROWS', raising=False)
	monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'both')
	assert components.InputViews.configured(True).compact_rows
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_ROWS', 'off')
	assert not components.InputViews.configured(True).compact_rows
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_ROWS', 'on')
	assert components.InputViews.configured(True).compact_rows
	assert not components.InputViews.configured(False).compact_rows
	monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'jev')
	assert not components.InputViews.configured(True).compact_rows


def test_grid_axes_do_not_guess_on_spans():
	def node(role, children=(), text=''):
		nodes = list(children)
		if text:
			nodes.append(_make_node(node_id=8, tag_name='#text', node_type=NodeType.TEXT_NODE, node_value=text))
		n = _make_node(node_id=3, tag_name='div', attributes={'role': role}, children=nodes)
		for child in nodes:
			child.parent_node = n
		return n

	header = node('row', [node('columnheader', text='Skill'), node('columnheader', text='Strong')])
	control = node('radio')
	row = node('row', [node('rowheader', text='Writing'), node('gridcell', [control])])
	node('grid', [header, row])
	assert components.relations({9: control})[9] == {'table_row': 'Writing', 'table_column': 'Strong'}
	header.children[0].attributes['aria-colspan'] = '2'
	assert 9 not in components.relations({9: control})


def test_same_label_does_not_infer_menu_selection_or_expand_state():
	box = _make_node(node_id=2, tag_name='span')
	parent = _make_node(node_id=1, tag_name='li', attributes={'role': 'menuitem', 'aria-haspopup': 'true'}, children=[box])
	box.parent_node = parent
	nodes = {1: parent, 2: box}
	clicks = [Candidate(key=str(i), index=i, kind='element', name='News', role=r) for i, r in [(1, 'menuitem'), (2, 'checkbox')]]
	assert not components.relations(nodes, controls=clicks)
	clicks[1].name = 'Other'
	assert not components.relations(nodes, controls=clicks)


def test_compact_dom_preserves_frame_boundaries_and_empty_fallback():
	empty = SerializedDOMState(_root=None, selector_map={})
	assert components.planner_dom(empty, None, False, {}) == empty.llm_representation()
	field = _make_node(node_id=1, tag_name='input', attributes={'placeholder': 'Local'})
	frame = _make_node(node_id=2, tag_name='iframe', children=[field])
	field.parent_node = frame
	frame.parent_node = _make_node(node_id=3, tag_name='form', attributes={'aria-label': 'Outer'}, children=[frame])
	assert components.relations({1: field}) == {}
	control = SimplifiedNode(original_node=field, children=[], is_interactive=True, selector_index=1, is_new=True)
	root = SimplifiedNode(original_node=frame, children=[control])
	dom = SerializedDOMState(_root=root, selector_map={1: field})
	out = components.planner_dom(dom, None, False, {})
	assert '|scroll element|<iframe /> (scroll)' in dom.llm_representation()
	assert '|scroll element|<iframe> (scroll)' in out and '*<input' in out and 'placeholder=Local' in out
	control.is_shadow_host = True
	assert '|SHADOW(open)|' in components.planner_dom(dom, None, False, {})


def test_compact_non_element_targets_retain_identity_and_destination():
	choices = {
		'click_target': Candidate(key='tab:4', role='tab', kind='tab', name='Doc', href='https://example.org/docs'),
		'select_target': Candidate(key='21:2', index=21, role='option', kind='option', name='North', states={'selected': False}),
		'scroll_down_target': Candidate(key='region:18', index=18, role='region', kind='scroll', name='Messages'),
		'scroll_up_target': Candidate(key='page', role='page', kind='scroll', name=''),
	}
	questions = {'operation': {'instructions': 'Choose', 'criteria': {}}}
	for name, c in choices.items():
		questions[name] = {'instructions': 'Choose', 'criteria': {c.key: c.criterion()}}
	wire = components.compact_questions({'page': {}, 'current_subgoal': {}}, questions, {})
	assert 'https://example.org/docs' in wire['click_target']['criteria']['tab:4']
	assert 'selected=false' in wire['select_target']['criteria']['21:2']
	assert 'Messages' in wire['scroll_down_target']['criteria']['region:18']
	assert 'whole page' in wire['scroll_up_target']['criteria']['page']
	assert FakeJev.field('page', wire['scroll_up_target']['criteria']['page'], 'role') == 'page'


async def test_covered_input_returns_to_targets_when_overlay_is_dismissed(jev_browser, httpserver, tmp_path, monkeypatch):
	monkeypatch.delenv('BROWSER_USE_JEV_COMPONENT_VIEW', raising=False)
	body = """
	<input aria-label="City" value="Lisbon">
	<div style="position:fixed;inset:0;background:white;z-index:10">
	<button onclick="this.parentElement.remove()">Dismiss</button></div>"""
	fake = FakeJev(httpserver, [{'operation': 'CLICK', 'target': 'Dismiss'}, {'operation': 'STEP_DONE'}])
	agent, executor, _ = await start_stage(jev_browser, httpserver, tmp_path, body=body, goal='Dismiss the overlay')
	try:
		await routed(agent)
		await routed(agent)
		assert not fake.errors
		covered, clear = fake.requests
		assert covered['state']['page']['covered_fields'] == ['name="City" value="Lisbon" actionable=false']
		assert 'Lisbon' not in str(covered['questions'])
		assert 'covered_fields' not in clear['state']['page']
		assert 'Lisbon' in str(clear['questions']['type_text_target']['criteria'])
		assert not executor.covered_fields
	finally:
		await close_driver(agent)


@pytest.mark.parametrize('abstain', [False, True])
async def test_wire_and_structured_click_review(jev_browser, httpserver, tmp_path, monkeypatch, abstain):
	monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'both')
	fake = FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': 'Enable', 'target_p': 0.6},
			{'operation': 'CLICK', 'target': 'None of these targets is supported' if abstain else 'Enable'},
		],
	)
	agent, executor, _ = await start_stage(jev_browser, httpserver, tmp_path)
	try:
		out = await routed(agent)
		assert not fake.errors and len(fake.requests) == 2
		first, review = (r['questions']['click_target']['criteria'] for r in fake.requests)
		assert all(isinstance(v, str) for v in first.values())
		assert '__no_grounded_target__' in review
		assert any(isinstance(v, dict) and 'Enable' in v['element'] for v in review.values())
		assert (out.model_output is None) == abstain
		assert await browser_eval(jev_browser, 'document.querySelector("output").textContent') == (
			'Default' if abstain else 'Enabled'
		)
		assert len(executor.task_actions) == (0 if abstain else 1)
	finally:
		await close_driver(agent)


def test_planner_dom_purify_switch_defaults_on(monkeypatch):
	monkeypatch.delenv('BROWSER_USE_JEV_PLANNER_DOM_PURIFY', raising=False)
	monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'both')
	assert components.InputViews.configured(True).purify_planner_dom
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_DOM_PURIFY', 'off')
	assert not components.InputViews.configured(True).purify_planner_dom
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_DOM_PURIFY', 'on')
	assert components.InputViews.configured(True).purify_planner_dom
	monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'jev')
	assert not components.InputViews.configured(True).purify_planner_dom
	monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'both')
	monkeypatch.setenv('BROWSER_USE_JEV_PLANNER_DOM_PURIFY', 'invalid')
	with pytest.raises(ValueError, match='BROWSER_USE_JEV_PLANNER_DOM_PURIFY'):
		components.InputViews.configured(True)


def test_planner_dom_purify_drops_only_conservative_noise_and_keeps_semantics():
	long_href = 'https://example.org/articles/' + 'a' * 120 + '?token=keep_full_url'
	deco_svg = SimplifiedNode(original_node=_make_node(node_id=10, tag_name='svg'), children=[])
	icon_btn_svg = SimplifiedNode(
		original_node=_make_node(node_id=11, tag_name='svg'), children=[], is_interactive=True, selector_index=11
	)
	labeled_svg = SimplifiedNode(
		original_node=_make_node(node_id=12, tag_name='svg', attributes={'aria-label': 'Close'}), children=[]
	)
	link_node = SimplifiedNode(
		original_node=_make_node(node_id=13, tag_name='a', attributes={'href': long_href}),
		children=[],
		is_interactive=True,
		selector_index=13,
	)
	noise_input = SimplifiedNode(
		original_node=_make_node(
			node_id=20,
			tag_name='input',
			attributes={
				'type': 'text',
				'autocomplete': 'off',
				'aria-autocomplete': 'none',
				'maxlength': '6',
				'placeholder': 'Code',
			},
		),
		children=[],
		is_interactive=True,
		selector_index=20,
		is_shadow_host=True,
	)
	semantic_input = SimplifiedNode(
		original_node=_make_node(
			node_id=21,
			tag_name='input',
			attributes={
				'type': 'text',
				'autocomplete': 'one-time-code',
				'aria-autocomplete': 'list',
				'title': 'Verification code',
			},
		),
		children=[],
		is_interactive=True,
		selector_index=21,
	)
	root = SimplifiedNode(
		original_node=_make_node(node_id=1, tag_name='div'),
		children=[deco_svg, icon_btn_svg, labeled_svg, link_node, noise_input, semantic_input],
	)
	dom = SerializedDOMState(_root=root, selector_map={})
	facts = {
		20: {'field_hint': 'el-id-3142-18', 'group': 'Dates'},
		21: {'field_hint': 'search-query'},
	}

	unpurified = components.planner_dom(dom, None, False, components.planner_hints(facts, purify=False))
	purified = components.planner_dom(dom, None, False, components.planner_hints(facts, purify=True))
	indexed = components.planner_dom(dom, None, False, components.planner_hints(facts, keep_indices=True, purify=True))

	assert unpurified.count('<svg>') == 2
	assert 'autocomplete=off' in unpurified and 'aria-autocomplete=none' in unpurified
	assert 'field_hint="el-id-3142-18"' in unpurified

	assert purified.count('<svg>') == 1
	assert '<svg aria-label=Close>' in purified
	assert 'autocomplete=off' not in purified
	assert 'aria-autocomplete=none' not in purified
	assert 'field_hint="el-id-3142-18"' not in purified
	assert 'group="Dates"' in purified
	assert 'field_hint="search-query"' in purified
	assert 'maxlength=6' in purified
	assert '|SHADOW(open)|' in purified
	assert 'autocomplete=one-time-code' in purified
	assert 'aria-autocomplete=list' in purified
	assert 'title=Verification code' in purified

	# keep_indices=True preserves all interactive element indices while still purifying decorative noise.
	assert '[11]<svg>' in indexed and '[13]<a>' in indexed and '[20]<input' in indexed and '[21]<input' in indexed
	assert indexed.count('<svg>') == 1
	assert '<svg aria-label=Close>' in indexed
	assert 'autocomplete=off' not in indexed and 'aria-autocomplete=none' not in indexed
	assert 'field_hint="el-id-3142-18"' not in indexed and 'group="Dates"' in indexed and 'field_hint="search-query"' in indexed


def test_relations_derives_deterministic_field_and_icon_hints_without_controls():
	dest_input = _make_node(
		node_id=30,
		tag_name='input',
		attributes={'type': 'text', 'id': 'destinationInput', 'placeholder': 'Destination'},
	)
	svg_child = _make_node(node_id=32, tag_name='svg')
	dropdown_div = _make_node(
		node_id=31,
		tag_name='div',
		attributes={'class': 'split-btn-right'},
		children=[svg_child],
	)
	svg_child.parent_node = dropdown_div
	labeled_svg = _make_node(node_id=34, tag_name='svg')
	labeled_btn = _make_node(
		node_id=33,
		tag_name='button',
		attributes={'aria-label': 'Send', 'class': 'split-btn-right'},
		children=[labeled_svg],
	)
	labeled_svg.parent_node = labeled_btn

	nodes = {10: dest_input, 11: dropdown_div, 12: labeled_btn}
	no_controls = components.relations(nodes)
	assert no_controls[10] == {'field_hint': 'destinationInput'}
	assert no_controls[11] == {'icon_hint': 'dropdown'}
	assert 12 not in no_controls

	controls = [
		Candidate(
			key='10', index=10, kind='element', role='textbox', name='Destination', context={'field_hint': 'destinationInput'}
		),
		Candidate(key='11', index=11, kind='element', role='div', name='', context={'icon_hint': 'dropdown'}),
		Candidate(key='12', index=12, kind='element', role='button', name='Send'),
	]
	assert components.relations(nodes, controls=controls) == no_controls


def test_planner_dom_purify_normalizes_volatile_name_nonces_and_omits_new_marker():
	radio_a = SimplifiedNode(
		original_node=_make_node(
			node_id=40,
			tag_name='input',
			attributes={'type': 'radio', 'name': '473-q-0-abcd', 'value': 'o-0-abcd'},
		),
		children=[],
		is_interactive=True,
		selector_index=40,
		is_new=True,
	)
	radio_b = SimplifiedNode(
		original_node=_make_node(
			node_id=41,
			tag_name='input',
			attributes={'type': 'radio', 'name': '50-q-0-abcd', 'value': 'o-0-abcd'},
		),
		children=[],
		is_interactive=True,
		selector_index=41,
		is_new=False,
	)
	auto_name = SimplifiedNode(
		original_node=_make_node(
			node_id=42,
			tag_name='input',
			attributes={'type': 'text', 'name': 'el-id-3142-18', 'placeholder': 'Code'},
		),
		children=[],
		is_interactive=True,
		selector_index=42,
		is_new=True,
	)
	semantic_name = SimplifiedNode(
		original_node=_make_node(
			node_id=43,
			tag_name='input',
			attributes={'type': 'text', 'name': 'email', 'placeholder': 'Email'},
		),
		children=[],
		is_interactive=True,
		selector_index=43,
		is_new=False,
	)
	dom = SerializedDOMState(
		_root=SimplifiedNode(
			original_node=_make_node(node_id=1, tag_name='div'),
			children=[radio_a, radio_b, auto_name, semantic_name],
		),
		selector_map={},
	)

	legacy_purified = components.planner_dom(
		dom, None, False, components.planner_hints({}, keep_indices=True, purify=True, omit_new_marker=False)
	)
	aligned_purified = components.planner_dom(
		dom, None, False, components.planner_hints({}, keep_indices=True, purify=True, omit_new_marker=True)
	)
	raw_unpurified = components.planner_dom(
		dom, None, False, components.planner_hints({}, keep_indices=True, purify=False, omit_new_marker=False)
	)

	# Both randomized render-nonce prefixes normalize to the same logical group name under purify=True.
	assert '473-q-0-abcd' not in aligned_purified and '50-q-0-abcd' not in aligned_purified
	assert aligned_purified.count('name=q-0-abcd') == 2
	assert 'el-id-3142-18' not in aligned_purified
	assert 'name=email' in aligned_purified
	# Unpurified preserves raw names verbatim.
	assert 'name=473-q-0-abcd' in raw_unpurified and 'name=el-id-3142-18' in raw_unpurified
	# aligned omits transient * marker while legacy preserves it.
	assert '*[40]' in legacy_purified and '*[42]' in legacy_purified
	assert '*[40]' not in aligned_purified and '*[42]' not in aligned_purified
	assert '[40]<input' in aligned_purified and '[42]<input' in aligned_purified


def test_editable_anchors_expose_safe_href_only_inside_editors():
	from browser_use.dom.views import EnhancedAXNode, EnhancedAXProperty, NodeType

	def _text(node_id: int, value: str) -> SimplifiedNode:
		return SimplifiedNode(
			original_node=_make_node(node_id=node_id, tag_name='#text', node_type=NodeType.TEXT_NODE, node_value=value),
			children=[],
		)

	editor_interactive_link = SimplifiedNode(
		original_node=_make_node(node_id=11, tag_name='a', attributes={'href': 'https://www.zhihu.com/'}),
		children=[_text(12, '知乎网站')],
		is_interactive=True,
		selector_index=11,
	)
	editor_non_interactive_link = SimplifiedNode(
		original_node=_make_node(node_id=13, tag_name='a', attributes={'href': 'https://www.deepseek.com/'}),
		children=[_text(14, 'DeepSeek')],
		is_interactive=False,
	)
	editor_unsafe_link = SimplifiedNode(
		original_node=_make_node(node_id=15, tag_name='a', attributes={'href': 'javascript:void(0)'}),
		children=[_text(16, 'Unsafe')],
		is_interactive=False,
	)
	non_editable_island = SimplifiedNode(
		original_node=_make_node(node_id=17, tag_name='div', attributes={'contenteditable': 'false'}),
		children=[
			SimplifiedNode(
				original_node=_make_node(node_id=18, tag_name='a', attributes={'href': 'https://island.example/'}),
				children=[_text(19, 'Island')],
				is_interactive=True,
				selector_index=18,
			)
		],
	)
	editor = SimplifiedNode(
		original_node=_make_node(node_id=10, tag_name='div', attributes={'contenteditable': 'true', 'role': 'textbox'}),
		children=[editor_interactive_link, editor_non_interactive_link, editor_unsafe_link, non_editable_island],
		is_interactive=True,
		selector_index=10,
	)
	outside_link = SimplifiedNode(
		original_node=_make_node(node_id=20, tag_name='a', attributes={'href': 'https://outside.example/'}),
		children=[_text(21, 'Outside')],
		is_interactive=True,
		selector_index=20,
	)
	design_body_node = _make_node(node_id=30, tag_name='body')
	design_body_node.ax_node = EnhancedAXNode(
		ax_node_id='30',
		ignored=False,
		role='generic',
		name=None,
		description=None,
		properties=[EnhancedAXProperty(name='editable', value='true')],
		child_ids=None,
	)
	design_body = SimplifiedNode(
		original_node=design_body_node,
		children=[
			SimplifiedNode(
				original_node=_make_node(node_id=31, tag_name='a', attributes={'href': 'mailto:team@example.com'}),
				children=[_text(32, 'Email')],
				is_interactive=False,
			)
		],
		is_interactive=True,
		selector_index=30,
	)
	dom = SerializedDOMState(
		_root=SimplifiedNode(
			original_node=_make_node(node_id=1, tag_name='div'),
			children=[editor, outside_link, design_body],
		),
		selector_map={},
	)

	rendered = components.planner_dom(dom, None, False, components.planner_hints({}, keep_indices=True, purify=True))
	assert '[11]<a href=https://www.zhihu.com/>' in rendered
	assert '<a href=https://www.deepseek.com/>' in rendered
	assert '<a href=mailto:team@example.com>' in rendered
	assert 'javascript:void(0)' not in rendered
	assert 'https://island.example/' not in rendered
	assert 'https://outside.example/' not in rendered


def collection_dom(
	offset: int = 0, *, selected: int = 0, card_rows: list[tuple[list[tuple[int, str, str]], str]] | None = None
) -> SerializedDOMState:
	"""A compact feed, filter strip, list and two icon rows for offline DOM comparisons."""
	from browser_use.dom.views import EnhancedDOMTreeNode, EnhancedSnapshotNode

	nodes: dict[int, EnhancedDOMTreeNode] = {}
	serial = 0

	def el(tag: str, *children: SimplifiedNode, text: str = '', key: int | None = None, **attrs: str) -> SimplifiedNode:
		nonlocal serial
		serial += 1
		n = _make_node(node_id=serial, tag_name=tag, attributes=attrs)
		items = list(children)
		if text:
			serial += 1
			value = _make_node(node_id=serial, tag_name='#text', node_type=NodeType.TEXT_NODE, node_value=text)
			value.snapshot_node = EnhancedSnapshotNode(
				is_clickable=False,
				cursor_style=None,
				bounds=value.absolute_position,
				clientRects=value.absolute_position,
				scrollRects=None,
				computed_styles={},
				paint_order=None,
				stacking_contexts=None,
			)
			items.append(SimplifiedNode(value, []))
		n.children_nodes = [item.original_node for item in items]
		for child in n.children_nodes:
			child.parent_node = n
		index = None if key is None else key + offset
		if index is not None:
			nodes[index] = n
		return SimplifiedNode(n, items, is_interactive=index is not None, selector_index=index)

	if card_rows is not None:
		sections = [
			el('section', *[el('a', key=key, href=href, text=text) for key, href, text in links], el('span', text=count))
			for links, count in card_rows
		]
		return SerializedDOMState(_root=el('main', *sections), selector_map=nodes)

	feed = el(
		'main',
		*[
			el(
				'section',
				el('a', key=key, href=f'/story/{key}', text=title),
				el('footer', el('a', key=key + 1, href=f'/author/{key}', rel='author', text=author), el('span', text=likes)),
			)
			for key, title, author, likes in [
				(10, '', '甲作者', '1172'),
				(20, '同名标题', '乙作者', '385'),
				(30, '同名标题', '丙作者', '901'),
			]
		],
	)
	filters = el(
		'div',
		*[
			el('div', el('span', text=label), el('span', text=count), key=key)
			for key, label, count in [(40, '好评', '5万+'), (41, '中评', '253'), (42, '差评', '114')]
		],
	)
	messages = el(
		'ul',
		*[
			el('li', key=50 + i, text='同一主题', **{'class': 'row is-active' if selected == i else 'row', 'data-id': str(i)})
			for i in range(3)
		],
	)
	areas = [
		el(
			'section',
			el('h2', text=title),
			el('div', el('span', text=label), el('div', el('i'), key=key, **{'aria-expanded': 'false'})),
		)
		for key, title, label in [(60, '个人资料', '所在地'), (61, '动态', '排序')]
	]
	return SerializedDOMState(_root=el('body', feed, filters, messages, *areas), selector_map=nodes)


def _collection_frame(dom: SerializedDOMState):
	from browser_use.agent.jev.snapshot import PageFrame, compact_isolated_outline

	hints = components.planner_hints(
		components.relations(dom.selector_map, collection=True), keep_indices=True, purify=True, omit_new_marker=True
	)
	raw = components.planner_dom(dom, None, False, hints)
	frame = PageFrame(
		'Current tab: T1\nInteractive elements:\n' + raw, 'Visible results', ('T1', 1.0, 'https://example.org/feed')
	)
	return compact_isolated_outline(frame, keep_indices=components.skill_indices(dom.selector_map))


def test_collection_boundaries_and_actions_survive_serialization_and_stay_local():
	dom = collection_dom()
	nodes = dom.selector_map
	facts = components.relations(nodes, collection=True)
	controls = [Candidate(key=str(i), index=i, kind='element', role='button', name='') for i in nodes]
	assert components.relations(nodes, controls=controls, collection=True) == facts
	assert facts[10] == {'card': 'start', 'card_title': 'missing', 'link_role': 'detail'}
	assert facts[11]['link_role'] == 'author'
	assert 'card_title' not in facts[20] and 'card_title' not in facts[30]
	assert facts[40]['clickable_option'] == '好评 5万+'
	assert facts[50]['row_state'] == 'suspected_current'
	assert facts[60] == {'icon_region': '个人资料', 'icon_near': '所在地', 'expanded': 'false'}
	assert facts[61]['icon_region'] == '动态' and facts[61]['icon_near'] == '排序'
	assert not components.relations(nodes)
	output = _collection_frame(dom).browser_state
	_, first, second, third = output.split('card="start"')
	assert 'missing' in first and '甲作者' in first and '1172' in first and '同名标题' not in first
	assert '乙作者' in second and '385' in second and '同名标题' in second and '丙作者' not in second
	assert '丙作者' in third and '901' in third and '同名标题' in third
	assert output.count('clickable_option="好评 5万+"') == 1 and '[40]' not in output
	assert 'selected=true' not in output and 'row_state="suspected_current"' in output
	assert 'icon_near="所在地"' in output and 'icon_near="排序"' in output
	qs = {
		'operation': {'instructions': 'Click', 'criteria': {'CLICK': {}}},
		'click_target': {'instructions': 'Choose', 'criteria': {c.key: c.criterion() for c in controls}},
	}
	wire = components.compact_questions({'page': {}, 'current_subgoal': {}}, qs, facts)['click_target']['criteria']
	assert '所在地' in wire['60'] and '排序' not in wire['60'] and '排序' in wire['61']
	assert 'link_role="author"' in wire['11'] and 'clickable_option="好评 5万+"' in wire['40']


def _untagged_cards():
	return [
		([(86, '/items/blank?src=feed', ''), (87, '/people/one', '甲作者')], '1172'),
		([(10, '/items/a', ''), (11, '/items/a', '有标题 A'), (12, '/people/two', '乙作者')], '385'),
		([(20, '/people/three', '丙作者'), (21, '/items/b', '有标题 B'), (22, '/items/b', '')], '901'),
		([(30, '/items/new#image', ''), (31, '/people/four', '丁作者')], '赞'),
	]


def test_untagged_cards_infer_only_unique_detail_routes_without_link_order():
	dom = collection_dom(card_rows=_untagged_cards())
	facts = components.relations(dom.selector_map, collection=True)
	for key in (86, 30):
		assert facts[key] == {'card': 'start', 'card_title': 'missing', 'link_role': 'detail'}
	for key in (10, 11, 21, 22):
		assert facts[key]['link_role'] == 'detail' and 'card_title' not in facts[key]
	for key in (87, 12, 20, 31):
		assert 'link_role' not in facts.get(key, {})
	rendered = _collection_frame(dom).browser_state
	assert rendered.count('card="start"') == 4 and rendered.count('card_title="missing"') == 2
	assert 'link_role="author"' not in rendered


def test_explicit_author_confirms_the_group_without_inventing_roles_for_other_links():
	dom = collection_dom()
	dom.selector_map[11].attributes.pop('rel')
	dom.selector_map[21].attributes.pop('rel')
	dom.selector_map[21].attributes['itemprop'] = 'author'
	facts = components.relations(dom.selector_map, collection=True)
	assert facts[10]['link_role'] == 'detail' and facts[10]['card_title'] == 'missing'
	assert 'link_role' not in facts.get(11, {})
	assert facts[21]['link_role'] == facts[31]['link_role'] == 'author'
	dom.selector_map[31].attributes['href'] = '/story/other'
	conflict = components.relations(dom.selector_map, collection=True)
	assert 'link_role' not in conflict[10] and 'card_title' not in conflict[10]


@pytest.mark.parametrize('case', ['collision', 'conflict', 'other_host', 'multiple', 'no_seeds', 'too_few', 'navigation'])
def test_card_route_inference_fails_closed(case):
	rows = _untagged_cards()
	if case == 'collision':
		rows[1][0][-1] = (12, '/items/category', '同一路径分类')
	elif case == 'conflict':
		rows[2][0][1:] = [(21, '/other/b', '另一路径'), (22, '/other/b', '')]
	elif case == 'other_host':
		rows[0][0][0] = (86, 'https://other.example/items/blank', '')
	elif case == 'multiple':
		rows[0][0][1] = (87, '/items/second', '同一路径另一项')
	elif case == 'no_seeds':
		rows = [([(1, '/a/one', 'A'), (2, '/b/two', 'B')], '8'), ([(3, '/a/three', 'C'), (4, '/b/four', 'D')], '9')]
	elif case == 'too_few':
		rows = rows[1:2] + rows[3:]
	else:
		rows = [([(1, '/a/one', '首页'), (2, '/b/two', '目录')], ''), ([(3, '/a/three', '推荐'), (4, '/b/four', '更多')], '')]
	facts = components.relations(collection_dom(card_rows=rows).selector_map, collection=True)
	assert not any('link_role' in facts.get(key, {}) or 'card_title' in facts.get(key, {}) for key in (86, 87))
	if case in ('navigation', 'too_few'):
		assert not any('card' in fields for fields in facts.values())
	if case == 'no_seeds':
		assert not any('link_role' in fields for fields in facts.values())


def test_collection_renumbering_preserves_outline_and_row_change_is_local():
	from browser_use.agent.jev.snapshot import render_snapshot

	first = _collection_frame(collection_dom())
	same = _collection_frame(collection_dom(5000))
	assert same.browser_state == first.browser_state
	assert same.source_browser_state != first.source_browser_state
	current = _collection_frame(collection_dom(5000, selected=1))
	assert current.browser_state != first.browser_state
	assert current.browser_state.count('suspected_current') == 1
	assert 'selected=true' not in current.browser_state
	diff = render_snapshot(current, first)
	assert diff.mode == 'delta' and '[5051]' not in diff.text


def test_collection_explicit_state_overrides_styles_and_ignores_conflicting_classes():
	from browser_use.dom.views import EnhancedAXNode, EnhancedAXProperty

	nodes = collection_dom().selector_map
	nodes[51].attributes['aria-selected'] = 'true'
	nodes[52].attributes['aria-current'] = 'page'
	rows = components.relations(nodes, collection=True)
	assert 'row_state' not in rows.get(50, {})
	assert rows[51]['row_state'] == 'selected' and rows[52]['row_state'] == 'current'
	nodes[51].attributes.pop('aria-selected')
	nodes[50].attributes['aria-current'] = 'false'
	assert components.relations(nodes, collection=True)[50]['row_state'] == 'not_current'
	nodes[50].attributes.pop('aria-current')
	nodes[52].attributes.pop('aria-current')
	nodes[51].attributes['class'] = 'row focused'
	assert all('row_state' not in v for v in components.relations(nodes, collection=True).values())
	nodes[51].ax_node = EnhancedAXNode(
		ax_node_id='51',
		ignored=False,
		role='listitem',
		name=None,
		description=None,
		properties=[EnhancedAXProperty(name='selected', value=True)],
		child_ids=None,
	)
	assert components.relations(nodes, collection=True)[51]['row_state'] == 'selected'


def test_collection_indices_require_an_actual_nonsensitive_editor_or_structured_root():
	from browser_use.agent.jev.snapshot import PageFrame, compact_isolated_outline

	nodes = {
		0: _make_node(node_id=1, tag_name='div', attributes={'contenteditable': 'true'}),
		3: _make_node(node_id=3, tag_name='div'),
		4: _make_node(node_id=4, tag_name='table'),
		5: _make_node(node_id=5, tag_name='input', attributes={'type': 'password'}),
		6: _make_node(node_id=6, tag_name='div', attributes={'role': 'grid'}),
		7: _make_node(node_id=7, tag_name='textarea'),
		8: _make_node(node_id=8, tag_name='button'),
		9: _make_node(node_id=9, tag_name='input', attributes={'type': 'number'}),
	}
	indices = components.skill_indices(nodes)
	assert indices == {0, 4, 6, 7}
	raw = (
		'Current tab: T1\nInteractive elements:\n'
		+ '\n'.join(f'[{i}]<{node.tag_name}>' for i, node in nodes.items())
		+ '\n[99]<textarea>\n|SHADOW(open)|[100]<button>\n|scroll element[101]<div>'
	)
	frame = PageFrame(raw, 'Body', ('T1', 1.0, 'https://example.org'))
	enabled = compact_isolated_outline(frame, keep_indices=indices).browser_state
	disabled = compact_isolated_outline(frame, keep_indices=set()).browser_state
	assert '|SHADOW(open)|<button>' in enabled and '|scroll element|<div>' in enabled
	for i in (*nodes, 99, 100, 101):
		assert (f'[{i}]' in enabled) == (i in indices)
		assert f'[{i}]' not in disabled


@pytest.mark.parametrize('boundary', ['nested', 'frame', 'shadow', 'hidden'])
def test_card_metadata_cannot_cross_structural_boundaries(boundary):
	nodes = collection_dom().selector_map
	footer = nodes[11].parent
	assert footer is not None
	if boundary == 'frame':
		footer.frame_id = 'other'
	elif boundary == 'shadow':
		footer.shadow_root_type = 'open'
	elif boundary == 'nested':
		footer.node_name = 'SECTION'
	else:
		footer.attributes['aria-hidden'] = 'true'
	facts = components.relations(nodes, collection=True)
	assert 'card' not in facts.get(10, {})
	assert 'link_role' not in facts.get(11, {})
	assert facts[20]['card'] == facts[30]['card'] == 'start'


def test_collection_row_evidence_requires_unique_detail_identifier():
	dom = collection_dom()
	nodes = dom.selector_map
	row = nodes[50]
	assert row.parent and row.parent.parent
	root = row.parent.parent
	pane = _make_node(node_id=100, tag_name='article', attributes={'data-id': '0'})
	root.children.append(pane)
	facts = components.relations(nodes, collection=True)
	assert facts[50] == {'row_state': 'suspected_current', 'row_evidence': 'matching_detail'}
	assert not any('selected' in fields for fields in facts.values())
	nodes[51].attributes['data-id'] = '0'
	assert 'row_evidence' not in components.relations(nodes, collection=True)[50]


async def test_collection_facts_on_real_selectors_and_unsupported_controls(jev_browser, httpserver):
	from browser_use.agent.jev import state
	from browser_use.agent.jev.views import JevSettings
	from tests.ci.jev_support import serve_page

	page = """
	<main>
	  <section><a href="/a">封面一</a><footer><a rel="author" href="/u1">甲作者</a><span>1172</span></footer></section>
	  <section><a href="/b">封面二</a><footer><a rel="author" href="/u2">乙作者</a><span>385</span></footer></section>
	</main>
	<div><div onclick="void(0)"><span>好评</span><span>5万+</span></div>
	<div onclick="void(0)"><span>中评</span><span>235</span></div></div>
	<section aria-label="个人资料"><span>所在地</span><div onclick="void(0)" style="height:25px;width:25px"><i></i></div></section>
	<ul><li onclick="void(0)" class="row">同一主题</li><li onclick="void(0)" class="row is-current">同一主题</li></ul>
	<textarea>正文</textarea><button>下一页</button>
	"""
	await jev_browser.navigate_to(serve_page(httpserver, '/collection', page))
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	dom = summary.dom_state
	before = dom.llm_representation()
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	nodes = dom.selector_map
	facts = components.relations(nodes, collection=True)
	assert facts == components.relations(nodes, controls=obs.candidates['CLICK'], collection=True)
	output = _collection_frame(dom).browser_state
	assert dom.llm_representation() == before
	assert output.count('card="start"') == 2
	assert output.count('clickable_option="好评 5万+"') == 1
	assert 'icon_region="个人资料"' in output and 'icon_near="所在地"' in output
	assert output.count('suspected_current') == 1
	(editor,) = (index for index, node in nodes.items() if node.tag_name == 'textarea')
	assert components.skill_indices(nodes) == {editor} and f'[{editor}]' in output
