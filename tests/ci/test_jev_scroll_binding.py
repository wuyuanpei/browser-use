"""Unit and real-Chromium tests for P1-C ScrollBinding: offscreen target <-> owning scroll container binding."""

from __future__ import annotations

from browser_use.agent.jev import components, decision
from browser_use.agent.jev.state import _bind_offscreen_scroll_owners, observe
from browser_use.agent.jev.views import (
	Candidate,
	DelegateSubgoalParams,
	JevSettings,
	Observation,
	Operation,
	ScrollBinding,
	ScrollRegion,
	SubgoalRun,
)
from browser_use.dom.views import DOMRect, EnhancedDOMTreeNode, EnhancedSnapshotNode, NodeType
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.jev_support import serve_page


def _node(
	backend_id: int,
	tag: str = 'div',
	*,
	parent: EnhancedDOMTreeNode | None = None,
	target_id: str = 't1',
	frame_id: str | None = 'f1',
	node_type: NodeType = NodeType.ELEMENT_NODE,
	scroll_y: float | None = None,
	scroll_h: float | None = None,
	client_h: float | None = None,
) -> EnhancedDOMTreeNode:
	snap = None
	if scroll_y is not None and scroll_h is not None and client_h is not None:
		snap = EnhancedSnapshotNode(
			is_clickable=False,
			cursor_style=None,
			bounds=DOMRect(x=0, y=0, width=300, height=client_h),
			clientRects=DOMRect(x=0, y=0, width=300, height=client_h),
			scrollRects=DOMRect(x=0, y=scroll_y, width=300, height=scroll_h),
			computed_styles={},
			paint_order=None,
			stacking_contexts=None,
		)
	n = EnhancedDOMTreeNode(
		node_id=backend_id,
		backend_node_id=backend_id,
		node_type=node_type,
		node_name=tag.upper() if node_type == NodeType.ELEMENT_NODE else '#document',
		node_value='',
		attributes={},
		is_scrollable=scroll_h is not None,
		is_visible=True,
		absolute_position=DOMRect(x=0, y=0, width=100, height=30),
		target_id=target_id,
		frame_id=frame_id,
		session_id=None,
		content_document=None,
		shadow_root_type=None,
		shadow_roots=None,
		parent_node=parent,
		children_nodes=[],
		ax_node=None,
		snapshot_node=snap,
	)
	if parent is not None and parent.children_nodes is not None:
		parent.children_nodes.append(n)
	return n


def _offscreen_click(index: int, name: str, direction: str = 'below') -> Candidate:
	return Candidate(
		key=str(index),
		kind='element',
		index=index,
		role='button',
		name=name,
		context={'offscreen': direction},
	)


def _page_scroll_cand() -> Candidate:
	return Candidate(key='page', kind='scroll', role='page', name='the whole page')


def _region_cand(backend_id: int, name: str = 'Scrollable region') -> Candidate:
	return Candidate(key=f'region:{backend_id}', kind='scroll', role='region', name=name)


def test_single_page_container_adds_no_scroll_owner_noise():
	doc = _node(1, '#document', node_type=NodeType.DOCUMENT_NODE)
	body = _node(2, 'body', parent=doc)
	btn = _node(10, 'button', parent=body)
	cand = _offscreen_click(10, '查看更多', 'below')
	bindings = _bind_offscreen_scroll_owners(
		[cand],
		{10: btn},
		[],
		{'SCROLL_UP': [], 'SCROLL_DOWN': [_page_scroll_cand()]},
		{'pixels_above': 0, 'pixels_below': 1200},
		't1',
	)
	assert bindings == []
	assert 'scroll_owner' not in cand.context


def test_page_plus_sidebar_binds_each_target_to_its_owner():
	doc = _node(1, '#document', node_type=NodeType.DOCUMENT_NODE)
	body = _node(2, 'body', parent=doc)
	sidebar = _node(100, 'aside', parent=body)
	sidebar_item = _node(101, 'button', parent=sidebar)
	main_item = _node(102, 'button', parent=body)

	c_side = _offscreen_click(101, '西湖区', 'below')
	c_main = _offscreen_click(102, '杭州君悦酒店', 'below')
	region = ScrollRegion(
		key='region:100',
		backend_node_id=100,
		target_id='t1',
		document=1.0,
		scroll_top=0,
		scroll_height=1500,
		client_height=500,
	)
	bindings = _bind_offscreen_scroll_owners(
		[c_side, c_main],
		{101: sidebar_item, 102: main_item},
		[region],
		{'SCROLL_UP': [], 'SCROLL_DOWN': [_page_scroll_cand(), _region_cand(100, 'Filter sidebar')]},
		{'pixels_above': 0, 'pixels_below': 2000},
		't1',
	)
	assert c_side.context['scroll_owner'] == 'region:100'
	assert c_main.context['scroll_owner'] == 'page'
	assert bindings == [
		ScrollBinding(target_key='101', scroll_key='region:100', direction='down'),
		ScrollBinding(target_key='102', scroll_key='page', direction='down'),
	]
	assert 'scroll_owner:region:100' in decision._operation_target(c_side)
	assert 'scroll_owner:page' in decision._operation_target(c_main)


def test_two_parallel_panels_bind_independently():
	doc = _node(1, '#document', node_type=NodeType.DOCUMENT_NODE)
	body = _node(2, 'body', parent=doc)
	panel_a = _node(200, 'div', parent=body)
	panel_b = _node(300, 'div', parent=body)
	btn_a = _node(201, 'button', parent=panel_a)
	btn_b = _node(301, 'button', parent=panel_b)

	c_a = _offscreen_click(201, 'Panel A Item', 'below')
	c_b = _offscreen_click(301, 'Panel B Item', 'above')
	reg_a = ScrollRegion(
		key='region:200', backend_node_id=200, target_id='t1', document=1.0, scroll_top=0, scroll_height=1200, client_height=400
	)
	reg_b = ScrollRegion(
		key='region:300', backend_node_id=300, target_id='t1', document=1.0, scroll_top=300, scroll_height=1200, client_height=400
	)
	bindings = _bind_offscreen_scroll_owners(
		[c_a, c_b],
		{201: btn_a, 301: btn_b},
		[reg_a, reg_b],
		{'SCROLL_UP': [_region_cand(300)], 'SCROLL_DOWN': [_region_cand(200)]},
		{'pixels_above': 0, 'pixels_below': 0},
		't1',
	)
	assert c_a.context['scroll_owner'] == 'region:200'
	assert c_b.context['scroll_owner'] == 'region:300'
	assert bindings == [
		ScrollBinding(target_key='201', scroll_key='region:200', direction='down'),
		ScrollBinding(target_key='301', scroll_key='region:300', direction='up'),
	]


def test_nested_panels_scroll_chaining_when_inner_at_boundary():
	doc = _node(1, '#document', node_type=NodeType.DOCUMENT_NODE)
	body = _node(2, 'body', parent=doc)
	outer = _node(400, 'div', parent=body)
	inner = _node(410, 'div', parent=outer)
	btn = _node(411, 'button', parent=inner)

	reg_outer = ScrollRegion(
		key='region:400', backend_node_id=400, target_id='t1', document=1.0, scroll_top=0, scroll_height=2000, client_height=600
	)
	# Case A: inner can still scroll down -> bind to inner
	reg_inner_can = ScrollRegion(
		key='region:410', backend_node_id=410, target_id='t1', document=1.0, scroll_top=100, scroll_height=1000, client_height=400
	)
	c1 = _offscreen_click(411, 'Inner Hotel', 'below')
	_bind_offscreen_scroll_owners(
		[c1],
		{411: btn},
		[reg_outer, reg_inner_can],
		{'SCROLL_UP': [_region_cand(410)], 'SCROLL_DOWN': [_region_cand(400), _region_cand(410)]},
		{'pixels_above': 0, 'pixels_below': 0},
		't1',
	)
	assert c1.context['scroll_owner'] == 'region:410'

	# Case B: inner is already at bottom (scroll_top + client_height == scroll_height) -> chains to outer
	reg_inner_at_bottom = ScrollRegion(
		key='region:410', backend_node_id=410, target_id='t1', document=1.0, scroll_top=600, scroll_height=1000, client_height=400
	)
	c2 = _offscreen_click(411, 'Inner Hotel', 'below')
	_bind_offscreen_scroll_owners(
		[c2],
		{411: btn},
		[reg_outer, reg_inner_at_bottom],
		{'SCROLL_UP': [_region_cand(410)], 'SCROLL_DOWN': [_region_cand(400)]},
		{'pixels_above': 0, 'pixels_below': 0},
		't1',
	)
	assert c2.context['scroll_owner'] == 'region:400'


def test_iframe_isolation_does_not_falsely_bind_to_outer_region_or_page():
	outer_doc = _node(1, '#document', node_type=NodeType.DOCUMENT_NODE, frame_id='main')
	outer_body = _node(2, 'body', parent=outer_doc, frame_id='main')
	outer_scroll = _node(500, 'div', parent=outer_body, frame_id='main')
	iframe = _node(501, 'iframe', parent=outer_scroll, frame_id='main')
	inner_doc = _node(502, '#document', parent=iframe, node_type=NodeType.DOCUMENT_NODE, frame_id='child')
	inner_btn = _node(503, 'button', parent=inner_doc, frame_id='child')

	reg_outer = ScrollRegion(
		key='region:500', backend_node_id=500, target_id='t1', document=1.0, scroll_top=0, scroll_height=1600, client_height=500
	)
	c_iframe = _offscreen_click(503, 'Embedded Action', 'below')
	bindings = _bind_offscreen_scroll_owners(
		[c_iframe],
		{503: inner_btn},
		[reg_outer],
		{'SCROLL_UP': [], 'SCROLL_DOWN': [_page_scroll_cand(), _region_cand(500)]},
		{'pixels_above': 0, 'pixels_below': 1000},
		't1',
	)
	assert bindings == []
	assert 'scroll_owner' not in c_iframe.context


def test_compact_questions_emits_owns_offscreen_and_fit_request_strips_it_before_candidates():
	c_target = Candidate(
		key='101',
		kind='element',
		index=101,
		role='button',
		name='杭州希尔顿酒店',
		context={'offscreen': 'below', 'scroll_owner': 'region:100'},
	)
	c_visible = Candidate(key='55', kind='element', index=55, role='button', name='价格排序')
	reg = ScrollRegion(
		key='region:100',
		backend_node_id=100,
		target_id='t1',
		document=1.0,
		scroll_top=0,
		scroll_height=2400,
		client_height=600,
	)
	obs = Observation(
		step=1,
		url='https://hotels.ctrip.com/list',
		title='Hotels',
		scroll={'y': 0, 'viewport_height': 800, 'page_height': 800, 'pixels_above': 0, 'pixels_below': 0},
		viewport_width=1280,
		viewport_height=800,
		visible_text='Hotels',
		links=[],
		candidates={
			'CLICK': [c_visible],
			'TYPE_TEXT': [],
			'SELECT': [],
			'SCROLL_UP': [],
			'SCROLL_DOWN': [_page_scroll_cand(), _region_cand(100, 'Hotel list')],
		},
		offscreen_clicks=[c_target],
		scroll_bindings=[ScrollBinding(target_key='101', scroll_key='region:100', direction='down')],
		scroll_regions=[reg],
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='fp1',
	)
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(
			objective='找到杭州希尔顿酒店并查看详情',
			completion='打开杭州希尔顿酒店页面',
			reason='查看酒店',
		),
		identity='id1',
		max_actions=15,
		started_step=1,
		start_url='https://hotels.ctrip.com/list',
		start_site='ctrip.com',
	)
	offered: list[Operation] = ['CLICK', 'SCROLL_DOWN', 'STEP_DONE', 'UNABLE']
	shared = decision.build_state(obs, run, '查找杭州希尔顿酒店', [], None)
	original = decision.build_questions(
		obs, run, offered, selected_targets={'CLICK': [c_visible, c_target], 'SCROLL_DOWN': obs.candidates['SCROLL_DOWN']}
	)
	wire = components.compact_questions(shared, original, {}, obs=obs, run=run)

	# Verify owns_offscreen appears in both scroll_down_target criteria and page.scroll_targets
	reg_crit = wire['scroll_down_target']['criteria']['region:100']
	assert 'owns_offscreen=["杭州希尔顿酒店"]' in reg_crit
	assert 'owns_offscreen' not in wire['scroll_down_target']['criteria']['page']
	scroll_targets = {t['key']: t for t in shared['page']['scroll_targets']}
	assert scroll_targets['region:100']['owns_offscreen'] == ['杭州希尔顿酒店']

	# Verify fit_request strips owns_offscreen and scroll_targets BEFORE trimming any actionable candidates
	full_size = decision.request_size(shared, wire, None, with_image=False)
	tight_limit = full_size - 40
	trimmed_state, trimmed_wire, new_size = components.fit_request(shared, wire, None, False, tight_limit)
	assert new_size < full_size
	assert 'scroll_targets' not in trimmed_state['page']
	assert 'owns_offscreen=' not in trimmed_wire['scroll_down_target']['criteria']['region:100']
	# Actionable CLICK candidate must still be intact
	assert '55' in trimmed_wire['click_target']['criteria']
	assert 'region:100' in trimmed_wire['scroll_down_target']['criteria']


async def test_real_chromium_binds_offscreen_targets_to_sidebar_region_and_page(jev_browser, httpserver):
	iframe_url = serve_page(
		httpserver,
		'/embedded-frame',
		"""
		<div style="height: 900px;">Frame top</div>
		<button id="iframe-btn">Deep Iframe Action</button>
		""",
	)
	url = serve_page(
		httpserver,
		'/split-scroll',
		f"""
		<style>
			body {{ margin: 0; font-family: sans-serif; }}
			.layout {{ display: flex; align-items: flex-start; }}
			#sidebar {{
				width: 280px;
				height: 360px;
				overflow-y: auto;
				border: 1px solid #999;
				padding: 12px;
			}}
			#main {{ flex: 1; padding: 12px; }}
			.spacer-side {{ height: 700px; }}
			.spacer-main {{ height: 900px; }}
		</style>
		<div class="layout">
			<aside id="sidebar" aria-label="Filter Sidebar">
				<h2>Filter Sidebar</h2>
				<button id="top-filter">Top Filter</button>
				<div class="spacer-side">Sidebar filler</div>
				<button id="deep-filter">Deep Sidebar Filter</button>
			</aside>
			<main id="main">
				<h1>Main Results</h1>
				<button id="top-result">Top Result</button>
				<iframe src="{iframe_url}" style="width: 300px; height: 120px; border: 1px solid #ccc;"></iframe>
				<div class="spacer-main">Main filler</div>
				<button id="deep-result">Deep Main Result</button>
			</main>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	obs = await observe(jev_browser, summary, JevSettings(), 1)

	non_page_down = [c for c in obs.candidates['SCROLL_DOWN'] if c.key != 'page']
	assert non_page_down, f'Expected a scrollable sidebar container in {obs.candidates["SCROLL_DOWN"]}'
	by_name = {c.name: c for c in obs.offscreen_clicks}
	assert 'Deep Sidebar Filter' in by_name, f'Expected offscreen sidebar button in {list(by_name)}'
	assert 'Deep Main Result' in by_name, f'Expected offscreen main button in {list(by_name)}'

	side_owner = by_name['Deep Sidebar Filter'].context.get('scroll_owner')
	main_owner = by_name['Deep Main Result'].context.get('scroll_owner')
	assert side_owner is not None and side_owner in {c.key for c in non_page_down}
	assert main_owner == 'page'
	if 'Deep Iframe Action' in by_name:
		assert by_name['Deep Iframe Action'].context.get('scroll_owner') not in {'page', side_owner}
	assert (
		ScrollBinding(target_key=by_name['Deep Sidebar Filter'].key, scroll_key=side_owner, direction='down')
		in obs.scroll_bindings
	)
	assert ScrollBinding(target_key=by_name['Deep Main Result'].key, scroll_key='page', direction='down') in obs.scroll_bindings
