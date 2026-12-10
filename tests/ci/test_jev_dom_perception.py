"""Regression tests for PR 2: external label[for] proxy, wrapper/overlay pruning, PUA/swatch/icon fidelity, and candidate budgeting."""

from __future__ import annotations

from browser_use import Tools
from browser_use.agent.jev import decision, pruning, state
from browser_use.agent.jev import state as jev_state
from browser_use.agent.jev.views import (
	Candidate,
	DelegateSubgoalParams,
	Handback,
	JevSettings,
	Observation,
	SubgoalRun,
)
from browser_use.dom.views import DOMRect, EnhancedDOMTreeNode, EnhancedSnapshotNode, NodeType
from tests.ci.jev_support import browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_executor import close_driver, start_stage

# V2 Pillar 1: Perceptual Fidelity (1A-1E)
# ---------------------------------------------------------------------------


async def test_label_for_hidden_radio_checkbox_is_indexed_without_duplicating_visible_inputs(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/label-for-hidden',
		"""
		<style>
			.hidden-zero { opacity: 0; position: absolute; width: 0; height: 0; margin: 0; }
			.hidden-none { display: none; }
			.opt { display: inline-block; padding: 6px 12px; border: 1px solid #ccc; cursor: pointer; }
		</style>
		<form>
			<div class="group">
				<input type="radio" id="r-all" name="comment" class="hidden-zero" checked />
				<label for="r-all" class="opt" id="lbl-all">所有人</label>
				<input type="radio" id="r-fans" name="comment" class="hidden-zero" />
				<label for="r-fans" class="opt" id="lbl-fans">我关注的人</label>
			</div>
			<div class="group">
				<input type="checkbox" id="c-hide" class="hidden-none" />
				<label for="c-hide" class="opt" id="lbl-hide">仅自己可见</label>
			</div>
			<div class="group">
				<input type="checkbox" id="c-vis" style="width:16px;height:16px" />
				<label for="c-vis" class="opt" id="lbl-vis">公开显示</label>
			</div>
		</form>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	clicks = obs.candidates['CLICK']
	radios = [c for c in clicks if c.role == 'radio']
	checkboxes = [c for c in clicks if c.role == 'checkbox']
	assert {c.name for c in radios} == {'所有人', '我关注的人'}
	assert next(c for c in radios if c.name == '所有人').states.get('checked') is True
	assert next(c for c in radios if c.name == '我关注的人').states.get('checked') is not True
	# Hidden display:none checkbox proxied via label[for], while visible c-vis is NOT duplicated by lbl-vis.
	assert [c.name for c in checkboxes if c.name == '仅自己可见'] == ['仅自己可见']
	vis_matches = [c for c in clicks if c.name == '公开显示']
	assert len(vis_matches) == 1
	assert vis_matches[0].tag == 'input'
	# Clicking the proxied label for "我关注的人" actually toggles the hidden native radio.
	fans_lbl = next(c for c in radios if c.name == '我关注的人')
	res = await Tools().registry.execute_action('click', {'index': fans_lbl.index}, browser_session=jev_browser)
	assert not res.error
	assert await browser_eval(jev_browser, "document.getElementById('r-fans').checked") is True


async def test_unlabeled_multi_child_delegated_container_dropped_while_single_child_icon_kept(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/delegated-container',
		"""
		<style>
			.panel { width: 620px; height: 240px; padding: 20px; border: 1px solid #ddd; cursor: pointer; }
			.icon-btn { width: 28px; height: 28px; display: inline-flex; align-items: center; justify-content: center; cursor: pointer; }
		</style>
		<div id="delegated-panel" class="panel" onclick="window.panelClicked = true">
			<div style="margin-bottom: 80px;">
				<button type="button" id="opt-a">所有人</button>
				<button type="button" id="opt-b">仅粉丝</button>
			</div>
			<div id="solo-icon" class="icon-btn" onclick="window.iconClicked = true">
				<svg width="16" height="16"><circle cx="8" cy="8" r="6"/></svg>
			</div>
		</div>
		<div id="clickable-card" style="width:240px;height:80px;cursor:pointer" onclick="window.cardClicked = true">
			<h3>文章标题</h3>
			<button type="button" id="card-like">点赞</button>
			<button type="button" id="card-save">收藏</button>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	ids = {summary.dom_state.selector_map[c.index].attributes.get('id') for c in obs.candidates['CLICK'] if c.index is not None}
	assert 'delegated-panel' not in ids
	assert {'opt-a', 'opt-b', 'solo-icon', 'clickable-card', 'card-like', 'card-save'} <= ids


async def test_pua_iconfont_glyph_stripped_so_title_and_aria_label_fallbacks_fire(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/iconfont-pua',
		"""
		<div role="toolbar">
			<a id="btn-bold" href="javascript:void(0)" title="加粗" onclick="window.b=1"><i>&#xe630;</i></a>
			<button id="btn-italic" type="button" aria-label="斜体"><span>&#xe631;</span></button>
			<button id="btn-mixed" type="button"><i>&#xe632;</i> 删除线</button>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	by_id = {
		summary.dom_state.selector_map[c.index].attributes.get('id'): c for c in obs.candidates['CLICK'] if c.index is not None
	}
	assert by_id['btn-bold'].name == '加粗'
	assert by_id['btn-italic'].name == '斜体'
	assert by_id['btn-mixed'].name == '删除线'
	assert by_id['btn-mixed'].risky_effect is None


async def test_multiline_wrapped_link_pruned_when_all_rects_occluded_and_kept_when_partially_visible(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/multiline-modal',
		"""
		<style>
			html, body { overflow: hidden; height: 600px; margin: 0; font-size: 16px; line-height: 24px; }
			.card-covered { position: absolute; left: 40px; top: 80px; width: 120px; }
			.card-partial { position: absolute; left: 40px; top: 340px; width: 140px; }
			#modal-backdrop { position: fixed; left: 20px; top: 20px; width: 300px; height: 335px; background: transparent; z-index: 15; }
			#modal-cover { position: fixed; left: 360px; top: 20px; width: 200px; height: 120px; background: white; z-index: 20; }
		</style>
		<div class="card-covered">
			<a id="covered-wrap" href="#covered">这是一段非常长而且会自动换行的背景笔记标题链接</a>
		</div>
		<div class="card-partial">
			<a id="partial-wrap" href="#partial">这是一段上半部分被遮挡但是下半部分清晰可见的多行链接</a>
		</div>
		<div id="modal-backdrop"></div>
		<div id="modal-cover" role="dialog" aria-label="Detail">
			<button id="modal-close">关闭</button>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	assert await browser_eval(jev_browser, "document.getElementById('covered-wrap').getClientRects().length") >= 2
	assert await browser_eval(jev_browser, "document.getElementById('partial-wrap').getClientRects().length") >= 2
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	raw_ids = {
		summary.dom_state.selector_map[c.index].attributes.get('id') for c in obs.candidates['CLICK'] if c.index is not None
	}
	assert {'covered-wrap', 'partial-wrap', 'modal-close'} <= raw_ids
	audit = {}
	filtered, stats = await pruning.prune_click_targets(jev_browser, summary, obs, maximum=200, audit=audit)
	kept_ids = {summary.dom_state.selector_map[c.index].attributes.get('id') for c in filtered if c.index is not None}
	assert 'modal-close' in kept_ids
	assert 'covered-wrap' not in kept_ids
	assert 'partial-wrap' in kept_ids
	assert stats['occluded'] >= 1


def test_candidate_element_surfaces_color_or_icon_hint_only_when_unnamed():
	swatch = Candidate(
		key='1610', kind='element', role='div', name='', context={'color': 'orange (#ff8800)', 'icon_hint': 'orange'}
	)
	icon = Candidate(key='1520', kind='element', role='div', name='', context={'icon_hint': 'dropdown'})
	named = Candidate(key='10', kind='element', role='button', name='保存', context={'icon_hint': 'save'})
	assert swatch.element() == '[1610] div "" color="orange (#ff8800)"'
	assert icon.element() == '[1520] div "" hint="dropdown"'
	assert named.element() == '[10] button "保存"'


# Wave A2: Candidate Recall, Binary-Search Budget, Icon Hints & Vision Escalation
# ---------------------------------------------------------------------------


def test_wave_a2_operation_href_strip_keeps_click_target_href_and_tab_href():
	link = Candidate(key='10', kind='element', role='link', name='详情', tag='a', href='https://example.org/item?token=abc')
	tab = Candidate(key='tab:1', kind='tab', role='tab', name='Docs', href='https://docs.example.org')
	assert 'https://example.org/item?token=abc' in link.element(include_href=True)
	assert 'https://example.org/item?token=abc' not in link.element(include_href=False)
	assert 'https://docs.example.org' in tab.element(include_href=False)

	obs = Observation(
		step=1,
		url='https://example.org',
		title='List',
		scroll={'y': 0, 'viewport_height': 800, 'page_height': 800, 'pixels_above': 0, 'pixels_below': 0},
		visible_text='List',
		links=[],
		candidates={'CLICK': [link, tab], 'TYPE_TEXT': [], 'SELECT': [], 'SCROLL_UP': [], 'SCROLL_DOWN': []},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='fp-href',
	)
	run = SubgoalRun(
		id='sg1',
		identity='id',
		params=DelegateSubgoalParams(objective='打开详情', completion='详情已打开', reason='查看'),
		max_actions=10,
		started_step=1,
		start_url='https://example.org',
		start_site='example.org',
	)
	q_full = decision.build_questions(obs, run, ['CLICK'], include_operation_href=True)
	q_compact = decision.build_questions(obs, run, ['CLICK'], include_operation_href=False)
	assert 'https://example.org/item?token=abc' in q_full['operation']['criteria']['CLICK']['current_targets'][0]
	assert 'https://example.org/item?token=abc' not in q_compact['operation']['criteria']['CLICK']['current_targets'][0]
	# Full href MUST remain intact inside click_target.criteria!
	assert 'https://example.org/item?token=abc' in q_compact['click_target']['criteria']['10']['element']


def test_wave_a2_newly_appeared_gating_and_bounded_vision_icon_quota():
	from browser_use.agent.jev.service import _newly_appeared_click_keys

	def make_obs(keys: list[str], *, url: str = 'https://example.org/p', scroll_y: int = 0) -> Observation:
		return Observation(
			step=1,
			url=url,
			title='T',
			scroll={'y': scroll_y, 'viewport_height': 800, 'page_height': 2000, 'pixels_above': scroll_y, 'pixels_below': 1200},
			visible_text='T',
			links=[],
			candidates={
				'CLICK': [Candidate(key=k, kind='element', role='button', name=f'Btn {k}') for k in keys],
				'TYPE_TEXT': [],
				'SELECT': [],
				'SCROLL_UP': [],
				'SCROLL_DOWN': [],
			},
			tabs=[],
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			fingerprint=f'fp-{len(keys)}-{scroll_y}',
		)

	run = SubgoalRun(
		id='sg1',
		identity='id',
		params=DelegateSubgoalParams(objective='点击菜单项', completion='菜单项已点击', reason='操作'),
		max_actions=10,
		started_step=1,
		start_url='https://example.org/p',
		start_site='example.org',
	)
	prev = make_obs([str(i) for i in range(1, 21)])
	# Popover opens: +4 items, 0 removed -> accepted
	popover = make_obs([str(i) for i in range(1, 25)])
	assert _newly_appeared_click_keys(prev, popover, run) == {'21', '22', '23', '24'}
	# Scrolled down -> rejected
	scrolled = make_obs([str(i) for i in range(1, 25)], scroll_y=300)
	assert _newly_appeared_click_keys(prev, scrolled, run) == set()
	# Modal close / tab switch: >10 removed -> rejected
	switched = make_obs([str(i) for i in range(15, 25)])
	assert _newly_appeared_click_keys(prev, switched, run) == set()

	# Vision icon boost is capped at _VISION_ICON_BOOST_QUOTA (20) and preserves named goal matches first
	goal_btn = Candidate(key='goal', kind='element', role='button', name='打开菜单')
	dialog_icons = [
		Candidate(key=f'd{i}', kind='element', role='button', name='', dialog_key='dlg1', context={'unlabeled': 'icon'})
		for i in range(5)
	]
	plain_icons = [
		Candidate(key=f'p{i}', kind='element', role='button', name='', context={'unlabeled': 'icon'}) for i in range(30)
	]
	filler_named = [Candidate(key=f'n{i}', kind='element', role='button', name=f'其他按钮{i}') for i in range(10)]
	targets = filler_named + plain_icons + dialog_icons + [goal_btn]
	ranked = decision.ranked_target_indices(targets, decision.subgoal_terms(run), vision=True)
	ranked_keys = [targets[i].key for i in ranked]
	assert ranked_keys[0] == 'goal'
	# All 5 dialog icons boosted ahead of filler_named, total boosted icons bounded to 20 (5 dialog + 15 plain)
	top_icons = [k for k in ranked_keys[:21] if k.startswith(('d', 'p'))]
	assert len(top_icons) == 20 and all(f'd{i}' in top_icons for i in range(5))


async def test_wave_a2_semantic_icon_hints_safe_allowlist_and_fixed_popover_not_pruned(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/wave-a2-dom',
		"""
		<div style="display:flex;gap:8px;margin-bottom:12px">
			<button id="b-poll" type="button" data-tooltip="投票" style="width:32px;height:32px"><svg width="16" height="16"></svg></button>
			<button id="b-topic" type="button" style="width:32px;height:32px"><svg width="16" height="16"><use xlink:href="#icon-topic"></use></svg></button>
			<button id="b-emo" type="button" style="width:32px;height:32px"><i class="woo-font--emoticon"></i></button>
			<button id="b-junk" type="button" class="woo-box-flex s7K4YLGp" style="width:32px;height:32px"><i class="forbidden-99"></i></button>
		</div>
		<div id="card" onclick="window.cardClicked=true" style="width:260px;height:140px;border:1px solid #ccc;padding:12px;position:relative">
			<a href="/author" style="display:inline-block;width:60px;height:20px">作者</a>
			<a href="/tag" style="display:inline-block;width:60px;height:20px">标签</a>
			<p>卡片主体文字区域</p>
		</div>
		<section id="media-card" onclick="window.mediaClicked=true" style="width:200px;height:220px;border:1px solid #aaa">
			<canvas width="180" height="160" style="display:block;width:180px;height:160px;background:#eef"></canvas>
			<a href="/u1" style="display:inline-block;width:60px;height:20px">博主</a>
			<button type="button" style="width:50px;height:20px">赞</button>
		</section>
		<div style="width:120px;height:40px;overflow:hidden;border:1px solid #999;margin-top:12px">
			<button id="fixed-btn" type="button" style="position:fixed;left:420px;top:240px;width:90px;height:32px">固定浮层按钮</button>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	clicks = obs.candidates['CLICK']
	hints = {c.context.get('icon_hint') for c in clicks if c.context.get('icon_hint')}
	assert '投票' in hints
	assert 'topic' in hints
	assert 'emoticon' in hints
	assert not any(bad in hints for bad in ('woo-box-flex', 's7K4YLGp', 'forbidden', 'forbidden-99'))
	# Clickable text card AND clickable media-only card (<85% inner control coverage) MUST be preserved!
	ids = {summary.dom_state.selector_map[c.index].attributes.get('id') for c in clicks if c.index is not None}
	assert {'card', 'media-card'} <= ids
	# Fixed-position button inside overflow:hidden ancestor MUST survive extended pruning!
	pruned, _ = await pruning.prune_click_targets(jev_browser, summary, obs, 50, enabled=True, budget_ms=500)
	assert any(c.name == '固定浮层按钮' for c in pruned)


async def test_wave_a2_loop_retry_refused_allows_single_vision_escalation(jev_browser, httpserver, tmp_path):
	from browser_use.agent.jev.views import DelegateSubgoalParamsSmart

	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		screenshot_policy='smart',
		body='<button type="button">图标按钮</button>',
	)
	try:
		p1 = DelegateSubgoalParamsSmart(
			objective='点击图标',
			completion='弹窗打开',
			reason='第一次尝试',
			screenshot_required=False,
			screenshot_reason='先纯文本',
		)
		# Simulate two consecutive text-only loop handbacks with the same goal
		executor.runs[-1].params = p1
		executor.runs[-1].vision = False
		executor.runs[-1].status = 'handed_back'
		executor.runs[-1].handback = Handback(reason='loop_repeat', detail='loop 1', step=2)
		run2 = executor.runs[-1].model_copy(update={'id': 'sg2', 'started_step': 3})
		executor.runs.append(run2)
		assert executor.active_run is None

		# Escalating from vision=False -> screenshot_required=True MUST be allowed once!
		escalated = DelegateSubgoalParamsSmart(
			objective='点击图标',
			completion='弹窗打开',
			reason='切视觉排查图标',
			review_note='纯文本无法区分图标位置，开启截图定位',
			screenshot_required=True,
			screenshot_reason='需要查看图标视觉外观',
		)
		res_ok = await executor.delegate(escalated, jev_browser)
		assert res_ok.error is None
		assert executor.active_run is not None and executor.active_run.vision is True

		# If the vision run ALSO loops, a subsequent retry MUST be refused!
		run3 = executor.active_run
		run3.status = 'handed_back'
		run3.handback = Handback(reason='loop_repeat', detail='loop 3', step=5)
		assert executor.active_run is None
		res_refused = await executor.delegate(escalated, jev_browser)
		assert res_refused.error is not None and 'loop twice' in res_refused.error
	finally:
		await close_driver(agent)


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


def test_risky_effect_exempts_strikethrough_labels_while_preserving_delete_and_custom_labels():
	from browser_use.agent.jev import rules

	for label in ('删除线', '删除线 (Ctrl+Shift+X)', '删除线S', '删除线样式', '删除线快捷键'):
		assert rules.risky_effect('button', label) is None
	assert rules.risky_effect('button', '删除') == 'delete'
	assert rules.risky_effect('button', '删除线路') == 'delete'
	assert rules.risky_effect('button', '确认删除') == 'delete'
	# Lexical exemption uses continue so custom extra_labels still match.
	assert rules.risky_effect('button', '删除线', extra_labels=['删除线']) == 'custom'


async def test_label_for_hidden_input_works_inside_same_origin_iframe_without_cross_doc_collision(jev_browser, httpserver):
	serve_page(
		httpserver,
		'/iframe-label-inner',
		"""
		<style>.hide-zero { opacity: 0; position: absolute; width: 0; height: 0; margin: 0; } .hide-none { display: none; } .opt { display: inline-block; padding: 6px 12px; cursor: pointer; }</style>
		<input type="checkbox" id="shared-opt" class="hide-zero" />
		<label for="shared-opt" id="inner-lbl" class="opt">帧内隐藏选项</label>
		<input type="checkbox" id="inner-none" class="hide-none" />
		<label for="inner-none" id="inner-none-lbl" class="opt">帧内无框选项</label>
		""",
	)
	url = serve_page(
		httpserver,
		'/iframe-label-outer',
		"""
		<style>.hide-zero { opacity: 0; position: absolute; width: 0; height: 0; margin: 0; } .opt { display: inline-block; padding: 6px 12px; cursor: pointer; }</style>
		<input type="checkbox" id="shared-opt" class="hide-zero" checked />
		<label for="shared-opt" id="outer-lbl" class="opt">外层隐藏选项</label>
		<iframe id="sub" src="/iframe-label-inner" style="width:320px;height:140px;border:1px solid #ccc"></iframe>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	checkboxes = {c.name: c for c in obs.candidates['CLICK'] if c.role == 'checkbox'}
	assert {'外层隐藏选项', '帧内隐藏选项', '帧内无框选项'} <= checkboxes.keys()
	assert checkboxes['外层隐藏选项'].states.get('checked') is True
	assert checkboxes['帧内隐藏选项'].states.get('checked') is not True
	# Clicking inner iframe label toggles ONLY the inner iframe checkbox, leaving outer untouched.
	res = await Tools().registry.execute_action('click', {'index': checkboxes['帧内隐藏选项'].index}, browser_session=jev_browser)
	assert not res.error
	assert (
		await browser_eval(jev_browser, "document.getElementById('sub').contentDocument.getElementById('shared-opt').checked")
		is True
	)
	assert await browser_eval(jev_browser, "document.getElementById('shared-opt').checked") is True


def test_drop_click_wrappers_propagates_risky_effect_to_non_layout_child_span_without_action_hint():
	child_main = _make_node('span', node_id=5102, rect=(10, 10, 40, 20), text='发送')
	child_hint = _make_node(
		'span', node_id=5103, attrs={'data-x': '1'}, rect=(50, 10, 80, 20), clickable=True, text='(Ctrl+Enter)'
	)
	btn = _make_node(
		'button',
		node_id=5101,
		attrs={'onclick': 'send()'},
		rect=(10, 10, 130, 24),
		clickable=True,
		listener=True,
		children=[child_main, child_hint],
	)
	nodes = {n.backend_node_id: n for n in (btn, child_hint)}
	btn_cand = _cand(btn, name='发送 (Ctrl+Enter)', role='button').model_copy(update={'risky_effect': 'send'})
	hint_cand = _cand(child_hint, name='(Ctrl+Enter)', role='span')
	kept = jev_state._drop_click_wrappers([btn_cand, hint_cand], nodes, viewport=(1280, 720), for_targets={})
	by_key = {c.key: c for c in kept}
	assert by_key['5101'].risky_effect == 'send'
	assert by_key['5103'].risky_effect == 'send'
	assert 'action_hint' not in by_key['5103'].context


async def test_pua_button_with_explicit_title_beats_social_class_hint(jev_browser, httpserver):
	from browser_use.agent.jev import rules

	assert rules.risky_effect('button', '删除', action_hint='like') == 'delete'
	assert rules.risky_effect('span', '275', action_hint='like') == 'like'
	url = serve_page(
		httpserver,
		'/pua-title-vs-social-hint',
		"""
		<button id="close-like" class="like-dialog-close" title="关闭"><i>&#xe60c;</i></button>
		<button id="delete-like" class="like-btn" title="删除"><i>&#xe60c;</i></button>
		<span id="like-count" class="like-wrapper" style="cursor:pointer" onclick="void 0">275</span>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	nodes = summary.dom_state.selector_map
	by_id = {nodes[c.index].attributes.get('id'): c for c in obs.candidates['CLICK'] if c.index is not None}
	assert by_id['close-like'].name == '关闭'
	assert by_id['close-like'].context.get('action_hint') is None
	assert by_id['close-like'].risky_effect is None
	assert by_id['delete-like'].name == '删除'
	assert by_id['delete-like'].context.get('action_hint') is None
	assert by_id['delete-like'].risky_effect == 'delete'
	assert by_id['like-count'].context.get('action_hint') == 'like'
	assert by_id['like-count'].risky_effect == 'like'
