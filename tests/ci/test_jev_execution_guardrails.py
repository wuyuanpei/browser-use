"""Regression tests for Jev execution guardrails, alignment hardening, loop detection, and collection."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock

from browser_use.agent.jev import decision, prompts, rules, state
from browser_use.agent.jev.service import JevExecutor, _action_cycle, _carousel_indicator, _intent_target, _repeated_intent
from browser_use.agent.jev.views import (
	ActionRecord,
	Candidate,
	DelegateSubgoalParams,
	Observation,
	SubgoalRun,
)
from browser_use.agent.views import ActionResult
from browser_use.browser.views import BrowserStateSummary
from browser_use.dom.views import DOMRect, EnhancedDOMTreeNode, EnhancedSnapshotNode, NodeType, SimplifiedNode
from tests.ci.jev_support import FakeJev, browser_eval
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_alignment import native_summary, viewport
from tests.ci.test_jev_executor import close_driver, routed, start_stage


def _make_node(
	tag: str,
	*,
	node_id: int,
	rect: tuple[float, float, float, float] = (0, 0, 20, 20),
	children: list[EnhancedDOMTreeNode] | None = None,
) -> EnhancedDOMTreeNode:
	dom_rect = DOMRect(x=rect[0], y=rect[1], width=rect[2], height=rect[3])
	snap = EnhancedSnapshotNode(
		is_clickable=False,
		cursor_style=None,
		bounds=dom_rect,
		clientRects=dom_rect,
		scrollRects=None,
		computed_styles={},
		paint_order=None,
		stacking_contexts=None,
	)
	node = EnhancedDOMTreeNode(
		node_id=node_id,
		backend_node_id=node_id,
		node_type=NodeType.ELEMENT_NODE,
		node_name=tag.upper(),
		node_value='',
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
		parent_node=None,
		children_nodes=[],
		ax_node=None,
		snapshot_node=snap,
		has_js_click_listener=False,
	)
	if children:
		node.children_nodes = list(children)
		for child in node.children_nodes:
			child.parent_node = node
	return node


# ---------------------------------------------------------------------------
# Pre-dispatch verification & matrix fingerprint multiplicity
# ---------------------------------------------------------------------------


async def test_dispatch_allows_editable_and_checkbox_clicks_while_still_blocking_recycled_buttons(
	jev_browser, httpserver, tmp_path
):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<ul><li><input id="cb" type="checkbox" value="on" /><span>同意服务协议</span></li></ul>
		<div id="ed" role="textbox" contenteditable="true" style="width:300px;height:100px;border:1px solid #ccc">已输入的正文内容</div>
		<button id="btn" type="button">保存</button>
		""",
	)
	FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': '同意服务协议'},
			{'operation': 'CLICK', 'target': '已输入的正文内容'},
			{'operation': 'CLICK', 'target': '保存'},
		],
	)
	try:
		# 1. Checkbox named from row text with value="on" must NOT be discarded as text-changed.
		assert (await routed(agent, execute=False)).model_output is not None
		assert await executor.on_dispatch(agent) is None
		assert executor.pending_record is not None and executor.pending_record.status == 'dispatched'
		await executor.on_executed(agent, [ActionResult()])
		# 2. Editable rich-text div whose innerText changes before dispatch must NOT be discarded.
		assert (await routed(agent, execute=False)).model_output is not None
		await browser_eval(jev_browser, "document.getElementById('ed').textContent = '完全不同的草稿内容'")
		assert await executor.on_dispatch(agent) is None
		assert executor.pending_record is not None and executor.pending_record.status == 'dispatched'
		await executor.on_executed(agent, [ActionResult()])
		# 3. Negative safety: a button whose label genuinely mutates ("保存" -> "删除") MUST still be discarded.
		assert (await routed(agent, execute=False)).model_output is not None
		await browser_eval(
			jev_browser, "document.getElementById('btn').textContent = '删除'; document.getElementById('btn').title = '\ue630'"
		)
		err = await executor.on_dispatch(agent)
		assert err is not None and err.error and err.error.startswith('The click target text changed')
	finally:
		await close_driver(agent)


def test_meaningful_fingerprint_distinguishes_unlabeled_matrix_checkbox_and_radio_counts():
	def make_obs(text: str, clicks: list[Candidate]) -> Observation:
		return Observation(
			step=1,
			url='https://example.org/survey',
			title='Survey',
			scroll={'y': 0},
			visible_text=text,
			links=[],
			candidates={'CLICK': clicks},
			tabs=[],
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			fingerprint='fp',
		)

	obs_one = make_obs(
		'在线 101',
		[
			Candidate(key='1', kind='element', role='checkbox', name='', states={'checked': True}),
			Candidate(key='2', kind='element', role='checkbox', name='', states={'checked': False}),
			Candidate(key='3', kind='element', role='checkbox', name='', states={'checked': False}),
		],
	)
	obs_two = make_obs(
		'在线 101',
		[
			Candidate(key='1', kind='element', role='checkbox', name='', states={'checked': True}),
			Candidate(key='2', kind='element', role='checkbox', name='', states={'checked': True}),
			Candidate(key='3', kind='element', role='checkbox', name='', states={'checked': False}),
		],
	)
	obs_counter_only = make_obs(
		'在线 102',
		[
			Candidate(key='1', kind='element', role='checkbox', name='', states={'checked': True}),
			Candidate(key='2', kind='element', role='checkbox', name='', states={'checked': False}),
			Candidate(key='3', kind='element', role='checkbox', name='', states={'checked': False}),
		],
	)
	assert state.meaningful_fingerprint(obs_one) != state.meaningful_fingerprint(obs_two)
	assert state.meaningful_fingerprint(obs_one) == state.meaningful_fingerprint(obs_counter_only)

	radio_a = make_obs(
		'Matrix',
		[
			Candidate(
				key='1',
				kind='element',
				role='radio',
				name='',
				states={'checked': True},
				context={'table_row': 'Q1', 'table_column': '满意'},
			),
			Candidate(
				key='2',
				kind='element',
				role='radio',
				name='',
				states={'checked': False},
				context={'table_row': 'Q1', 'table_column': '不满意'},
			),
		],
	)
	radio_b = make_obs(
		'Matrix',
		[
			Candidate(
				key='1',
				kind='element',
				role='radio',
				name='',
				states={'checked': False},
				context={'table_row': 'Q1', 'table_column': '满意'},
			),
			Candidate(
				key='2',
				kind='element',
				role='radio',
				name='',
				states={'checked': True},
				context={'table_row': 'Q1', 'table_column': '不满意'},
			),
		],
	)
	assert state.meaningful_fingerprint(radio_a) != state.meaningful_fingerprint(radio_b)


# ---------------------------------------------------------------------------
# Risky action & Enter-key safety guardrails
# ---------------------------------------------------------------------------


def test_risky_effect_excludes_settings_suffixes_while_guarding_real_submissions():
	for safe_label in ('发布设置', '发送设置', '发布权限', '发布规则', 'publish settings', 'send options', 'payment config'):
		assert rules.risky_effect('button', safe_label) is None, safe_label
	assert rules.risky_effect('button', '发布') == 'publish'
	assert rules.risky_effect('button', '发布草稿') == 'publish'
	assert rules.risky_effect('button', '发布文章') == 'publish'
	assert rules.risky_effect('button', '发送') == 'send'
	assert rules.risky_effect('button', '发送邮件') == 'send'
	assert rules.risky_effect('button', '删除记录') == 'delete'
	assert rules.risky_effect('button', '删除历史') == 'delete'
	assert rules.risky_effect('button', 'publish now') == 'publish'


def test_risky_effect_never_exempts_delete_settings_or_rules():
	for destructive in ('删除配置', '删除规则', '删除设置', 'Delete rules', 'delete config', 'delete settings'):
		assert rules.risky_effect('button', destructive) == 'delete', destructive
	for safe_label in ('发布设置', '发送选项', 'publish settings', 'send options'):
		assert rules.risky_effect('button', safe_label) is None, safe_label


def test_enter_effect_allows_multiline_document_editors_while_guarding_compact_chat():
	send_btn = Candidate(key='99', kind='element', role='button', name='发送', risky_effect='send')
	iframe_body = Candidate(
		key='1',
		kind='element',
		role='textbox',
		name='iframe body',
		tag='body',
		editable=True,
		rich_text=True,
		rect={'x': 0, 'y': 0, 'w': 600, 'h': 100},
	)
	tall_email_div = Candidate(
		key='2',
		kind='element',
		role='textbox',
		name='正文',
		tag='div',
		editable=True,
		rich_text=True,
		rect={'x': 0, 'y': 0, 'w': 600, 'h': 260},
	)
	compact_chat = Candidate(
		key='3',
		kind='element',
		role='textbox',
		name='输入消息',
		tag='div',
		editable=True,
		rich_text=True,
		rect={'x': 0, 'y': 0, 'w': 400, 'h': 48},
	)
	assert rules.enter_effect(iframe_body, [send_btn]) is None
	assert rules.enter_effect(tall_email_div, [send_btn]) is None
	assert rules.enter_effect(compact_chat, [send_btn]) == ('send', send_btn)


# ---------------------------------------------------------------------------
# Snapshot alignment hardening & deferred screenshot tolerance
# ---------------------------------------------------------------------------


async def test_capture_deferred_screenshot_allows_counter_only_drift_and_rejects_real_drift(monkeypatch):
	base = viewport(text='Title\n00:01 / 01:30\nBody')
	tick = viewport(text='Title\n00:02 / 01:30\nBody')
	mutated = viewport(text='Title\n00:02 / 01:30\nCompletely new modal')
	browser = Mock()
	browser.agent_focus_target_id = 'tab'
	browser.take_screenshot = AsyncMock(return_value=b'jpg-bytes')
	summary = native_summary()
	summary.jev_viewport = base

	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[tick, tick]))
	encoded = await state.capture_deferred_screenshot(browser, summary, include_regions=True)
	assert encoded is not None and len(encoded) > 0

	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[tick, mutated]))
	assert await state.capture_deferred_screenshot(browser, summary, include_regions=True) is None


async def test_capture_aligned_state_rereads_fresh_before_after_same_doc_settle(monkeypatch):
	v0 = viewport(text='Loading...')
	v1 = viewport(text='Half-hydrated')
	v2 = viewport(text='Settled content')
	v3 = viewport(text='Settled content')
	read = AsyncMock(side_effect=[v0, v1, v2, v3])
	sleeps: list[float] = []

	async def fake_sleep(delay: float):
		sleeps.append(delay)

	monkeypatch.setattr(state, 'read_visible_text', read)
	monkeypatch.setattr(state.asyncio, 'sleep', fake_sleep)
	browser = Mock()
	s1, s2 = native_summary(), native_summary()
	browser.get_browser_state_summary = AsyncMock(side_effect=[s1, s2])
	result = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='enforce')
	assert result is s2
	assert read.await_count == 4
	assert sleeps == [0.25]


async def test_alignment_ignores_title_marquee_and_center_scroll_height_but_keeps_none_distinction(monkeypatch):
	b1 = {**viewport(text='Inbox\nMail 1'), 'title': '您有1封新邮件', 'centerScroll': [120, 800]}
	a1 = {**viewport(text='Inbox\nMail 1'), 'title': '封新邮件 您有1', 'centerScroll': [120, 1400]}
	# _alignment preserves title and strips only scrollHeight-dependent remaining centerScroll distance.
	assert state._alignment({**b1, 'title': 'Inbox'}) == state._alignment({**a1, 'title': 'Inbox'})
	assert state._alignment(b1) != state._alignment(a1)
	assert state._alignment({**b1, 'centerScroll': None}) != state._alignment({**b1, 'centerScroll': [0, 500]})
	# Safe cyclic marquee & badge counter titles pass _counter_only_text_drift (and capture_aligned_state / deferred screenshot).
	comp = state._alignment_attempt(1, b1, a1, a1['url'])
	assert state._counter_only_text_drift(b1, a1, comp) is True
	assert state._deferred_screenshot_aligned(b1, a1) is True
	for t_old, t_new, allowed in [
		('(1) 收件箱', '(2) 收件箱', True),
		('(99+) Inbox', 'Inbox', True),
		('（1）收件箱', '（2）收件箱', True),
		('1234', '3412', False),
		('USD CNY', 'CNY USD', False),
		('收件箱', '已发送', False),
	]:
		assert state._safe_title_drift(t_old, t_new) is allowed
	# Empty or purely numeric page text must not allow title drift (prevents wizard/canvas page transitions).
	empty_old = {**b1, 'text': '   ', 'title': '(1) Sheet'}
	empty_new = {**b1, 'text': '   ', 'title': '(2) Sheet'}
	assert (
		state._counter_only_text_drift(empty_old, empty_new, state._alignment_attempt(1, empty_old, empty_new, empty_new['url']))
		is False
	)


async def test_alignment_safe_links_and_rejects_unrelated_carousel_link_churn(monkeypatch):
	l_old = [{'text': '12 条评论', 'url': 'https://example.org/p/1'}]
	l_new = [{'text': '13 条评论', 'url': 'https://example.org/p/1'}]
	l_retarget = [{'text': '12 条评论', 'url': 'https://example.org/p/1?id=2'}]
	assert state._safe_links_equivalent(l_old, l_new) is True
	assert state._safe_links_equivalent(l_old, l_retarget) is False

	v_a = {**viewport(text='Post\n12 条评论'), 'links': l_old}
	v_b = {**viewport(text='Post\n13 条评论'), 'links': l_new}
	read_ok = AsyncMock(side_effect=[v_a, v_b])
	monkeypatch.setattr(state, 'read_visible_text', read_ok)
	browser = Mock()
	s1 = native_summary()
	browser.get_browser_state_summary = AsyncMock(return_value=s1)
	res = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='record')
	assert res is s1 and res.screenshot == 'png' and not res.jev_screenshot_deferred and read_ok.await_count == 2

	# Rotating unrelated links/text in enforce mode must be rejected (no unsafe ambient carousel bypass).
	ad1 = {**viewport(text='Main\nAd A\nLine 2'), 'links': [{'text': 'Ad A', 'url': 'https://example.org/ad1'}]}
	ad2 = {**viewport(text='Main\nAd B\nLine 2'), 'links': [{'text': 'Ad B', 'url': 'https://example.org/ad2'}]}
	read_ad = AsyncMock(side_effect=[ad1, ad2, ad2, ad1])
	sleep_mock = AsyncMock()
	monkeypatch.setattr(state, 'read_visible_text', read_ad)
	monkeypatch.setattr(state.asyncio, 'sleep', sleep_mock)
	browser.get_browser_state_summary = AsyncMock(side_effect=[native_summary(), native_summary()])
	res2 = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='enforce')
	assert isinstance(res2, state.UnalignedState) and read_ad.await_count == 4 and sleep_mock.await_count == 1

	# Cross-document retry must NOT sleep or perform a 4th read.
	doc1 = {**viewport(text='Page 1'), 'document': 1}
	doc2 = {**viewport(text='Page 2'), 'document': 2}
	read_cross = AsyncMock(side_effect=[doc1, doc2, doc2])
	sleep_cross = AsyncMock()
	monkeypatch.setattr(state, 'read_visible_text', read_cross)
	monkeypatch.setattr(state.asyncio, 'sleep', sleep_cross)
	s_cross = native_summary()
	browser.get_browser_state_summary = AsyncMock(side_effect=[native_summary(), s_cross])
	res_cross = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='enforce')
	assert res_cross is s_cross and read_cross.await_count == 3 and sleep_cross.await_count == 0


# ---------------------------------------------------------------------------
# Digit-normalized loop detection, discard cap & 2-pass input literal resolver
# ---------------------------------------------------------------------------


def test_progress_state_key_and_loop_detection_invariants():
	def make_obs(text: str, *, val: str = '', url: str = 'https://example.org/p') -> Observation:
		return Observation(
			step=1,
			url=url,
			title='视频播放 00:01',
			scroll={'y': 0, 'viewport_height': 800, 'page_height': 800, 'pixels_above': 0, 'pixels_below': 0},
			visible_text=text,
			links=[],
			candidates={
				'CLICK': [Candidate(key='1', kind='element', role='textbox', name='数量', value=val, editable=True)],
				'TYPE_TEXT': [],
				'SELECT': [],
				'SCROLL_UP': [],
				'SCROLL_DOWN': [],
			},
			tabs=[],
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			fingerprint='fp',
		)

	o1 = make_obs('播放中 00:01 / 05:00', val='1')
	o2 = make_obs('播放中 00:02 / 05:00', val='1')
	o3 = make_obs('播放中 00:02 / 05:00', val='2')
	assert state.progress_state_key(o1) == state.progress_state_key(o2)
	assert state.progress_state_key(o2) != state.progress_state_key(o3)

	def rec(n: int, sig: str, sb: str, sa: str, pb: str, pa: str, *, key: str = '10') -> ActionRecord:
		return ActionRecord(
			n=n,
			step=n,
			run_id='sg1',
			operation='CLICK',
			target_key=key,
			bu_action={'click': {'index': int(key)}},
			fingerprint_before=f'fp-{n}',
			url_before='https://example.org/p',
			state_before=sb,
			state_after=sa,
			progress_before=pb,
			progress_after=pa,
			target_signature=sig,
			status='executed_ok',
		)

	cyc = [
		rec(1, 'button|A', 's1', 's2', 'pA', 'pB', key='1'),
		rec(2, 'button|B', 's2', 's3', 'pB', 'pA', key='2'),
		rec(3, 'button|A', 's3', 's4', 'pA', 'pB', key='3'),
		rec(4, 'button|B', 's4', 's5', 'pB', 'pA', key='4'),
	]
	assert _action_cycle(cyc) == 2

	pag = [
		rec(1, 'button|下一页', 'page1', 'page2', 'pSame', 'pSame', key='1'),
		rec(2, 'button|下一页', 'page2', 'page3', 'pSame', 'pSame', key='2'),
		rec(3, 'button|下一页', 'page3', 'page4', 'pSame', 'pSame', key='3'),
		rec(4, 'button|下一页', 'page4', 'page5', 'pSame', 'pSame', key='4'),
	]
	assert _action_cycle(pag) is None

	tick_clicks = [
		rec(1, 'button|打开菜单', 's1', 's2', 'pA', 'pA', key='1'),
		rec(2, 'button|打开菜单', 's2', 's3', 'pA', 'pA', key='2'),
		rec(3, 'button|打开菜单', 's3', 's4', 'pA', 'pA', key='3'),
	]
	assert len(_repeated_intent(tick_clicks, 'CLICK', 'button|打开菜单', None, target_name='打开菜单')) == 3
	assert _repeated_intent(tick_clicks, 'CLICK', 'button|打开菜单', None, target_name='撤销') == []
	assert _repeated_intent(tick_clicks, 'CLICK', 'button|打开菜单', None, target_name='>') == []

	row1 = Candidate(key='10', kind='element', role='button', name='删除', context={'row': '第1行', 'item_position': '1 of 5'})
	row2 = Candidate(key='11', kind='element', role='button', name='删除', context={'row': '第2行', 'item_position': '2 of 5'})
	assert _intent_target(row1) != _intent_target(row2)


def test_resolve_input_literal_strict_two_pass_and_unique_nearby():
	start_year = Candidate(
		key='1',
		kind='element',
		role='textbox',
		name='',
		placeholder='开始年份',
		editable=True,
		context={'field_hint': 'advanced-search-year-start'},
	)
	end_year = Candidate(
		key='2',
		kind='element',
		role='textbox',
		name='',
		placeholder='结束年份',
		editable=True,
		context={'field_hint': 'advanced-search-year-end'},
	)
	assert decision.resolve_input_literal('语言检索范围=中文', start_year, [start_year, end_year]) is None
	assert (
		decision.resolve_input_literal('语言检索范围=中文; 开始年份=2020; 结束年份=2025', start_year, [start_year, end_year])
		== '2020'
	)

	recip = Candidate(key='3', kind='element', role='textbox', name='收件人', editable=True)
	assert decision.resolve_input_literal('收件人追加字符=;', recip, [recip]) is None

	f_unique = Candidate(key='4', kind='element', role='textbox', name='', editable=True, context={'nearby_text': '联系邮箱'})
	f_other = Candidate(key='5', kind='element', role='textbox', name='', editable=True, context={'nearby_text': '联系电话'})
	assert decision.resolve_input_literal('联系邮箱=a@b.com', f_unique, [f_unique, f_other]) == 'a@b.com'

	f_dup1 = Candidate(key='6', kind='element', role='textbox', name='', editable=True, context={'nearby_text': '时间范围'})
	f_dup2 = Candidate(key='7', kind='element', role='textbox', name='', editable=True, context={'nearby_text': '时间范围'})
	assert decision.resolve_input_literal('时间范围=2025', f_dup1, [f_dup1, f_dup2]) is None

	f_hyphen = Candidate(key='8', kind='element', role='textbox', name='', editable=True, context={'row': '-'})
	assert decision.resolve_input_literal('start-date=2025-01-01', f_hyphen, [f_hyphen, f_other]) is None


async def test_precheck_discard_cap_hands_back_after_three_discards(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(jev_browser, httpserver, tmp_path, body='<button>OK</button>')
	try:
		run = executor.runs[-1]
		obs = Observation(
			step=1,
			url=run.start_url,
			title='T',
			scroll={'y': 0, 'viewport_height': 800, 'page_height': 800, 'pixels_above': 0, 'pixels_below': 0},
			visible_text='OK',
			links=[],
			candidates={'CLICK': [], 'TYPE_TEXT': [], 'SELECT': [], 'SCROLL_UP': [], 'SCROLL_DOWN': []},
			tabs=[],
			can_go_back=False,
			is_pdf=False,
			state_error=None,
			fingerprint='fp',
		)
		for i in range(1, 3):
			run.actions.append(
				ActionRecord(
					n=i,
					step=i,
					run_id=run.id,
					operation='CLICK',
					bu_action={'click': {'index': 1}},
					fingerprint_before='fp',
					url_before=run.start_url,
					status='discarded',
				)
			)
		assert executor._precheck(run, obs) is None
		run.actions.append(
			ActionRecord(
				n=3,
				step=3,
				run_id=run.id,
				operation='CLICK',
				bu_action={'click': {'index': 1}},
				fingerprint_before='fp',
				url_before=run.start_url,
				status='discarded',
			)
		)
		stop = executor._precheck(run, obs)
		assert stop is not None and stop[0] == 'observation_changed'
	finally:
		await close_driver(agent)


# ---------------------------------------------------------------------------
# Vision rejection scoping, COLLECT applied status, media stub & prompt grounding
# ---------------------------------------------------------------------------


def test_disable_vision_keeps_400_422_request_scoped_after_prior_success():
	run = SubgoalRun(
		id='sg1',
		identity='id',
		params=DelegateSubgoalParams(objective='查看页面', completion='完成', reason='test'),
		max_actions=5,
		started_step=1,
		start_url='https://example.org',
		start_site='example.org',
	)
	stub = SimpleNamespace(
		step=2,
		_vision_disabled=None,
		_vision_succeeded_once=True,
		trace=Mock(),
		usage=Mock(),
	)
	JevExecutor._disable_vision(cast(JevExecutor, stub), run, 400)
	assert stub._vision_disabled is None
	stub.usage.record_vision_rejection.assert_called_once_with(400, 2, disable=False)

	# Without prior vision success, HTTP 400 disables vision for the task.
	stub_fresh = SimpleNamespace(
		step=2,
		_vision_disabled=None,
		_vision_succeeded_once=False,
		trace=Mock(),
		usage=Mock(),
	)
	JevExecutor._disable_vision(cast(JevExecutor, stub_fresh), run, 400)
	assert stub_fresh._vision_disabled == {'status': 400, 'step': 2, 'run_id': 'sg1'}
	stub_fresh.usage.record_vision_rejection.assert_called_once_with(400, 2, disable=True)


async def test_collect_marks_applied_only_when_new_capture_saved(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(jev_browser, httpserver, tmp_path, body='<p>Fresh evidence body</p>')
	try:
		run = executor.runs[-1]
		# 1. New capture saved -> metadata={'saved_new': True} -> record.capture_saved=True -> applied=True
		rec_new = ActionRecord(
			n=1,
			step=executor.step,
			run_id=run.id,
			operation='COLLECT',
			bu_action={'collect_page': {}},
			fingerprint_before='fp',
			url_before=run.start_url,
			status='dispatched',
		)
		executor._source = 'system1'
		executor.pending_record = rec_new
		await executor.on_executed(
			agent, [ActionResult(long_term_memory='Saved', metadata={'capture_id': 'c1', 'saved_new': True})]
		)
		assert rec_new.status == 'executed_ok'
		assert rec_new.capture_saved is True

		# 2. Duplicate capture (no saved_new metadata) -> capture_saved remains False
		rec_dup = ActionRecord(
			n=2,
			step=executor.step,
			run_id=run.id,
			operation='COLLECT',
			bu_action={'collect_page': {}},
			fingerprint_before='fp',
			url_before=run.start_url,
			status='dispatched',
		)
		executor.pending_record = rec_dup
		await executor.on_executed(agent, [ActionResult(long_term_memory='Already saved')])
		assert rec_dup.status == 'executed_ok'
		assert rec_dup.capture_saved is False
	finally:
		await close_driver(agent)


def _media_page(*children: SimplifiedNode) -> BrowserStateSummary:
	summary = native_summary()
	summary.dom_state._root = SimplifiedNode(original_node=_make_node('div', node_id=500), children=list(children))
	return summary


def test_visible_media_uses_original_bounds_and_filters_hidden_background_and_small_nodes():
	video = SimplifiedNode(_make_node('video', node_id=501, rect=(0, 0, 160, 120)), [])
	summary = _media_page(video)
	assert JevExecutor._detect_media_stub(summary, '轮播图集 1/10') == {'has_video': True, 'carousel_indicator': '1/10'}
	video.original_node.absolute_position = None
	assert JevExecutor._detect_media_stub(summary, '') == {'has_video': True}
	video.original_node.is_visible = False
	assert JevExecutor._detect_media_stub(summary, '') is None
	video.original_node.is_visible = True
	video.excluded_by_parent = True
	assert JevExecutor._detect_media_stub(summary, '') is None
	video.excluded_by_parent = False
	video.ignored_by_paint_order = True
	assert JevExecutor._detect_media_stub(summary, '') is None
	video.ignored_by_paint_order = False
	video.original_node.snapshot_node = None
	assert JevExecutor._detect_media_stub(summary, '') is None
	video.original_node.absolute_position = DOMRect(0, 0, 159, 120)
	assert JevExecutor._detect_media_stub(summary, '') is None

	images = [SimplifiedNode(_make_node('img', node_id=i, rect=(0, 0, 200, 200)), []) for i in range(3)]
	assert JevExecutor._detect_media_stub(_media_page(*images), '') == {'large_images': 3}
	images[0].original_node.is_visible = False
	assert JevExecutor._detect_media_stub(_media_page(*images), '') is None


def test_visible_media_inside_a_suppressed_card_and_compact_gallery_counter():
	video = SimplifiedNode(_make_node('video', node_id=30, rect=(0, 0, 400, 300)), [])
	wrapper = SimplifiedNode(_make_node('div', node_id=29), [video], excluded_by_parent=True)
	assert JevExecutor._detect_media_stub(_media_page(wrapper), '') == {'has_video': True}
	wrapper.ignored_by_paint_order = True
	assert JevExecutor._detect_media_stub(_media_page(wrapper), '') is None
	assert _carousel_indicator('正文\n1/6\n作者', gallery_size=6) == '1/6'
	for text in ('1/10', '1/3', '1/6日', '2026/1/6', '第 1/6 页'):
		assert _carousel_indicator(text, gallery_size=6) is None
	assert _carousel_indicator('1/6') is None


def test_carousel_requires_a_label_or_unambiguous_counter():
	summary = _media_page()
	assert JevExecutor._detect_media_stub(summary, '相册\n2 / 8\n其他') == {'carousel_indicator': '2 / 8'}
	assert JevExecutor._detect_media_stub(summary, '轮播图 2/8') == {'carousel_indicator': '2/8'}
	assert JevExecutor._detect_media_stub(summary, '笔记标题 1/10 #好物', verified=False) == {'carousel_indicator': '1/10'}
	for text in ('1/10', '2026/1/10', '1/10日', '1/3', '4/5分', '1/3杯', '2/5星', '第 1/5 页', '图片 8/4', '正文'):
		assert JevExecutor._detect_media_stub(summary, text) is None, text


async def test_wave4_media_is_trace_only(tmp_path, monkeypatch):
	from tests.ci.test_jev_finish_evidence import events, offline_agent
	from tests.ci.test_jev_research import observation

	agent = offline_agent(tmp_path, monkeypatch)
	ex = agent._jev
	assert ex is not None
	try:
		page = _media_page(SimplifiedNode(_make_node('video', node_id=501, rect=(0, 0, 400, 300)), []))
		ex._routed_observation = page
		ex.last_observation = observation(page.url, '一段正文')
		ex.last_observation.step = ex.step
		result = await ex.collect(agent.browser_session)
		assert not result.is_done
		(record,) = ex.captures.records
		assert record.summary == record.text == '一段正文'
		assert 'media_stub' not in ex.captures.path(record).read_text(encoding='utf-8')
		assert 'media_stub' not in record.model_dump()
		assert events(tmp_path, 'capture')[0]['media_stub'] == {'has_video': True}
	finally:
		await close_driver(agent)


def test_unlocked_prompts_include_exact_count_and_provenance_rules():
	assert 'at most N qualifying items' in prompts.ANSWER_PROMPT
	assert 'search-page aggregate' in prompts.SUMMARY_PROMPT
	assert 'search-page aggregate' in prompts.COLLECTION_EVIDENCE_PROMPT


def test_wave_b_form_multiline_editor_exempts_enter_while_compact_chat_guards_send():
	from browser_use.agent.jev.service import JevExecutor

	send_btn = Candidate(key='90', kind='element', role='button', name='发送', risky_effect='send', is_submit=True, form_key='f1')
	pub_btn = Candidate(
		key='91', kind='element', role='button', name='发布', risky_effect='publish', is_submit=True, form_key='f1'
	)
	tall_ta = Candidate(
		key='1',
		kind='element',
		role='textbox',
		name='正文',
		tag='textarea',
		editable=True,
		form_key='f1',
		rect={'x': 0, 'y': 0, 'w': 600, 'h': 180},
	)
	tall_rt = Candidate(
		key='2',
		kind='element',
		role='textbox',
		name='文章正文',
		tag='div',
		editable=True,
		rich_text=True,
		form_key='f1',
		rect={'x': 0, 'y': 0, 'w': 600, 'h': 180},
	)
	short_chat_ta = Candidate(
		key='3',
		kind='element',
		role='textbox',
		name='聊天输入',
		tag='textarea',
		editable=True,
		form_key='f1',
		rect={'x': 0, 'y': 0, 'w': 400, 'h': 44},
	)
	obs = Observation(
		step=1,
		url='https://example.org/compose',
		title='Compose',
		scroll={'y': 0, 'viewport_height': 800, 'page_height': 800, 'pixels_above': 0, 'pixels_below': 0},
		visible_text='Compose',
		links=[],
		candidates={
			'CLICK': [send_btn, pub_btn],
			'TYPE_TEXT': [tall_ta, tall_rt, short_chat_ta],
			'SELECT': [],
			'SCROLL_UP': [],
			'SCROLL_DOWN': [],
		},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='fp-form',
	)
	assert rules.enter_effect(tall_ta, [send_btn, pub_btn]) is None
	assert rules.enter_effect(tall_rt, [send_btn, pub_btn]) is None
	assert JevExecutor._enter_is_submit(obs, tall_ta) is False
	assert JevExecutor._enter_is_submit(obs, tall_rt) is False
	# Short <form><textarea> still guards 'send', but not 'publish'
	assert rules.enter_effect(short_chat_ta, [send_btn]) == ('send', send_btn)
	assert rules.enter_effect(short_chat_ta, [pub_btn]) is None
	# Search <textarea> with field_hint still triggers submit guard even when multiline skips native is_submit.
	xhs_search = Candidate(
		key='4',
		kind='element',
		role='textbox',
		name='朋友圈背景图',
		placeholder='朋友圈背景图',
		tag='textarea',
		editable=True,
		form_key='f1',
		context={'field_hint': 'search-input-in-feeds aiSearchTextarea'},
		rect={'x': 0, 'y': 0, 'w': 400, 'h': 40},
	)
	assert JevExecutor._enter_is_submit(obs, xhs_search) is True


def test_live_name_changed_blocks_meaning_mutations_and_risky_effect_prefix_order():
	from browser_use.agent.jev.service import _live_name_changed

	# Substring expansion and char-overlap mutations must both be caught.
	assert _live_name_changed('保存', '保存并发布', role='button') is True
	assert _live_name_changed('保存草稿', '保存设置', role='button') is True
	assert _live_name_changed('点赞 12', '点赞 13', role='button') is False
	assert _live_name_changed('收件箱', '收件箱 (99+)', role='link') is False
	long_prefix = '文章标题详情内容' * 15  # 120 chars
	assert _live_name_changed(long_prefix, long_prefix + ' 更多后缀', role='link') is False

	# Longest-label-first avoids '发送' shadowing '发送邮件' in '发送邮件设置', and continue preserves custom extra_labels.
	assert rules.risky_effect('button', '发送邮件设置') is None
	assert rules.risky_effect('button', 'pay now settings') is None
	assert rules.risky_effect('button', '发送设置', extra_labels=['发送设置']) == 'custom'


def test_context_and_document_key_preserve_iframe_dialog_while_isolating_forms_and_enter():
	# Modal dialog wrapping an iframe keeps dialog context/key while isolating form and document_key.
	outer_doc = _make_node('html', node_id=1)
	outer_doc.node_type = NodeType.DOCUMENT_NODE
	outer_form = _make_node('form', node_id=2)
	outer_form.attributes = {'id': 'outer-form'}
	dialog = _make_node('div', node_id=3)
	dialog.attributes = {'role': 'dialog', 'aria-label': '写信'}
	iframe = _make_node('iframe', node_id=4)
	inner_doc = _make_node('html', node_id=5)
	inner_doc.node_type = NodeType.DOCUMENT_NODE
	inner_ta = _make_node('textarea', node_id=6)
	outer_btn = _make_node('button', node_id=7)

	outer_doc.children_nodes = [outer_form]
	outer_form.parent_node = outer_doc
	outer_form.children_nodes = [dialog, outer_btn]
	dialog.parent_node = outer_form
	outer_btn.parent_node = outer_form
	dialog.children_nodes = [iframe]
	iframe.parent_node = dialog
	iframe.children_nodes = [inner_doc]
	inner_doc.parent_node = iframe
	inner_doc.children_nodes = [inner_ta]
	inner_ta.parent_node = inner_doc

	ctx, form_key, dialog_key = state._context(inner_ta)
	assert ctx.get('dialog') == '写信' and dialog_key == '3'
	assert form_key is None
	ta_doc = state._document_key(inner_ta)
	btn_doc = state._document_key(outer_btn)
	iframe_doc = state._document_key(iframe)
	assert ta_doc is not None and btn_doc is not None and ta_doc != btn_doc
	assert iframe_doc == btn_doc

	ta_cand = Candidate(
		key='6',
		kind='element',
		role='textbox',
		name='短编辑框',
		tag='textarea',
		editable=True,
		dialog_key=dialog_key,
		document_key=ta_doc,
		rect={'x': 0, 'y': 0, 'w': 300, 'h': 60},
	)
	outer_send = Candidate(
		key='7',
		kind='element',
		role='button',
		name='发送',
		risky_effect='send',
		dialog_key=dialog_key,
		document_key=btn_doc,
	)
	assert rules.enter_effect(ta_cand, [outer_send]) is None

	# Explicit form="" clears ancestor form, and non-form first ID match does not bind later <form id="dup">.
	inp_empty_form = _make_node('input', node_id=10)
	inp_empty_form.attributes = {'form': ''}
	inp_dup_form = _make_node('input', node_id=11)
	inp_dup_form.attributes = {'form': 'dup'}
	non_form_dup = _make_node('div', node_id=12)
	non_form_dup.attributes = {'id': 'dup'}
	later_form_dup = _make_node('form', node_id=13)
	later_form_dup.attributes = {'id': 'dup'}
	outer_form.children_nodes.extend([inp_empty_form, inp_dup_form, non_form_dup, later_form_dup])
	for child in (inp_empty_form, inp_dup_form, non_form_dup, later_form_dup):
		child.parent_node = outer_form
	assert state._context(inp_empty_form)[1] is None
	assert state._context(inp_dup_form)[1] is None


async def test_dispatch_click_name_guards_cleared_iframe_title_svg_title_and_placeholder(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<iframe id="ed-frame" title="Message editor" style="width:400px;height:140px"
			srcdoc="<body contenteditable='true'>Draft</body>"></iframe>
		<button id="svg-btn" type="button"><svg width="16" height="16"><title>保存草稿</title><rect width="16" height="16"/></svg></button>
		<input id="ph-inp" type="text" placeholder="搜索关键词" />
		<button id="title-btn" type="button" title="保存设置"><svg width="14" height="14"></svg></button>
		""",
	)
	FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': '保存草稿'},
			{'operation': 'CLICK', 'target': '保存草稿'},
			{'operation': 'CLICK', 'target': '搜索关键词'},
			{'operation': 'CLICK', 'target': 'Message editor (iframe body)'},
			{'operation': 'CLICK', 'target': '保存设置'},
		],
	)
	try:
		# 1. Unchanged <svg><title> button must read the exact live name and NOT false-discard.
		assert (await routed(agent, execute=False)).model_output is not None
		svg_target = executor._record_target
		routed_obs = executor._routed_observation
		assert svg_target is not None and svg_target.index is not None and routed_obs is not None
		svg_node = routed_obs.dom_state.selector_map[svg_target.index]
		assert (
			await state.live_click_name(
				jev_browser,
				svg_node,
				prefer_title=(svg_target.name_source == 'title'),
				name_source=svg_target.name_source,
			)
			== '保存草稿'
		)
		assert await executor.on_dispatch(agent) is None
		await executor.on_executed(agent, [ActionResult()])

		# 1b. Mutating <svg><title> before dispatch MUST be blocked.
		assert (await routed(agent, execute=False)).model_output is not None
		await browser_eval(jev_browser, "document.querySelector('#svg-btn svg title').textContent = '删除草稿'")
		svg_blocked = await executor.on_dispatch(agent)
		assert svg_blocked is not None and svg_blocked.error and svg_blocked.error.startswith('The click target text changed')
		await browser_eval(jev_browser, "document.querySelector('#svg-btn svg title').textContent = '保存草稿'")

		# 2. Dynamically cleared placeholder on <input> must NOT false-discard.
		assert (await routed(agent, execute=False)).model_output is not None
		await browser_eval(jev_browser, "document.getElementById('ph-inp').removeAttribute('placeholder')")
		assert await executor.on_dispatch(agent) is None
		await executor.on_executed(agent, [ActionResult()])

		# 3. Clearing an English iframe title ("Message editor" -> "") MUST be blocked (no 'iframe body' overlap bypass).
		assert (await routed(agent, execute=False)).model_output is not None
		await browser_eval(jev_browser, "document.getElementById('ed-frame').title = ''")
		blocked = await executor.on_dispatch(agent)
		assert blocked is not None and blocked.error and blocked.error.startswith('The click target text changed')

		# 4. Clearing authoritative title attribute on a button MUST be blocked.
		assert (await routed(agent, execute=False)).model_output is not None
		await browser_eval(jev_browser, "document.getElementById('title-btn').removeAttribute('title')")
		blocked2 = await executor.on_dispatch(agent)
		assert blocked2 is not None and blocked2.error and blocked2.error.startswith('The click target text changed')
	finally:
		await close_driver(agent)


async def test_dispatch_allows_custom_combobox_text_source_while_blocking_mutations(jev_browser, httpserver, tmp_path):
	import json

	img = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7'
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body=f"""
		<style>
			.multiselect {{ width: 192px; min-height: 34px; border: 1px solid #ccc; cursor: pointer; position: relative; }}
			.multiselect__input {{ width: 0px; height: 20px; position: absolute; padding: 0px; border: 0; }}
			.arrow-icon {{ display: inline-block; width: 16px; height: 16px; }}
		</style>
		<div id="weibo-year" tabindex="-1" class="multiselect" role="combobox" aria-expanded="false" aria-owns="listbox-null"
			onclick="this.setAttribute('aria-expanded','true'); document.getElementById('year-list').style.display='block';">
			<div class="multiselect__select"></div>
			<div class="multiselect__tags">
				<input type="text" placeholder="请选择" aria-label="-searchbox" class="multiselect__input" />
				<span id="year-label" class="multiselect__placeholder">请选择</span>
			</div>
			<div id="year-list" class="multiselect__content-wrapper" style="display: none;">
				<ul><li><span>1999</span></li></ul>
			</div>
		</div>
		<div id="custom-ind" tabindex="-1" class="multiselect" role="combobox" aria-expanded="false" style="margin-top: 80px" onclick="void 0">
			<div class="multiselect__tags">
				<span id="ind-label">媒体/公关</span>
				<span class="arrow-icon" aria-label="展开下拉"></span>
				<img src="{img}" alt="行业图标" width="16" height="16" />
				<div><span>深层忽略文本</span></div>
			</div>
		</div>
		<button id="ax-btn" type="button" style="margin-top: 40px"><span>提交</span><span id="ax-badge" role="img" aria-label="草稿"></span></button>
		""",
	)
	FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': '请选择'},
			{'operation': 'CLICK', 'target': '媒体/公关'},
			{'operation': 'CLICK', 'target': '请选择'},
			{'operation': 'CLICK', 'target': '媒体/公关'},
			{'operation': 'CLICK', 'target': '提交 草稿'},
		],
	)
	try:
		# 1. Exact Weibo vue-multiselect combobox (nested 0px <input aria-label="-searchbox">) must pass and open.
		out1 = await routed(agent, execute=False)
		assert out1.model_output is not None
		t1 = executor._record_target
		obs1 = executor._routed_observation
		assert t1 is not None and t1.index is not None and obs1 is not None
		assert t1.role == 'combobox' and t1.name == '请选择' and t1.name_source == 'text'
		node1 = obs1.dom_state.selector_map[t1.index]
		assert await state.live_click_name(jev_browser, node1) == '请选择'
		assert await state.live_click_name(jev_browser, node1, name_source=t1.name_source) == '请选择'
		agent.state.last_model_output = out1.model_output
		await agent._execute_actions()
		assert await browser_eval(jev_browser, "document.getElementById('weibo-year').getAttribute('aria-expanded')") == 'true'
		assert await browser_eval(jev_browser, "getComputedStyle(document.getElementById('year-list')).display") == 'block'

		# 2. Custom combobox with visible descendant aria-label, img alt, and depth-4 text must match describe_name().
		assert (await routed(agent, execute=False)).model_output is not None
		t2 = executor._record_target
		obs2 = executor._routed_observation
		assert t2 is not None and t2.index is not None and obs2 is not None
		assert t2.role == 'combobox' and t2.name == '媒体/公关' and t2.name_source == 'text'
		node2 = obs2.dom_state.selector_map[t2.index]
		assert await state.live_click_name(jev_browser, node2, name_source=t2.name_source) == '媒体/公关'
		assert await executor.on_dispatch(agent) is None
		await executor.on_executed(agent, [ActionResult()])

		# 3. Genuine text mutation on a text-sourced combobox MUST still be blocked and emit click_name_drift.
		assert (await routed(agent, execute=False)).model_output is not None
		await browser_eval(jev_browser, "document.getElementById('year-label').textContent = '删除账号'")
		blocked_text = await executor.on_dispatch(agent)
		assert blocked_text is not None and blocked_text.error and blocked_text.error.startswith('The click target text changed')
		drift_events = [
			json.loads(line)
			for line in executor.trace.path.read_text(encoding='utf-8').splitlines()
			if json.loads(line).get('event') == 'click_name_drift'
		]
		assert drift_events and drift_events[-1]['name_source'] == 'text'
		assert drift_events[-1]['expected'] == '请选择' and drift_events[-1]['live'] == '删除账号'

		# 4. Adding a direct title attribute on a previously text-sourced container MUST be caught.
		assert (await routed(agent, execute=False)).model_output is not None
		await browser_eval(jev_browser, "document.getElementById('custom-ind').setAttribute('title', '删除确认')")
		blocked_title = await executor.on_dispatch(agent)
		assert (
			blocked_title is not None and blocked_title.error and blocked_title.error.startswith('The click target text changed')
		)

		# 5. Negative guard on ax_name button: mutating a non-input descendant aria-label MUST still be blocked.
		assert (await routed(agent, execute=False)).model_output is not None
		t5 = executor._record_target
		assert t5 is not None and t5.name_source == 'ax_name'
		await browser_eval(jev_browser, "document.getElementById('ax-badge').setAttribute('aria-label', '立即发布')")
		blocked_ax = await executor.on_dispatch(agent)
		assert blocked_ax is not None and blocked_ax.error and blocked_ax.error.startswith('The click target text changed')
	finally:
		await close_driver(agent)
