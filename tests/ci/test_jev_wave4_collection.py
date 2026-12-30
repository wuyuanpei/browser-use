"""Behavioral tests for Wave-4a EvidenceLedger and Wave-4 collection primitives."""

import json

import pytest

from browser_use.agent.jev.context import PlannerContext, _rank_capture_links
from browser_use.agent.jev.evidence_ledger import EvidenceLedger
from browser_use.agent.jev.research import CaptureStore, ForegroundProjection
from browser_use.agent.jev.snapshot import PageFrame
from browser_use.agent.jev.trace import JevTrace
from browser_use.agent.jev.views import (
	Candidate,
	JevSettings,
	Observation,
	SubgoalRun,
)
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.jev_support import serve_page
from tests.ci.test_jev_agent_integration import make_agent


def _obs(url: str, text: str, *, step: int = 1, can_go_back: bool = True) -> Observation:
	return Observation(
		step=step,
		url=url,
		title='Test',
		scroll={},
		visible_text=text,
		links=[],
		candidates={
			'CLICK': [Candidate(key='10', kind='element', index=10, role='link', name='Item 1')],
			'TYPE_TEXT': [Candidate(key='11', kind='element', index=11, role='textbox', name='Box')],
			'SELECT': [Candidate(key='12:0', kind='option', index=12, role='option', name='Opt A', option_text='Opt A')],
			'SCROLL_DOWN': [Candidate(key='page', kind='scroll', role='scroll', name='page')],
		},
		tabs=[],
		can_go_back=can_go_back,
		is_pdf=False,
		state_error=None,
		fingerprint=f'fp-{step}',
	)


def test_evidence_ledger_preserves_fragment_identity_and_scroll_aggregation(tmp_path):
	store = CaptureStore(tmp_path, 'agent-1')
	ledger = EvidenceLedger()

	# Two distinct SPA mail messages sharing the same base URL but different fragments (#78-style).
	m1 = store.add(
		'sg1',
		2,
		{
			'url': 'https://mail.163.com/js6/main.jsp#module=read|mid=101',
			'title': 'Sent 1',
			'text': 'First email body',
			'links': [],
		},
		summarize=False,
	)
	m2 = store.add(
		'sg1',
		4,
		{
			'url': 'https://mail.163.com/js6/main.jsp#module=read|mid=102',
			'title': 'Sent 2',
			'text': 'Second email body',
			'links': [],
		},
		summarize=False,
	)
	o1, b1, new1 = ledger.bind(m1, trigger='pre_leave')
	o2, b2, new2 = ledger.bind(m2, trigger='pre_leave')
	assert new1 and new2
	assert o1.object_id != o2.object_id
	assert o1.capture_ids == ['p1'] and o2.capture_ids == ['p2']
	assert b1.capture_id == 'p1' and b2.capture_id == 'p2'

	# Idempotent re-binding of same capture does not bump revision or duplicate binding.
	o1_again, b1_again, new_again = ledger.bind(m1, trigger='collect')
	assert not new_again and o1_again.object_id == o1.object_id and b1_again == b1 and o1.evidence_revision == 1

	# Scroll continuation on same exact URL aggregates into the same object and bumps revision.
	m2_scroll = store.add(
		'sg1',
		5,
		{
			'url': 'https://mail.163.com/js6/main.jsp#module=read|mid=102',
			'title': 'Sent 2',
			'text': 'Second email continuation',
			'links': [],
		},
		summarize=False,
		scroll_start=4,
	)
	o2_s, _, new_s = ledger.bind(m2_scroll, trigger='scroll')
	assert new_s and o2_s.object_id == o2.object_id
	assert o2_s.capture_ids == ['p2', 'p3'] and o2_s.evidence_revision == 2

	# Append-only delta rendering respects watermark.
	upd1, wm1 = ledger.render_update(0)
	assert upd1 is not None and wm1 == 3
	assert '<evidence_update>' in upd1 and '"cap":"p1"' in upd1 and '"cap":"p3"' in upd1
	upd_empty, wm2 = ledger.render_update(wm1)
	assert upd_empty is None and wm2 == 3

	# Reset on new task clears all objects/bindings.
	ledger.start_task()
	assert ledger.objects == [] and ledger.bindings == []


def test_foreground_ledger_keeps_scroll_revisions_separate_from_other_details_and_ordinary_pages(tmp_path):
	store = CaptureStore(tmp_path, 'agent')
	ledger = EvidenceLedger()
	url = 'https://example.test/feed#tab'

	def add(view, *, scroll=False, address=url):
		step = len(store.records) + 1
		capture = store.add(
			'sg1',
			step,
			{'url': address, 'title': 'Same title', 'text': 'Same background'},
			foreground_projection=view,
			scroll_start=step - 1 if scroll else None,
		)
		return ledger.bind(capture, trigger='scroll' if scroll else 'collect')[0]

	first = add(ForegroundProjection('Initial title', 'First paragraph', 'object-a'))
	other = add(ForegroundProjection('Initial title', 'First paragraph', 'object-b'))
	again = add(ForegroundProjection('Changed preview', 'Later content', 'object-a'), scroll=True)
	assert first is again and first.capture_ids == ['p1', 'p3'] and first.evidence_revision == 2
	assert first.object_identity == 'object-a' and other.object_identity == 'object-b'
	assert first.anchor == 'First paragraph'
	assert first is not other
	assert add(ForegroundProjection('Initial title', 'First paragraph', 'object-a'), address=url + '2') is not first
	unknown = ForegroundProjection('Initial title', 'First paragraph')
	unknown_one, unknown_two = add(unknown), add(unknown, scroll=True)
	assert unknown_one is unknown_two and unknown_one.foreground and unknown_one.evidence_revision == 2
	plain = add(None)
	assert not plain.foreground and add(None, scroll=True) is plain
	assert len(ledger.objects) == 5


def _capture_rows(message):
	return {row['id']: row for line in message.splitlines() if line.startswith('{"id":"p') and (row := json.loads(line))}


def test_foreground_visible_in_referenced_viewport_restores_original_after_compaction(tmp_path):
	ctx = PlannerContext(max_uncompacted_observations=2, keep_recent_observations=1)
	ledger = EvidenceLedger()
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent')
	url = 'https://example.test/feed'
	store = CaptureStore(tmp_path, 'agent')
	body = 'Author and date\nFull detail text'
	original = f'Navigation\n{body}\nFooter'
	cap = store.add(
		'sg1',
		1,
		{'url': url, 'title': 'Feed', 'text': original},
		summarize=False,
		foreground_projection=ForegroundProjection('Detail preview', body, 'object-1'),
	)
	cap.summary = 'Background preview'
	ledger.bind(cap, trigger='collect')

	def render(step, viewport):
		frame = PageFrame('[1]<button>View</button>', viewport, ('tab', 1.0, url))
		return ctx.render(
			'Read',
			'',
			frame,
			run=None,
			handback=None,
			captures=[cap],
			trace=trace,
			step=step,
			force_full=True,
			evidence_ledger=ledger,
		)

	first = _capture_rows(render(1, original + '\n<viewport_links>\n...'))['p1']
	assert first['text_source'] == 'viewport of observation step 1' and 'text' not in first
	assert first['summary'] == 'Detail preview' and cap.summary == 'Background preview'
	ctx.commit(None, [])
	render(2, 'List')
	ctx.commit(None, [])
	restored = _capture_rows(render(3, 'Another view'))['p1']
	assert ctx.compaction_count == 1
	assert 'text_source' not in restored and restored['text'] == original and restored['summary'] == 'Detail preview'


@pytest.mark.parametrize('previous_frame', [False, True])
def test_foreground_missing_from_truncated_viewport_is_shown_with_metadata_and_links(tmp_path, previous_frame):
	ctx = PlannerContext()
	store = CaptureStore(tmp_path, 'agent')
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent')
	ledger = EvidenceLedger()
	url = 'https://example.test/feed'
	body = 'Author • 12/28\n热榜\n' + 'x' * 1600
	text = 'Header\n' + 'a' * 6200 + '\n' + body
	frame = PageFrame('[1]<button>Open</button>', 'Header\n[truncated]', ('tab', 1.0, url))
	if previous_frame:
		ctx.render('Read', '', frame, run=None, handback=None, captures=[], trace=trace, step=1, evidence_ledger=ledger)
		ctx.commit(None, [])
		frame = PageFrame('Item list', 'Other page', ('tab', 2.0, url + '/other'))
	topic = {'url': 'https://example.test/topic', 'text': '热榜'}
	links = [{'url': f'{url}/{n}', 'text': f'Navigation section {n}'} for n in range(12)] + [topic]
	cap = store.add(
		'sg1',
		1,
		{'url': url, 'title': 'List', 'text': text, 'links': links},
		summarize=False,
		foreground_projection=ForegroundProjection('Preview', body, 'item-1'),
	)
	ledger.bind(cap, trigger='collect')
	rendered = ctx.render(
		'Read',
		'',
		frame,
		run=None,
		handback=None,
		captures=[cap],
		trace=trace,
		step=2 if previous_frame else 1,
		evidence_ledger=ledger,
	)
	row = _capture_rows(rendered)['p1']
	assert 'text_source' not in row and 'summary' not in row
	assert row['text'] == body[:1199] + '…' and row['links'][0] == topic
	assert cap.text == text and cap.links == links


def test_natural_ellipsis_is_not_a_synthetic_cutoff(tmp_path):
	store = CaptureStore(tmp_path, 'agent')
	ledger = EvidenceLedger()
	for step, body in enumerate(['A complete sentence…', 'A complete sentence…\nLater detail'], 1):
		record = store.add(
			'sg1',
			step,
			{'url': 'https://example.test/feed', 'title': 'Feed', 'text': body},
			foreground_projection=ForegroundProjection('Preview', body, 'object'),
		)
		ledger.bind(record, trigger='collect')
	frame = PageFrame('Index', 'Other page', ('tab', 1.0, 'https://example.test/'))
	message = PlannerContext().render(
		'Read',
		'',
		frame,
		run=None,
		handback=None,
		captures=store.records,
		trace=JevTrace(tmp_path / 'trace.jsonl', 'agent'),
		step=3,
		evidence_ledger=ledger,
	)
	assert _capture_rows(message)['p2']['text'] == 'Later detail'


def test_incremental_foreground_only_suppresses_complete_displayed_lines_of_the_same_object(tmp_path):
	store = CaptureStore(tmp_path, 'agent')
	url = 'https://example.test/feed'
	ledger = EvidenceLedger()
	ctx = PlannerContext()
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent')
	frame = PageFrame('List', 'Other', ('tab', 1.0, url))
	partial = 'z' * 400
	first = 'Heading\n' + 'a' * 1000 + '\n' + partial + '\nHidden'
	next_body = 'Heading\n' + partial + '\nHidden\nBackground'
	for step, (identity, body) in enumerate([('one', first), ('one', next_body), ('two', next_body)], 1):
		record = store.add(
			'sg1',
			step,
			{'url': url, 'title': 'Feed', 'text': 'Background\n' + body},
			summarize=False,
			foreground_projection=ForegroundProjection('Preview', body, identity),
		)
		ledger.bind(record, trigger='collect')
		message = ctx.render(
			'Read', '', frame, run=None, handback=None, captures=store.records, trace=trace, step=step, evidence_ledger=ledger
		)
		ctx.commit(None, [])
		row = _capture_rows(message)[record.id]
		if step == 1:
			assert len(row['text']) == 1200 and row['text'].endswith('…')
		elif step == 2:
			assert row['incremental'] and row['text'] == partial + '\nHidden\nBackground'
		else:
			assert row['text'] == next_body and 'incremental' not in row


@pytest.mark.parametrize('enabled', [False, True])
def test_unshown_ordinary_lines_can_reappear_only_with_collection_skills_enabled(tmp_path, enabled):
	store = CaptureStore(tmp_path, 'agent')
	ledger = EvidenceLedger()
	url = 'https://example.test/list'
	for step, text in enumerate(('Heading\n' + 'x' * 1500 + '\nHidden', 'Heading\nHidden\nNew'), 1):
		cap = store.add('sg1', step, {'url': url, 'title': 'List', 'text': text}, summarize=False)
		cap.summary = 'List'
		ledger.bind(cap, trigger='collect')
	msg = PlannerContext().render(
		'Read',
		'',
		PageFrame('Back', 'Other page', ('tab', 1.0, 'https://example.test')),
		run=None,
		handback=None,
		captures=store.records,
		trace=JevTrace(tmp_path / 'trace.jsonl', 'agent'),
		step=3,
		evidence_ledger=ledger,
		collection_skills=enabled,
	)
	assert _capture_rows(msg)['p2']['text'] == ('Hidden\nNew' if enabled else 'New')


def test_rank_capture_links_prioritizes_content_links_over_navbar(tmp_path):
	store = CaptureStore(tmp_path, 'agent-rank')
	nav_links = [{'text': f'导航{i}', 'url': f'https://www.zhihu.com/nav/{i}'} for i in range(12)]
	hot_links = [
		{'text': '麦当劳被曝特许经营权纠纷引发热议', 'url': 'https://www.zhihu.com/question/1001'},
		{'text': '如何评价最新开源大模型评测基准', 'url': 'https://www.zhihu.com/question/1002'},
		{'text': '人类简史作者最新人工智能预言解读', 'url': 'https://www.zhihu.com/question/1003'},
	]
	body = '\n'.join(['知乎热榜', *(item['text'] for item in hot_links)])
	rec = store.add(
		'sg1',
		2,
		{'url': 'https://www.zhihu.com/hot', 'title': '热榜', 'text': body, 'links': [*nav_links, *hot_links]},
		summarize=False,
	)
	ranked = _rank_capture_links(rec, limit=10)
	urls = [item['url'] for item in ranked]
	assert urls[:3] == [
		'https://www.zhihu.com/question/1001',
		'https://www.zhihu.com/question/1002',
		'https://www.zhihu.com/question/1003',
	]


def test_planner_context_emits_append_only_evidence_update_and_preserves_prefix(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	store = CaptureStore(tmp_path, 'agent-ctx')
	ledger = EvidenceLedger()
	ctx = PlannerContext()
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent-ctx')

	f1 = PageFrame(
		browser_state='[10]<a href=https://example.org/a>Alpha</a>',
		viewport='URL: https://example.org/list\nAlpha\nBeta',
		document=('tab1', 1.0, 'https://example.org/list'),
	)
	msg1 = ctx.render(
		'Collect items', '<state/>', f1, run=None, handback=None, captures=[], trace=trace, step=1, evidence_ledger=ledger
	)
	assert '<evidence_update>' not in msg1
	ctx.commit(None, [])

	c1 = store.add(
		'sg1', 2, {'url': 'https://example.org/a', 'title': 'Alpha', 'text': 'Alpha details', 'links': []}, summarize=False
	)
	ledger.bind(c1, trigger='pre_leave')
	f2 = PageFrame(
		browser_state='[10]<a href=https://example.org/b>Beta</a>',
		viewport='URL: https://example.org/b\nBeta details',
		document=('tab1', 2.0, 'https://example.org/b'),
	)
	msg2 = ctx.render(
		'Collect items', '<state/>', f2, run=None, handback=None, captures=[c1], trace=trace, step=2, evidence_ledger=ledger
	)
	assert msg2.startswith(msg1)
	assert msg2.count('<evidence_update>') == 1 and '"obj":"o1"' in msg2 and '"cap":"p1"' in msg2
	ctx.commit(None, [])

	# Next turn with no new binding does not re-emit <evidence_update> and keeps exact prefix.
	msg3 = ctx.render(
		'Collect items', '<state/>', f2, run=None, handback=None, captures=[c1], trace=trace, step=3, evidence_ledger=ledger
	)
	assert msg3.startswith(msg2)
	assert msg3.count('<evidence_update>') == 1


def test_rank_capture_links_prefers_recovered_card_titles_and_dedups_seen_navbar(tmp_path):
	store = CaptureStore(tmp_path, 'agent-card-rank')
	nav_links = [
		{'text': '关注', 'url': 'https://www.zhihu.com/follow'},
		{'text': '推荐', 'url': 'https://www.zhihu.com/'},
		{'text': '热榜', 'url': 'https://www.zhihu.com/hot'},
		{'text': '专栏', 'url': 'https://www.zhihu.com/column-square'},
		{'text': '圈子', 'url': 'https://www.zhihu.com/ring-feeds'},
		{'text': 'AI Works Beta', 'url': 'https://www.zhihu.com/project-square'},
		{'text': '故事', 'url': 'https://www.zhihu.com/vip'},
		{'text': '直答', 'url': 'https://zhida.zhihu.com/'},
		{'text': '消息通知列表入口', 'url': 'https://www.zhihu.com/notifications'},
		{'text': '创作者中心入口页', 'url': 'https://www.zhihu.com/creator'},
	]
	card_links = [
		{
			'text': '麦当劳中国回应河南餐厅暂停营业 近日有消费者反映河南市场餐厅暂停营业',
			'url': 'https://www.zhihu.com/question/2001',
		},
		{
			'text': '如何评价开源评测基准假阳性问题 评测结果进行独立验证发现假阳性',
			'url': 'https://www.zhihu.com/question/2002',
		},
	]
	body = (
		'关注\n推荐\n热榜\n专栏\n圈子\nAI Works Beta\n故事\n直答\n消息通知列表入口\n创作者中心入口页\n'
		'麦当劳中国回应河南餐厅暂停营业\n近日有消费者反映河南市场餐厅暂停营业\n'
		'如何评价开源评测基准假阳性问题\n评测结果进行独立验证发现假阳性'
	)
	rec = store.add(
		'sg1',
		2,
		{'url': 'https://www.zhihu.com/hot', 'title': '热榜', 'text': body, 'links': [*nav_links, *card_links]},
		summarize=False,
	)
	rec.link_titles = {'p1.11': '麦当劳中国回应河南餐厅暂停营业', 'p1.12': '如何评价开源评测基准假阳性问题'}
	ranked = _rank_capture_links(rec, limit=10)
	assert [item['url'] for item in ranked[:2]] == [
		'https://www.zhihu.com/question/2001',
		'https://www.zhihu.com/question/2002',
	]
	assert ranked[0]['text'] == '麦当劳中国回应河南餐厅暂停营业'
	# Subsequent capture omits all already-seen (url, text) pairs.
	seen = {(item['url'], item['text']) for item in ranked}
	ranked_again = _rank_capture_links(rec, limit=10, seen_links=seen)
	assert not ({(item['url'], item['text']) for item in ranked_again} & seen)


def test_planner_context_incremental_scroll_dedup_and_exact_url_coverage(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	store = CaptureStore(tmp_path, 'agent-inc')
	ledger = EvidenceLedger()
	ctx = PlannerContext()
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent-inc')

	f1 = PageFrame(
		browser_state='[10]<a>Hub</a>',
		viewport='URL: https://example.org/search\nHeader\nItem 1',
		document=('tab1', 1.0, 'https://example.org/search'),
	)
	c1 = store.add(
		'sg1',
		2,
		{
			'url': 'https://example.org/search',
			'title': 'Search',
			'text': 'Header\nNavBar\nItem 1 details\nItem 2 details',
			'links': [{'text': 'NavHome', 'url': 'https://example.org/'}],
		},
		summarize=False,
	)
	ledger.bind(c1, trigger='scroll')
	# Second capture on same URL overlaps Header/NavBar/Item 2 and adds Item 3.
	c2 = store.add(
		'sg1',
		3,
		{
			'url': 'https://example.org/search',
			'title': 'Search',
			'text': 'Header\nNavBar\nItem 2 details\nItem 3 new details',
			'links': [{'text': 'NavHome', 'url': 'https://example.org/'}],
		},
		summarize=False,
		scroll_start=2,
	)
	ledger.bind(c2, trigger='scroll')
	msg1 = ctx.render(
		'Collect', '<state/>', f1, run=None, handback=None, captures=[c1, c2], trace=trace, step=3, evidence_ledger=ledger
	)
	assert '"incremental":true' in msg1
	assert 'Item 3 new details' in msg1
	assert msg1.count('Item 2 details') == 1
	ctx.commit(None, [])

	# Exact-URL coverage prevents duplicate capture on same URL while allowing different fragment.
	assert store.is_exact_url_covered('https://example.org/search', 'Header\nItem 1 details')
	assert not store.is_exact_url_covered('https://example.org/search#tab2', 'Header\nItem 1 details')


def test_compact_isolated_outline_strips_empty_wrappers_and_stabilizes_diffs():
	from browser_use.agent.jev.snapshot import compact_isolated_outline, render_snapshot

	unchanged_items = '\n'.join(f'\t\t[{200 + i}]<a>\n\t\t\tStatic Menu Entry Number {i}' for i in range(30))
	raw_a = (
		'<page_stats>25 links</page_stats>\n'
		'Current tab: T1\n'
		'Available tabs:\nTab T1: https://example.org/list - List\n\n'
		'Interactive elements:\n'
		'[Start of page]\n'
		'\t[101]<div>\n'
		'\t\t[102]<span>\n'
		'\t\t[103]<a>\n'
		'\t\t\tHot Topic One Title\n'
		'\t\t[104]<svg /> <!-- SVG content collapsed -->\n'
		'\t\t[105]<button aria-label=Filter>\n'
		'\t\t[106]<div role=radio aria-checked=true>\n'
		'\t\t\tDouble Breakfast\n'
		'\t\t[107]<input type=text value="Shanghai">\n'
		'\t\t[108]<a href=https://example.org/keep>Editable Link</a>\n'
		f'{unchanged_items}\n'
	)
	# Same page after dynamic DOM re-indexing (every numeric ID shifted, only 1 label changed).
	raw_b = raw_a.replace('[1', '[51').replace('[2', '[52').replace('Hot Topic One Title', 'Hot Topic Two Title')
	fa = compact_isolated_outline(PageFrame(raw_a, 'Hot Topic One Title', ('T1', 1.0, 'https://example.org/list')))
	fb = compact_isolated_outline(PageFrame(raw_b, 'Hot Topic Two Title', ('T1', 1.0, 'https://example.org/list')))
	assert '[101]' not in fa.browser_state and '[102]' not in fa.browser_state and '<svg' not in fa.browser_state
	assert '-a Hot Topic One Title' in fa.browser_state
	assert '-button aria-label=Filter' in fa.browser_state
	assert '-div role=radio aria-checked=true Double Breakfast' in fa.browser_state
	assert '-input type=text value="Shanghai"' in fa.browser_state
	assert 'href=https://example.org/keep' in fa.browser_state
	assert fa.source_browser_state == raw_a
	snap = render_snapshot(fb, fa, allow_delta=True)
	assert snap.mode == 'delta' and snap.reason == 'local_change'
	assert len(snap.text) < len(raw_b) // 2


def test_planner_context_pilot_d_bounds_capture_text_without_blinding_planner(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	store = CaptureStore(tmp_path, 'agent-bound')
	ledger = EvidenceLedger()
	ctx = PlannerContext()
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent-bound')

	long_body = 'Key startup takeaway line. ' * 90  # ~2430 chars
	cap = store.add(
		'sg1',
		2,
		{'url': 'https://example.org/post/1', 'title': 'Post 1', 'text': long_body, 'links': []},
		summarize=False,
	)
	cap.summary = long_body[:300]
	ledger.bind(cap, trigger='collect')
	frame = PageFrame('[10]<a>Back</a>', 'URL: https://example.org/list\nList', ('t1', 1.0, 'https://example.org/list'))
	msg = ctx.render(
		'Collect', '<state/>', frame, run=None, handback=None, captures=[cap], trace=trace, step=2, evidence_ledger=ledger
	)
	assert '"text":"Key startup takeaway line.' in msg
	assert '…"' in msg
	assert '"summary":' not in msg
	assert len(cap.text) == len(long_body)  # Full original preserved in CaptureStore for AnswerHelper.


def test_loop_guards_catch_scroll_oscillation_and_repeated_non_increment_click():
	from browser_use.agent.jev.service import _action_cycle, _repeated_intent
	from browser_use.agent.jev.views import ActionRecord

	def rec(
		n: int,
		op: str,
		*,
		key: str = 'page',
		sig: str | None = None,
		url_before: str = 'https://example.org/feed',
		url_after: str | None = 'https://example.org/feed',
	) -> ActionRecord:
		return ActionRecord(
			n=n,
			step=n,
			run_id='sg1',
			operation=op,  # type: ignore[arg-type]
			target_key=key,
			bu_action={'scroll': {'down': op == 'SCROLL_DOWN'}} if op.startswith('SCROLL_') else {'click': {'index': 10}},
			fingerprint_before=f'fp-{n}',
			url_before=url_before,
			url_after=url_after,
			state_before=f's-{n}',
			state_after=f's-{n + 1}',
			progress_before=f'p-{n}',
			progress_after=f'p-{n + 1}',
			target_signature=sig,
			status='executed_ok',
		)

	osc = [
		rec(1, 'SCROLL_DOWN'),
		rec(2, 'SCROLL_UP'),
		rec(3, 'SCROLL_DOWN'),
		rec(4, 'SCROLL_UP'),
	]
	assert _action_cycle(osc) == 2
	one_way = [rec(i, 'SCROLL_DOWN') for i in range(1, 5)]
	assert _action_cycle(one_way) is None

	same_btn = [rec(i, 'CLICK', key='268', sig='button|打开用户主页') for i in range(1, 4)]
	assert len(_repeated_intent(same_btn, 'CLICK', 'button|打开用户主页', None, target_name='打开用户主页')) == 3
	# Pagination / calendar controls remain allowed even with distinct states.
	next_month = [rec(i, 'CLICK', key='300', sig='button|下个月') for i in range(1, 4)]
	assert _repeated_intent(next_month, 'CLICK', 'button|下个月', None, target_name='下个月') == []


async def test_wave4_iframe_completeness_marker_preserves_visible_text(browser_session, httpserver):
	from browser_use.agent.jev import state
	from browser_use.agent.jev.service import JevExecutor
	from browser_use.browser.views import BrowserStateSummary
	from browser_use.dom.views import SerializedDOMState

	iframe_url = serve_page(
		httpserver,
		'/mail-body',
		'<p><a href="https://example.org/ref">https://example.org/ref</a></p><ol><li>Alice</li><li>Bob</li></ol>',
	)
	page_url = serve_page(
		httpserver,
		'/mail-reader',
		f'<h1>Subject: Test</h1><iframe src="{iframe_url}" style="width:500px;height:260px;border:0"></iframe>',
	)
	await browser_session.navigate_to(page_url)
	vp = await state.read_visible_text(browser_session)
	assert '[iframe] https://example.org/ref' in vp['text']
	assert '[iframe] Alice' in vp['text']
	assert '<iframe_status>' not in vp['text']
	stats = vp.get('iframeStats')
	assert isinstance(stats, list) and len(stats) == 1
	assert stats[0]['complete'] is True and stats[0]['images'] == 0

	summary = BrowserStateSummary(
		dom_state=SerializedDOMState(_root=None, selector_map={}),
		url=page_url,
		title='Mail',
		tabs=[],
		jev_viewport=vp,
	)
	marker = JevExecutor._format_iframe_status(summary)
	assert marker == '<iframe_status>visible [iframe] text is complete (no vertical overflow, no images)</iframe_status>'


def test_wave4_consecutive_scroll_down_guard_hands_back_at_six(tmp_path):
	from browser_use.agent.jev.views import ActionRecord, DelegateSubgoalParams

	agent = make_agent(
		'Browse list',
		[],
		JevSettings(
			context_mode='aligned', screenshot_policy='smart', jev_api_key='local-test', trace_path=tmp_path / 'trace.jsonl'
		),
	)
	executor = agent._jev
	assert executor is not None
	executor.wave4_collection = True
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective='Browse list', completion='Items seen', reason='check'),
		identity='browse\nitems',
		max_actions=20,
		started_step=1,
		start_url='https://example.org/hotels',
		start_site='example.org',
	)
	obs = _obs('https://example.org/hotels', 'Hotel list', step=7)
	for i in range(1, 6):
		run.actions.append(
			ActionRecord(
				n=i,
				step=i,
				run_id='sg1',
				operation='SCROLL_DOWN',
				target_key='page',
				bu_action={'scroll': {'down': True}},
				fingerprint_before=f'fp-{i}',
				url_before='https://example.org/hotels',
				url_after='https://example.org/hotels',
				status='executed_ok',
			)
		)
	assert executor._precheck(run, obs) is None
	run.actions.append(
		ActionRecord(
			n=6,
			step=6,
			run_id='sg1',
			operation='SCROLL_DOWN',
			target_key='page',
			bu_action={'scroll': {'down': True}},
			fingerprint_before='fp-6',
			url_before='https://example.org/hotels',
			url_after='https://example.org/hotels',
			status='executed_ok',
		)
	)
	stop = executor._precheck(run, obs)
	assert stop is not None and stop[0] == 'action_budget' and 'scrolled down 6 times' in stop[1]
	executor.wave4_collection = False
	assert executor._precheck(run, obs) is None


async def test_wave4_skills_and_finish_answer_default_on_with_opt_out(tmp_path, monkeypatch):
	for var in ('JEV_COST_PILOT', 'JEV_WAVE4_COLLECTION', 'JEV_SKILLS', 'JEV_FINISH_ANSWER'):
		monkeypatch.delenv(var, raising=False)

	aligned = make_agent(
		'Collect top items',
		[],
		JevSettings(context_mode='aligned', jev_api_key='local-test', trace_path=tmp_path / 'default.jsonl'),
	)
	ex = aligned._jev
	assert ex is not None
	try:
		assert ex.planner_context is not None and ex.planner_context.experiment == 'D'
		assert ex.wave4_collection is True
		assert ex.skills is not None
		assert ex._finish_answer is True
	finally:
		await aligned.eventbus.stop(clear=True, timeout=3)
		await ex.aclose()

	# Explicit opt-out disables each switch cleanly.
	monkeypatch.setenv('JEV_WAVE4_COLLECTION', '0')
	monkeypatch.setenv('JEV_SKILLS', '0')
	monkeypatch.setenv('JEV_FINISH_ANSWER', '0')
	opt_out = make_agent(
		'Collect top items',
		[],
		JevSettings(context_mode='aligned', jev_api_key='local-test', trace_path=tmp_path / 'optout.jsonl'),
	)
	ex_off = opt_out._jev
	assert ex_off is not None
	try:
		assert ex_off.wave4_collection is False
		assert ex_off.skills is None
		assert ex_off._finish_answer is False
	finally:
		await opt_out.eventbus.stop(clear=True, timeout=3)
		await ex_off.aclose()

	# Unset JEV_SKILLS stays silently disabled outside aligned+isolated layout; explicit JEV_SKILLS=1 still errors.
	for var in ('JEV_WAVE4_COLLECTION', 'JEV_SKILLS', 'JEV_FINISH_ANSWER'):
		monkeypatch.delenv(var, raising=False)
	legacy = make_agent(
		'Legacy task',
		[],
		JevSettings(context_mode='legacy', jev_api_key='local-test', trace_path=tmp_path / 'legacy.jsonl'),
	)
	ex_legacy = legacy._jev
	assert ex_legacy is not None
	try:
		assert ex_legacy.wave4_collection is False
		assert ex_legacy.skills is None
		assert ex_legacy._finish_answer is False
	finally:
		await legacy.eventbus.stop(clear=True, timeout=3)
		await ex_legacy.aclose()

	monkeypatch.setenv('JEV_SKILLS', '1')
	with pytest.raises(ValueError, match='aligned isolated'):
		make_agent(
			'Legacy task',
			[],
			JevSettings(context_mode='legacy', jev_api_key='local-test', trace_path=tmp_path / 'legacy_err.jsonl'),
		)
