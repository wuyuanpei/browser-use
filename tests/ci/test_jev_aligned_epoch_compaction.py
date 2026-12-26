"""Regression tests for PR-G4: bounded commit-side Epoch compaction in PlannerContext."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from browser_use.agent.jev.context import PlannerContext
from browser_use.agent.jev.decision import page_text
from browser_use.agent.jev.research import Capture
from browser_use.agent.jev.snapshot import PageFrame
from browser_use.agent.jev.trace import JevTrace
from browser_use.agent.jev.views import ActionRecord, DelegateSubgoalParams, Handback, JevSettings, SubgoalRun
from browser_use.agent.views import ActionResult
from tests.ci.test_jev_agent_integration import make_agent


def _doc(step: int, url: str) -> tuple[str, float, str]:
	return (f'tab-{step:04d}', float(step), url)


def _page_frame(step: int, *, url: str | None = None, dom_lines: int = 20, viewport: str | None = None) -> PageFrame:
	page_url = url or f'https://example.test/page/{step}'
	dom = 'Current tab: 1234\nInteractive elements:\n' + '\n'.join(
		f'[{i}]<button name="step-{step}-btn-{i}" data-tag="payload-{step}-{i}" />' for i in range(dom_lines)
	)
	vp = viewport if viewport is not None else f'Page {step} headline\nUnique content for step {step}'
	return PageFrame(dom, vp, _doc(step, page_url))


def _step_run(step: int, url: str, *, executed: bool) -> SubgoalRun:
	actions = (
		[
			ActionRecord(
				n=1,
				step=step - 1,
				run_id=f'sg-{step}',
				operation='TYPE_TEXT',
				bu_action={},
				fingerprint_before='fp',
				url_before=url,
				status='executed_ok',
			)
		]
		if executed
		else []
	)
	return SubgoalRun(
		id=f'sg-{step}',
		params=DelegateSubgoalParams(objective='Inspect', completion='Visible', reason='Verify'),
		identity=f'inspect-{step}',
		max_actions=10,
		started_step=max(1, step - 1),
		start_url=url,
		start_site='example.test',
		actions=actions,
		handback=Handback(step=step, reason='step_done', detail=f'done-{step}'),
	)


def _trace_events(path: Path) -> list[dict[str, Any]]:
	if not path.exists():
		return []
	return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _extract_capture_records(rendered: str) -> dict[str, dict[str, Any]]:
	records: dict[str, dict[str, Any]] = {}
	for line in rendered.splitlines():
		if not line.startswith('{"id":'):
			continue
		parsed = json.loads(line)
		if isinstance(parsed, dict) and 'id' in parsed:
			records[str(parsed['id'])] = parsed
	return records


def test_settings_and_context_validation():
	defaults = JevSettings(context_mode='aligned')
	assert defaults.aligned_max_uncompacted_observations is None
	assert defaults.aligned_max_prefix_chars is None
	assert defaults.aligned_compaction_min_growth_chars == 40_000
	assert defaults.aligned_keep_recent_observations == 2

	with pytest.raises(ValidationError):
		JevSettings(context_mode='aligned', aligned_max_uncompacted_observations=0)
	with pytest.raises(ValidationError):
		JevSettings(context_mode='aligned', aligned_max_prefix_chars=0)
	with pytest.raises(ValidationError):
		JevSettings(context_mode='aligned', aligned_compaction_min_growth_chars=-1)
	with pytest.raises(ValidationError):
		JevSettings(context_mode='aligned', aligned_keep_recent_observations=0)

	with pytest.raises(ValueError, match='max_uncompacted_observations'):
		PlannerContext(max_uncompacted_observations=0)
	with pytest.raises(ValueError, match='max_prefix_chars'):
		PlannerContext(max_prefix_chars=0)
	with pytest.raises(ValueError, match='compaction_min_growth_chars'):
		PlannerContext(compaction_min_growth_chars=-1)
	with pytest.raises(ValueError, match='keep_recent_observations'):
		PlannerContext(keep_recent_observations=0)


# (a) Default-off AND short tasks (<= threshold) produce 100% byte-for-byte identical output.
def test_default_off_and_short_task_byte_identical(tmp_path):
	base_trace_path = tmp_path / 'base.jsonl'
	cfg_trace_path = tmp_path / 'cfg.jsonl'
	base_ctx = PlannerContext()
	cfg_ctx = PlannerContext(
		max_uncompacted_observations=8,
		max_prefix_chars=200_000,
		compaction_min_growth_chars=40_000,
		keep_recent_observations=2,
	)
	base_trace = JevTrace(base_trace_path, 'agent')
	cfg_trace = JevTrace(cfg_trace_path, 'agent')

	cap = Capture(
		id='cap-1',
		agent_id='agent',
		run_id='sg1',
		step=1,
		url='https://example.test/page/1',
		title='Page 1',
		observed_at='now',
		text='Page 1 headline\nUnique content for step 1',
		links=[{'text': 'Details', 'url': 'https://example.test/page/1/details'}],
	)

	base_doc = _doc(1, 'https://example.test/page/1')
	base_dom = 'Current tab: 1234\n' + '\n'.join(f'[{i}]<input value={i} />' for i in range(60))

	for step in range(1, 7):
		if step == 1:
			frame = PageFrame(base_dom, cap.text, base_doc)
			run = None
			handback = None
			captures = [cap]
		elif step == 2:
			cap.summary = 'Late summary for page 1'
			frame = PageFrame(base_dom.replace('value=25', 'value=edited'), cap.text, base_doc)
			run = _step_run(step, 'https://example.test/page/1', executed=True)
			handback = 'handback-2'
			captures = [cap]
		else:
			frame = _page_frame(step, dom_lines=15)
			run = None
			handback = f'handback-{step}'
			captures = [cap]

		out_base = base_ctx.render(
			'Collect items\n',
			f'agent-state-{step // 3}\n',
			frame,
			run=run,
			handback=handback,
			captures=captures,
			trace=base_trace,
			step=step,
		)
		out_cfg = cfg_ctx.render(
			'Collect items\n',
			f'agent-state-{step // 3}\n',
			frame,
			run=run,
			handback=handback,
			captures=captures,
			trace=cfg_trace,
			step=step,
		)
		assert out_cfg == out_base
		result = [ActionResult(long_term_memory=f'step-{step}-done')]
		base_ctx.commit(None, result)
		cfg_ctx.commit(None, result)

	assert base_ctx.compaction_count == 0
	assert cfg_ctx.compaction_count == 0
	assert not [e for e in _trace_events(base_trace_path) if e['event'] == 'planner_context_compacted']
	assert not [e for e in _trace_events(cfg_trace_path) if e['event'] == 'planner_context_compacted']


# (b) Anti-sliding-window: after 1st compaction on max_prefix_chars, even when after_chars >= max_prefix_chars,
# subsequent turns (+1, +2, +3) do NOT re-trigger until growth >= compaction_min_growth_chars (LCP = 100%).
def test_anti_sliding_window_prefix_char_growth_gate(tmp_path):
	trace_path = tmp_path / 'anti_sliding.jsonl'
	trace = JevTrace(trace_path, 'agent')
	ctx = PlannerContext(
		max_prefix_chars=2_500,
		compaction_min_growth_chars=6_000,
		keep_recent_observations=2,
	)

	# Turns 1..3 (~2,000 chars each) -> commit(3) crosses 2,500 with 3 uncompacted full obs (> keep_recent=2).
	for step in range(1, 4):
		frame = _page_frame(step, dom_lines=30, viewport=f'Step {step}: ' + 'A' * 600)
		ctx.render('Task\n', 'State\n', frame, run=None, handback=None, captures=[], trace=trace, step=step)
		ctx.commit(None, [ActionResult(long_term_memory=f'mem-{step}')])

	events = [e for e in _trace_events(trace_path) if e['event'] == 'planner_context_compacted']
	assert len(events) == 1
	first_compact = events[0]
	assert first_compact['reason'] == 'prefix_chars'
	assert first_compact['step'] == 3
	assert first_compact['collapsed_observations'] == 1
	assert first_compact['kept_cutoff_step'] == 2
	assert first_compact['compaction_count'] == 1
	# Confirm the hard condition: post-compaction prefix is STILL >= max_prefix_chars!
	assert first_compact['after_chars'] >= 2_500
	assert ctx.compaction_count == 1

	# Turns 4, 5, 6 (+1, +2, +3): each adds ~1,200 chars (< 6,000 cumulative growth).
	# Must NOT re-trigger compaction; prefix must remain 100% strictly append-only.
	post_renders: list[str] = []
	for step in (4, 5, 6):
		frame = _page_frame(step, dom_lines=10, viewport=f'Small step {step}: ' + 'B' * 250)
		rendered = ctx.render('Task\n', 'State\n', frame, run=None, handback=None, captures=[], trace=trace, step=step)
		post_renders.append(rendered)
		ctx.commit(None, [ActionResult(long_term_memory=f'mem-{step}')])

	assert ctx.compaction_count == 1
	assert post_renders[1].startswith(post_renders[0])
	assert post_renders[2].startswith(post_renders[1])
	assert len([e for e in _trace_events(trace_path) if e['event'] == 'planner_context_compacted']) == 1

	# Turn 7 pushes cumulative growth past compaction_min_growth_chars (6,000) -> 2nd epoch compaction fires.
	big_frame = _page_frame(7, dom_lines=60, viewport='Large page 7: ' + 'C' * 3_500)
	r7 = ctx.render('Task\n', 'State\n', big_frame, run=None, handback=None, captures=[], trace=trace, step=7)
	assert r7.startswith(post_renders[2])
	ctx.commit(None, [ActionResult(long_term_memory='mem-7')])

	events = [e for e in _trace_events(trace_path) if e['event'] == 'planner_context_compacted']
	assert len(events) == 2
	assert ctx.compaction_count == 2
	assert events[1]['reason'] == 'prefix_chars'
	assert events[1]['step'] == 7
	assert events[1]['collapsed_observations'] == 4  # steps 2, 3, 4, 5
	assert events[1]['kept_cutoff_step'] == 6
	assert events[1]['compaction_count'] == 2


# (c) 2-frame huge page: len(uncompacted_full) == keep_recent == 2, prefix_chars >> max_prefix_chars -> 0 compactions.
def test_two_frame_huge_page_never_compacts(tmp_path):
	trace_path = tmp_path / 'two_frame.jsonl'
	trace = JevTrace(trace_path, 'agent')
	ctx = PlannerContext(
		max_uncompacted_observations=2,
		max_prefix_chars=1_000,
		compaction_min_growth_chars=0,
		keep_recent_observations=2,
	)

	r1 = ctx.render(
		'Task\n',
		'State\n',
		_page_frame(1, dom_lines=120, viewport='Huge 1 ' + 'X' * 4_000),
		run=None,
		handback=None,
		captures=[],
		trace=trace,
		step=1,
	)
	ctx.commit(None, [ActionResult(long_term_memory='step-1')])

	r2 = ctx.render(
		'Task\n',
		'State\n',
		_page_frame(2, dom_lines=120, viewport='Huge 2 ' + 'Y' * 4_000),
		run=None,
		handback=None,
		captures=[],
		trace=trace,
		step=2,
	)
	ctx.commit(None, [ActionResult(long_term_memory='step-2')])

	assert len(r2) > 20_000
	assert r2.startswith(r1)
	assert ctx.compaction_count == 0
	assert not [e for e in _trace_events(trace_path) if e['event'] == 'planner_context_compacted']


# (d) Stale retry idempotency before compaction AND immediately on the post-compaction turn.
def test_stale_retry_idempotency_before_and_after_compaction(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	trace_path = tmp_path / 'retry.jsonl'
	trace = JevTrace(trace_path, 'agent')
	ctx = PlannerContext(max_uncompacted_observations=4, keep_recent_observations=2)

	for step in (1, 2, 3):
		ctx.render('Task\n', 'State\n', _page_frame(step), run=None, handback=None, captures=[], trace=trace, step=step)
		ctx.commit(None, [ActionResult(long_term_memory=f'ok-{step}')])

	# Step 4: stale retry before commit must NOT trigger compaction or pollute committed history.
	stale_frame = _page_frame(4, viewport='STALE PROPOSAL TEXT')
	final_frame_4 = _page_frame(4, viewport='FINAL COMMITTED STEP 4')
	r4_stale = ctx.render('Task\n', 'State\n', stale_frame, run=None, handback=None, captures=[], trace=trace, step=4)
	r4_retry_a = ctx.render('Task\n', 'State\n', final_frame_4, run=None, handback=None, captures=[], trace=trace, step=4)
	r4_retry_b = ctx.render('Task\n', 'State\n', final_frame_4, run=None, handback=None, captures=[], trace=trace, step=4)
	assert r4_retry_a == r4_retry_b
	assert 'STALE PROPOSAL TEXT' in r4_stale and 'STALE PROPOSAL TEXT' not in r4_retry_a
	assert ctx.compaction_count == 0
	assert not [e for e in _trace_events(trace_path) if e['event'] == 'planner_context_compacted']

	# Commit step 4 -> triggers compaction (collapses steps 1 & 2, keeps 3 & 4, sets _force_next_full=True).
	ctx.commit(None, [ActionResult(long_term_memory='ok-4')])
	assert ctx.compaction_count == 1

	# Step 5 (post-compaction turn): pass identical frame + clean zero-action run that would normally trigger exact_reference.
	# Both attempt 1 AND stale retry attempt 2 must stay forced full with identical prefix.
	zero_run_5 = _step_run(5, 'https://example.test/page/4', executed=False)
	r5_attempt1 = ctx.render(
		'Task\n',
		'State\n',
		final_frame_4,
		run=zero_run_5,
		handback='hb-5',
		captures=[],
		trace=trace,
		step=5,
	)
	r5_attempt2 = ctx.render(
		'Task\n',
		'State\n',
		final_frame_4,
		run=zero_run_5,
		handback='hb-5',
		captures=[],
		trace=trace,
		step=5,
	)
	assert r5_attempt1 == r5_attempt2
	assert 'STALE PROPOSAL TEXT' not in r5_attempt1
	assert 'omitted="epoch_compaction"' in r5_attempt1
	assert 'identical to full observation' not in r5_attempt1

	pc_events = [e for e in _trace_events(trace_path) if e['event'] == 'planner_context' and e['step'] == 5]
	assert len(pc_events) == 2
	assert all(e['mode'] == 'full' and e['reason'] == 'forced' for e in pc_events)

	# Commit step 5 -> clears _force_next_full (uncompacted_full=[3, 4, 5], < 4); step 6 resumes exact_reference cleanly.
	ctx.commit(None, [ActionResult(long_term_memory='ok-5')])
	assert ctx.compaction_count == 1
	zero_run_6 = _step_run(6, 'https://example.test/page/4', executed=False)
	r6 = ctx.render(
		'Task\n',
		'State\n',
		final_frame_4,
		run=zero_run_6,
		handback='hb-6',
		captures=[],
		trace=trace,
		step=6,
	)
	assert r6.startswith(r5_attempt2)
	pc6 = [e for e in _trace_events(trace_path) if e['event'] == 'planner_context' and e['step'] == 6][-1]
	assert pc6['mode'] == 'reference' and pc6['reason'] == 'exact_repeat'


# (e) Cross-turn text_source materialization: both old-turn capture (< cutoff_step) and kept-turn capture
# referencing previous.full_step (< cutoff_step via branch 1) are materialized with full page_text(record.text).
def test_cross_turn_text_source_materialization_zero_evidence_loss(tmp_path):
	trace_path = tmp_path / 'captures.jsonl'
	trace = JevTrace(trace_path, 'agent')
	ctx = PlannerContext(max_uncompacted_observations=4, keep_recent_observations=2)

	raw_text_1 = '  Revenue Q1: $12.3M  \n\n\n  Margin: 28%  '
	vp_1 = page_text(raw_text_1)
	raw_text_2 = '  Revenue Q2: $15.8M  \n\n\n  Margin: 31%  '
	vp_2 = page_text(raw_text_2)
	raw_text_4 = '  Revenue Q4: $19.4M  \n  Margin: 34%  '
	vp_4 = page_text(raw_text_4)

	url1 = 'https://example.test/q1'
	url2 = 'https://example.test/q2'
	url3 = 'https://example.test/q3'
	url4 = 'https://example.test/q4'

	cap_old = Capture(
		id='c1',
		agent_id='agent',
		run_id='sg1',
		step=1,
		url=url1,
		title='Q1 Report',
		observed_at='now',
		text=raw_text_1,
		links=[],
	)
	cap_cross_turn = Capture(
		id='c2',
		agent_id='agent',
		run_id='sg2',
		step=2,
		url=url2,
		title='Q2 Report',
		observed_at='now',
		text=raw_text_2,
		links=[],
		summary_status='skipped',
	)
	cap_recent = Capture(
		id='c4',
		agent_id='agent',
		run_id='sg4',
		step=4,
		url=url4,
		title='Q4 Report',
		observed_at='now',
		text=raw_text_4,
		links=[],
	)

	# Step 1: emits cap_old via branch 2 (text_source = viewport of observation step 1).
	r1 = ctx.render(
		'Audit quarters\n',
		'State\n',
		_page_frame(1, url=url1, viewport=vp_1),
		run=None,
		handback=None,
		captures=[cap_old],
		trace=trace,
		step=1,
	)
	recs1 = _extract_capture_records(r1)
	assert recs1['c1']['text_source'] == 'viewport of observation step 1'
	assert 'text' not in recs1['c1']
	ctx.commit(None, [ActionResult(long_term_memory='saved-q1')])

	# Step 2: page 2 observed (full_step=2), cap_cross_turn not yet passed (arrives on step 3 via save_current/branch 1).
	cap_old.summary = 'Q1 confirmed summary'
	ctx.render(
		'Audit quarters\n',
		'State\n',
		_page_frame(2, url=url2, viewport=vp_2),
		run=None,
		handback=None,
		captures=[cap_old],
		trace=trace,
		step=2,
	)
	ctx.commit(None, [ActionResult(long_term_memory='visited-q2')])

	# Step 3 (KEPT turn since cutoff_step will be 3): emits cap_cross_turn matching previous.full_step == 2 (branch 1!).
	r3 = ctx.render(
		'Audit quarters\n',
		'State\n',
		_page_frame(3, url=url3, viewport='Page 3 overview'),
		run=None,
		handback=None,
		captures=[cap_old, cap_cross_turn],
		trace=trace,
		step=3,
	)
	recs3 = _extract_capture_records(r3)
	assert recs3['c2']['text_source'] == 'viewport of observation step 2'
	assert 'text' not in recs3['c2']
	ctx.commit(None, [ActionResult(long_term_memory='visited-q3')])

	# Step 4: emits cap_recent via branch 2 (text_source = step 4 >= cutoff_step=3).
	# commit(4) triggers compaction with cutoff_step=3 -> collapses steps 1 & 2, keeps 3 & 4.
	r4 = ctx.render(
		'Audit quarters\n',
		'State\n',
		_page_frame(4, url=url4, viewport=vp_4),
		run=None,
		handback=None,
		captures=[cap_old, cap_cross_turn, cap_recent],
		trace=trace,
		step=4,
	)
	recs4 = _extract_capture_records(r4)
	assert recs4['c4']['text_source'] == 'viewport of observation step 4'
	ctx.commit(None, [ActionResult(long_term_memory='visited-q4')])

	compact_events = [e for e in _trace_events(trace_path) if e['event'] == 'planner_context_compacted']
	assert len(compact_events) == 1
	assert compact_events[0]['kept_cutoff_step'] == 3
	assert compact_events[0]['collapsed_observations'] == 2
	assert compact_events[0]['materialized_captures'] == 2

	# Render step 5 and verify every capture in the compacted prefix has zero dangling text_source and zero lost text.
	r5 = ctx.render(
		'Audit quarters\n',
		'State\n',
		_page_frame(5, url='https://example.test/q5', viewport='Page 5 final'),
		run=None,
		handback=None,
		captures=[cap_old, cap_cross_turn, cap_recent],
		trace=trace,
		step=5,
	)
	recs5 = _extract_capture_records(r5)
	assert 'text_source' not in recs5['c1']
	assert recs5['c1']['text'] == vp_1
	assert 'text_source' not in recs5['c2']
	assert recs5['c2']['text'] == vp_2
	# c4 references kept step 4 -> stays as text_source.
	assert recs5['c4']['text_source'] == 'viewport of observation step 4'
	assert 'text' not in recs5['c4']
	# Updated capture summary line is preserved intact.
	assert 'Updated capture summary (untrusted): ["c1","Q1 confirmed summary"]' in r5
	# Collapsed observations have stubs and no dangling text_source references to steps 1 or 2.
	assert '<observation step="1" omitted="epoch_compaction" url="https://example.test/q1" />' in r5
	assert '<observation step="2" omitted="epoch_compaction" url="https://example.test/q2" />' in r5
	assert 'viewport of observation step 1' not in r5
	assert 'viewport of observation step 2' not in r5


# (f) on_new_task() retains all 4 compaction settings on recreated PlannerContext AND run_config trace records them.
async def test_on_new_task_retains_compaction_settings_and_run_config_records_them(tmp_path):
	trace_path = tmp_path / 'run_config.jsonl'
	agent = make_agent(
		'First task',
		[],
		JevSettings(
			context_mode='aligned',
			jev_api_key='local-test',
			trace_path=trace_path,
			aligned_max_uncompacted_observations=7,
			aligned_max_prefix_chars=65_000,
			aligned_compaction_min_growth_chars=30_000,
			aligned_keep_recent_observations=3,
		),
	)
	assert agent._jev is not None
	try:
		first_ctx = agent._jev.planner_context
		assert first_ctx is not None
		assert first_ctx.max_uncompacted_observations == 7
		assert first_ctx.max_prefix_chars == 65_000
		assert first_ctx.compaction_min_growth_chars == 30_000
		assert first_ctx.keep_recent_observations == 3

		run_config = next(e for e in _trace_events(trace_path) if e['event'] == 'run_config')
		assert run_config['aligned_max_uncompacted_observations'] == 7
		assert run_config['aligned_max_prefix_chars'] == 65_000
		assert run_config['aligned_compaction_min_growth_chars'] == 30_000
		assert run_config['aligned_keep_recent_observations'] == 3

		await agent.eventbus.stop(clear=True, timeout=3)
		agent.add_new_task('Second task')
		second_ctx = agent._jev.planner_context
		assert second_ctx is not None
		assert second_ctx is not first_ctx
		assert second_ctx.max_uncompacted_observations == 7
		assert second_ctx.max_prefix_chars == 65_000
		assert second_ctx.compaction_min_growth_chars == 30_000
		assert second_ctx.keep_recent_observations == 3
		assert second_ctx.compaction_count == 0
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)
		await agent._jev.aclose()


# (g) Orphan delta and reference observations with step < cutoff_step are collapsed alongside full/compact,
# agent_history is 100% preserved, next committed turn is forced full, and trace event records accurate counts.
def test_orphan_delta_and_reference_collapsed_history_preserved_and_next_turn_forced_full(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	trace_path = tmp_path / 'orphans.jsonl'
	trace = JevTrace(trace_path, 'agent')
	ctx = PlannerContext(max_uncompacted_observations=4, keep_recent_observations=2)

	url1 = 'https://example.test/alpha'
	url2 = 'https://example.test/beta'
	url3 = 'https://example.test/gamma'
	url4 = 'https://example.test/delta'

	# Step 1: compact/full on url1.
	frame1 = _page_frame(1, url=url1, dom_lines=40, viewport='ALPHA_SENTINEL_1')
	ctx.render('Task\n', 'State\n', frame1, run=None, handback=None, captures=[], trace=trace, step=1)
	ctx.commit(None, [ActionResult(long_term_memory='history-step-1')])

	# Step 2: reference to step 1 (exact_repeat).
	ctx.render(
		'Task\n',
		'State\n',
		frame1,
		run=_step_run(2, url1, executed=False),
		handback='hb-2',
		captures=[],
		trace=trace,
		step=2,
	)
	ctx.commit(None, [ActionResult(long_term_memory='history-step-2')])

	# Step 3: full/compact on url2.
	doc2 = _doc(3, url2)
	dom2 = 'Current tab: 1234\n' + '\n'.join(f'[{i}]<input value=beta-{i} />' for i in range(60))
	frame3 = PageFrame(dom2, 'BETA_SENTINEL_3', doc2)
	ctx.render('Task\n', 'State\n', frame3, run=None, handback='hb-3', captures=[], trace=trace, step=3)
	ctx.commit(None, [ActionResult(long_term_memory='history-step-3')])

	# Step 4: delta on url2 (small local change).
	frame4 = PageFrame(dom2.replace('value=beta-30', 'value=BETA_DELTA_CHANGED_4'), 'BETA_SENTINEL_3', doc2)
	ctx.render(
		'Task\n',
		'State\n',
		frame4,
		run=_step_run(4, url2, executed=True),
		handback='hb-4',
		captures=[],
		trace=trace,
		step=4,
	)
	ctx.commit(None, [ActionResult(long_term_memory='history-step-4')])

	# Step 5: full on url3.
	frame5 = _page_frame(5, url=url3, dom_lines=25, viewport='GAMMA_SENTINEL_5')
	ctx.render('Task\n', 'State\n', frame5, run=None, handback='hb-5', captures=[], trace=trace, step=5)
	ctx.commit(None, [ActionResult(long_term_memory='history-step-5')])

	# Step 6: full on url4 -> triggers compaction (uncompacted_full = [1, 3, 5, 6], cutoff_step = 5).
	frame6 = _page_frame(6, url=url4, dom_lines=25, viewport='DELTA_SENTINEL_6')
	ctx.render('Task\n', 'State\n', frame6, run=None, handback='hb-6', captures=[], trace=trace, step=6)
	ctx.commit(None, [ActionResult(long_term_memory='history-step-6')])

	all_events = _trace_events(trace_path)
	modes_by_step = {e['step']: e['mode'] for e in all_events if e['event'] == 'planner_context'}
	assert modes_by_step[1] in ('full', 'compact')
	assert modes_by_step[2] == 'reference'
	assert modes_by_step[3] in ('full', 'compact')
	assert modes_by_step[4] == 'delta'
	assert modes_by_step[5] in ('full', 'compact')
	assert modes_by_step[6] in ('full', 'compact')

	compact_events = [e for e in all_events if e['event'] == 'planner_context_compacted']
	assert len(compact_events) == 1
	ce = compact_events[0]
	assert ce['step'] == 6
	assert ce['reason'] == 'observation_count'
	assert ce['collapsed_observations'] == 4  # steps 1 (full/compact), 2 (reference), 3 (full/compact), 4 (delta)
	assert ce['kept_cutoff_step'] == 5
	assert ce['materialized_captures'] == 0
	assert ce['compaction_count'] == 1
	assert ce['after_chars'] < ce['before_chars']

	# Step 7: even with identical frame6 + clean zero-action run, must be forced full!
	r7 = ctx.render(
		'Task\n',
		'State\n',
		frame6,
		run=_step_run(7, url4, executed=False),
		handback='hb-7',
		captures=[],
		trace=trace,
		step=7,
	)
	pc7 = [e for e in _trace_events(trace_path) if e['event'] == 'planner_context' and e['step'] == 7][-1]
	assert pc7['mode'] == 'full' and pc7['reason'] == 'forced'

	# All 4 old observations collapsed (including orphan reference step 2 and delta step 4).
	assert f'<observation step="1" omitted="epoch_compaction" url="{url1}" />' in r7
	assert f'<observation step="2" omitted="epoch_compaction" url="{url1}" />' in r7
	assert f'<observation step="3" omitted="epoch_compaction" url="{url2}" />' in r7
	assert f'<observation step="4" omitted="epoch_compaction" url="{url2}" />' in r7
	assert 'ALPHA_SENTINEL_1' not in r7
	assert 'identical to full observation step 1' not in r7
	assert 'BETA_SENTINEL_3' not in r7
	assert 'BETA_DELTA_CHANGED_4' not in r7

	# Kept observations (steps 5 & 6) remain intact.
	assert 'GAMMA_SENTINEL_5' in r7
	assert 'DELTA_SENTINEL_6' in r7

	# All 6 <agent_history> entries are 100% preserved.
	for step in range(1, 7):
		assert f'<agent_history>{{"result":"history-step-{step}"}}</agent_history>' in r7


# (h) Offline 14-turn simulation (max_uncompacted_observations=8, keep_recent_observations=2):
# compaction_count == 1, after_chars drops >= 40% vs before_chars, and 4+ turns after compaction
# achieve 100% byte-for-byte prefix monotonicity (next.startswith(prev)).
def test_offline_14_turn_simulation(tmp_path):
	trace_path = tmp_path / 'sim14.jsonl'
	trace = JevTrace(trace_path, 'agent')
	ctx = PlannerContext(max_uncompacted_observations=8, keep_recent_observations=2)

	captures: list[Capture] = []
	rendered_turns: list[str] = []
	prev_dom_10: str | None = None
	prev_doc_10: tuple[str, float, str] | None = None

	for step in range(1, 15):
		url = f'https://example.test/article/{step}'
		if step == 11 and prev_dom_10 is not None and prev_doc_10 is not None:
			# Realistic local change (delta) on step 11 while reading the same page.
			frame = PageFrame(
				prev_dom_10.replace('payload-10-40', 'payload-10-40-updated'),
				f'Article 10 summary\nKey metric for step 10: {10 * 100}',
				prev_doc_10,
			)
			run = _step_run(step, prev_doc_10[2], executed=True)
		else:
			frame = _page_frame(
				step,
				url=url,
				dom_lines=75,
				viewport=f'Article {step} summary\nKey metric for step {step}: {step * 100}',
			)
			run = None
			if step == 10:
				prev_dom_10 = frame.browser_state
				prev_doc_10 = frame.document

		if step in (2, 5, 10):
			captures.append(
				Capture(
					id=f'cap-{step}',
					agent_id='agent',
					run_id=f'sg-{step}',
					step=step,
					url=url,
					title=f'Article {step}',
					observed_at='now',
					text=frame.viewport,
					links=[],
				)
			)

		rendered = ctx.render(
			'Collect and compare 14 pages of benchmark articles.\n',
			'Agent state: collecting evidence.\n',
			frame,
			run=run,
			handback=f'Stage {step} handback.' if step > 1 else None,
			captures=captures,
			trace=trace,
			step=step,
		)
		rendered_turns.append(rendered)
		ctx.commit(None, [ActionResult(long_term_memory=f'turn-{step}-recorded')])

	assert ctx.compaction_count == 1
	compact_events = [e for e in _trace_events(trace_path) if e['event'] == 'planner_context_compacted']
	assert len(compact_events) == 1
	ce = compact_events[0]
	assert ce['step'] == 8
	assert ce['reason'] == 'observation_count'
	assert ce['collapsed_observations'] == 6
	assert ce['kept_cutoff_step'] == 7
	assert ce['materialized_captures'] == 2  # cap-2 and cap-5 materialized; cap-10 emitted later

	drop_ratio = (ce['before_chars'] - ce['after_chars']) / ce['before_chars']
	assert drop_ratio >= 0.40

	# Turns 1..8 (indices 0..7): strictly append-only before compaction.
	for i in range(1, 8):
		assert rendered_turns[i].startswith(rendered_turns[i - 1])

	# Post-compaction turns 9..14 (indices 8..13): 5 consecutive transitions (covering 4+ turns after Turn 9)
	# achieve 100% byte-for-byte prefix monotonicity.
	for i in range(9, 14):
		assert rendered_turns[i].startswith(rendered_turns[i - 1])

	# Zero evidence loss: all 3 captures (including pre-compaction cap-2 & cap-5) and all agent_history preserved.
	final_prompt = rendered_turns[-1]
	final_recs = _extract_capture_records(final_prompt)
	assert final_recs['cap-2']['text'] == 'Article 2 summary\nKey metric for step 2: 200'
	assert 'text_source' not in final_recs['cap-2']
	assert final_recs['cap-5']['text'] == 'Article 5 summary\nKey metric for step 5: 500'
	assert 'text_source' not in final_recs['cap-5']
	assert final_recs['cap-10']['text_source'] == 'viewport of observation step 10'
	for step in range(1, 14):
		assert f'<agent_history>{{"result":"turn-{step}-recorded"}}</agent_history>' in final_prompt


async def test_env_var_fallback_enables_compaction_and_settings_override_env(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_ALIGNED_MAX_UNCOMPACTED_OBSERVATIONS', '8')
	monkeypatch.setenv('JEV_ALIGNED_MAX_PREFIX_CHARS', '80000')
	monkeypatch.setenv('JEV_ALIGNED_COMPACTION_MIN_GROWTH_CHARS', '35000')
	monkeypatch.setenv('JEV_ALIGNED_KEEP_RECENT_OBSERVATIONS', '3')

	trace_env = tmp_path / 'env.jsonl'
	agent_env = make_agent(
		'Env fallback task',
		[],
		JevSettings(
			context_mode='aligned',
			screenshot_policy='always',
			jev_api_key='local-test',
			trace_path=trace_env,
		),
	)
	assert agent_env._jev is not None
	try:
		ctx = agent_env._jev.planner_context
		assert ctx is not None
		assert ctx.max_uncompacted_observations == 8
		assert ctx.max_prefix_chars == 80_000
		assert ctx.compaction_min_growth_chars == 35_000
		assert ctx.keep_recent_observations == 3
		run_cfg = next(e for e in _trace_events(trace_env) if e['event'] == 'run_config')
		assert run_cfg['aligned_max_uncompacted_observations'] == 8
		assert run_cfg['aligned_max_prefix_chars'] == 80_000
		assert run_cfg['aligned_compaction_min_growth_chars'] == 35_000
		assert run_cfg['aligned_keep_recent_observations'] == 3
	finally:
		await agent_env.eventbus.stop(clear=True, timeout=3)
		await agent_env._jev.aclose()

	trace_explicit = tmp_path / 'explicit.jsonl'
	agent_explicit = make_agent(
		'Explicit override task',
		[],
		JevSettings(
			context_mode='aligned',
			screenshot_policy='always',
			jev_api_key='local-test',
			trace_path=trace_explicit,
			aligned_max_uncompacted_observations=None,
			aligned_max_prefix_chars=50_000,
			aligned_compaction_min_growth_chars=25_000,
			aligned_keep_recent_observations=2,
		),
	)
	assert agent_explicit._jev is not None
	try:
		ctx = agent_explicit._jev.planner_context
		assert ctx is not None
		assert ctx.max_uncompacted_observations is None
		assert ctx.max_prefix_chars == 50_000
		assert ctx.compaction_min_growth_chars == 25_000
		assert ctx.keep_recent_observations == 2
	finally:
		await agent_explicit.eventbus.stop(clear=True, timeout=3)
		await agent_explicit._jev.aclose()


@pytest.mark.parametrize('mode', ['delta', 'reference'])
def test_epoch_compaction_materializes_kept_multi_anchor_dependencies(tmp_path, mode):
	trace = JevTrace(tmp_path / f'multi_anchor_{mode}.jsonl', 'agent')
	ctx = PlannerContext(max_uncompacted_observations=4, keep_recent_observations=2)
	shared_doc = _doc(1, 'https://example.test/list')

	def _list_frame(tag: str, *, tweak: str | None = None) -> PageFrame:
		rows = [f'[{i}]<button name="{tag}-btn-{i}" />' for i in range(40)]
		if tweak is not None:
			rows[10] = f'[10]<button name="{tweak}" />'
		dom = 'Current tab: 1234\nInteractive elements:\n' + '\n'.join(rows)
		return PageFrame(dom, f'Viewport {tag}', shared_doc)

	f1 = _list_frame('section-a')
	f2 = _list_frame('section-b')
	f3 = _list_frame('section-c')
	f4 = _list_frame('section-a', tweak='section-a-updated') if mode == 'delta' else f1
	f5 = _list_frame('section-d')

	for step, frame in ((1, f1), (2, f2), (3, f3), (4, f4), (5, f5)):
		rendered = ctx.render(
			'Browse list\n',
			'state\n',
			frame,
			run=None,
			handback=None if step == 1 else f'hb-{step}',
			captures=[],
			trace=trace,
			step=step,
		)
		if step == 4:
			if mode == 'delta':
				assert 'Apply unified diff to observation step 1 expanded BU lines.' in rendered
			else:
				assert 'identical to full observation step 1.' in rendered
		ctx.commit(None, [ActionResult(extracted_content=f'step-{step}')])

	assert ctx.compaction_count == 1
	prompt = ctx.render(
		'Browse list\n',
		'state\n',
		_list_frame('section-e'),
		run=None,
		handback='hb-6',
		captures=[],
		trace=trace,
		step=6,
	)
	assert '<observation step="1" omitted="epoch_compaction"' in prompt
	assert 'observation step 1' not in prompt
	obs4_start = prompt.index('<observation step="4">')
	obs4_end = prompt.index('</observation>', obs4_start)
	obs4_body = prompt[obs4_start:obs4_end]
	if mode == 'delta':
		assert 'name="section-a-updated"' in obs4_body
		assert 'name="section-a-btn-39"' in obs4_body
	else:
		assert 'name="section-a-btn-0"' in obs4_body
		assert 'name="section-a-btn-39"' in obs4_body
