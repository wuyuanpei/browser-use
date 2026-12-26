"""Isolated Planner history, retry boundaries and live DOM readback."""

import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from browser_use.agent.jev.context import PlannerContext
from browser_use.agent.jev.research import Capture
from browser_use.agent.jev.snapshot import PageFrame
from browser_use.agent.jev.trace import JevTrace
from browser_use.agent.jev.views import ActionRecord, DelegateSubgoalParams, Handback, JevSettings, SubgoalRun
from browser_use.agent.views import ActionResult
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, serve_page
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_agent_integration import finish, make_agent, subgoal

URL = 'https://example.test/form'
DOC = ('tab-1234', 1.0, URL)


def test_opt_in():
	assert JevSettings().context_mode == 'legacy'
	assert JevSettings(context_mode='aligned', screenshot_policy='smart').screenshot_policy == 'smart'
	for mode in ('collaborative', 'off'):
		with pytest.raises(ValidationError, match='isolated'):
			JevSettings.model_validate({'context_mode': 'aligned', 'mode': mode})


def test_append_only_dispatch_history_and_capture_updates(tmp_path):
	context = PlannerContext()
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent')
	capture = Capture(
		id='p1',
		agent_id='agent',
		run_id='sg1',
		step=1,
		url=URL,
		title='Test',
		observed_at='now',
		text='visible source',
		links=[{'text': 'link', 'url': URL + '/detail'}],
	)

	def render(step: int, text: str, handback: str | None = None) -> str:
		return context.render(
			'task\n',
			'agent\n',
			PageFrame('DOM data', text, DOC),
			run=None,
			handback=handback,
			captures=[capture],
			trace=trace,
			step=step,
		)

	render(1, 'stale')
	first = render(1, 'visible source')
	assert 'stale' not in first and first.count('visible source') == 1 and 'text_source' in first and URL + '/detail' in first
	context.commit(None, [ActionResult(error='invalid delegation')])
	capture.summary = 'Late summary'
	second = render(2, 'after', 'first handback')
	assert second.startswith(first) and 'invalid delegation' in second
	assert second.count('Late summary') == 1 and second.count('visible source') == 1
	context.commit(None, [])
	third = render(3, 'next', 'first handback')
	assert third.startswith(second) and third.count('first handback') == 1 and third.count('Late summary') == 1
	assert third.count('task\n') == 1


@pytest.mark.parametrize(
	'reason,status,expected',
	[
		('step_done', 'executed_ok', 'delta'),
		('no_effect', 'executed_ok', 'delta'),
		('step_done', 'discarded', 'delta'),
		('step_done', 'executed_failed', 'full'),
		('step_error', 'executed_ok', 'full'),
	],
)
def test_changed_field_with_identical_viewport(tmp_path, reason, status, expected):
	context = PlannerContext()
	path = tmp_path / 'trace.jsonl'
	trace = JevTrace(path, 'agent')
	dom = '\n'.join(f'[{i}]<input value={i} />' for i in range(100))

	def frame(text):
		return PageFrame(text, 'unchanged', DOC)

	first = context.render('task', 'state', frame(dom), run=None, handback=None, captures=[], trace=trace, step=1)
	context.commit(None, [])
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective='Edit', completion='Visible', reason='First'),
		identity='edit',
		max_actions=15,
		started_step=1,
		start_url=URL,
		start_site='example.test',
		actions=[
			ActionRecord(
				n=1,
				step=2,
				run_id='sg1',
				operation='TYPE_TEXT',
				bu_action={},
				fingerprint_before='x',
				url_before=URL,
				status=status,
			)
		],
		handback=Handback(step=3, reason=reason, detail='review'),
	)
	second = context.render(
		'task',
		'state',
		frame(dom.replace('value=55', 'value=changed')),
		run=run,
		handback='receipt',
		captures=[],
		trace=trace,
		step=3,
	)
	assert second.startswith(first) and 'value=changed' in second[len(first) :]
	assert json.loads(path.read_text(encoding='utf8').splitlines()[-1])['mode'] == expected


@pytest.mark.parametrize('pilot', ['D', 'exact', 'outline', 'AB'])
async def test_smart_jevs_hand_back_verified_changes_without_repeating_actions(httpserver, tmp_path, monkeypatch, pilot):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	if pilot in ('outline', 'AB'):
		monkeypatch.setenv('BROWSER_USE_JEV_COMPONENT_VIEW', 'off')
	url = serve_page(
		httpserver,
		'/form',
		"<h1>Choose</h1><button aria-pressed=\"false\" onclick=\"this.setAttribute('aria-pressed','true');this.textContent='Selected'\">Select item</button>"
		+ ''.join(f'<a href="/book/{i}">Book {i}</a> ' for i in range(20)),
	)
	fake = FakeJev(httpserver, [{'operation': 'CLICK', 'target': 'Select item'}, {'operation': 'STEP_DONE'}])
	trace = tmp_path / 'trace.jsonl'
	agent = make_agent(
		f'Open {url} and select the item.',
		[subgoal('Select the item', 'Selected is shown', requires_action=True, screenshot_required=False), finish()],
		JevSettings(
			context_mode='aligned',
			screenshot_policy='smart',
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local-test',
			trace_path=trace,
			time_budget_seconds=345,
			answer_llm=create_mock_llm(['{"text":"Selected"}']),
		),
	)
	predict = AsyncMock(wraps=agent.get_model_output)
	monkeypatch.setattr(agent, 'get_model_output', predict)
	history = await agent.run(max_steps=7)
	assert not fake.errors and history.is_successful()
	assert len(fake.requests) == 2 and predict.await_count == 2
	before, after = (call.args[0] for call in predict.await_args_list)
	assert before[0].text == after[0].text
	assert before[1].text.count('<browser_state>') == 1 and before[1].text.count('</browser_state>') == 1
	assert ('Interactive outline' in before[1].text) == (pilot in ('outline', 'AB'))
	assert 'Do not write the final answer yourself' in before[0].text
	assert history.final_result() == 'Selected'
	assert 'Book 19' in before[1].text
	assert after[1].text.startswith(before[1].text.split('<step_info>')[0])
	text = '\n'.join(m.text for m in after[1:])
	assert '<time_budget>' not in before[1].text and '<time_budget>' not in after[1].text
	assert text.count('<time_budget>') <= 1 and text.count('<step_info>') == 1
	assert text.count('<system1_handback>') == 1 and 'Selected' in text and 'Evaluate the visible evidence' in text
	assert text.count('1. CLICK') == 1 and 'observed=' in text
	events = [json.loads(line) for line in trace.read_text(encoding='utf8').splitlines()]
	click = next(e for e in events if e['event'] == 'action_result')
	assert click['observed_effect']['label'] == ['Select item', 'Selected']
	assert len([e for e in events if e['event'] == 'planner_context']) == 2
	assert agent._jev is not None
	old = agent._jev.planner_context
	agent.add_new_task('new task')
	assert agent._jev.planner_context is not old


@pytest.mark.parametrize('mode', ['legacy', 'aligned'])
async def test_smart_only_attaches_requested_stage_images_in_both_arms(httpserver, tmp_path, mode):
	from tests.ci.test_jev_executor import _VisionJev

	url = serve_page(
		httpserver,
		'/colors',
		"""<h1>Choose</h1>
	<button style="color:green" onclick="this.textContent='Selected'">Green</button>
	<button onclick="this.textContent='Complete'">Continue</button>""",
	)
	fake = _VisionJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': 'Green'},
			{'operation': 'STEP_DONE'},
			{'operation': 'CLICK', 'target': 'Continue'},
			{'operation': 'STEP_DONE'},
		],
	)
	agent = make_agent(
		f'Open {url}, select green, then continue.',
		[
			subgoal(
				'Select green',
				'Selected appears',
				screenshot_required=True,
				screenshot_reason='Check color.',
				requires_action=True,
			),
			subgoal('Continue the selection', 'Complete appears', requires_action=True),
			finish(),
		],
		JevSettings(
			context_mode=mode,
			screenshot_policy='smart',
			jev_base_url=httpserver.url_for('/'),
			jev_api_key='local',
			trace_path=tmp_path / 'trace.jsonl',
			answer_llm=create_mock_llm(['{"text":"Complete"}']),
		),
	)
	result = await agent.run(max_steps=9)
	assert not fake.errors and result.is_successful()
	assert ['assets' in req for req in fake.requests] == [True, True, False, False]
	assert agent._jev is not None
	assert [a.vision_source for a in agent._jev.runs] == ['planner', None]
	assert [a.operation for a in agent._jev.task_actions] == ['CLICK', 'CLICK']


@pytest.mark.parametrize(
	'variant', ['exact', 'D', 'discarded', 'rollback', 'changed', 'retry', 'error', 'truncated', 'document', 'failed']
)
def test_reference_only_after_clean_zero_action_commit(tmp_path, monkeypatch, variant):
	monkeypatch.setenv('JEV_COST_PILOT', 'D' if variant == 'D' else 'exact')
	context = PlannerContext()
	trace = JevTrace(tmp_path / 'log', 'agent')
	page = PageFrame('Current tab: 1234\n[7]<input value=2010 />', 'year 2010', DOC)
	first = context.render('request', 'state', page, run=None, handback=None, captures=[], trace=trace, step=3)
	if variant != 'retry':
		context.commit(None, [])
	run = SubgoalRun(
		id='sg',
		params=DelegateSubgoalParams(objective='Read', completion='Visible', reason='Check'),
		identity='read',
		max_actions=2,
		started_step=3,
		start_url=URL,
		start_site='example.test',
		handback=Handback(step=4, reason='step_done', detail='review', reverted_inputs=['year'] if variant == 'rollback' else []),
	)
	if variant in ('discarded', 'failed'):
		run.actions.append(
			ActionRecord(
				n=1,
				step=4,
				run_id='sg',
				operation='TYPE_TEXT',
				bu_action={},
				fingerprint_before='x',
				url_before=URL,
				status='executed_failed' if variant == 'failed' else 'discarded',
			)
		)
	if variant == 'changed':
		page = PageFrame('Current tab: 1234\n[7]<input value=2026 />', page.viewport, DOC)
	if variant == 'document':
		page = PageFrame(page.browser_state, page.viewport, (DOC[0], 2.0, URL))
	if variant == 'error':
		page = PageFrame(page.browser_state, page.viewport, DOC, unsafe=True)
	if variant == 'truncated':
		page = PageFrame(page.browser_state, page.viewport + '\n[truncated]', DOC)
	second = context.render('request', 'state', page, run=run, handback='receipt', captures=[], trace=trace, step=4)
	current = second.split('<observation step="4">')[1]
	assert 'receipt' in second
	if variant in ('exact', 'D', 'discarded'):
		assert (
			'identical to full observation step 3' in current and page.browser_state not in current and second.startswith(first)
		)
	else:
		assert page.browser_state in current and page.viewport in current


def test_new_text_references_preserve_transient_duplicate_and_truncated_evidence(tmp_path, monkeypatch):
	from browser_use.agent.jev.prompts import render_handback

	monkeypatch.setenv('JEV_COST_PILOT', 'exact')
	context = PlannerContext()
	fresh = 'This is newly visible unique information'
	dup = 'This line appeared twice on the page'
	earlier = 'First appeared at an earlier step'
	long = 'z' * 160
	lines = [fresh, dup, earlier, long, 'transient status']
	context.latest_new_text = (4, set(lines) - {earlier})
	run = SubgoalRun(
		id='sg',
		params=DelegateSubgoalParams(objective='Read', completion='Visible', reason='Check'),
		identity='read',
		max_actions=2,
		started_step=3,
		start_url=URL,
		start_site='example.test',
		handback=Handback(step=4, reason='step_done', detail='review', new_text=lines),
	)
	body = render_handback(run, False, effects={})
	viewport = '\n'.join([dup, fresh, dup, earlier, long])
	result = context.render(
		'task',
		'state',
		PageFrame('DOM', viewport, DOC),
		run=run,
		handback=body,
		captures=[],
		trace=JevTrace(tmp_path / 'log', 'agent'),
		step=4,
	)
	assert result.count(fresh) == 1 and viewport in result
	assert body in result.replace('viewport line 2', fresh)
	assert run.handback and run.handback.new_text == lines


@pytest.mark.parametrize('pilot', ['outline', 'AB'])
def test_outline_uses_same_dom_without_changing_bindings(monkeypatch, tmp_path, pilot):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	from browser_use.agent.jev.snapshot import planner_outline
	from browser_use.dom.views import EnhancedAXNode, EnhancedAXProperty, SerializedDOMState, SimplifiedNode
	from tests.ci.test_jev_dom_perception import _make_node

	nodes = {i: _make_node('div', node_id=i, attrs={'title': f'Book {i}'}) for i in range(20)}
	nodes[3].ax_node = EnhancedAXNode('3', False, 'tab', None, None, [EnhancedAXProperty('selected', True)], None)
	root = SimplifiedNode(
		_make_node('main', node_id=100), [SimplifiedNode(n, [], is_interactive=True, selector_index=i) for i, n in nodes.items()]
	)
	dom = SerializedDOMState(root, nodes)
	raw = dom.llm_representation(['title'])
	text = (
		'Current tab: 1234\n<page_info>1 page below</page_info>\nInteractive elements:\n'
		+ raw
		+ '\n\tDate 08-10, Author A, ¥39\n|scroll element|<div />\n[99]<input value=2010 invalid=true />'
	)
	nodes[99] = _make_node('input', node_id=99)
	page = PageFrame(text, 'dialog\nvisible only', DOC)
	before = list(nodes.items())
	out = planner_outline(page, nodes)
	assert 'Interactive outline' in out.browser_state and 'title=Book 3 role=tab selected=true' in out.browser_state
	assert 'Date 08-10, Author A, ¥39\n|scroll element|<div />\n- input value=2010 invalid=true' in out.browser_state
	assert out.viewport == page.viewport and out.document == DOC and list(nodes.items()) == before
	assert dom.llm_representation(['title']) == raw
	assert planner_outline(page, {99: nodes[99]}) == page
	from dataclasses import replace

	renumbered = planner_outline(replace(page, browser_state=text.replace('[99]', '[100]')), {**nodes, 100: nodes[99]})
	assert renumbered.browser_state == out.browser_state
	ctx = PlannerContext()
	trace = JevTrace(tmp_path / 'trace.jsonl', 'agent')
	ctx.render('request', 'state', out, run=None, handback=None, captures=[], trace=trace, step=1)
	ctx.commit(None, [])
	run = SubgoalRun(
		id='sg',
		params=DelegateSubgoalParams(objective='Read', completion='Visible', reason='Check'),
		identity='read',
		max_actions=2,
		started_step=1,
		start_url=URL,
		start_site='example.test',
		handback=Handback(step=2, reason='step_done', detail='review'),
	)
	for current in (renumbered, out):
		result = ctx.render('request', 'state', current, run=run, handback='receipt', captures=[], trace=trace, step=2)
		assert ('identical to full observation step 1' in result) == (current is out)
	for bad in (
		PageFrame(text, 'x\n[truncated]', DOC),
		PageFrame(text + '\n[3]<div />', 'x', DOC),
		PageFrame(text, 'x', DOC, True),
	):
		assert planner_outline(bad, nodes) == bad


@pytest.mark.parametrize('pilot', ['ABC', 'Loaded', 'Read', 'RichBatch'])
def test_retired_pilot_never_runs_a_mislabeled_baseline(monkeypatch, pilot):
	monkeypatch.setenv('JEV_COST_PILOT', pilot)
	with pytest.raises(ValueError, match='Retired JEV_COST_PILOT'):
		PlannerContext()


def test_aligned_delta_chain_bound_non_delegate_reference_and_delegation_lookup(tmp_path, monkeypatch):
	from browser_use.agent.jev.prompts import render_handback

	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	context = PlannerContext()
	log = tmp_path / 'chain.jsonl'
	trace = JevTrace(log, 'agent')
	base_dom = '\n'.join(f'[{i}]<input value={i} />' for i in range(80))

	def frame(dom_text: str) -> PageFrame:
		return PageFrame(dom_text, 'unchanged', DOC)

	# Step 1: compact anchor; Step 2..5: 4 consecutive deltas (even with run=None / Planner-only tool turns).
	context.render('task', 'state', frame(base_dom), run=None, handback=None, captures=[], trace=trace, step=1)
	context.commit(None, [ActionResult(long_term_memory='Delegated sg1 to System1: Fill form\n[skill note]')])
	assert context.has_delegation('sg1', 'Fill form') is True
	assert context.has_delegation('sg1', 'Fill') is False
	assert context.has_delegation('sg2', 'Fill form') is False

	cur_dom = base_dom
	for step in range(2, 6):
		cur_dom = cur_dom.replace(f'value={step} ', f'value=ed{step} ')
		context.render('task', 'state', frame(cur_dom), run=None, handback=None, captures=[], trace=trace, step=step)
		context.commit(None, [])

	# Step 6: identical frame after delta chain -> reference to observation step 5 without advancing delta count.
	ref_out = context.render('task', 'state', frame(cur_dom), run=None, handback=None, captures=[], trace=trace, step=6)
	assert 'identical to observation step 5.' in ref_out.split('<observation step="6">')[1]
	context.commit(None, [])

	# Step 7: 5th delta exceeds _MAX_CONSECUTIVE_DELTAS (4) -> refreshes full anchor and deduplicates new_text under D.
	fresh = 'Newly appeared confirmation banner'
	context.latest_new_text = (7, {fresh})
	run = SubgoalRun(
		id='sg2',
		params=DelegateSubgoalParams(objective='Check', completion='Visible', reason='Verify'),
		identity='check',
		max_actions=3,
		started_step=6,
		start_url=URL,
		start_site='example.test',
		handback=Handback(step=7, reason='step_done', detail='done', new_text=[fresh]),
	)
	hb = render_handback(run, False, effects={}, include_new_text_on_done=True)
	cur_dom = cur_dom.replace('value=7 ', 'value=ed7 ')
	anchor_out = context.render(
		'task',
		'state',
		PageFrame(cur_dom, f'Header\n{fresh}', DOC),
		run=run,
		handback=hb,
		captures=[],
		trace=trace,
		step=7,
	)
	assert anchor_out.count(fresh) == 1 and 'viewport line 2' in anchor_out

	modes = [json.loads(line)['mode'] for line in log.read_text(encoding='utf-8').splitlines()]
	assert modes == ['compact', 'delta', 'delta', 'delta', 'delta', 'reference', 'full']

	# When epoch compaction is configured, handback new_text must not turn into a dangling viewport-line ref.
	compacting = PlannerContext(max_uncompacted_observations=3, keep_recent_observations=1)
	compacting.latest_new_text = (7, {fresh})
	comp_out = compacting.render(
		'task',
		'state',
		PageFrame(cur_dom, f'Header\n{fresh}', DOC),
		run=run,
		handback=hb,
		captures=[],
		trace=JevTrace(tmp_path / 'comp.jsonl', 'agent'),
		step=7,
	)
	assert 'viewport line 2' not in comp_out and comp_out.count(fresh) == 2


def test_aligned_multi_anchor_reuses_earlier_uncompacted_frame_and_drops_compacted_anchors(tmp_path, monkeypatch):
	monkeypatch.setenv('JEV_COST_PILOT', 'D')
	log = tmp_path / 'anchors.jsonl'
	trace = JevTrace(log, 'agent')
	context = PlannerContext()
	top_dom = '<page_info>0.0 pages above, 3.7 pages below</page_info>\nInteractive elements:\n' + '\n'.join(
		f'[{i}]<button aria-label=Filter {i} />' for i in range(1, 61)
	)
	mid_dom = '<page_info>3.2 pages above, 0.5 pages below</page_info>\nInteractive elements:\n' + '\n'.join(
		f'[{i}]<a aria-label=HotelCard {i} />' for i in range(200, 260)
	)
	top_frame = PageFrame(top_dom, 'Filters visible', DOC)
	mid_frame = PageFrame(mid_dom, 'Hotels visible', DOC)

	# Step 1 (top, compact) -> Step 2 (scrolled mid, full large_change) -> Step 3 (exact return to top -> reference@1).
	context.render('task', 'state', top_frame, run=None, handback=None, captures=[], trace=trace, step=1)
	context.commit(None, [])
	context.render('task', 'state', mid_frame, run=None, handback=None, captures=[], trace=trace, step=2)
	context.commit(None, [])
	out3 = context.render('task', 'state', top_frame, run=None, handback=None, captures=[], trace=trace, step=3)
	assert 'identical to full observation step 1.' in out3.split('<observation step="3">')[1]
	context.commit(None, [])

	# Step 4 (exact return to mid -> reference@2) -> Step 5 (top with tiny page_info growth -> delta against step 1).
	out4 = context.render('task', 'state', mid_frame, run=None, handback=None, captures=[], trace=trace, step=4)
	assert 'identical to full observation step 2.' in out4.split('<observation step="4">')[1]
	context.commit(None, [])

	top_grown = PageFrame(top_dom.replace('3.7 pages below', '7.5 pages below'), 'Filters visible', DOC)
	out5 = context.render('task', 'state', top_grown, run=None, handback=None, captures=[], trace=trace, step=5)
	obs5 = out5.split('<observation step="5">')[1]
	assert 'Apply unified diff to observation step 1 expanded BU lines.' in obs5
	assert '+<page_info>0.0 pages above, 7.5 pages below</page_info>' in obs5
	context.commit(None, [])

	modes = [(json.loads(line)['step'], json.loads(line)['mode']) for line in log.read_text(encoding='utf-8').splitlines()]
	assert modes == [(1, 'compact'), (2, 'full'), (3, 'reference'), (4, 'reference'), (5, 'delta')]

	# Epoch compaction invalidates collapsed anchors so later turns never reference omitted observations.
	comp_log = tmp_path / 'comp_anchors.jsonl'
	comp_trace = JevTrace(comp_log, 'agent')
	comp_ctx = PlannerContext(max_uncompacted_observations=3, keep_recent_observations=1)
	low_dom = '<page_info>6.0 pages above, 0.0 pages below</page_info>\nInteractive elements:\n' + '\n'.join(
		f'[{i}]<a aria-label=FooterCard {i} />' for i in range(400, 460)
	)
	low_frame = PageFrame(low_dom, 'Footer visible', DOC)
	for step, frame in ((1, top_frame), (2, mid_frame), (3, low_frame)):
		comp_ctx.render('task', 'state', frame, run=None, handback=None, captures=[], trace=comp_trace, step=step)
		comp_ctx.commit(None, [])
	assert comp_ctx.compaction_count == 1
	# Step 4 is forced full after compaction; Step 5 returning to compacted step 1 must NOT reference step 1.
	step4_frame = PageFrame(low_dom.replace('FooterCard 400', 'FooterCard 400 updated'), 'Footer visible', DOC)
	comp_ctx.render('task', 'state', step4_frame, run=None, handback=None, captures=[], trace=comp_trace, step=4)
	comp_ctx.commit(None, [])
	out5_comp = comp_ctx.render('task', 'state', top_frame, run=None, handback=None, captures=[], trace=comp_trace, step=5)
	obs5_comp = out5_comp.split('<observation step="5">')[1]
	assert 'observation step 1' not in obs5_comp and '<browser_state>' in obs5_comp
