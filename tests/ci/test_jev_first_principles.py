"""Regression tests for first-principles Jev harness fixes (#12, #26, #31, #33, #52, #68, #90)."""

from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest

from browser_use import Agent, Tools
from browser_use.agent.jev import decision, prompts, pruning, rules, state
from browser_use.agent.jev.views import (
	Candidate,
	DelegateSubgoalParams,
	Handback,
	JevChecks,
	JevSettings,
	Observation,
	SubgoalRun,
)
from browser_use.agent.views import ActionResult
from browser_use.llm.base import BaseChatModel
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_alignment import native_summary, viewport
from tests.ci.test_jev_executor import close_driver, routed, start_stage

# ---------------------------------------------------------------------------
# P0-1: Snapshot alignment counter-only drift + readback decoupling (#26, #52)
# ---------------------------------------------------------------------------


async def test_enforce_alignment_allows_counter_only_text_churn(monkeypatch):
	before = viewport(text='Title\n00:01 / 01:30\nBody text')
	after = viewport(text='Title\n00:02 / 01:30\nBody text')
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[before, after]))
	browser = Mock()
	summary = native_summary()
	browser.get_browser_state_summary = AsyncMock(return_value=summary)
	result = await state.capture_aligned_state(
		browser, include_recent_events=False, alignment_mode='enforce', include_screenshot=False
	)
	assert result is summary
	assert not result.state_error
	assert result.jev_viewport == after
	assert result.jev_alignment_drift is not None
	browser.update_cached_selector_map.assert_not_called()


async def test_typed_readback_does_not_falsely_fail_on_unaligned_observation(jev_browser, httpserver, tmp_path, monkeypatch):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body='<div id="editor" role="textbox" aria-label="正文" contenteditable="true">写好故事的三个</div>',
	)
	run = executor.runs[-1]
	run.params.text_mode = 'append'
	run.params.inputs = '关键点'
	FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': '正文'}])
	try:
		step1 = await routed(agent)
		assert step1.model_output is not None
		assert await browser_eval(jev_browser, 'editor.innerText') == '写好故事的三个关键点'
		# Simulate an UnalignedState on the next observation (e.g. non-counter dynamic text churn).
		unaligned = state.UnalignedState(
			url=httpserver.url_for('/page'),
			title='Page',
			tabs=[],
			dom_state=state.SerializedDOMState(None, {}),
			screenshot=None,
			state_error='Page changed while taking its DOM snapshot. Observe again before choosing an element.',
			jev_viewport=None,
			jev_screenshot_deferred=False,
			alignment_attempts=[
				{
					'attempt': 1,
					'components': ['text'],
					'ignored_components': [],
					'text': {'before_changed_lines': 1, 'after_changed_lines': 1},
				}
			],
		)
		await executor.route(agent, unaligned)
		(record,) = run.executed_actions
		assert record.status == 'executed_ok'
		assert record.error is None
		assert record.verified is True
	finally:
		await close_driver(agent)


# ---------------------------------------------------------------------------
# P0-2: Hidden checkbox proxy binding, tri-state mixed, unlabeled icon dedup (#12, #68, #90)
# ---------------------------------------------------------------------------


async def test_dispatch_clicks_questionnaire_options_with_opaque_values(jev_browser, httpserver, tmp_path):
	agent, _, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<ul><li><input id="job" type="checkbox" value="o-0-abcd"><span>校园招聘会</span></li></ul>
		<input id="outlook" type="radio" value="o-1-abcd"><label for="outlook">比较严峻</label>
		<input id="comment" type="text" value="已输入内容">
		""",
	)
	FakeJev(httpserver, [{'operation': 'CLICK', 'target': name} for name in ['校园招聘会', '比较严峻']])
	try:
		for control in ('job', 'outlook'):
			assert (await routed(agent)).model_output
			assert await browser_eval(jev_browser, f'document.getElementById("{control}").checked') is True

		summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
		field = next(node for node in summary.dom_state.selector_map.values() if node.attributes.get('id') == 'comment')
		assert await state.live_click_name(jev_browser, field) == ''
	finally:
		await close_driver(agent)


@pytest.mark.parametrize(
	('markup', 'name', 'rename'),
	[
		(
			'<input id="choice" type="radio" value="o-1-abcd"><label id="caption" for="choice">校园招聘会</label>',
			'校园招聘会',
			"caption.textContent = '网上申请'",
		),
		('<input id="submitter" type="submit" value="提交">', '提交', "submitter.value = '取消'"),
		('<button id="publish">发布</button>', '发布', "publish.textContent = '关闭'"),
	],
	ids=['radio-label', 'submit-value', 'button-text'],
)
async def test_dispatch_blocks_renamed_form_control(jev_browser, httpserver, tmp_path, markup, name, rename):
	agent, executor, _ = await start_stage(
		jev_browser, httpserver, tmp_path, body=markup, checks=JevChecks(risky_action='record')
	)
	FakeJev(httpserver, [{'operation': 'CLICK', 'target': name}])
	try:
		assert (await routed(agent, execute=False)).model_output
		await browser_eval(jev_browser, rename)
		blocked = await executor.on_dispatch(agent)
		assert blocked is not None and blocked.error == 'The click target text changed before dispatch. Observe the page again.'
	finally:
		await close_driver(agent)


async def test_element_plus_zero_rect_checkbox_binds_semantics_and_row_text_to_visible_label(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/cascader',
		"""
		<style>
			.el-cascader-node { display: flex; align-items: center; height: 34px; width: 200px; }
			.el-checkbox { display: inline-flex; align-items: center; width: 14px; height: 32px; position: relative; }
			.el-checkbox__inner { display: inline-block; width: 14px; height: 14px; border: 1px solid #999; }
			.el-checkbox__original { opacity: 0; position: absolute; width: 0; height: 0; margin: 0; }
		</style>
		<ul role="menu">
			<li class="el-cascader-node" role="menuitem" id="row-decision">
				<label class="el-checkbox" id="lbl-decision">
					<span class="el-checkbox__input">
						<span class="el-checkbox__inner" id="inner-decision"></span>
						<input type="checkbox" class="el-checkbox__original" id="orig-decision" />
					</span>
				</label>
				<span class="el-cascader-node__label">法规性决定</span>
			</li>
		</ul>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	checkboxes = [c for c in obs.candidates['CLICK'] if c.role == 'checkbox']
	assert len(checkboxes) == 1
	assert checkboxes[0].name == '法规性决定'
	assert checkboxes[0].rect is not None and checkboxes[0].rect['w'] > 0 and checkboxes[0].rect['h'] > 0


async def test_aria_checked_mixed_is_indeterminate_not_checked_true(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/mixed-checkbox',
		"""
		<ul>
			<li role="menuitem">
				<label><span id="parent-chk" role="checkbox" tabindex="0" aria-checked="mixed"
					style="display:inline-block;width:14px;height:14px;border:1px solid #000"></span></label>
				<span>司法解释</span>
			</li>
		</ul>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	chk = next(
		c
		for c in obs.candidates['CLICK']
		if c.index is not None and summary.dom_state.selector_map[c.index].attributes.get('id') == 'parent-chk'
	)
	assert chk.states.get('indeterminate') is True
	assert chk.states.get('checked') is not True


async def test_unlabeled_concentric_icon_wrappers_collapse_without_merging_siblings(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/toolbar',
		"""
		<style>
			.bar { display: flex; gap: 8px; }
			.wrap { width: 36px; height: 28px; display: flex; align-items: center; justify-content: center; cursor: pointer; }
			.btn { width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; cursor: pointer; }
			.ico { width: 20px; height: 20px; display: flex; align-items: center; justify-content: center; cursor: pointer; }
		</style>
		<div class="bar" role="toolbar">
			<div class="wrap" id="icon1-wrap" data-tooltip="字体颜色" onclick="window.clicked='color'">
				<div class="btn" id="icon1-btn"><div class="ico"><svg width="16" height="16"><path d="M0 0h16v16z"/></svg></div></div>
			</div>
			<div class="wrap" id="icon2-wrap" onclick="window.clicked='bold'">
				<div class="btn" id="icon2-btn"><div class="ico"><svg width="16" height="16"><path d="M0 0h16v16z"/></svg></div></div>
			</div>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	# Each 4-layer icon collapses to 1 candidate; the two sibling icons remain 2 distinct candidates.
	toolbar_clicks = [c for c in obs.candidates['CLICK'] if c.rect and c.rect['y'] < 60]
	assert len(toolbar_clicks) == 2
	assert toolbar_clicks[0].rect is not None and toolbar_clicks[1].rect is not None
	assert toolbar_clicks[0].rect['x'] != toolbar_clicks[1].rect['x']
	assert toolbar_clicks[0].context.get('icon_hint') == '字体颜色'


# ---------------------------------------------------------------------------
# P0-3: Modal occlusion pruning runs even when len(clicks) <= max_candidates (#52)
# ---------------------------------------------------------------------------


async def test_modal_overlay_prunes_occluded_background_cards_under_candidate_limit(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/modal-under-limit',
		"""
		<style>
			html, body { overflow: hidden; height: 600px; margin: 0; }
			#bg-card { position: absolute; left: 550px; top: 100px; width: 200px; height: 60px; }
			#backdrop { position: fixed; inset: 0; background: transparent; z-index: 10; }
			#dialog { position: fixed; left: 50px; top: 50px; width: 400px; height: 300px; background: white; z-index: 20; }
		</style>
		<a id="bg-card" href="#card">Background Card</a>
		<div id="backdrop"></div>
		<div id="dialog" role="dialog" aria-label="Note detail">
			<button id="close-btn">Close</button>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	assert len(obs.candidates['CLICK']) <= 200
	assert 'Background Card' in {c.name for c in obs.candidates['CLICK']}
	audit = {}
	filtered, stats = await pruning.prune_click_targets(jev_browser, summary, obs, maximum=200, audit=audit)
	kept_names = {c.name for c in filtered}
	assert 'Close' in kept_names
	assert 'Background Card' not in kept_names
	assert stats['occluded'] >= 1


# ---------------------------------------------------------------------------
# P1-1: Date commit blur survival & cross-subgoal rollback tracking (#90)
# ---------------------------------------------------------------------------


async def test_single_date_input_detects_blur_revert_immediately(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<div class="el-date-editor"><input id="d1" aria-label="开始日期" type="text"></div>
		<button type="button" id="other">其他</button>
		<script>
			const d1 = document.getElementById('d1');
			d1.addEventListener('blur', () => { d1.value = ''; });
		</script>
		""",
	)
	run = executor.runs[-1]
	run.params.inputs = '2016-04-02'
	FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': '开始日期'}])
	try:
		await routed(agent)
		assert run.actions[0].status == 'executed_failed'
		assert run.actions[0].verified is False
	finally:
		await close_driver(agent)


async def test_date_rollback_tracking_persists_across_subgoals_on_same_document(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<div class="el-date-editor el-range-editor"><input class="el-range-input" id="r1" aria-label="开始日期" type="text"></div>
		<button type="button" id="next">下一步</button>
		<script>
			const r1 = document.getElementById('r1');
			r1.addEventListener('blur', () => { r1.value = ''; });
		</script>
		""",
	)
	run1 = executor.runs[-1]
	run1.params.inputs = '2026-01-01'
	FakeJev(
		httpserver,
		[
			{'operation': 'TYPE_TEXT', 'target': '开始日期'},
			{'operation': 'STEP_DONE'},
			{'operation': 'CLICK', 'target': '下一步'},
		],
	)
	try:
		await routed(agent)  # type into el-range-input (kept focused)
		await routed(agent)  # STEP_DONE -> handback sg1
		assert run1.handback and run1.handback.reason == 'step_done'
		# Start sg2 on the SAME document
		await executor.delegate(
			DelegateSubgoalParams(objective='点下一步', completion='已点', reason='继续'),
			jev_browser,
		)
		await routed(agent)  # CLICK 下一步 blurs r1 -> r1 clears to ''
		await routed(agent)  # Next observation must detect the cross-subgoal date revert!
		run2 = executor.runs[-1]
		assert run2.handback and run2.handback.reason == 'action_error'
		assert run2.handback.reverted_inputs == ['[开始日期]']
	finally:
		await close_driver(agent)


# ---------------------------------------------------------------------------
# P1-2: Decouple upload_file from poc_mode (#33)
# ---------------------------------------------------------------------------


async def test_isolated_mode_exposes_upload_file_when_available_file_paths_set_without_poc_mode(tmp_path):
	sample = tmp_path / 'eval.txt'
	sample.write_text('hello', encoding='utf-8')
	agent_with = Agent(
		task='Upload eval.txt',
		llm=create_mock_llm(),
		use_judge=False,
		available_file_paths=[str(sample)],
		jev=JevSettings(jev_api_key='test', mode='isolated', trace_path=tmp_path / 't1.jsonl'),
	)
	agent_without = Agent(
		task='Read page',
		llm=create_mock_llm(),
		use_judge=False,
		jev=JevSettings(jev_api_key='test', mode='isolated', trace_path=tmp_path / 't2.jsonl'),
	)
	try:
		schema_with = agent_with._planner_output_format().model_json_schema()
		schema_without = agent_without._planner_output_format().model_json_schema()
		assert 'upload_file' in str(schema_with)
		assert 'upload_file' not in str(schema_without)
	finally:
		await agent_with.eventbus.stop(clear=True, timeout=3)
		if agent_with._jev is not None:
			await agent_with._jev.aclose()
		await agent_without.eventbus.stop(clear=True, timeout=3)
		if agent_without._jev is not None:
			await agent_without._jev.aclose()


# ---------------------------------------------------------------------------
# P1-3: Field hints, single-field literal matching, and rich-text multi-segment replace (#52, #31, #26)
# ---------------------------------------------------------------------------


async def test_search_textarea_with_trending_placeholder_retains_field_hint_and_matches_literal(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/xhs-search',
		'<div class="search-input"><textarea id="search-input-in-feeds" name="aiSearchTextarea" placeholder="朋友圈背景图"></textarea></div>',
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	(field,) = obs.candidates['TYPE_TEXT']
	assert 'field_hint' in field.context
	assert 'search' in field.context['field_hint'].lower()
	assert decision.resolve_input_literal('搜索框=平价粉底液测评', field, [field]) == '平价粉底液测评'


def test_multi_field_mismatch_still_defers_to_text_helper():
	end_date = Candidate(key='687', kind='element', role='textbox', name='结束日期', placeholder='结束日期', editable=True)
	title = Candidate(key='671', kind='element', role='textbox', name='法律标题', placeholder='法律标题', editable=True)
	assert decision.resolve_input_literal('法律法规分类=法规性决定', end_date, [title, end_date]) is None


async def test_rich_text_replace_mode_appends_second_distinct_segment_in_same_subgoal(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body='<div id="editor" role="textbox" aria-label="正文" contenteditable="true">旧脏正文</div>',
	)
	run = executor.runs[-1]
	run.params.text_mode = 'replace'
	executor.helpers.text = AsyncMock(side_effect=['第一段', '第二段'])
	FakeJev(
		httpserver,
		[{'operation': 'TYPE_TEXT', 'target': '正文'}, {'operation': 'TYPE_TEXT', 'target': '正文'}],
	)
	try:
		await routed(agent)
		assert await browser_eval(jev_browser, 'editor.innerText') == '第一段'
		await routed(agent)
		assert await browser_eval(jev_browser, 'editor.innerText') == '第一段第二段'
	finally:
		await close_driver(agent)


def test_render_handback_reports_candidate_limit_omitted():
	run = SubgoalRun(
		id='sg1',
		identity='id-1',
		params=DelegateSubgoalParams(objective='点击下载按钮', completion='下载按钮已点击', reason='下载文件'),
		max_actions=10,
		started_step=1,
		start_url='https://example.test/doc',
		start_site='example.test',
		handback=Handback(reason='unable', detail='target not in candidates', step=4),
	)
	text = prompts.render_handback(run, False, candidate_limit_omitted=83)
	assert 'Candidate limit omitted 83 visible clickable control(s) on this page.' in text
	plain = prompts.render_handback(run, False)
	assert 'Candidate limit omitted' not in plain


# ---------------------------------------------------------------------------
# Iteration 2: Real-site downstream blockers (#12, #26, #31, #68, #90)
# ---------------------------------------------------------------------------


async def test_rich_text_enter_not_blocked_by_publish_button_under_enforce(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		goal='填写文章草稿无序列表，不要发布。',
		checks=JevChecks(default='enforce'),
		body="""
		<div id="editor" role="textbox" aria-label="正文" contenteditable="true"><ul><li><br></li></ul></div>
		<button type="button" onclick="window.published = true">发布</button>
		<script>editor.focus(); document.getSelection().collapse(editor.querySelector('li'), 0);</script>
		""",
	)
	executor.runs[-1].params.may_submit = False
	executor.helpers.text = AsyncMock(return_value='人物要立住')
	FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': '正文'}, {'operation': 'PRESS_ENTER'}])
	try:
		assert (await routed(agent)).model_output is not None
		res = await routed(agent)
		assert res.model_output is not None, executor.runs[-1].handback
		assert await browser_eval(jev_browser, "editor.querySelectorAll('li').length") == 2
		assert await browser_eval(jev_browser, 'window.published === true') is False
	finally:
		await close_driver(agent)


def test_enter_effect_still_guards_chat_send_button():
	chat = Candidate(key='1', kind='element', role='textbox', name='消息', editable=True, rich_text=True)
	send_btn = Candidate(key='2', kind='element', role='button', name='发送', risky_effect='send')
	pub_btn = Candidate(key='3', kind='element', role='button', name='发布', risky_effect='publish')
	assert rules.enter_effect(chat, [send_btn]) == ('send', send_btn)
	assert rules.enter_effect(chat, [pub_btn]) is None


async def test_spa_hash_mutation_during_type_still_verifies_typed_text(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<div id="compose" role="textbox" aria-label="输入正文" contenteditable="true" style="width:400px;height:120px"></div>
		<script>
			compose.addEventListener('input', () => {
				if (!location.hash.includes('mailid=')) {
					location.hash = '#/compose?mailid=ZD0002_test';
				}
			});
		</script>
		""",
	)
	executor.helpers.text = AsyncMock(return_value='奥创：这是一封')
	FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': '输入正文'}, {'operation': 'STEP_DONE'}])
	try:
		await routed(agent)
		await routed(agent)
		rec = executor.runs[-1].executed_actions[0]
		assert rec.status == 'executed_ok', rec.error
		assert rec.verified is True
	finally:
		await close_driver(agent)


async def test_unlabeled_full_page_and_split_button_wrappers_dropped_with_dropdown_hint(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/wrappers',
		"""
		<style>
			.page-container { width: 100vw; height: 90vh; position: relative; }
			.toolbar { display: flex; gap: 8px; padding: 10px; }
			.xmail-ui-split-btn { display: flex; width: 44px; height: 28px; cursor: pointer; }
			.ui-split-btn-left { width: 28px; height: 28px; cursor: pointer; }
			.ui-split-btn-right { width: 16px; height: 28px; cursor: pointer; }
		</style>
		<div id="page-wrap" class="page-container" onclick="window.bgClick = true">
			<div class="toolbar" role="toolbar">
				<div id="split-wrap" class="xmail-ui-split-btn" onclick="window.splitClick = true">
					<div id="color-apply" class="ui-split-btn-left" onclick="window.applyColor = true">
						<svg width="16" height="16"><rect width="16" height="16"/></svg>
					</div>
					<div id="color-drop" class="ui-split-btn-right" onclick="window.openPalette = true">
						<svg width="10" height="10"><path d="M1 3 L5 7 L9 3"/></svg>
					</div>
				</div>
				<button type="button" id="submit-btn" onclick="window.submitted = true">确定</button>
			</div>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	clicks = obs.candidates['CLICK']
	ids = {summary.dom_state.selector_map[c.index].attributes.get('id') for c in clicks if c.index is not None}
	assert 'page-wrap' not in ids
	assert 'split-wrap' not in ids
	assert {'color-apply', 'color-drop', 'submit-btn'} <= ids
	drop = next(
		c for c in clicks if c.index is not None and summary.dom_state.selector_map[c.index].attributes.get('id') == 'color-drop'
	)
	assert drop.context.get('icon_hint') == 'dropdown'


async def test_toolbar_toggle_buttons_expose_pressed_state_from_css_in_js_classes(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/toolbar-toggle',
		"""
		<style>
			.css-off { color: #444; background: transparent; width: 32px; height: 32px; }
			.css-on { color: #056de8; background: #e8f2ff; width: 32px; height: 32px; }
		</style>
		<div class="toolbar-section" role="toolbar">
			<button id="b-bold" type="button" aria-label="加粗" class="Button ToolbarButton css-off"><svg width="14" height="14"></svg></button>
			<button id="b-italic" type="button" aria-label="斜体" class="Button ToolbarButton css-off"><svg width="14" height="14"></svg></button>
			<button id="b-strike" type="button" aria-label="删除线" class="Button ToolbarButton css-off"><svg width="14" height="14"></svg></button>
			<button id="b-list" type="button" aria-label="无序列表" class="Button ToolbarButton css-off"><svg width="14" height="14"></svg></button>
			<button id="b-quote" type="button" aria-label="引用" class="Button ToolbarButton css-off"><svg width="14" height="14"></svg></button>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary0 = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs0 = await state.observe(jev_browser, summary0, JevSettings(), 1)
	bold0 = next(c for c in obs0.candidates['CLICK'] if c.name == '加粗')
	assert not bold0.states.get('pressed')

	await browser_eval(jev_browser, "document.getElementById('b-bold').className = 'Button ToolbarButton css-on'")
	await browser_eval(jev_browser, "document.getElementById('b-italic').className = 'Button ToolbarButton css-on'")
	summary1 = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs1 = await state.observe(jev_browser, summary1, JevSettings(), 2)
	by_name = {c.name: c for c in obs1.candidates['CLICK']}
	assert by_name['加粗'].states.get('pressed') is True
	assert by_name['斜体'].states.get('pressed') is True
	assert by_name['无序列表'].states.get('pressed') is False


# ---------------------------------------------------------------------------
# Iteration 3: Color swatches, rich-text DOM format echo, cascader parent/leaf (#68, #26, #90)
# ---------------------------------------------------------------------------


async def test_color_palette_swatches_expose_color_name_and_hex(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/color-palette',
		"""
		<style>
			.palette { display: flex; gap: 4px; padding: 8px; }
			.cmp-color-item { width: 20px; height: 20px; cursor: pointer; }
			.cmp-color-item-inner { width: 100%; height: 100%; }
		</style>
		<div class="palette">
			<div id="sw-red" class="cmp-color-item" onclick="window.c='red'"><div class="cmp-color-item-inner" style="background-color: rgb(255, 0, 0)"></div></div>
			<div id="sw-orange" class="cmp-color-item" onclick="window.c='orange'"><div class="cmp-color-item-inner" style="background-color: rgb(255, 136, 0)"></div></div>
			<div id="sw-green" class="cmp-color-item" onclick="window.c='green'"><div class="cmp-color-item-inner" style="background-color: rgb(0, 170, 0)"></div></div>
			<div id="sw-blue" class="cmp-color-item" onclick="window.c='blue'"><div class="cmp-color-item-inner" style="background-color: rgb(0, 102, 255)"></div></div>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	by_id = {
		summary.dom_state.selector_map[c.index].attributes.get('id'): c for c in obs.candidates['CLICK'] if c.index is not None
	}
	assert by_id['sw-orange'].context.get('color') == 'orange (#ff8800)'
	assert by_id['sw-orange'].context.get('icon_hint') == 'orange'
	assert by_id['sw-red'].context.get('icon_hint') == 'red'
	assert by_id['sw-blue'].context.get('icon_hint') == 'blue'


async def test_rich_text_handback_reports_verified_dom_bold_italic_color_and_list(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<div id="ed" role="textbox" aria-label="正文" contenteditable="true" style="color: rgb(0, 0, 0); font-size: 14px;">
			写好故事的三个<strong><em>关键点</em></strong><span style="color: rgb(255, 136, 0)">橙色</span>
			<ul><li>人物要立住</li><li>冲突要抓人</li></ul>
		</div>
		""",
	)
	executor.helpers.text = AsyncMock(return_value='补充')
	FakeJev(httpserver, [{'operation': 'TYPE_TEXT', 'target': '正文'}, {'operation': 'STEP_DONE'}])
	try:
		await routed(agent)
		await routed(agent)
		hb = executor._handback_message or ''
		assert 'Rich-text editor DOM format' in hb
		assert 'bold+italic="关键点"' in hb
		assert 'color=orange="橙色"' in hb
		assert 'unordered_list(2)' in hb
	finally:
		await close_driver(agent)


async def test_cascader_same_named_parent_and_leaf_checkboxes_disambiguated(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/cascader-dup',
		"""
		<style>
			.menu { display: flex; gap: 20px; }
			.el-checkbox__original { opacity: 0; position: absolute; width: 0; height: 0; }
			.el-checkbox { display: inline-flex; width: 16px; height: 16px; border: 1px solid #888; cursor: pointer; }
		</style>
		<div class="menu">
			<ul role="menu">
				<li role="menuitem" aria-haspopup="true" aria-owns="sub-1" class="el-cascader-node">
					<label id="parent-cb" class="el-checkbox is-checked">
						<input type="checkbox" class="el-checkbox__original" checked />
					</label>
					<span class="el-cascader-node__label">司法解释</span>
				</li>
			</ul>
			<ul id="sub-1" role="menu">
				<li role="menuitem" class="el-cascader-node">
					<label id="leaf-cb" class="el-checkbox is-checked">
						<input type="checkbox" class="el-checkbox__original" checked />
					</label>
					<span class="el-cascader-node__label">司法解释</span>
				</li>
				<li role="menuitem" class="el-cascader-node">
					<label id="target-cb" class="el-checkbox is-checked">
						<input type="checkbox" class="el-checkbox__original" checked />
					</label>
					<span class="el-cascader-node__label">两高工作文件</span>
				</li>
			</ul>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	by_id = {
		summary.dom_state.selector_map[c.index].attributes.get('id'): c for c in obs.candidates['CLICK'] if c.index is not None
	}
	assert by_id['parent-cb'].context.get('cascader_role') == 'parent (has submenu)'
	assert by_id['leaf-cb'].context.get('cascader_role') == 'leaf'


# ---------------------------------------------------------------------------
# Iteration 4: General literal commentary guard, unique rich-text direct match, live format refresh
# ---------------------------------------------------------------------------


def test_resolve_input_literal_defers_parenthetical_commentary_not_in_goal():
	body = Candidate(key='1', kind='element', role='textbox', name='输入正文', editable=True, rich_text=True)
	goal = '正文是“奥创：这是一封会议邮件”加上今天的日期，字体设置小三号。'
	assert (
		decision.resolve_input_literal(
			'正文=奥创：这是一封会议邮件2026-12-02（字号设置为小三号/15pt）',
			body,
			[body],
			goal=goal,
		)
		is None
	)
	assert (
		decision.resolve_input_literal(
			'奥创：这是一封会议邮件2026-12-02（仅此字符串，不要加括号）',
			body,
			[body],
			goal=goal,
		)
		is None
	)


def test_resolve_input_literal_keeps_goal_parentheses_and_matches_unique_rich_text_body():
	title = Candidate(key='1', kind='element', role='textbox', name='请输入标题', editable=True, rich_text=False)
	body = Candidate(key='2', kind='element', role='textbox', name='', editable=True, rich_text=True)
	goal = '标题写方案A（测试版），正文写你好世界。'
	assert (
		decision.resolve_input_literal('标题=方案A（测试版）；正文=你好世界', title, [title, body], goal=goal)
		== '方案A（测试版）'
	)
	assert decision.resolve_input_literal('标题=方案A（测试版）；正文=你好世界', body, [title, body], goal=goal) == '你好世界'
	assert decision.resolve_input_literal('正文=- 人物要立住', body, [title, body], goal=goal) is None


async def test_rich_text_handback_refreshes_format_after_toolbar_or_undo_click(jev_browser, httpserver, tmp_path):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body="""
		<button type="button" id="make-list" onclick="ed.innerHTML='<strong><em>关键点</em></strong><ul><li>第一项</li></ul>'">转列表</button>
		<div id="ed" role="textbox" aria-label="正文" contenteditable="true"></div>
		""",
	)
	executor.helpers.text = AsyncMock(return_value='普通文字')
	FakeJev(
		httpserver,
		[{'operation': 'TYPE_TEXT', 'target': '正文'}, {'operation': 'CLICK', 'target': '转列表'}, {'operation': 'STEP_DONE'}],
	)
	try:
		await routed(agent)
		await routed(agent)
		await routed(agent)
		hb = executor._handback_message or ''
		assert 'bold+italic="关键点"' in hb
		assert 'unordered_list(1)=["第一项"]' in hb
	finally:
		await close_driver(agent)


# ---------------------------------------------------------------------------
# Iteration 5: Outermost toolbar scope & deepest text-leaf caret for virtual-DOM editors (#26)
# ---------------------------------------------------------------------------


async def test_toolbar_toggle_uses_outermost_toolbar_scope_when_subsection_all_active(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/toolbar-nested',
		"""
		<style>
			.toolbarV3 { display: flex; gap: 12px; }
			.toolbar-section { display: flex; gap: 4px; }
			.css-3tq0b4 { color: #444; width: 32px; height: 32px; }
			.css-12niijw { color: #056de8; width: 32px; height: 32px; }
		</style>
		<div class="toolbarV3">
			<div class="mainArea">
				<div class="toolbar-section">
					<button type="button" aria-label="加粗" class="Button ToolbarButton css-12niijw"><svg width="12" height="12"></svg></button>
					<button type="button" aria-label="斜体" class="Button ToolbarButton css-12niijw"><svg width="12" height="12"></svg></button>
				</div>
				<div class="toolbar-section">
					<button type="button" aria-label="删除线" class="Button ToolbarButton css-3tq0b4"><svg width="12" height="12"></svg></button>
					<button type="button" aria-label="引用" class="Button ToolbarButton css-3tq0b4"><svg width="12" height="12"></svg></button>
					<button type="button" aria-label="代码" class="Button ToolbarButton css-3tq0b4"><svg width="12" height="12"></svg></button>
					<button type="button" aria-label="无序列表" class="Button ToolbarButton css-3tq0b4"><svg width="12" height="12"></svg></button>
				</div>
			</div>
		</div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	by_name = {c.name: c for c in obs.candidates['CLICK']}
	assert by_name['加粗'].states.get('pressed') is True
	assert by_name['斜体'].states.get('pressed') is True
	assert by_name['无序列表'].states.get('pressed') is False


async def test_contenteditable_append_collapses_caret_on_deepest_text_leaf(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/draftjs-caret',
		"""
		<div id="ed" role="textbox" aria-label="正文" contenteditable="true" style="width:400px;height:120px;border:1px solid #ccc">
			<div data-contents="true">
				<div data-block="true">
					<span data-offset-key="b0-0-0"><span id="leaf" data-text="true">写好故事的三个</span></span>
				</div>
			</div>
		</div>
		<script>
			// Simulate DraftJS/Slate selection sync: collapsing onto the outer root div
			// (which has no data-offset-key) snaps selection back to offset 0 of block 0.
			document.addEventListener('selectionchange', () => {
				const sel = document.getSelection();
				if (sel && sel.anchorNode === ed) {
					const t = document.getElementById('leaf').firstChild;
					sel.collapse(t, 0);
				}
			});
			// Start with caret at beginning (e.g. after undo/blur)
			ed.focus();
			document.getSelection().collapse(document.getElementById('leaf').firstChild, 0);
		</script>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	ed = next(c for c in obs.candidates['TYPE_TEXT'] if c.name == '正文')
	res = await Tools().registry.execute_action(
		'input', {'index': ed.index, 'text': '关键点', 'clear': False}, browser_session=jev_browser
	)
	assert not res.error
	assert await browser_eval(jev_browser, 'ed.innerText.trim()') == '写好故事的三个关键点'


def test_resolve_input_literal_defers_rich_text_with_extra_unmatched_segments_or_already_typed():
	title = Candidate(key='5147', kind='element', role='textbox', name='请输入标题', editable=True, rich_text=False)
	body = Candidate(key='5003', kind='element', role='textbox', name='', editable=True, rich_text=True, value='')
	multi_seg_inputs = '标题=如何写好故事；正文普通部分=写好故事的三个；需加粗斜体的文字=关键点；日期=2026-12-02'
	# Non-rich-text title field still resolves cleanly on the fast path.
	assert decision.resolve_input_literal(multi_seg_inputs, title, [title, body]) == '如何写好故事'
	# Rich-text body has extra unmatched sibling segments -> must defer to text_helper instead of repeating the first segment.
	assert decision.resolve_input_literal(multi_seg_inputs, body, [title, body]) is None
	# Single-segment inputs still resolve when body is empty, but defer once that text is already present in body.
	single_seg_inputs = '标题=如何写好故事；正文=写好故事的三个'
	assert decision.resolve_input_literal(single_seg_inputs, body, [title, body]) == '写好故事的三个'
	filled_body = Candidate(
		key='5003', kind='element', role='textbox', name='', editable=True, rich_text=True, value='写好故事的三个'
	)
	assert decision.resolve_input_literal(single_seg_inputs, filled_body, [title, filled_body]) is None
	assert decision.resolve_input_literal('写好故事的三个', filled_body, [filled_body]) is None


def test_operation_target_exposes_pressed_checked_selected_expanded_states():
	bold = Candidate(key='1', kind='element', role='button', name='加粗', states={'pressed': False})
	italic = Candidate(key='2', kind='element', role='button', name='斜体', states={'pressed': True})
	chk = Candidate(key='3', kind='element', role='checkbox', name='两高工作文件', states={'checked': True})
	mixed = Candidate(key='4', kind='element', role='checkbox', name='司法解释', states={'indeterminate': True})
	tab = Candidate(key='5', kind='element', role='tab', name='全部', states={'selected': True})
	menu = Candidate(key='6', kind='element', role='button', name='列表', states={'expanded': True})
	obs = Observation(
		step=1,
		url='https://example.org',
		title='Editor',
		scroll={'y': 0},
		visible_text='Editor',
		links=[],
		candidates={'CLICK': [bold, italic, chk, mixed, tab, menu]},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='fp',
	)
	run = SubgoalRun(
		id='sg1',
		identity='id',
		max_actions=6,
		started_step=1,
		params=DelegateSubgoalParams(objective='关闭斜体', completion='斜体关闭', reason='关闭斜体'),
		start_url='https://example.org',
		start_site='example.org',
	)
	q = decision.build_questions(obs, run, ['CLICK'])
	targets = q['operation']['criteria']['CLICK']['current_targets']
	assert targets == [
		'[1] button "加粗"',
		'[2] button "斜体" (pressed)',
		'[3] checkbox "两高工作文件" (checked)',
		'[4] checkbox "司法解释" (indeterminate)',
		'[5] tab "全部" (selected)',
		'[6] button "列表" (expanded)',
	]


# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# V2 Pillar 2: Execution & Progress Soundness (2A-2B)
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
		await browser_eval(jev_browser, "document.getElementById('btn').textContent = '删除'")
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

	# 1 checked + 2 unchecked vs 2 checked + 1 unchecked unlabeled checkboxes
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

	# Switching selected column in a matrix radio row (same 1-checked/1-unchecked count, different table_column)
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
# V2 Pillar 3: Precision Guardrails (3A-3B)
# ---------------------------------------------------------------------------


def test_risky_effect_excludes_settings_suffixes_while_guarding_real_submissions():
	# Non-submission settings/options/help suffixes are safe UI controls.
	for safe_label in ('发布设置', '发送设置', '发布权限', '发布规则', 'publish settings', 'send options', 'payment config'):
		assert rules.risky_effect('button', safe_label) is None, safe_label
	# Real submission / destructive verb+object controls MUST remain guarded!
	assert rules.risky_effect('button', '发布') == 'publish'
	assert rules.risky_effect('button', '发布草稿') == 'publish'
	assert rules.risky_effect('button', '发布文章') == 'publish'
	assert rules.risky_effect('button', '发送') == 'send'
	assert rules.risky_effect('button', '发送邮件') == 'send'
	assert rules.risky_effect('button', '删除记录') == 'delete'
	assert rules.risky_effect('button', '删除历史') == 'delete'
	assert rules.risky_effect('button', 'publish now') == 'publish'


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
# V2 Pillar 4: Resilient smart Mode (4B-4C; 4A retired by PR #4 L1-only)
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

	# Counter-only text drift (00:01 -> 00:02) succeeds and returns base64 image.
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[tick, tick]))
	encoded = await state.capture_deferred_screenshot(browser, summary, include_regions=True)
	assert encoded is not None and len(encoded) > 0

	# Negative safety: substantive text drift MUST still reject the deferred screenshot.
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[tick, mutated]))
	assert await state.capture_deferred_screenshot(browser, summary, include_regions=True) is None


async def test_capture_aligned_state_rereads_fresh_before_after_same_doc_settle(monkeypatch):
	"""Wave A1: after settling sleep on same-doc retry, attempt 2 MUST bracket with a fresh post-sleep before."""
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
	"""Wave A1: <head> title marquee on text-bearing pages and centerScroll[1] scrollHeight do not invalidate DOM."""
	b1 = {**viewport(text='Inbox\nMail 1'), 'title': '您有1封新邮件', 'centerScroll': [120, 800]}
	a1 = {**viewport(text='Inbox\nMail 1'), 'title': '封新邮件 您有1', 'centerScroll': [120, 1400]}
	assert state._alignment(b1) == state._alignment(a1)
	# Must still distinguish centerScroll=None vs centerScroll=[0, 500] (e.g. modal appearing over scroller)
	assert state._alignment({**b1, 'centerScroll': None}) != state._alignment({**b1, 'centerScroll': [0, 500]})
	# Empty-text canvas pages keep title in alignment
	assert state._alignment({**b1, 'text': '   ', 'title': 'Sheet 1'}) != state._alignment(
		{**b1, 'text': '   ', 'title': 'Sheet 2'}
	)


async def test_alignment_safe_links_and_attempt2_ambient_carousel_bounds(monkeypatch):
	"""Wave A1: exact-URL link counter drift passes on attempt 1; 1-card ambient carousel passes on attempt 2 ONLY; modals rejected."""
	l_old = [{'text': '12 条评论', 'url': 'https://example.org/p/1'}]
	l_new = [{'text': '13 条评论', 'url': 'https://example.org/p/1'}]
	l_retarget = [{'text': '12 条评论', 'url': 'https://example.org/p/1?id=2'}]
	assert state._safe_links_equivalent(l_old, l_new) is True
	assert state._safe_links_equivalent(l_old, l_retarget) is False

	# Attempt-1 counter-only drift keeps screenshot even in non-enforce mode!
	v_a = {**viewport(text='Post\n12 条评论'), 'links': l_old}
	v_b = {**viewport(text='Post\n13 条评论'), 'links': l_new}
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[v_a, v_b]))
	browser = Mock()
	s1 = native_summary()
	browser.get_browser_state_summary = AsyncMock(return_value=s1)
	res = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='record')
	assert res is s1 and res.screenshot == 'png' and not res.jev_screenshot_deferred

	# Attempt-2 bounded 1-card ambient ad rotation (2 symmetric link diff, 4 lines text, 0 scroll) passes on attempt 2
	ad1 = {**viewport(text='Main\nAd A\nLine 2'), 'links': [{'text': 'Ad A', 'url': 'https://example.org/ad1'}]}
	ad2 = {**viewport(text='Main\nAd B\nLine 2'), 'links': [{'text': 'Ad B', 'url': 'https://example.org/ad2'}]}
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[ad1, ad2, ad2, ad1]))
	monkeypatch.setattr(state.asyncio, 'sleep', AsyncMock())
	s_a, s_b = native_summary(), native_summary()
	browser.get_browser_state_summary = AsyncMock(side_effect=[s_a, s_b])
	res2 = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='enforce')
	assert res2 is s_b and res2.screenshot == 'png' and res2.jev_alignment_drift is not None

	# Negative safety: modal / large list mutation (>6 lines or >2 links) MUST STILL BE REJECTED on attempt 2!
	big1 = {**viewport(text='Main'), 'links': [{'text': 'A', 'url': 'https://example.org/a'}]}
	big2 = {
		**viewport(text='Main\n' + '\n'.join(f'Row {i}' for i in range(10))),
		'links': [{'text': f'L{i}', 'url': f'https://example.org/{i}'} for i in range(4)],
	}
	monkeypatch.setattr(state, 'read_visible_text', AsyncMock(side_effect=[big1, big2, big1, big2]))
	browser.get_browser_state_summary = AsyncMock(side_effect=[native_summary(), native_summary()])
	res3 = await state.capture_aligned_state(browser, include_recent_events=False, alignment_mode='enforce')
	assert isinstance(res3, state.UnalignedState)


# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Wave A3: Delete Safety, Digit-Normalized Multi-Step Cycles, Discard Cap & 2-Pass Literal Resolver
# ---------------------------------------------------------------------------


def test_wave_a3_risky_effect_never_exempts_delete_settings_or_rules():
	for destructive in ('删除配置', '删除规则', '删除设置', 'Delete rules', 'delete config', 'delete settings'):
		assert rules.risky_effect('button', destructive) == 'delete', destructive
	# Non-destructive settings suffixes remain safe.
	for safe_label in ('发布设置', '发送选项', 'publish settings', 'send options'):
		assert rules.risky_effect('button', safe_label) is None, safe_label


def test_wave_a3_progress_state_key_and_loop_detection_invariants():
	from browser_use.agent.jev.service import _action_cycle, _intent_target, _repeated_intent
	from browser_use.agent.jev.views import ActionRecord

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

	# Ticking clock collapses in progress_state_key, while distinct input values stay distinct!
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

	# Period-2 cycle (A -> B -> A -> B) under ticking timers MUST be caught!
	cyc = [
		rec(1, 'button|A', 's1', 's2', 'pA', 'pB', key='1'),
		rec(2, 'button|B', 's2', 's3', 'pB', 'pA', key='2'),
		rec(3, 'button|A', 's3', 's4', 'pA', 'pB', key='3'),
		rec(4, 'button|B', 's4', 's5', 'pB', 'pA', key='4'),
	]
	assert _action_cycle(cyc) == 2

	# Degenerate single-button pagination (Next x4 where raw state advances Page 1 -> 2 -> 3 -> 4 -> 5) MUST NOT trigger!
	pag = [
		rec(1, 'button|下一页', 'page1', 'page2', 'pSame', 'pSame', key='1'),
		rec(2, 'button|下一页', 'page2', 'page3', 'pSame', 'pSame', key='2'),
		rec(3, 'button|下一页', 'page3', 'page4', 'pSame', 'pSame', key='3'),
		rec(4, 'button|下一页', 'page4', 'page5', 'pSame', 'pSame', key='4'),
	]
	assert _action_cycle(pag) is None

	# _repeated_intent catches ticking-timer repeated clicks on non-increment buttons, but exempts increment controls (`>`, `撤销`, `+`)!
	tick_clicks = [
		rec(1, 'button|打开菜单', 's1', 's2', 'pA', 'pA', key='1'),
		rec(2, 'button|打开菜单', 's2', 's3', 'pA', 'pA', key='2'),
		rec(3, 'button|打开菜单', 's3', 's4', 'pA', 'pA', key='3'),
	]
	assert len(_repeated_intent(tick_clicks, 'CLICK', 'button|打开菜单', None, target_name='打开菜单')) == 3
	assert _repeated_intent(tick_clicks, 'CLICK', 'button|打开菜单', None, target_name='撤销') == []
	assert _repeated_intent(tick_clicks, 'CLICK', 'button|打开菜单', None, target_name='>') == []

	# _intent_target preserves disambiguating row / item_position digits!
	row1 = Candidate(key='10', kind='element', role='button', name='删除', context={'row': '第1行', 'item_position': '1 of 5'})
	row2 = Candidate(key='11', kind='element', role='button', name='删除', context={'row': '第2行', 'item_position': '2 of 5'})
	assert _intent_target(row1) != _intent_target(row2)


def test_wave_a3_resolve_input_literal_fixes_case14_case79_and_unique_nearby():
	# Live bug #14: field_hint="advanced-search-year-start" MUST NOT synonym-match "语言检索范围=中文" on multi-field form!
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

	# Live bug #79: empty value after splitting on ';' MUST return None (defer to text_helper), NEVER empty string ""!
	recip = Candidate(key='3', kind='element', role='textbox', name='收件人', editable=True)
	assert decision.resolve_input_literal('收件人追加字符=;', recip, [recip]) is None

	# Unique nearby_text (>=2 alnum/CJK) matches; duplicate nearby_text or 1-char '-' row does NOT match!
	f_unique = Candidate(key='4', kind='element', role='textbox', name='', editable=True, context={'nearby_text': '联系邮箱'})
	f_other = Candidate(key='5', kind='element', role='textbox', name='', editable=True, context={'nearby_text': '联系电话'})
	assert decision.resolve_input_literal('联系邮箱=a@b.com', f_unique, [f_unique, f_other]) == 'a@b.com'

	f_dup1 = Candidate(key='6', kind='element', role='textbox', name='', editable=True, context={'nearby_text': '时间范围'})
	f_dup2 = Candidate(key='7', kind='element', role='textbox', name='', editable=True, context={'nearby_text': '时间范围'})
	assert decision.resolve_input_literal('时间范围=2025', f_dup1, [f_dup1, f_dup2]) is None

	f_hyphen = Candidate(key='8', kind='element', role='textbox', name='', editable=True, context={'row': '-'})
	assert decision.resolve_input_literal('start-date=2025-01-01', f_hyphen, [f_hyphen, f_other]) is None


async def test_wave_a3_precheck_discard_cap_hands_back_after_three_discards(jev_browser, httpserver, tmp_path):
	from browser_use.agent.jev.views import ActionRecord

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
# Wave A4: Concurrency-Safe UsageLedger, Adaptive Download Timeout & Preview Fallback
# ---------------------------------------------------------------------------


async def test_wave_a4_usage_ledger_concurrent_invocations_do_not_misattribute_to_other(tmp_path):
	import asyncio
	from types import SimpleNamespace

	from browser_use.agent.jev.trace import JevTrace
	from browser_use.agent.jev.usage import UsageLedger
	from browser_use.llm.views import ChatInvokeUsage
	from browser_use.tokens.service import TokenCost

	cost = TokenCost(include_cost=False)
	trace = JevTrace(tmp_path / 'usage.jsonl', 'agent-wave-a4')
	ledger = UsageLedger(cost, trace)
	summary_started = asyncio.Event()
	release_summary = asyncio.Event()

	class FakeLLM:
		def __init__(self, model: str, tokens: int, *, wait: bool = False):
			self.model = model
			self.tokens = tokens
			self.wait = wait

		async def ainvoke(self, messages, **kwargs):
			usage = ChatInvokeUsage(
				prompt_tokens=self.tokens,
				prompt_cached_tokens=0,
				prompt_cache_creation_tokens=0,
				prompt_image_tokens=0,
				completion_tokens=10,
				total_tokens=self.tokens + 10,
			)
			if self.wait:
				summary_started.set()
				await release_summary.wait()
			cost.add_usage(self.model, usage)
			return SimpleNamespace(completion='ok', usage=usage)

	summary_llm = FakeLLM('summary-m', 100, wait=True)
	text_llm = FakeLLM('text-m', 50, wait=False)

	t_summary = asyncio.create_task(ledger.invoke(1, 'summary', cast(BaseChatModel, summary_llm), []))
	await summary_started.wait()
	await ledger.invoke(2, 'text', cast(BaseChatModel, text_llm), [])
	release_summary.set()
	await t_summary
	await ledger.sync_other(3)

	assert ledger.roles['summary'].calls == 1 and ledger.roles['summary'].prompt_tokens == 100
	assert ledger.roles['text'].calls == 1 and ledger.roles['text'].prompt_tokens == 50
	assert ledger.roles['other'].calls == 0


def test_wave_a4_click_download_timeout_deny_list_and_signals():
	from browser_use.browser.watchdogs.default_action_watchdog import DefaultActionWatchdog

	def fake_node(tag: str, attrs: dict[str, str], text: str = ''):
		node = Mock()
		node.tag_name = tag
		node.attributes = attrs
		node.get_all_children_text = Mock(return_value=text)
		return node

	timeout = DefaultActionWatchdog._click_download_timeout
	assert timeout(fake_node('input', {'type': 'text'})) == 0.0
	assert timeout(fake_node('input', {'type': 'checkbox'})) == 0.0
	assert timeout(fake_node('textarea', {})) == 0.0
	assert timeout(fake_node('div', {'role': 'tab'}, '详情')) == 0.0
	assert timeout(fake_node('a', {'download': ''}, '保存')) == 0.5
	assert timeout(fake_node('a', {'href': 'https://x.test/report.pdf'}, '查看')) == 0.5
	assert timeout(fake_node('button', {}, '导出 CSV')) == 0.5
	assert timeout(fake_node('div', {'onclick': 'blobDownload()'}, '生成报告')) == 0.15


def test_wave_a4_research_state_preview_fallback_while_summary_pending(tmp_path):
	from browser_use.agent.jev.research import CaptureStore

	store = CaptureStore(tmp_path / 'captures', 'agent-a4')
	obs = Observation(
		step=1,
		url='https://example.org/doc',
		title='Doc',
		scroll={'y': 0, 'viewport_height': 800, 'page_height': 800, 'pixels_above': 0, 'pixels_below': 0},
		visible_text='First line of content\n' + 'x' * 300,
		links=[],
		candidates={},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='fp-a4',
	)
	rec = store.add('sg1', 1, {'url': obs.url, 'title': obs.title, 'text': obs.visible_text, 'links': []})
	rs = store.research_state(obs)
	assert rs is not None
	preview = rs['collected_pages'][0]['summary']
	assert preview is not None and preview.startswith('First line of content') and len(preview) <= 200
	rec.summary = 'Concise LLM summary'
	rs2 = store.research_state(obs)
	assert rs2 is not None and rs2['collected_pages'][0]['summary'] == 'Concise LLM summary'


# ---------------------------------------------------------------------------
# Wave B: Multiline <form> Enter, Rich-Text Caret/Replace/Value/Format & Combobox
# ---------------------------------------------------------------------------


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


async def test_wave_b_rich_text_caret_formatting_tag_void_safety_and_multiparagraph_replace(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/wave-b-rt',
		"""
		<div id="ed-fmt" role="textbox" aria-label="格式正文" contenteditable="true" style="width:400px;height:120px;border:1px solid #ccc"><p>前文</p><p><strong id="b"><br></strong></p></div>
		<div id="ed-zwsp" role="textbox" aria-label="零宽格式" contenteditable="true" style="width:400px;height:120px;border:1px solid #ccc"><p>前文<span id="red" style="color:rgb(255,0,0)">&#8203;</span></p></div>
		<div id="ed-void" role="textbox" aria-label="组件正文" contenteditable="true" style="width:400px;height:120px;border:1px solid #ccc"><p>起点<span id="void-pill" contenteditable="false" data-slate-void="true">[附件]</span></p></div>
		<div id="ed-multi" role="textbox" aria-label="多段正文" contenteditable="true" style="width:400px;height:140px;border:1px solid #ccc"><p>旧第一段</p><p>旧第二段</p></div>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	by_id = {node.attributes.get('id'): node for node in summary.dom_state.selector_map.values()}

	from browser_use.browser.events import TypeTextEvent

	# 1. Typing with clear=False collapses inside empty trailing <strong> and styled <span>
	await jev_browser.event_bus.dispatch(TypeTextEvent(node=by_id['ed-fmt'], text='加粗字', clear=False))
	assert await browser_eval(jev_browser, "document.getElementById('b').textContent") == '加粗字'
	await jev_browser.event_bus.dispatch(TypeTextEvent(node=by_id['ed-zwsp'], text='红字', clear=False))
	assert '红字' in await browser_eval(jev_browser, "document.getElementById('red').textContent")

	# 2. Void non-editable pill is NEVER entered or mutated when typing with clear=False
	await jev_browser.event_bus.dispatch(TypeTextEvent(node=by_id['ed-void'], text='后缀', clear=False))
	assert await browser_eval(jev_browser, "document.getElementById('void-pill').textContent") == '[附件]'
	assert '后缀' in await browser_eval(jev_browser, "document.getElementById('ed-void').innerText")

	# 3. Replacing a multi-paragraph editor succeeds cleanly (no textContent vs selection newline mismatch!)
	await jev_browser.event_bus.dispatch(TypeTextEvent(node=by_id['ed-multi'], text='全新替换内容', clear=True))
	assert await browser_eval(jev_browser, "document.getElementById('ed-multi').innerText.trim()") == '全新替换内容'


async def test_wave_b_rich_text_value_format_and_non_editable_combobox(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/wave-b-obs',
		"""
		<div id="ed" role="textbox" aria-label="邮件正文" contenteditable="true" style="width:400px;height:160px;font-family:sans-serif">
			<span class="ql-placeholder" aria-hidden="true">请输入正文</span>
			<p><span style="font-family:Georgia">引用段落</span> <a href="https://example.org/ref">参考链接</a></p>
		</div>
		<div id="custom-combo" role="combobox" tabindex="0" onclick="window.opened=true" style="width:160px;height:32px;border:1px solid #999">选择分类</div>
		<input id="input-combo" role="combobox" type="text" aria-label="搜索城市" style="width:160px;height:32px">
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)

	# Rich-text Candidate.value skips placeholder/aria-hidden and includes real content
	ed_cand = next(c for c in obs.candidates['TYPE_TEXT'] if c.name == '邮件正文')
	assert ed_cand.value is not None
	assert '引用段落' in ed_cand.value and '请输入正文' not in ed_cand.value

	# read_rich_text_format reports fontFamily + a[href] link
	assert ed_cand.index is not None
	ed_node = summary.dom_state.selector_map[ed_cand.index]
	fmt = await state.read_rich_text_format(jev_browser, ed_node)
	assert fmt is not None and 'font=Georgia' in fmt and 'link=https://example.org/ref' in fmt

	# Non-editable <div role="combobox"> is CLICK-only; <input role="combobox"> stays editable!
	type_ids = {
		summary.dom_state.selector_map[c.index].attributes.get('id') for c in obs.candidates['TYPE_TEXT'] if c.index is not None
	}
	click_ids = {
		summary.dom_state.selector_map[c.index].attributes.get('id') for c in obs.candidates['CLICK'] if c.index is not None
	}
	assert 'custom-combo' not in type_ids and 'custom-combo' in click_ids
	assert 'input-combo' in type_ids
