"""Stage 1B tests: field identity (unlabeled + generic placeholders), offscreen in operation, SlimInst, and scroll alignment."""

from copy import deepcopy

from browser_use.agent.jev import components, decision, helpers, questions, state
from browser_use.agent.jev.views import (
	ActionRecord,
	Candidate,
	DelegateSubgoalParams,
	JevSettings,
	Observation,
	ScrollEffect,
	ScrollRegion,
	SubgoalRun,
)
from tests.ci.jev_support import jev_browser as _jev_browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.jev_support import serve_page


def _run(objective: str = 'Fill form', completion: str = 'Done') -> SubgoalRun:
	return SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective=objective, completion=completion, reason='Proceed'),
		identity='fill',
		max_actions=6,
		started_step=1,
		start_url='https://example.test/',
		start_site='example.test',
	)


async def test_unlabeled_and_generic_placeholder_inputs_recover_field_identity_in_chromium(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/form-identity',
		"""
		<form>
			<div class="row">
				<div class="lbl">昵称</div>
				<div class="val"><input id="nick" type="text" value="用户7994" /></div>
			</div>
			<div class="row">
				<div class="lbl">个性域名</div>
				<div class="val"><span>https://weibo.com/</span><input id="domain" type="text" value="" /></div>
			</div>
			<div class="question-card">
				<div class="q-title">14. 您希望学校提供哪些就业帮助？</div>
				<div class="q-body"><textarea id="q14" placeholder="请输入"></textarea></div>
			</div>
			<div class="question-card">
				<div class="q-title">16. 您对企业招聘会有什么建议？</div>
				<div class="q-body"><textarea id="q16" placeholder="请输入"></textarea></div>
			</div>
			<div class="two-in-one">
				<div class="lbl">禁止串行标题</div>
				<input id="a1" type="text" />
				<input id="a2" type="text" />
			</div>
			<div class="foreign-label">
				<label for="other-id">他人标签</label>
				<input id="bare" type="text" />
			</div>
		</form>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	by_id = {}
	for c in obs.candidates['TYPE_TEXT']:
		assert c.index is not None
		node = summary.dom_state.selector_map[c.index]
		by_id[node.attributes.get('id')] = c

	# 1) Unlabeled Weibo-style inputs recover nearby_text (skipping pure URL prefix)
	assert by_id['nick'].context.get('nearby_text') == '昵称'
	assert by_id['domain'].context.get('nearby_text') == '个性域名'

	# 2) Generic placeholder "请输入" inputs recover their distinct question titles AND reach Text Helper via field_info()
	assert '就业帮助' in by_id['q14'].context.get('nearby_text', '')
	assert '企业招聘会' in by_id['q16'].context.get('nearby_text', '')
	assert '就业帮助' in helpers.field_info(by_id['q14'])['context'].get('nearby_text', '')
	assert '企业招聘会' in helpers.field_info(by_id['q16'])['context'].get('nearby_text', '')

	# 3) Anti-bleed guard: container with 2 controls or <label for="other-id"> MUST NOT leak onto unrelated inputs
	assert 'nearby_text' not in by_id['a1'].context
	assert 'nearby_text' not in by_id['a2'].context
	assert 'nearby_text' not in by_id['bare'].context


def test_operation_target_exposes_offscreen_direction_and_slim_instructions():
	off = Candidate(key='10', kind='element', index=10, role='div', tag='div', name='家乡', context={'offscreen': 'below'})
	on = Candidate(key='11', kind='element', index=11, role='button', tag='button', name='保存')
	page_scroll = Candidate(key='page', kind='scroll', role='page', name='the whole page')
	obs = Observation(
		step=1,
		url='https://example.test/',
		title='Profile',
		visible_text='Profile',
		fingerprint='fp',
		scroll={'x': 0, 'y': 0, 'pixels_above': 0, 'pixels_below': 800},
		links=[],
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		candidates={'CLICK': [on, off], 'SCROLL_DOWN': [page_scroll]},
	)
	qs = decision.build_questions(
		obs,
		_run('Edit hometown', 'Hometown updated'),
		['CLICK', 'SCROLL_DOWN', 'STEP_DONE'],
		selected_targets={'CLICK': [on, off], 'SCROLL_DOWN': [page_scroll]},
	)
	op_targets = qs['operation']['criteria']['CLICK']['current_targets']
	assert any('家乡' in item and 'offscreen:below' in item for item in op_targets)
	assert any('保存' in item and 'offscreen' not in item for item in op_targets)

	# SlimInst: scroll_down_target uses SCROLL_TARGET_RULES and omits table/nested/TYPE_TEXT rules
	scroll_inst = qs['scroll_down_target']['instructions']
	assert questions.SCROLL_TARGET_RULES in scroll_inst
	assert questions.TARGET_TABLE_RULE not in scroll_inst
	assert questions.TARGET_NESTED_RULE not in scroll_inst
	assert 'TYPE_TEXT' not in scroll_inst

	# Click target omits conditional table/repeated/nested rules when candidates lack those fields
	click_inst = qs['click_target']['instructions']
	assert questions.CLICK_TARGET_RULES in click_inst
	assert questions.TARGET_TABLE_RULE not in click_inst
	assert questions.TARGET_REPEATED_RULE not in click_inst
	assert questions.TARGET_NESTED_RULE not in click_inst

	# Conditional rules ARE included when candidates actually carry table_row / item_position / inside_same_label
	nested_table = Candidate(
		key='12',
		kind='element',
		index=12,
		role='span',
		tag='span',
		name='甘肃',
		context={'table_row': '地区', 'item_position': '1 of 2', 'inside_same_label': 'true'},
	)
	qs2 = decision.build_questions(
		obs,
		_run(),
		['CLICK'],
		selected_targets={'CLICK': [nested_table]},
	)
	click_inst2 = qs2['click_target']['instructions']
	assert questions.TARGET_TABLE_RULE in click_inst2
	assert questions.TARGET_REPEATED_RULE in click_inst2
	assert questions.TARGET_NESTED_RULE in click_inst2


def test_scroll_container_alignment_and_safe_labeled_observed_values():
	page_scroll = Candidate(key='page', kind='scroll', role='page', name='the whole page')
	region = Candidate(key='region:18743', kind='scroll', role='region', name='Scrollable region')
	labeled_tb = Candidate(
		key='10',
		kind='element',
		index=10,
		role='textbox',
		tag='input',
		name='',
		value='用户7994',
		editable=True,
		context={'nearby_text': '昵称'},
	)
	unlabeled_tb = Candidate(
		key='11',
		kind='element',
		index=11,
		role='textbox',
		tag='input',
		name='',
		value='secret-default',
		editable=True,
	)
	obs = Observation(
		step=2,
		url='https://example.test/list',
		title='List',
		visible_text='Items',
		fingerprint='fp2',
		viewport_width=1280,
		viewport_height=720,
		scroll={'x': 0, 'y': 1440, 'pixels_above': 1440, 'pixels_below': 0},
		scroll_regions=[
			ScrollRegion(
				key='region:18743',
				backend_node_id=18743,
				target_id='t1',
				document=1.0,
				scroll_top=0,
				scroll_height=2000,
				client_height=500,
			)
		],
		links=[],
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		candidates={'SCROLL_DOWN': [page_scroll, region], 'TYPE_TEXT': [labeled_tb, unlabeled_tb]},
	)
	run = _run('Scroll list to bottom', 'Last item visible')
	run.actions.append(
		ActionRecord(
			n=1,
			step=1,
			run_id='sg1',
			operation='SCROLL_DOWN',
			target_key='page',
			bu_action={'scroll': {'down': True}},
			fingerprint_before='fp1',
			url_before='https://example.test/list',
			url_after='https://example.test/list',
			status='executed_ok',
			page_changed=False,
			scroll_effect=ScrollEffect(
				target_key='page',
				measurable=True,
				url_changed=False,
				root_delta_y=0,
				center_delta_y=0,
			),
		)
	)
	orig_scroll = deepcopy(obs.scroll)
	shared = decision.build_state(obs, run, 'Scroll list', [], None)
	qs = decision.build_questions(
		obs,
		run,
		['SCROLL_DOWN', 'TYPE_TEXT', 'STEP_DONE'],
		selected_targets={'SCROLL_DOWN': [page_scroll, region], 'TYPE_TEXT': [labeled_tb, unlabeled_tb]},
	)
	wire = components.compact_questions(shared, qs, {}, obs=obs, run=run)

	# obs.scroll must NOT be mutated
	assert obs.scroll == orig_scroll
	# wire page.scroll adds viewports_above/below
	assert shared['page']['scroll']['viewports_above'] == 2.0
	assert shared['page']['scroll']['viewports_below'] == 0.0
	# scroll_targets and scroll_down_target criteria expose physical remaining_px & last=scroll_not_moved
	assert len(shared['page']['scroll_targets']) == 2
	sd = wire['scroll_down_target']['criteria']
	assert 'remaining_px=0' in sd['page'] and 'can_scroll=false' in sd['page'] and 'last=scroll_not_moved' in sd['page']
	assert 'remaining_px=1500' in sd['region:18743'] and 'can_scroll=true' in sd['region:18743']

	# observed_values keeps labeled textbox (with label!) and omits unlabeled bare textbox
	ov = shared['page']['observed_values']
	assert any('[10] "昵称" value="用户7994"' in x for x in ov)
	assert not any('[11]' in x for x in ov)

	# fit_request drops scroll_targets before displacing candidates when over budget
	trimmed_state, _, _ = components.fit_request(shared, wire, 'jev-latest', False, 10)
	assert 'scroll_targets' not in trimmed_state['page']
