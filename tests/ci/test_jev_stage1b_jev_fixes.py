"""Stage 1B tests: field identity (unlabeled + generic placeholders), offscreen in operation, SlimInst, and scroll alignment."""

from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast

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
	System1Reply,
)
from browser_use.dom.views import SerializedDOMState
from tests.ci.jev_support import jev_browser as _jev_browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.jev_support import serve_page
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_dom_perception import _make_node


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
			<div class="nested-foreign-label">
				<div><label for="other-id">Email</label></div>
				<input id="nested-bare" type="text" />
			</div>
			<input id="other-id" type="text" />
		</form>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	fields = obs.candidates['TYPE_TEXT']
	by_id = {}
	for c in fields:
		assert c.index is not None
		node = summary.dom_state.selector_map[c.index]
		by_id[node.attributes.get('id')] = c

	# 1) Unlabeled Weibo-style inputs recover nearby_text (skipping pure URL prefix) with inferred provenance
	assert by_id['nick'].context.get('nearby_text') == '昵称'
	assert by_id['nick'].nearby_text_inferred is True
	assert by_id['domain'].context.get('nearby_text') == '个性域名'
	# Heuristic nearby_text helps Jev/Text Helper without triggering deterministic literal bypass!
	assert decision.resolve_input_literal('昵称=WrongBypass', by_id['nick'], fields) is None

	# 2) Generic placeholder "请输入" inputs recover their distinct question titles AND reach Text Helper via field_info()
	assert '就业帮助' in by_id['q14'].context.get('nearby_text', '')
	assert '企业招聘会' in by_id['q16'].context.get('nearby_text', '')
	assert '就业帮助' in helpers.field_info(by_id['q14'])['context'].get('nearby_text', '')
	assert '企业招聘会' in helpers.field_info(by_id['q16'])['context'].get('nearby_text', '')

	# 3) Anti-bleed guard: container with 2 controls or direct/nested <label for="other-id"> MUST NOT leak onto unrelated inputs
	assert 'nearby_text' not in by_id['a1'].context
	assert 'nearby_text' not in by_id['a2'].context
	assert 'nearby_text' not in by_id['bare'].context
	assert 'nearby_text' not in by_id['nested-bare'].context
	assert decision.resolve_input_literal('Email=leak@test.com', by_id['nested-bare'], fields) is None


def test_truncated_container_scan_refuses_to_infer_exclusive_label():
	# Container with >80 children exceeds scan cap -> must fail closed and NOT infer an exclusive label
	parent = _make_node('div', node_id=1)
	lbl = _make_node('div', node_id=2, text='Header Label')
	inp = _make_node('input', node_id=3, attrs={'id': 'a'})
	fillers = [_make_node('span', node_id=10 + i, text=f'x{i}') for i in range(85)]
	inp2 = _make_node('input', node_id=200, attrs={'id': 'b'})
	parent.children_nodes = [lbl, inp, *fillers, inp2]
	for ch in parent.children_nodes:
		ch.parent_node = parent
	label, explicit = state._exclusive_field_label(inp)
	assert label == '' and explicit is False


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
	unmeasured_idx = Candidate(key='55', kind='scroll', index=55, role='div', name='Scrollable panel')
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
	unlabeled_with_placeholder_tb = Candidate(
		key='11',
		kind='element',
		index=11,
		role='textbox',
		tag='input',
		input_type='text',
		name='',
		placeholder='foo',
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
		candidates={
			'SCROLL_DOWN': [page_scroll, region, unmeasured_idx],
			'SCROLL_UP': [page_scroll, region, unmeasured_idx],
			'TYPE_TEXT': [labeled_tb, unlabeled_with_placeholder_tb],
		},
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
		['SCROLL_DOWN', 'SCROLL_UP', 'TYPE_TEXT', 'STEP_DONE'],
		selected_targets={
			'SCROLL_DOWN': [page_scroll, region, unmeasured_idx],
			'SCROLL_UP': [page_scroll, region, unmeasured_idx],
			'TYPE_TEXT': [labeled_tb, unlabeled_with_placeholder_tb],
		},
	)
	wire = components.compact_questions(shared, qs, {}, obs=obs, run=run)

	# obs.scroll must NOT be mutated
	assert obs.scroll == orig_scroll
	# wire page.scroll adds viewports_above/below
	assert shared['page']['scroll']['viewports_above'] == 2.0
	assert shared['page']['scroll']['viewports_below'] == 0.0
	# scroll_targets and scroll_down_target criteria expose physical remaining_px & direction-bound last=scroll_not_moved
	assert len(shared['page']['scroll_targets']) == 3
	sd = wire['scroll_down_target']['criteria']
	su = wire['scroll_up_target']['criteria']
	assert 'remaining_px=0' in sd['page'] and 'can_scroll=false' in sd['page'] and 'last=scroll_not_moved' in sd['page']
	# SCROLL_DOWN failure MUST NOT leak onto SCROLL_UP!
	assert 'last=scroll_not_moved' not in su['page']
	assert 'remaining_px=1440' in su['page'] and 'can_scroll=true' in su['page']
	assert 'remaining_px=1500' in sd['region:18743'] and 'can_scroll=true' in sd['region:18743']
	# Unmeasured indexed scroll container MUST NOT fabricate can_scroll=true
	assert 'can_scroll' not in sd['55'] and 'can_scroll' not in su['55']
	idx_summary = next(item for item in shared['page']['scroll_targets'] if item['key'] == '55')
	assert 'can_scroll_down' not in idx_summary and 'can_scroll_up' not in idx_summary

	# observed_values keeps labeled textbox and omits unlabeled textbox even when placeholder="foo" is present!
	ov = shared['page']['observed_values']
	assert any('[10] "昵称" value="用户7994"' in x for x in ov)
	assert not any('[11]' in x for x in ov)
	assert not any('placeholder=' in x for x in ov)

	# fit_request drops scroll_targets, viewports_*, AND inline scroll notes so borderline requests stay under budget!
	base_size = decision.request_size(shared, wire, 'jev-latest', with_image=False)
	trimmed_state, trimmed_wire, new_size = components.fit_request(shared, wire, 'jev-latest', False, base_size - 1)
	assert new_size < base_size
	assert 'scroll_targets' not in trimmed_state['page']
	assert 'viewports_above' not in trimmed_state['page']['scroll']
	assert 'remaining_px=' not in trimmed_wire['scroll_down_target']['criteria']['page']
	assert 'last=scroll_not_moved' not in trimmed_wire['scroll_down_target']['criteria']['page']
	# All scroll candidates remain intact (not displaced)
	assert set(trimmed_wire['scroll_down_target']['criteria'].keys()) == {'page', 'region:18743', '55'}


async def test_focus_click_review_handles_offscreen_candidate_without_keyerror(tmp_path):
	agent = make_agent(
		'Click button',
		[],
		JevSettings(jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'),
	)
	ex = agent._jev
	assert ex is not None
	on_btn = Candidate(key='1', kind='element', index=1, role='button', tag='button', name='Save')
	off_btn = Candidate(
		key='2', kind='element', index=2, role='button', tag='button', name='Next', context={'offscreen': 'below'}
	)
	obs = Observation(
		step=1,
		url='https://example.test/',
		title='T',
		visible_text='T',
		fingerprint='fp',
		scroll={'x': 0, 'y': 0, 'pixels_above': 0, 'pixels_below': 500},
		links=[],
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		candidates={'CLICK': [on_btn]},
		offscreen_clicks=[off_btn],
	)
	summary = cast(
		Any,
		SimpleNamespace(
			url='https://example.test/',
			state_error=None,
			jev_alignment_drift=None,
			jev_viewport={'target_id': 't1', 'document': 1.0, 'url': 'https://example.test/'},
			dom_state=SerializedDOMState(None, {}),
		),
	)
	questions_dict = {
		'operation': {
			'type': 'choice',
			'criteria': {'CLICK': {'current_targets': ['[1] button "Save"', '[2] button "Next"']}},
			'instructions': '',
		},
		'click_target': {'type': 'choice', 'criteria': {'1': on_btn.criterion(), '2': off_btn.criterion()}, 'instructions': ''},
	}
	reply = System1Reply(
		answers={
			'operation': {'choice': 'CLICK', 'confidence': 0.9, 'probabilities': {'CLICK': 0.9}},
			'click_target': {'choice': '2', 'confidence': 0.6, 'probabilities': {'2': 0.6, '1': 0.4}},
		},
		latency_ms=10,
		attempts=[],
		has_probabilities=True,
	)
	proofs, aliases = await ex._focus_click_review(summary, obs, reply, questions_dict)
	assert proofs == {} and aliases == {}
	await ex.aclose()


def test_iframe_body_field_info_and_literal_resolution_with_auxiliary_iframe():
	from browser_use.agent.jev import prompts

	main_body = Candidate(
		key='101', kind='element', index=101, role='textbox', tag='body', name='iframe body', editable=True, rich_text=True
	)
	main_with_aux_content = Candidate(
		key='108',
		kind='element',
		index=108,
		role='textbox',
		tag='body',
		name='iframe body',
		value='Discuss AI assistant sidebar changes',
		context={'editor_format': 'plain="AI assistant sidebar"'},
		editable=True,
		rich_text=True,
	)
	aux_body = Candidate(
		key='102',
		kind='element',
		index=102,
		role='textbox',
		tag='body',
		name='webaiIframe (iframe body)',
		editable=True,
		rich_text=True,
	)
	aux_underscore = Candidate(
		key='104',
		kind='element',
		index=104,
		role='textbox',
		tag='body',
		name='ai_assistant (iframe body)',
		editable=True,
		rich_text=True,
	)
	aux_cn_body_helper = Candidate(
		key='106',
		kind='element',
		index=106,
		role='textbox',
		tag='div',
		name='AI 正文助手',
		editable=True,
		rich_text=True,
	)
	aux_sidebar = Candidate(
		key='107',
		kind='element',
		index=107,
		role='textbox',
		tag='div',
		name='sidebar editor',
		editable=True,
		rich_text=True,
	)
	aux_context_only = Candidate(
		key='109',
		kind='element',
		index=109,
		role='textbox',
		tag='div',
		name='',
		context={'dialog': '智能写作助手'},
		editable=True,
		rich_text=True,
	)
	chat_box = Candidate(
		key='110',
		kind='element',
		index=110,
		role='textbox',
		tag='div',
		name='消息',
		editable=True,
		rich_text=True,
	)
	second_main = Candidate(
		key='105',
		kind='element',
		index=105,
		role='textbox',
		tag='body',
		name='iframe body',
		editable=True,
		rich_text=True,
	)
	plain_subj = Candidate(key='103', kind='element', index=103, role='textbox', tag='input', name='主题', editable=True)

	# 1) TEXT_PROMPT treats rich_text=true as capability (NOT main body identity) and warns against auxiliary/chat widgets
	assert 'rich_text=true' in prompts.TEXT_PROMPT
	assert 'is the main email or document body editor' not in prompts.TEXT_PROMPT
	assert 'auxiliary_editor=true' in prompts.TEXT_PROMPT
	assert 'chat box' in prompts.TEXT_PROMPT
	assert 'sidebar' in prompts.TEXT_PROMPT

	# 2) field_info() distinguishes capability (rich_text) from auxiliary_editor without content false positives
	main_info = helpers.field_info(main_body)
	assert main_info.get('rich_text') is True and 'auxiliary_editor' not in main_info
	content_info = helpers.field_info(main_with_aux_content)
	assert content_info.get('rich_text') is True and 'auxiliary_editor' not in content_info
	for aux in (aux_body, aux_underscore, aux_cn_body_helper, aux_sidebar, aux_context_only):
		aux_info = helpers.field_info(aux)
		assert aux_info.get('rich_text') is True
		assert aux_info.get('auxiliary_editor') is True
	chat_info = helpers.field_info(chat_box)
	assert chat_info.get('rich_text') is True and 'auxiliary_editor' not in chat_info
	plain_info = helpers.field_info(plain_subj)
	assert 'rich_text' not in plain_info and 'auxiliary_editor' not in plain_info

	# 3) Single primary + auxiliary (webai, ai_assistant, AI 正文助手, sidebar) resolves body to main only
	val = decision.resolve_input_literal('主题=会议通知; 正文=明早九点开会', main_body, [plain_subj, main_body, aux_body])
	assert val == '明早九点开会'
	assert decision.resolve_input_literal('主题=会议通知; 正文=明早九点开会', aux_body, [plain_subj, main_body, aux_body]) is None
	assert (
		decision.resolve_input_literal('主题=会议通知; 正文=明早九点开会', main_body, [plain_subj, main_body, aux_underscore])
		== '明早九点开会'
	)
	assert (
		decision.resolve_input_literal('主题=会议通知; 正文=明早九点开会', main_body, [plain_subj, main_body, aux_cn_body_helper])
		== '明早九点开会'
	)
	assert (
		decision.resolve_input_literal(
			'主题=会议通知; 正文=明早九点开会', aux_cn_body_helper, [plain_subj, main_body, aux_cn_body_helper]
		)
		is None
	)
	assert (
		decision.resolve_input_literal('主题=会议通知; 正文=明早九点开会', main_body, [plain_subj, main_body, aux_sidebar])
		== '明早九点开会'
	)
	assert (
		decision.resolve_input_literal('主题=会议通知; 正文=明早九点开会', aux_sidebar, [plain_subj, main_body, aux_sidebar])
		is None
	)
	# Solo auxiliary editor (even when name contains "正文") must NOT receive body auto-fill
	assert decision.resolve_input_literal('正文=明早九点开会', aux_body, [plain_subj, aux_body]) is None
	assert decision.resolve_input_literal('正文=明早九点开会', aux_cn_body_helper, [plain_subj, aux_cn_body_helper]) is None
	assert decision.resolve_input_literal('明早九点开会', aux_body, [aux_body]) is None
	# Chat box explicitly named "消息" must NOT accept synthetic body auto-fill, while direct "消息=" still resolves
	assert decision.resolve_input_literal('正文=明早九点开会', chat_box, [chat_box]) is None
	assert decision.resolve_input_literal('消息=你好', chat_box, [chat_box]) == '你好'
	# Two primary rich-text editors are ambiguous and must NOT auto-fill body
	assert decision.resolve_input_literal('正文=明早九点开会', main_body, [plain_subj, main_body, second_main]) is None


async def test_text_helper_payload_exposes_auxiliary_editor_and_capability_prompt():
	import json

	from tests.ci.conftest import create_mock_llm

	main_body = Candidate(
		key='101', kind='element', index=101, role='textbox', tag='body', name='iframe body', editable=True, rich_text=True
	)
	aux_webai = Candidate(
		key='102',
		kind='element',
		index=102,
		role='textbox',
		tag='body',
		name='webaiIframe (iframe body)',
		editable=True,
		rich_text=True,
	)
	aux_cn = Candidate(
		key='106',
		kind='element',
		index=106,
		role='textbox',
		tag='div',
		name='AI 正文助手',
		editable=True,
		rich_text=True,
	)
	plain_subj = Candidate(key='103', kind='element', index=103, role='textbox', tag='input', name='主题', editable=True)
	obs = Observation(
		step=1,
		url='https://mail.example.test/compose',
		title='写信',
		visible_text='主题 正文 AI 正文助手',
		fingerprint='fp-mail',
		scroll={'x': 0, 'y': 0},
		links=[],
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		candidates={'TYPE_TEXT': [plain_subj, main_body, aux_webai, aux_cn]},
	)
	run = _run('Write email body', 'Body filled')
	captured: list[tuple[str, str, dict[str, Any]]] = []
	mock_llm = create_mock_llm(['{"text": null}', '{"text": "明早九点开会"}'])

	async def fake_invoke(role, llm, messages, **kwargs):
		captured.append((role, str(messages[0].content), json.loads(str(messages[1].content))))
		return await llm.ainvoke(messages, **kwargs)

	model_helpers = helpers.ModelHelpers(JevSettings(), mock_llm, fake_invoke, 5.0)

	# 1) Auxiliary webaiIframe receives auxiliary_editor=True and honest capability prompt; returns None
	aux_result = await model_helpers.text('给同事发邮件，正文写：明早九点开会', run, obs, aux_webai, [])
	assert aux_result is None
	role1, sys_prompt1, payload1 = captured[0]
	assert role1 == 'text'
	assert 'is the main email or document body editor' not in sys_prompt1
	assert 'auxiliary_editor=true' in sys_prompt1
	assert payload1['field']['key'] == '102'
	assert payload1['field']['rich_text'] is True
	assert payload1['field']['auxiliary_editor'] is True
	fields_by_key = {f['key']: f for f in payload1['page']['fields']}
	assert fields_by_key['101'].get('rich_text') is True and 'auxiliary_editor' not in fields_by_key['101']
	assert fields_by_key['102'].get('rich_text') is True and fields_by_key['102'].get('auxiliary_editor') is True
	assert fields_by_key['106'].get('rich_text') is True and fields_by_key['106'].get('auxiliary_editor') is True
	assert 'rich_text' not in fields_by_key['103'] and 'auxiliary_editor' not in fields_by_key['103']

	# 2) Primary iframe body receives rich_text=True with NO auxiliary_editor flag and returns body text
	main_result = await model_helpers.text('给同事发邮件，正文写：明早九点开会', run, obs, main_body, [])
	assert main_result == '明早九点开会'
	_, _, payload2 = captured[1]
	assert payload2['field']['key'] == '101'
	assert payload2['field']['rich_text'] is True
	assert 'auxiliary_editor' not in payload2['field']


def test_placeholder_name_source_excluded_from_observed_values():
	field = Candidate(
		key='10',
		kind='element',
		index=10,
		role='textbox',
		tag='input',
		name='请输入邮箱',
		placeholder='请输入邮箱',
		name_source='placeholder',
		value='draft@example.test',
		editable=True,
	)
	obs = Observation(
		step=1,
		url='https://example.test/form',
		title='Form',
		viewport_width=1280,
		viewport_height=720,
		scroll={},
		visible_text='',
		links=[],
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=None,
		fingerprint='fp-ph',
		candidates={'TYPE_TEXT': [field]},
	)
	shared = {'current_subgoal': {'objective': 'Fill'}, 'page': {'scroll': {}}}
	original = {
		'operation': {'instructions': '', 'criteria': {'TYPE_TEXT': {'current_targets': ['[10] textbox "请输入邮箱"']}}},
		'type_text_target': {'instructions': '', 'criteria': {'10': field.criterion()}},
	}
	components.compact_questions(shared, original, {}, obs=obs)
	assert 'observed_values' not in shared['page']


def test_foreign_label_aborts_earlier_heading_and_explicit_label_isolates_text():
	row1 = _make_node('div', node_id=1)
	heading = _make_node('h3', node_id=2, text='无关大标题')
	foreign_lbl = _make_node('label', node_id=3, attrs={'for': 'other_input'}, text='别人标签')
	inp = _make_node('input', node_id=4, attrs={'id': 'my_input', 'type': 'text'})
	row1.children_nodes = [heading, foreign_lbl, inp]
	for ch in row1.children_nodes:
		ch.parent_node = row1
	label, explicit = state._exclusive_field_label(inp)
	assert label == '' and explicit is False

	# Sibling container with both matching <label for="x"> and extra non-label hint text isolates only <label> text
	row2 = _make_node('div', node_id=10)
	wrap = _make_node('div', node_id=11)
	match_lbl = _make_node('label', node_id=12, attrs={'for': 'nick'}, text='昵称')
	extra_span = _make_node('span', node_id=13, text='每月仅可修改一次')
	wrap.children_nodes = [match_lbl, extra_span]
	for ch in wrap.children_nodes:
		ch.parent_node = wrap
	nick_inp = _make_node('input', node_id=14, attrs={'id': 'nick', 'type': 'text'})
	row2.children_nodes = [wrap, nick_inp]
	for ch in row2.children_nodes:
		ch.parent_node = row2
	label2, explicit2 = state._exclusive_field_label(nick_inp)
	assert label2 == '昵称' and explicit2 is True
