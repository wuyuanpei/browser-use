"""Regression tests for first-principles Jev harness fixes (#12, #26, #31, #33, #52, #68, #90)."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from pytest_httpserver import HTTPServer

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
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_alignment import native_summary, viewport
from tests.ci.test_jev_executor import close_driver, routed, start_stage


async def test_interaction_controls_expose_only_their_own_action(jev_browser, httpserver):
	icon = '<svg width="20" height="20" class="reds-icon"><path d="M0 0h20v20H0z"/></svg>'
	counts = ''.join(
		f'<span id="{kind}" class="{kind}-wrapper" onclick="void 0">{icon}'
		f'<span id="{kind}-count" class="count" selected-disabled-search="">{count}</span></span>'
		for kind, count in [('like', '275'), ('collect', '189'), ('chat', '6')]
	)
	url = serve_page(
		httpserver,
		'/interaction-controls',
		'<style>.buttons span, .negative {cursor:pointer;display:inline-flex;align-items:center;padding:2px}</style>'
		f'<div class="buttons engage-bar-style" id="bar" onclick="void 0">{counts}'
		'<span id="empty" class="like-wrapper" onclick="void 0"><svg class="like-icon" width="20" height="20"></svg></span>'
		'<span id="deep" class="engage-btn" onclick="void 0"><span class="icon-wrap">'
		'<svg width="20" height="20"><use xlink:href="#thumbs-up"/></svg></span><span>1.2w</span></span>'
		'<button class="woo-like-main">\ue60c 1,234</button><button data-testid="shareButton">10万+</button>'
		'<button data-e2e="upvoteCount">1.2万</button><button class="like">\ue60c</button>'
		'<button id="ambiguous"><i class="like"></i><i class="bookmark"></i>7</button></div>'
		'<span id="likely" class="negative likely-rating" onclick="void 0">4.9</span>'
		'<span id="dislike" class="negative dislike-btn" onclick="void 0">12</span>'
		'<span id="date" class="negative like" onclick="void 0">10-15</span>'
		'<button id="full-date" class="like">2026/12/04</button><button id="word" class="like">读后感</button>'
		'<span id="passive" class="negative rating-like-display" style="cursor:pointer">4.9</span>'
		'<nav>' + '<div>' * 15 + '<button id="channel">关注</button>' + '</div>' * 15 + '</nav>'
		'<article><header><button id="follow">\ue00f 关注</button></header></article>',
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	clicks = obs.candidates['CLICK']
	nodes = summary.dom_state.selector_map
	by_id = {nodes[c.index].attributes.get('id'): c for c in clicks if c.index is not None}
	for name, hint, effect in [
		('275', 'like', 'like'),
		('189', 'bookmark', 'bookmark'),
		('6', 'comment', None),
		('1.2w', 'like', 'like'),
		('1,234', 'like', 'like'),
		('10万+', 'share', None),
		('1.2万', 'like', 'like'),
	]:
		matches = [c for c in clicks if c.name == name]
		assert matches, name
		assert all((c.context.get('action_hint'), c.risky_effect) == (hint, effect) for c in matches), matches
	pua_only_like_buttons = [c for c in clicks if c.tag == 'button' and c.name == '']
	assert len(pua_only_like_buttons) == 1
	assert (pua_only_like_buttons[0].context.get('action_hint'), pua_only_like_buttons[0].risky_effect) == ('like', 'like')
	assert len([c for c in clicks if c.name == '1.2w']) == 1
	assert by_id['empty'].context['action_hint'] == by_id['empty'].risky_effect == 'like'
	# The SVGs under the listener and under each count must not survive as unguarded click targets.
	for c in clicks:
		if c.index is not None and c.tag in {'svg', 'path'} and not c.name:
			assert not any(
				n.attributes.get('id') in {'empty', 'like', 'collect', 'chat'} for n in state._control_ancestors(nodes[c.index])
			)
	assert by_id['channel'].risky_effect is None
	assert by_id['follow'].risky_effect == 'follow'
	# Unlabeled generic multi-control container #bar is pruned by Stage 5 while every inner control remains intact.
	assert 'bar' not in by_id
	for key in ('ambiguous', 'likely', 'dislike', 'date', 'full-date', 'word', 'passive'):
		assert by_id[key].context.get('action_hint') is None and by_id[key].risky_effect is None


@pytest.mark.parametrize(
	('check_mode', 'target_id', 'effect'),
	[('enforce', 'owner', 'like'), ('enforce', 'count', 'like'), ('record', 'owner', 'like'), ('record', 'follow', 'follow')],
)
async def test_readonly_subgoal_checks_social_click(jev_browser, httpserver, tmp_path, check_mode, target_id, effect):
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body='<div class="buttons engage-bar-style"><span id="owner" class="like-wrapper like-active" '
		'style="display:inline-flex;align-items:center;cursor:pointer" onclick="out.value=1">'
		'<svg width="20" height="20"></svg><span id="count" class="count" selected-disabled-search="">275</span></span>'
		'<button id="follow" onclick="out.value=1">\ue00f 关注</button><output id="out"></output></div>',
		checks=JevChecks(risky_action='enforce') if check_mode == 'enforce' else JevChecks(),
	)
	run = executor.runs[-1]
	run.params.may_submit = False
	try:
		summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
		index = next(i for i, node in summary.dom_state.selector_map.items() if node.attributes.get('id') == target_id)
		FakeJev(httpserver, [{'operation': 'CLICK', 'target': f'[{index}]'}])
		out = await routed(agent)
		events = [json.loads(line) for line in (tmp_path / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
		checks = [e for e in events if e['event'] == 'check' and e['name'] == 'risky_action']
		assert len(checks) == 1 and effect in checks[0]['detail']
		if check_mode == 'enforce':
			assert out.model_output is None and run.handback and run.handback.reason == 'risk_not_allowed'
			assert (
				checks[0]['outcome'] == 'blocked'
				and await browser_eval(jev_browser, 'document.querySelector("output").value') == ''
			)
		else:
			assert out.model_output and checks[0]['outcome'] == 'would_block'
			assert await browser_eval(jev_browser, 'document.querySelector("output").value') == '1'
	finally:
		await close_driver(agent)


async def test_passive_social_count_span_dedup_keeps_non_layout_guarded(jev_browser, httpserver, tmp_path):
	# Aligns with Xiaohongshu's engage-bar DOM (102_xiaoyi_4_12 / 55_xiaoyi_18):
	# pure-layout passive count spans collapse into their owner, while non-layout
	# inner spans stay guarded with inherited action_hint and risky_effect.
	body = """
	<style>
		.engage-bar-style .like-wrapper, .engage-bar-style .collect-wrapper {
			cursor: pointer; display: inline-flex; align-items: center; gap: 4px; padding: 4px 8px;
		}
		.engage-bar-style .like-lottie { display: inline-block; width: 24px; height: 24px; }
		.engage-bar-style .count, .engage-bar-style .like-count { font-size: 14px; line-height: 16px; }
	</style>
	<div class="buttons engage-bar-style">
		<span id="xhs-like" class="like-wrapper like-active" data-v-4e093e84="" data-v-650bdca2="">
			<span class="like-lottie" data-v-4e093e84=""></span>
			<span class="count" data-v-4e093e84="">5492</span>
		</span>
		<span id="xhs-collect" class="collect-wrapper" data-v-4e093e84="" data-v-650bdca2="">
			<svg width="20" height="20"></svg>
			<span class="count" data-v-4e093e84="">680</span>
		</span>
		<span id="xhs-hint-like" class="like-wrapper" data-v-4e093e84="">
			<svg width="20" height="20"></svg>
			<span class="like-count" data-v-4e093e84="">99</span>
		</span>
		<span id="ambiguous-inner" style="cursor:pointer;display:inline-flex;padding:4px 8px" onclick="void 0"><i class="like"></i><i class="bookmark"></i><span class="like-count">77</span></span>
		<span id="xhs-guarded" class="like-wrapper like-active" data-v-4e093e84="" data-v-650bdca2="">
			<svg width="20" height="20"></svg>
			<span id="xhs-guarded-count" class="count" data-v-4e093e84="" selected-disabled-search="">275</span>
		</span>
	</div>
	<output id="out"></output>
	<script>
		for (const el of document.querySelectorAll('.like-wrapper, .collect-wrapper')) {
			el.addEventListener('click', () => { out.value = el.id; });
		}
	</script>
	"""
	agent, executor, _ = await start_stage(jev_browser, httpserver, tmp_path, body=body, checks=JevChecks(risky_action='enforce'))
	run = executor.runs[-1]
	run.params.may_submit = False
	try:
		summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
		obs = await state.observe(jev_browser, summary, JevSettings(), 1)
		clicks = obs.candidates['CLICK']
		nodes = summary.dom_state.selector_map

		for label, target_id, hint in [
			('5492', 'xhs-like', 'like'),
			('680', 'xhs-collect', 'bookmark'),
			('99', 'xhs-hint-like', 'like'),
		]:
			matches = [c for c in clicks if c.name == label]
			assert len(matches) == 1, (label, matches)
			assert matches[0].index is not None
			assert nodes[matches[0].index].attributes.get('id') == target_id
			assert (matches[0].context.get('action_hint'), matches[0].risky_effect) == (hint, hint)
			assert 'contains_same_label' not in matches[0].context

		ambiguous_matches = [c for c in clicks if c.name == '77']
		assert len(ambiguous_matches) == 2, ambiguous_matches
		ambiguous_inner = next(c for c in ambiguous_matches if c.context.get('inside_same_label') == 'true')
		assert ambiguous_inner.risky_effect == 'like'

		guarded_matches = [c for c in clicks if c.name == '275']
		assert len(guarded_matches) == 2, guarded_matches
		assert all((c.context.get('action_hint'), c.risky_effect) == ('like', 'like') for c in guarded_matches), guarded_matches
		inner_guarded = next(c for c in guarded_matches if c.context.get('inside_same_label') == 'true')
		assert inner_guarded.index is not None and not nodes[inner_guarded.index].has_js_click_listener

		# Enforce check still blocks clicking the retained non-layout inner count span,
		# while clicking the deduplicated outer like-wrapper succeeds when allowed.
		guarded_index = next(i for i, node in nodes.items() if node.attributes.get('id') == 'xhs-guarded-count')
		FakeJev(httpserver, [{'operation': 'CLICK', 'target': f'[{guarded_index}]'}])
		out = await routed(agent)
		assert out.model_output is None and run.handback is not None and run.handback.reason == 'risk_not_allowed'
		assert await browser_eval(jev_browser, 'out.value') == ''

		like_index = next(i for i, node in nodes.items() if node.attributes.get('id') == 'xhs-like')
		res = await Tools().registry.execute_action('click', {'index': like_index}, browser_session=jev_browser)
		assert not res.error
		assert await browser_eval(jev_browser, 'out.value') == 'xhs-like'
	finally:
		await close_driver(agent)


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
		(
			'<label for="choice">原生标签</label><input id="choice" aria-label="邮件正文">',
			'邮件正文',
			"choice.setAttribute('aria-label','删除确认')",
		),
	],
	ids=['radio-label', 'submit-value', 'button-text', 'aria-label-over-native-label'],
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


@pytest.mark.parametrize(('cross_origin', 'title'), [(False, ''), (False, '写信正文'), (True, '写信正文')])
async def test_dispatch_names_frame_editor_from_live_host(jev_browser, httpserver, tmp_path, cross_origin, title):
	with HTTPServer(host='127.0.0.1', port=0, threaded=True) as other_origin:
		source = serve_page(
			other_origin if cross_origin else httpserver,
			'/editor',
			"""<style>html,body{height:100%;margin:0}</style>
			<script>document.body.contentEditable = 'true'; document.body.setAttribute('aria-label', '富文本编辑器');
			document.body.append('奥创：这是一封预约会议邮件');
			onmessage = event => {
				if (event.source === parent && event.data === 'edit') {
					document.body.textContent = '观察后修改的正文';
					parent.postMessage(document.body.textContent, '*');
				}
			};
			document.body.onclick = () => parent.postMessage('editor-click', '*');</script>""",
		)
		agent, executor, _ = await start_stage(
			jev_browser,
			httpserver,
			tmp_path,
			body=f'<iframe title="{title}" style="width:540px;height:220px" src="{source}"></iframe><output></output>'
			"<script>onmessage=e=>{if(e.data==='editor-click')document.querySelector('output').textContent='clicked'}</script>",
		)
		expected = f'{title} (iframe body)' if title else 'iframe body'
		FakeJev(httpserver, [{'operation': 'CLICK', 'target': expected}] * 2)
		try:
			out = await routed(agent, execute=False)
			target = executor._record_target
			routed_obs = executor._routed_observation
			assert out.model_output and target is not None and target.tag == 'body' and target.name == expected
			assert routed_obs is not None and target.index is not None
			node = routed_obs.dom_state.selector_map[target.index]
			edited = await browser_eval(
				jev_browser,
				"""new Promise(resolve => {
					const frame = document.querySelector('iframe').contentWindow;
					const receive = event => {
						if (event.source !== frame) return;
						removeEventListener('message', receive);
						resolve(event.data);
					};
					addEventListener('message', receive);
					frame.postMessage('edit', '*');
				})""",
			)
			assert edited == '观察后修改的正文'
			assert await state.live_click_name(jev_browser, node) == (title or 'iframe body')
			agent.state.last_model_output = out.model_output
			await agent._execute_actions()
			assert await browser_eval(jev_browser, 'document.querySelector("output").textContent') == 'clicked'
			assert (await routed(agent, execute=False)).model_output
			target = executor._record_target
			assert target is not None and target.tag == 'body' and target.name == expected
			await browser_eval(jev_browser, "document.querySelector('iframe').title='广告弹窗'")
			blocked = await executor.on_dispatch(agent)
			assert blocked and blocked.error == 'The click target text changed before dispatch. Observe the page again.'
		finally:
			await close_driver(agent)


@pytest.mark.parametrize(('title', 'rename'), [('', False), ('点击观看', False), ('点击观看', True)])
async def test_dispatch_image_link_uses_alt_and_visible_badge(jev_browser, httpserver, tmp_path, title, rename):
	caption = '【全球CEO对话中国】波音全球集团总裁：中国经济增长对于全球至关重要'
	badge = '最新 1042 05:05'
	image = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7'
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body=f'<a href="#v1" title="{title}"><img src="{image}" alt="{caption}"><span>{badge}</span></a>',
	)
	FakeJev(httpserver, [{'operation': 'CLICK', 'target': caption}])
	try:
		assert (await routed(agent, execute=False)).model_output
		target = executor._record_target
		routed_obs = executor._routed_observation
		assert target is not None and target.tag == 'a' and caption in target.name and badge in target.name
		assert routed_obs is not None and target.index is not None
		node = routed_obs.dom_state.selector_map[target.index]
		assert await state.live_click_name(jev_browser, node) == f'{caption} {badge}'
		if rename:
			await browser_eval(jev_browser, "document.querySelector('img').alt='今日美食推荐教程'")
			blocked = await executor.on_dispatch(agent)
			assert blocked and blocked.error == 'The click target text changed before dispatch. Observe the page again.'
		else:
			assert await executor.on_dispatch(agent) is None
	finally:
		await close_driver(agent)


async def test_live_click_names_editor_labels_and_visible_images(jev_browser, httpserver):
	url = serve_page(
		httpserver,
		'/click-names',
		"""<div id="editor" contenteditable="true" aria-label="邮件正文">已写内容</div>
		<div id="bare" contenteditable="true">已写内容</div><div id="textbox" role="textbox" tabindex="0">已写内容</div>
		<label for="dual">原生标签</label><input id="dual" aria-label="搜索关键词">
		<button id="icon" title="删除"><svg></svg></button><a id="images" href="#x">前
		  <span style="display:none"><img alt="display none"></span>
		  <span aria-hidden="true"><img alt="aria hidden"></span>
		  <img role="presentation" alt="presentational">
		  <span style="visibility:hidden"><img style="visibility:visible;width:20px;height:20px" alt="可见图"></span>后</a>
		<div id="host"></div><script>host.attachShadow({mode:'open'}).innerHTML =
		  '<span id="innerLabel">内部名称</span><button id="shadowBtn" aria-labelledby="innerLabel">按钮</button>';</script>""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)
	nodes = {node.attributes.get('id'): node for node in summary.dom_state.selector_map.values()}
	for name, expected in {
		'editor': '邮件正文',
		'bare': '',
		'textbox': '',
		'dual': '搜索关键词',
		'icon': '删除',
		'images': '前 可见图 后',
		'shadowBtn': '内部名称',
	}.items():
		assert await state.live_click_name(jev_browser, nodes[name]) == expected
	await browser_eval(jev_browser, "bare.textContent = textbox.textContent = '输入后的正文'")
	assert await state.live_click_name(jev_browser, nodes['bare']) == ''
	assert await state.live_click_name(jev_browser, nodes['textbox']) == ''


@pytest.mark.parametrize('rename', [False, True])
async def test_editor_content_change_passes_dispatch_and_rename_blocks(jev_browser, httpserver, tmp_path, rename):
	agent, executor, _ = await start_stage(
		jev_browser, httpserver, tmp_path, body='<div id="editor" contenteditable="true" aria-label="邮件正文">已写内容</div>'
	)
	FakeJev(httpserver, [{'operation': 'CLICK', 'target': '邮件正文'}])
	try:
		assert (await routed(agent, execute=False)).model_output
		await browser_eval(jev_browser, "editor.innerText='新的正文'")
		if rename:
			await browser_eval(jev_browser, "editor.setAttribute('aria-label','删除确认')")
			blocked = await executor.on_dispatch(agent)
			assert blocked and blocked.error == 'The click target text changed before dispatch. Observe the page again.'
		else:
			assert await executor.on_dispatch(agent) is None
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


async def test_select_options_retain_field_hint_and_range_summary_to_disambiguate_hour_and_minute(jev_browser, httpserver):
	hour_opts = ''.join(f'<option value="{h}">{h}</option>' for h in range(24))
	min_opts = ''.join(f'<option value="{m}">{m}</option>' for m in range(60))
	url = serve_page(
		httpserver,
		'/sina-schedule-selects',
		f"""
		<form name="frm_writemail">
			<select id="objComposeHour">{hour_opts}</select>时
			<select id="objComposeMinute">{min_opts}</select>分
			<select aria-label="Region"><option value="sh">Shanghai</option><option value="bj">Beijing</option></select>
		</form>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False)
	obs = await state.observe(jev_browser, summary, JevSettings(), 1)
	opts_20 = [c for c in obs.candidates['SELECT'] if c.option_text == '20']
	assert len(opts_20) == 2
	by_hint = {c.context.get('field_hint'): c for c in opts_20}
	assert set(by_hint) == {'objComposeHour', 'objComposeMinute'}
	assert by_hint['objComposeHour'].context.get('select') == '0..23 (24 options)'
	assert by_hint['objComposeMinute'].context.get('select') == '0..59 (60 options)'
	region_opt = next(c for c in obs.candidates['SELECT'] if c.option_text == 'Shanghai')
	assert region_opt.context.get('select') == 'Region'
