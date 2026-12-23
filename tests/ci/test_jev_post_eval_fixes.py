"""Regression tests for the 5 issues diagnosed from the 39-task official DeepSeek paired eval."""

import html

from browser_use.agent.jev import decision, helpers, planner_context, prompts, rich_text
from browser_use.agent.jev.views import Candidate, JevSettings
from browser_use.agent.message_manager.views import HistoryItem
from browser_use.agent.prompts import SystemPrompt
from browser_use.agent.service import Agent
from browser_use.agent.views import AgentStepInfo
from tests.ci.conftest import create_mock_llm
from tests.ci.jev_support import FakeJev, browser_eval, serve_page
from tests.ci.jev_support import jev_browser as _jev_browser_fixture  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.test_jev_executor import close_driver, routed, start_stage


def _cand(key: str, *, name: str = '', rich_text: bool = False) -> Candidate:
	return Candidate(
		key=key,
		kind='element',
		index=int(key) if key.isdigit() else None,
		role='textbox',
		tag='body' if rich_text else 'input',
		name=name,
		editable=True,
		rich_text=rich_text,
	)


def test_fix1_preserve_planner_memory_and_deepseek_full_schema(tmp_path):
	from browser_use.llm.deepseek.chat import ChatDeepSeek

	agent = Agent(
		task='Send email',
		llm=create_mock_llm(),
		jev=JevSettings(jev_api_key='local-test', trace_path=tmp_path / 'trace.jsonl'),
	)
	assert agent._use_compact_planner_output() is True
	output_cls = agent._planner_output_format()

	# Salvaged non-finish turn synthesizes concise current-action note without copying stale prior memory.
	agent._message_manager.state.agent_history_items.append(HistoryItem(step_number=1, memory='Next: open compose page.'))
	salvaged = output_cls.model_validate(
		{
			'memory': None,
			'action': [
				{
					'edit_rich_text': {
						'mode': 'replace',
						'html': '<p>Hello</p>',
						'reason': 'Compose formatted body',
					}
				}
			],
		}
	)
	agent._preserve_planner_memory(salvaged)
	assert salvaged.memory == 'edit_rich_text: Compose formatted body'

	# Finish turns intentionally allow empty memory (must NOT overwrite).
	fin = output_cls.model_validate(
		{
			'memory': '',
			'action': [{'finish': {'success': True, 'reason': 'All verified'}}],
		}
	)
	agent._preserve_planner_memory(fin)
	assert fin.memory == ''

	# Non-thinking DeepSeek keeps the full AgentOutput envelope to prevent top-level action flattening.
	ds_no_think = ChatDeepSeek(model='deepseek-flash', api_key='test-key', thinking=False)
	ds_agent = Agent(
		task='Send email',
		llm=ds_no_think,
		jev=JevSettings(jev_api_key='local-test', trace_path=tmp_path / 'ds_trace.jsonl'),
	)
	assert ds_agent._use_compact_planner_output() is False
	ds_schema = ds_agent._planner_output_format().model_json_schema()
	assert 'evaluation_previous_goal' in ds_schema['properties'] and 'next_goal' in ds_schema['properties']
	assert '<compact_output>' not in str(ds_agent._message_manager.system_prompt.content)

	# Thinking DeepSeek still keeps compact_planner_output enabled.
	ds_think = ChatDeepSeek(model='deepseek-flash', api_key='test-key', thinking=True)
	ds_think_agent = Agent(
		task='Send email',
		llm=ds_think,
		jev=JevSettings(jev_api_key='local-test', trace_path=tmp_path / 'ds_think_trace.jsonl'),
	)
	assert ds_think_agent._use_compact_planner_output() is True

	# Negative-prompt attention magnet phrase must stay absent from compact output extensions.
	assert 'never flatten' not in prompts.COMPACT_OUTPUT_EXTENSION
	assert 'never flatten' not in prompts.COMPACT_OUTPUT_OPTIONAL_REASON_EXTENSION


async def test_fix2_rich_text_generic_hint_ignores_auxiliary_iframe_in_chromium(jev_browser, httpserver):
	"""On mail pages with an auxiliary AI iframe (e.g. 139 Mail webaiIframe), field_hint='正文' resolves the main body."""
	body_doc = "<body><p></p><script>document.designMode='on'</script></body>"
	aux_doc = "<body><p>AI助手</p><script>document.designMode='on'</script></body>"
	url = serve_page(
		httpserver,
		'/mail-139-aux',
		f"""
		<iframe id="main-editor" style="width:600px;height:280px;border:1px solid #888"
		        srcdoc="{html.escape(body_doc)}"></iframe>
		<iframe id="webaiIframe" name="webaiIframe" title="webaiIframe"
		        style="width:360px;height:280px;border:1px solid #ccc"
		        srcdoc="{html.escape(aux_doc)}"></iframe>
		""",
	)
	await jev_browser.navigate_to(url)
	summary = await jev_browser.get_browser_state_summary(include_screenshot=False)

	# 1. Generic hint "正文" succeeds despite auxiliary webaiIframe.
	res = await rich_text.execute_rich_text_edit(
		jev_browser,
		summary,
		None,
		mode='replace',
		html_content="<p style='font-size:16pt'><b>主正文内容</b></p>",
		field_hint='正文',
	)
	assert res.ok and res.text_verified and res.style_verified, res.summary_text
	main_text = await browser_eval(jev_browser, "document.getElementById('main-editor').contentDocument.body.innerText.trim()")
	aux_text = await browser_eval(jev_browser, "document.getElementById('webaiIframe').contentDocument.body.innerText.trim()")
	assert main_text == '主正文内容'
	assert aux_text == 'AI助手'

	# 2. Omitting field_hint also targets the primary body instead of failing on webaiIframe.
	summary2 = await jev_browser.get_browser_state_summary(include_screenshot=False)
	res2 = await rich_text.execute_rich_text_edit(
		jev_browser,
		summary2,
		None,
		mode='append',
		html_content='<p>追加行</p>',
	)
	assert res2.ok and res2.text_verified, res2.summary_text

	# 3. Explicitly requesting field_hint='webai' still targets the auxiliary iframe directly.
	summary3 = await jev_browser.get_browser_state_summary(include_screenshot=False)
	res3 = await rich_text.execute_rich_text_edit(
		jev_browser,
		summary3,
		None,
		mode='replace',
		html_content='<p>定向改写AI</p>',
		field_hint='webai',
	)
	assert res3.ok and res3.text_verified, res3.summary_text
	assert (
		await browser_eval(jev_browser, "document.getElementById('webaiIframe').contentDocument.body.innerText.trim()")
		== '定向改写AI'
	)


def test_fix3_iframe_body_field_info_and_literal_resolution_with_auxiliary_iframe():
	main_body = _cand('101', name='iframe body', rich_text=True)
	aux_body = _cand('102', name='webaiIframe (iframe body)', rich_text=True)
	plain_subj = _cand('103', name='主题', rich_text=False)

	# field_info surfaces rich_text=True only for rich-text editors.
	assert helpers.field_info(main_body).get('rich_text') is True
	assert 'rich_text' not in helpers.field_info(plain_subj)
	assert 'rich_text=true' in prompts.TEXT_PROMPT

	# resolve_input_literal matches 正文=... against main iframe body even with webaiIframe present.
	val = decision.resolve_input_literal('主题=会议通知; 正文=明早九点开会', main_body, [plain_subj, main_body, aux_body])
	assert val == '明早九点开会'
	assert decision.resolve_input_literal('主题=会议通知; 正文=明早九点开会', aux_body, [plain_subj, main_body, aux_body]) is None


def test_fix4_isolated_prompt_removes_conflicting_toolbar_rule_and_keeps_variants():
	# Default isolated mode removes the old conflicting toolbar-first line and mandates edit_rich_text.
	default_sys = str(
		SystemPrompt(use_thinking=True, flash_mode=False, jev_mode='isolated', jev_component_view=True)
		.get_system_message()
		.content
	)
	assert 'Enable the required rich-text formatting before entering' not in default_sys
	assert 'ALWAYS use edit_rich_text' in default_sys
	assert 'System1 cannot press Ctrl+A' in default_sys

	# Opt-in rich_source and formatted_input variants still keep their own instructions cleanly.
	rich_src = str(
		SystemPrompt(use_thinking=True, flash_mode=False, jev_mode='isolated', jev_rich_source=True).get_system_message().content
	)
	assert 'source_body' in rich_src
	fmt_in = str(
		SystemPrompt(use_thinking=True, flash_mode=False, jev_mode='isolated', jev_formatted_input=True)
		.get_system_message()
		.content
	)
	assert 'formatted_body' in fmt_in


async def test_fix5_discarded_click_drift_does_not_trigger_step_error_until_cap(jev_browser, httpserver, tmp_path):
	"""A single click_name_drift discard must let System1 re-observe instead of aborting as step_error."""
	agent, executor, _ = await start_stage(
		jev_browser,
		httpserver,
		tmp_path,
		body='<button id="btn" type="button">保存草稿</button>',
	)
	FakeJev(
		httpserver,
		[
			{'operation': 'CLICK', 'target': '保存草稿'},
			{'operation': 'CLICK', 'target': '继续编辑'},
		],
	)
	try:
		# Step 1: System1 predicts click on "保存草稿", then button mutates before dispatch -> discarded.
		out1 = await routed(agent, execute=False)
		assert out1.model_output is not None
		await browser_eval(jev_browser, "document.getElementById('btn').textContent = '继续编辑'")
		agent.state.last_model_output = out1.model_output
		await agent._execute_actions()
		assert executor.last_step_was_discarded() is True
		await agent._post_process()
		assert agent.state.consecutive_failures == 0

		# Step 2: Next route in the same subgoal must NOT hand back with step_error; System1 re-observes and acts.
		summary2 = await agent._prepare_context(AgentStepInfo(1, 20))
		out2 = await executor.route(agent, summary2)
		assert out2.model_output is not None
		assert executor.runs[-1].handback is None
	finally:
		await close_driver(agent)


def test_fix5_collect_rule_and_converged_p0_p1_guards(tmp_path):
	from browser_use.agent.jev import research, rules
	from browser_use.agent.jev.views import DelegateSubgoalParams, Handback, SubgoalRun
	from browser_use.llm.deepseek.chat import ChatDeepSeek

	# 1. COLLECT_RULE skips bare search lists / tag-only stubs while allowing sequential qualifying items.
	assert 'make saving it the next stage' not in planner_context.COLLECT_RULE
	assert 'skip bare search-result lists' in planner_context.COLLECT_RULE
	assert 'expand and COLLECT multiple qualifying items sequentially' in planner_context.COLLECT_RULE

	# 2. Full 7-key DeepSeek prompt gets in-place <output> brevity (NOT a tail block after </output>).
	ds_agent = Agent(
		task='Read posts',
		llm=ChatDeepSeek(model='deepseek-flash', api_key='test-key', thinking=False),
		jev=JevSettings(jev_api_key='local-test', trace_path=tmp_path / 'trace.jsonl'),
	)
	sys_txt = str(ds_agent._message_manager.system_prompt.content)
	assert '1-2 brief sentences (<=50 words)' in sys_txt
	assert 'Leave "current_plan_item" and "plan_update" null' in sys_txt
	assert sys_txt.index('Leave "current_plan_item" and "plan_update" null') < sys_txt.index('</output>')

	# 3. _display_capture_links drops regulatory beian hosts and caps display at 6 while keeping raw record.links.
	raw_links = [
		{'text': '沪ICP备13030189号', 'url': 'https://beian.miit.gov.cn/'},
		{'text': '沪公网安备', 'url': 'https://www.beian.gov.cn/portal/registerSystemInfo'},
		*[{'text': f'笔记{i}', 'url': f'https://www.xiaohongshu.com/explore/{i}'} for i in range(8)],
	]
	cap = research.Capture(
		id='p1',
		agent_id='a1',
		run_id='sg1',
		step=1,
		observed_at='2026-12-23T00:00:00Z',
		url='https://www.xiaohongshu.com/search_result',
		title='Search',
		text='content',
		links=raw_links,
	)
	shown = research._display_capture_links(cap)
	assert len(shown) == 6
	assert all('beian' not in item['url'] for item in shown)
	assert len(cap.links) == 10  # Raw capture links untouched

	# 4. Negative save/submit constraints from original user goal block Save/Submit buttons deterministically.
	assert rules.forbids_save('编辑个人资料但不要保存或提交') is True
	assert rules.forbids_submit('只填1-10题，填写就好，不要提交') is True
	assert rules.forbids_save('新建一篇笔记并保存') is False
	assert rules.is_save_control('button', '保存') is True
	assert rules.is_save_control('link', '保存') is False
	assert rules.is_submit_control('button', '提交') is True

	# 5. Broken scheme-only link in rich_text_format triggers explicit handback warning.
	run = SubgoalRun(
		id='sg1',
		identity='sg1-id',
		started_step=1,
		start_url='https://mail.163.com/',
		start_site='163.com',
		max_actions=15,
		params=DelegateSubgoalParams(objective='insert link', completion='link inserted', reason='r'),
		handback=Handback(reason='step_done', detail='done', step=2),
	)
	hb_text = prompts.render_handback(
		run,
		False,
		rich_text_format='caret=[size=48px]; underline+link=https://="https://www.deepseek.com/"',
	)
	assert 'empty destination (https:// or http://)' in hb_text
