"""Unit tests for DeepSeek tool_calls salvage using real Registry RootModel action schemas."""

from browser_use.agent.jev.views import AnswerFinishParams, DelegateSubgoalParams
from browser_use.agent.views import AgentOutput
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.tools.registry.service import Registry


def _real_jev_output_model():
	reg = Registry()

	@reg.action('Delegate subgoal', param_model=DelegateSubgoalParams)
	async def delegate_subgoal(params: DelegateSubgoalParams):
		return None

	@reg.action('Finish task', param_model=AnswerFinishParams)
	async def finish(params: AnswerFinishParams):
		return None

	action_model = reg.create_action_model()
	return AgentOutput.type_with_custom_actions_compact_thinking(action_model)


_JevOutput = _real_jev_output_model()


def test_extracts_rootmodel_registry_actions():
	extracted = ChatDeepSeek._extract_action_param_models(_JevOutput)
	assert set(extracted.keys()) == {'delegate_subgoal', 'finish'}


def test_salvage_flat_delegate_subgoal_wraps_into_action():
	raw = '{"objective": "Open hot list", "completion": "Hot list visible", "reason": "step 1"}'
	out = ChatDeepSeek._salvage_tool_arguments(raw, _JevOutput)
	assert out is not None
	assert len(out.action) == 1
	dumped = out.action[0].model_dump(exclude_none=True)
	assert dumped['delegate_subgoal']['objective'] == 'Open hot list'
	assert dumped['delegate_subgoal']['completion'] == 'Hot list visible'
	assert dumped['delegate_subgoal']['reason'] == 'step 1'


def test_salvage_flat_finish_wraps_into_action():
	raw = '{"success": true, "reason": "done", "answer": "All verified"}'
	out = ChatDeepSeek._salvage_tool_arguments(raw, _JevOutput)
	assert out is not None
	assert len(out.action) == 1
	dumped = out.action[0].model_dump(exclude_none=True)
	assert dumped['finish']['success'] is True
	assert dumped['finish']['answer'] == 'All verified'


def test_salvage_unquoted_review_note_in_flat_delegate_subgoal():
	raw = (
		'{"objective": "Check star folder", "completion": "Star folder visible", "reason": "verify", '
		'"review_note": 收件箱第一行“会议邮件”旁仍显示星标，改用左侧文件夹核实。, "select_text": null}'
	)
	out = ChatDeepSeek._salvage_tool_arguments(raw, _JevOutput)
	assert out is not None
	dumped = out.action[0].model_dump(exclude_none=True)
	assert dumped['delegate_subgoal']['objective'] == 'Check star folder'
	assert '收件箱第一行' in dumped['delegate_subgoal']['review_note']


def test_salvage_empty_colon_comma_null_values():
	raw = (
		'{"objective": "Click send", "completion": "Sent", "inputs": "", "text_mode": "auto", '
		'"may_submit": true, "requires_action": true, "max_actions": 5, "start_url": , '
		'"start_tab": "", "review_note": "", "select_text": , "select_occurrence": null}'
	)
	out = ChatDeepSeek._salvage_tool_arguments(raw, _JevOutput)
	assert out is not None
	dumped = out.action[0].model_dump(exclude_none=True)
	assert dumped['delegate_subgoal']['objective'] == 'Click send'
	assert dumped['delegate_subgoal']['reason'] == 'Click send'


def test_salvage_trailing_stray_brackets():
	raw = (
		'{"thinking": "ok", "memory": "m1", '
		'"action": [{"delegate_subgoal": {"objective": "Go", "completion": "Done", "reason": "step 1"}}]}]}'
	)
	out = ChatDeepSeek._salvage_tool_arguments(raw, _JevOutput)
	assert out is not None
	assert out.thinking == 'ok'
	assert out.action[0].model_dump(exclude_none=True)['delegate_subgoal']['objective'] == 'Go'


def test_salvage_flat_delegate_subgoal_missing_reason_only():
	raw = '{"objective": "Click send", "completion": "Message sent", "review_note": null}'
	out = ChatDeepSeek._salvage_tool_arguments(raw, _JevOutput)
	assert out is not None
	dumped = out.action[0].model_dump(exclude_none=True)
	assert dumped['delegate_subgoal']['objective'] == 'Click send'
	assert dumped['delegate_subgoal']['completion'] == 'Message sent'
	assert dumped['delegate_subgoal']['reason'] == 'Click send'


def test_salvage_rejects_empty_and_unknown_payloads():
	assert ChatDeepSeek._salvage_tool_arguments('{}', _JevOutput) is None
	assert ChatDeepSeek._salvage_tool_arguments('{"bogus_field": 123}', _JevOutput) is None
	assert ChatDeepSeek._salvage_tool_arguments('{"objective": "missing completion"}', _JevOutput) is None
	assert ChatDeepSeek._salvage_tool_arguments('{"objective": "truncated', _JevOutput) is None
