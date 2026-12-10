"""Regression tests for PR 1: CDP/Agent latency optimizations and LLM missing tool_calls salvage."""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image
from pydantic import BaseModel

from browser_use.agent.jev import helpers as jev_helpers
from browser_use.agent.jev.research import CaptureStore
from browser_use.agent.jev.trace import JevTrace
from browser_use.agent.jev.usage import UsageLedger
from browser_use.agent.jev.views import JevSettings, Observation
from browser_use.agent.jev.vision import prepare_screenshot
from browser_use.agent.service import Agent
from browser_use.browser.watchdogs.default_action_watchdog import DefaultActionWatchdog
from browser_use.llm.base import BaseChatModel
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.llm.exceptions import ModelOutputFormatError
from browser_use.llm.messages import UserMessage
from browser_use.llm.views import ChatInvokeCompletion, ChatInvokeUsage
from browser_use.tokens.service import TokenCost


async def test_usage_ledger_concurrent_invocations_do_not_misattribute_to_other(tmp_path):
	cost = TokenCost(include_cost=False)
	trace = JevTrace(tmp_path / 'usage.jsonl', 'agent-pr1')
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


def test_click_download_timeout_deny_list_and_signals():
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
	assert timeout(fake_node('button', {}, '打开')) == 0.5
	assert timeout(fake_node('div', {'onclick': 'blobDownload()'}, '生成报告')) == 0.15


def test_research_state_preview_fallback_while_summary_pending(tmp_path):
	store = CaptureStore(tmp_path / 'captures', 'agent-pr1')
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
		fingerprint='fp-pr1',
	)
	rec = store.add('sg1', 1, {'url': obs.url, 'title': obs.title, 'text': obs.visible_text, 'links': []})
	rs = store.research_state(obs)
	assert rs is not None
	preview = rs['collected_pages'][0]['summary']
	assert preview is not None and preview.startswith('First line of content') and len(preview) <= 200
	ps = store.planner_state('isolated', 'jev', None, (obs.url, obs.visible_text))
	assert f'[preview] {preview}' in ps and 'x' * 250 not in ps
	rec.summary = 'Concise LLM summary'
	rs2 = store.research_state(obs)
	assert rs2 is not None and rs2['collected_pages'][0]['summary'] == 'Concise LLM summary'
	ps2 = store.planner_state('isolated', 'jev', None, (obs.url, obs.visible_text))
	assert 'Concise LLM summary' in ps2 and '[preview]' not in ps2


class _SampleOut(BaseModel):
	answer: str


async def test_deepseek_missing_tool_calls_salvage_and_format_error(monkeypatch):
	llm = ChatDeepSeek(model='deepseek-chat', api_key='test-key')

	def _resp(content: str | None):
		return SimpleNamespace(
			choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None, content=content), finish_reason='stop')],
			usage=SimpleNamespace(
				prompt_tokens=12, completion_tokens=5, total_tokens=17, model_extra={}, prompt_tokens_details=None
			),
		)

	fake_create = AsyncMock(return_value=_resp('Here is the JSON:\n```json\n{"answer": "ok"}\n```'))
	monkeypatch.setattr(
		llm, '_client', lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
	)
	res = await llm.ainvoke([UserMessage(content='hi')], output_format=_SampleOut)
	assert isinstance(res.completion, _SampleOut) and res.completion.answer == 'ok'
	assert res.usage is not None and res.usage.prompt_tokens == 12

	fake_create.return_value = _resp('Sorry, I forgot to call the tool.')
	with pytest.raises(ModelOutputFormatError) as exc_info:
		await llm.ainvoke([UserMessage(content='hi')], output_format=_SampleOut)
	assert exc_info.value.usage is not None and exc_info.value.usage.prompt_tokens == 12
	assert Agent._planner_format_error(exc_info.value) is not None

	fake_create.return_value = _resp(None)
	with pytest.raises(ModelOutputFormatError, match='Expected tool_calls') as empty_exc:
		await llm.ainvoke([UserMessage(content='hi')], output_format=_SampleOut)
	assert empty_exc.value.raw_text == ''
	assert empty_exc.value.usage is not None and empty_exc.value.usage.prompt_tokens == 12
	assert Agent._planner_format_error(empty_exc.value) is not None


async def test_anthropic_missing_tool_use_empty_content_raises_format_error(monkeypatch):
	from browser_use.llm.anthropic.chat import ChatAnthropic

	llm = ChatAnthropic(model='claude-sonnet-4-20250514', api_key='test-key')
	fake_resp = SimpleNamespace(
		content=[],
		stop_reason='end_turn',
		usage=SimpleNamespace(
			input_tokens=15,
			output_tokens=0,
			cache_creation_input_tokens=0,
			cache_read_input_tokens=0,
		),
	)
	fake_create = AsyncMock(return_value=fake_resp)
	monkeypatch.setattr(llm, 'get_client', lambda: SimpleNamespace(messages=SimpleNamespace(create=fake_create)))
	with pytest.raises(ModelOutputFormatError, match='Expected tool use in response but none found') as exc_info:
		await llm.ainvoke([UserMessage(content='hi')], output_format=_SampleOut)
	assert exc_info.value.raw_text == ''
	assert exc_info.value.usage is not None and exc_info.value.usage.prompt_tokens == 15
	assert Agent._planner_format_error(exc_info.value) is not None


async def test_answer_helper_retries_on_model_output_format_error():
	settings = JevSettings(jev_api_key='test')
	calls = 0

	async def fake_invoke(role, llm, messages, **kwargs):
		nonlocal calls
		calls += 1
		if calls == 1:
			raise ModelOutputFormatError('Expected tool_calls in response but got text content', model='deepseek')
		return ChatInvokeCompletion(completion=jev_helpers.AnswerReply(text='Recovered answer'), usage=None)

	helper = jev_helpers.ModelHelpers(settings, cast(BaseChatModel, SimpleNamespace(model='mock')), fake_invoke, 5.0)
	assert await helper.answer({'task': 'test'}) == 'Recovered answer'
	assert calls == 2


def test_prepare_screenshot_accepts_jpeg_directly_without_reencode(tmp_path):
	from browser_use.agent.prompts import AgentMessagePrompt
	from browser_use.browser.views import BrowserStateSummary
	from browser_use.dom.views import SerializedDOMState
	from browser_use.filesystem.file_system import FileSystem
	from browser_use.llm.anthropic.serializer import AnthropicMessageSerializer
	from browser_use.llm.messages import ContentPartImageParam

	buf = io.BytesIO()
	Image.new('RGB', (800, 600), color=(255, 153, 0)).save(buf, format='JPEG', quality=72)
	raw_bytes = buf.getvalue()
	assert raw_bytes.startswith(b'\xff\xd8\xff')
	raw_b64 = base64.b64encode(raw_bytes).decode('ascii')
	prepared = prepare_screenshot(raw_b64, 800, 600, max_side=1600, quality=72)
	assert prepared is not None
	assert prepared.jpeg_b64 == raw_b64
	assert (prepared.width, prepared.height) == (800, 600)

	# Cross-consumer media-type contract: JPEG screenshots passed into Planner messages must declare image/jpeg (not image/png).
	summary = BrowserStateSummary(
		url='https://example.org/',
		title='Demo',
		tabs=[],
		dom_state=SerializedDOMState(None, {}),
		screenshot=raw_b64,
	)
	msg = AgentMessagePrompt(
		browser_state_summary=summary,
		file_system=FileSystem(tmp_path),
		screenshots=[raw_b64],
	).get_user_message(use_vision=True)
	assert isinstance(msg.content, list)
	img_parts = [p for p in msg.content if isinstance(p, ContentPartImageParam)]
	assert len(img_parts) == 1
	assert img_parts[0].image_url.media_type == 'image/jpeg'
	assert img_parts[0].image_url.url.startswith('data:image/jpeg;base64,/9j/')
	serialized = AnthropicMessageSerializer._serialize_content_part_image(img_parts[0])
	source = serialized['source']
	assert source['type'] == 'base64'
	assert source['media_type'] == 'image/jpeg'
