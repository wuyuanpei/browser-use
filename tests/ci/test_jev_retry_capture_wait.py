"""Unit tests for URL retry preservation, DeepSeek HTTP status forwarding, and WAIT limit."""

from pathlib import Path

import pytest
from pydantic import BaseModel

from browser_use import Agent
from browser_use.agent.jev.views import CONSECUTIVE_WAIT_LIMIT, WAIT_SECONDS
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.llm.exceptions import ModelProviderError
from browser_use.llm.messages import BaseMessage, UserMessage
from browser_use.llm.views import ChatInvokeCompletion


async def test_get_model_output_preserves_input_messages_for_url_restoration_on_retry(tmp_path: Path):
	long_url = 'https://example.com/search?alpha=1234567890&beta=abcdefghij&gamma=klmnopqrst&delta=uvwxyz0123'
	seen_contents: list[str] = []

	class FakeLLM:
		model = 'fake-model'
		provider = 'fake'
		name = 'fake-model'
		calls = 0

		async def ainvoke(self, messages, output_format=None, **kwargs):
			assert output_format is not None
			self.calls += 1
			content = str(messages[0].content)
			seen_contents.append(content)
			if self.calls == 1:
				output = output_format.model_validate(
					{
						'thinking': 'missing action on attempt 1',
						'evaluation_previous_goal': 'ok',
						'memory': 'retry',
						'next_goal': 'retry',
						'action': [],
					}
				)
				return ChatInvokeCompletion(completion=output, usage=None)
			short_url = next(tok for tok in content.split() if tok.startswith('https://example.com/search'))
			output = output_format.model_validate(
				{
					'thinking': 'ok',
					'evaluation_previous_goal': 'ok',
					'memory': short_url,
					'next_goal': 'finish',
					'action': [{'done': {'text': short_url, 'success': True}}],
				}
			)
			return ChatInvokeCompletion(completion=output, usage=None)

	agent = Agent(task='Retry URL check', llm=FakeLLM())  # type: ignore[arg-type]
	try:
		original_messages: list[BaseMessage] = [UserMessage(content=f'Visit {long_url} now')]
		recovered = await agent._get_model_output_with_retry(original_messages)
		assert long_url in str(original_messages[0].content)
		assert recovered.memory == long_url
		assert len(seen_contents) == 2 and seen_contents[0] == seen_contents[1]
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)


class _DummyOutput(BaseModel):
	ok: bool


@pytest.mark.parametrize('mode', ['text', 'tool', 'json'])
async def test_deepseek_forwards_upstream_http_status_code(httpserver, mode: str):
	httpserver.expect_request('/v1/chat/completions', method='POST').respond_with_json(
		{'error': {'message': 'unsupported image media type', 'type': 'invalid_request_error'}},
		status=415,
	)
	llm = ChatDeepSeek(model='deepseek-chat', api_key='test-key', base_url=httpserver.url_for('/v1'))

	with pytest.raises(ModelProviderError) as exc_info:
		if mode == 'text':
			await llm.ainvoke([UserMessage(content='hello')])
		elif mode == 'tool':
			await llm.ainvoke([UserMessage(content='hello')], output_format=_DummyOutput)
		else:
			await llm.ainvoke(
				[UserMessage(content='hello')],
				output_format=_DummyOutput,
				response_format={'type': 'json_object'},
			)
	assert exc_info.value.status_code == 415


async def test_agent_switches_to_fallback_llm_when_deepseek_returns_415(httpserver):
	httpserver.expect_request('/v1/chat/completions', method='POST').respond_with_json(
		{'error': {'message': 'unsupported image media type', 'type': 'invalid_request_error'}},
		status=415,
	)
	primary = ChatDeepSeek(model='deepseek-chat', api_key='test-key', base_url=httpserver.url_for('/v1'))

	class FallbackVisionLLM:
		model = 'fallback-vision'
		provider = 'fake'
		name = 'fallback-vision'
		calls = 0

		async def ainvoke(self, messages, output_format=None, **kwargs):
			self.calls += 1
			assert output_format is not None
			output = output_format.model_validate(
				{
					'thinking': 'fallback handled image',
					'evaluation_previous_goal': 'ok',
					'memory': 'done',
					'next_goal': 'finish',
					'action': [{'done': {'text': 'ok', 'success': True}}],
				}
			)
			return ChatInvokeCompletion(completion=output, usage=None)

	fallback = FallbackVisionLLM()
	agent = Agent(task='Vision task', llm=primary, fallback_llm=fallback)  # type: ignore[arg-type]
	try:
		out = await agent.get_model_output([UserMessage(content='inspect image')])
		assert agent.is_using_fallback_llm is True
		assert fallback.calls == 1
		assert out.memory == 'done'
	finally:
		await agent.eventbus.stop(clear=True, timeout=3)


def test_consecutive_wait_limit_constant():
	assert CONSECUTIVE_WAIT_LIMIT == 2
	assert WAIT_SECONDS == 2
