"""Offline checks of the isolated benchmark arms and post-serialization request evidence."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pydantic import BaseModel

import browser_use
from browser_use.benchmark import engine
from browser_use.benchmark.baseline import BaselineManager
from browser_use.benchmark.models import JEV_CONTEXT_MODE_ENV, runtime_settings
from browser_use.llm.deepseek.chat import ChatDeepSeek
from browser_use.llm.messages import UserMessage


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
	for name in ('PLANNER_API_KEY', 'TEXT_MODEL_API_KEY', 'TYPESAFE_API_KEY'):
		monkeypatch.setenv(name, 'fixture-credential')
	monkeypatch.delenv(JEV_CONTEXT_MODE_ENV, raising=False)


def test_context_requires_isolated_and_preserves_the_existing_presets(monkeypatch):
	default = runtime_settings(mode='isolated', screenshot_policy='smart')
	assert default.jev_context_mode == 'aligned'
	assert runtime_settings(mode='direct').jev_context_mode == 'legacy'
	assert runtime_settings(mode='collaborative').jev_context_mode == 'legacy'
	monkeypatch.setenv(JEV_CONTEXT_MODE_ENV, 'legacy')
	legacy = runtime_settings(mode='isolated', screenshot_policy='smart')
	assert legacy == default.model_copy(update={'jev_context_mode': 'legacy'})
	monkeypatch.setenv(JEV_CONTEXT_MODE_ENV, 'aligned')
	for mode in ('direct', 'collaborative'):
		with pytest.raises(ValueError, match='isolated'):
			runtime_settings(mode=mode)
	aligned = runtime_settings(mode='isolated', screenshot_policy='smart')
	assert aligned == default
	monkeypatch.setenv(JEV_CONTEXT_MODE_ENV, 'invalid')
	with pytest.raises(ValueError, match='jev_context_mode'):
		runtime_settings(mode='isolated')


def test_context_frozen_and_published_per_attempt(tmp_path, monkeypatch):
	monkeypatch.setenv(JEV_CONTEXT_MODE_ENV, 'aligned')
	manager = BaselineManager(tmp_path, 'http://127.0.0.1:8824')
	monkeypatch.setattr(manager, 'work', lambda *_: None)
	batch = manager.start([manager.tasks[0]['id']], execution_mode='isolated', screenshot_policy='smart')['batch']
	monkeypatch.setenv(JEV_CONTEXT_MODE_ENV, 'legacy')
	assert manager._settings is not None and manager._settings.jev_context_mode == 'aligned'
	manifest = json.loads((manager.folder(batch['id']) / 'manifest.json').read_bytes())
	row = batch['attempts'][0]
	snapshot = manager.read_attempt(batch['id'], row['id'])
	assert all(item['jev_context_mode'] == 'aligned' for item in (batch, manifest, row, snapshot))
	assert manifest['planner_max_tokens'] == manager._settings.execution.max_tokens
	assert 'fixture-credential' not in json.dumps(manifest)


class _Result(BaseModel):
	done: bool


@pytest.mark.parametrize('mode', ['legacy', 'aligned'])
def test_audit_matches_the_sdk_body_and_does_not_change_usage(tmp_path, monkeypatch, mode):
	"""A fake browser and in-memory HTTP transport exercise real SDK serialization."""
	monkeypatch.setenv(JEV_CONTEXT_MODE_ENV, mode)
	settings = runtime_settings(mode='isolated', screenshot_policy='smart')
	sent = []

	def respond(request):
		sent.append(request.content)
		tool_call = {'id': 'fixture', 'type': 'function', 'function': {'name': '_Result', 'arguments': '{"done":true}'}}
		return httpx.Response(
			200,
			json={
				'choices': [{'message': {'role': 'assistant', 'tool_calls': [tool_call]}, 'finish_reason': 'tool_calls'}],
				'usage': {'prompt_tokens': 32, 'completion_tokens': 6, 'total_tokens': 38, 'prompt_cache_hit_tokens': 16},
			},
		)

	client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
	monkeypatch.setattr(browser_use, 'ChatDeepSeek', lambda **kw: ChatDeepSeek(**kw, client_params={'http_client': client}))
	browser = SimpleNamespace(start=AsyncMock(), navigate_to=AsyncMock(), kill=AsyncMock())
	monkeypatch.setattr(browser_use, 'BrowserSession', lambda **kw: browser)
	monkeypatch.setattr(engine, '_BoundBrowser', lambda *_: Mock(bind=AsyncMock()))
	monkeypatch.setattr(browser_use, 'Agent', lambda **kw: SimpleNamespace(**kw, eventbus=SimpleNamespace(stop=AsyncMock())))
	monkeypatch.setattr(engine.BrowserUseRun, 'observe', lambda *_: None)
	run = engine.BrowserUseRun('about:blank', 'Read', settings, jev_artifact_dir=tmp_path)
	try:
		assert run._native is not None
		assert getattr(run._native, 'jev').context_mode == mode

		async def invoke(role, text):
			run._model_role.set(role)
			assert run._native is not None
			return await run._native.llm.ainvoke([UserMessage(content=text)], output_format=_Result)

		for role, text in [('planner', '敏感内容甲'), ('summary', '摘要'), ('planner', '敏感内容乙')]:
			assert run._bridge.run(invoke(role, text)).completion.done
		snapshot = run.snapshot()
	finally:
		run._bridge.run(client.aclose())
		run.close()

	assert snapshot['jev_context_mode'] == mode
	calls = snapshot['model_calls']
	assert len(calls) == len(sent) == 3
	wire = []
	for call, body in zip(calls, sent, strict=True):
		assert call['response']['usage']['prompt_cached_tokens'] == 16
		[item] = call['wire_requests']
		wire.append(item)
		assert item['body']['sha256'] == hashlib.sha256(body).hexdigest()
		for field in ('messages', 'tools', 'tool_choice'):
			encoded = json.dumps(json.loads(body)[field], ensure_ascii=False, separators=(',', ':')).encode()
			assert item[field]['sha256'] == hashlib.sha256(encoded).hexdigest()
	assert all(item['previous_call_id'] is None for item in wire[:2])
	assert wire[2]['previous_call_id'] == calls[0]['id']
	assert wire[2]['body']['prefix_bytes'] == next(i for i, (a, b) in enumerate(zip(sent[0], sent[2])) if a != b)
	assert wire[2]['tools']['prefix_bytes'] == wire[2]['tools']['bytes']
	assert wire[2]['messages']['prefix_bytes'] < wire[2]['messages']['bytes']
	assert 'fixture-credential' not in json.dumps(snapshot)
	assert '敏感内容' not in json.dumps(wire, ensure_ascii=False)
