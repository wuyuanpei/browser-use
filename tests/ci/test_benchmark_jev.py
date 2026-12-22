"""PR #1 workbench integration with the 0.13.14 Jev Agent, using only local model services."""

import asyncio
import csv
import json
import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from pytest_httpserver import HTTPServer
from werkzeug.wrappers import Response

from browser_use.benchmark.baseline import BaselineManager
from browser_use.benchmark.chrome_attachment import _OwnedClient
from browser_use.benchmark.engine import BrowserUnavailable, BrowserUseRun, RunCancelled, RunEvent, _attached_tools
from browser_use.benchmark.evaluation import build_context, outcome_statistics
from browser_use.benchmark.models import (
	EvaluationModel,
	ExecutionModel,
	ModelEndpoint,
	RunSettings,
	load_profile_environment,
	runtime_settings,
)
from browser_use.benchmark.tasks import CaseProbe
from browser_use.benchmark.token_usage import aggregate_token_usage, token_usage
from tests.ci.jev_support import capture_logger


def test_baseline_score_keeps_late_evidence_without_counting_it_as_a_pass():
	judgment = {'evaluation_status': 'completed', 'evaluation': {'final': {'verdict': 'met'}}}
	stats = outcome_statistics(
		[
			{**judgment, 'within_time_limit': True},
			{**judgment, 'within_time_limit': False},
			judgment,
		]
	)
	assert stats['met'] == 3
	assert stats['met_within_limit'] == 2
	assert stats['success_rate'] == 2 / 3
	assert stats['judged_success_rate'] == 1


def test_baseline_scoring_uses_standard_limit_for_long_diagnostic_runs():
	stats = outcome_statistics(
		[
			{
				'evaluation_status': 'completed',
				'evaluation': {'final': {'verdict': 'met'}},
				'within_time_limit': True,
				'within_scoring_limit': False,
			}
		]
	)
	assert stats['met'] == 1
	assert stats['met_within_limit'] == 0


def test_attached_isolated_executor_only_accepts_enter():
	excluded = ['send_keys', 'evaluate', 'upload_file']
	for mode in ('direct', 'collaborative'):
		assert 'send_keys' not in _attached_tools(excluded, mode).registry.registry.actions
	actions = _attached_tools(excluded, 'isolated').registry.registry.actions
	assert not {'evaluate', 'upload_file'} & actions.keys()
	params = actions['send_keys'].param_model
	assert params.model_validate({'keys': 'Enter'}).model_dump()['keys'] == 'Enter'
	for keys in ('Control+w', 'Tab', 'Enter Enter'):
		with pytest.raises(ValidationError):
			params.model_validate({'keys': keys})


def test_workbench_records_the_planner_selected_target_without_system1_confidence(monkeypatch):
	run = BrowserUseRun.__new__(BrowserUseRun)
	run._state = {
		'decision_rounds': 0,
		'model_calls': [],
		'decisions': [],
		'page': {'fingerprint': 'page'},
		'observation_index': 1,
	}
	executor = SimpleNamespace(
		planner_step_limit=None,
		step_source=lambda: 'system1',
		has_reviewed_click=lambda: True,
		planner_reviewed_click_key=lambda: '4',
	)
	monkeypatch.setattr(
		run,
		'_native',
		SimpleNamespace(_jev=executor),
		raising=False,
	)
	run._should_cancel = None
	run._deadline = None
	run._model_call_lock = threading.RLock()
	run._secrets = ('', '', None)
	run._emit = lambda *_args, **_kwargs: None

	async def predict():
		answers = {
			'operation': {'choice': 'CLICK', 'probabilities': {'CLICK': 1.0}},
			'click_target': {'choice': '3', 'confidence': 0.6, 'probabilities': {'3': 0.6, '4': 0.4}},
		}
		run._state['model_calls'].extend(
			[
				{'id': 1, 'role': 'system1', 'response': {'answers': answers}, 'latency_ms': 1},
				{'id': 2, 'role': 'planner', 'status': 'success'},
			]
		)
		return {'click': {'index': 4}}, 'click', '4', {}, {}, True

	monkeypatch.setattr(run, '_predict', predict)
	monkeypatch.setattr(run, '_bridge', SimpleNamespace(run=lambda call, **_: asyncio.run(call)), raising=False)
	run._choose()
	chosen = run._state['decision']
	assert chosen['native_target_key'] == '4'
	assert chosen['target_confidence'] is None
	assert chosen['target_review_model_call_id'] == 2
	assert chosen['model_call_id'] == 1
	assert chosen['native_target_probabilities'] == {'3': 0.6, '4': 0.4}


@pytest.mark.parametrize(
	('sample_changes', 'status', 'phase', 'included'),
	[
		({}, 'completed', 'final', True),
		({'source_document': 11.5}, 'completed', 'final', False),
		({'target_id': 'other-tab'}, 'completed', 'final', False),
		({'url': 'https://example.test/other'}, 'completed', 'final', False),
		({}, 'error', 'final', False),
		({}, 'completed', 'step', False),
	],
)
def test_final_native_dom_evidence_requires_a_matching_independent_document(sample_changes, status, phase, included):
	url = 'https://example.test/feed'
	dom = 'Rendered entry that the independently sampled viewport does not display'
	state = {
		'goal': 'Summarize the rendered entries',
		'final_browser_observation': {
			'url': url,
			'source_document': 10.5,
			'target_id': 'owner-tab',
			'step': 3,
			'dom_text': dom,
		},
	}
	page = {'url': url, 'source_document': 10.5, 'target_id': 'owner-tab', 'text': 'First entry', **sample_changes}
	samples = [{'phase': phase, 'sample_status': status, 'evidence': {'sampled_page': page}}]
	context = build_context(state, samples, task_started_at=None, task_ended_at=None, execution_status='done')
	evidence = context['independent_evidence']
	if included:
		native = evidence['final_native_dom']
		assert native['independent_sample_id'] == 'sample-1' and native['step'] == 3
		reading = evidence['texts'][native['text']['text_ref']]
		assert reading['text'] == dom
		assert evidence['sources'][reading['source_id']] == {'source_url': url, 'source_document': 10.5}
	else:
		assert 'final_native_dom' not in evidence and dom not in json.dumps(context)


@pytest.mark.parametrize('actual_context', ['dashboard', 'other'])
async def test_chrome_120_default_tab_requires_dashboard_context(actual_context, monkeypatch):
	client = _OwnedClient('ws://127.0.0.1', 'http://127.0.0.1:8824')
	client.context_id = 'dashboard'
	unsupported_id = RuntimeError({'code': -32000, 'message': 'Failed to find browser context with id dashboard'})
	request = AsyncMock(
		side_effect=[
			unsupported_id,
			{'targetId': 'new'},
			{'targetInfo': {'url': 'about:blank', 'browserContextId': actual_context}},
			{},
		]
	)
	monkeypatch.setattr(client, '_request', request)
	cleanup = AsyncMock()
	monkeypatch.setattr(client, 'close_case', cleanup)
	if actual_context == 'dashboard':
		assert await client.new_page() == 'new'
		assert request.await_args_list[-1].args == ('Target.attachToTarget', {'targetId': 'new', 'flatten': True})
	else:
		with pytest.raises(BrowserUnavailable, match='未落在测试台所在的 Chrome 资料'):
			await client.new_page()
		cleanup.assert_awaited_once()
		assert request.await_count == 3
	assert request.await_args_list[1].args == ('Target.createTarget', {'url': 'about:blank', 'background': True})


@pytest.mark.parametrize('recover', [True, False])
@pytest.mark.parametrize('context_transition', [False, True])
def test_workbench_waits_for_the_owned_document(monkeypatch, recover, context_transition):
	from browser_use.benchmark import engine

	browser = engine._BoundBrowser(SimpleNamespace(run=lambda call, **kwargs: asyncio.run(call)))
	monkeypatch.setattr(engine, 'DOCUMENT_READY_POLL', 0.001)
	monkeypatch.setattr(engine, 'DOCUMENT_READY_TIMEOUT', 0.3 if recover else 0.008)
	bind = AsyncMock(return_value='owned-tab')
	monkeypatch.setattr(browser, 'bind', bind)
	calls = []

	async def sample(method, params):
		calls.append(method)
		page = {'url': 'about:blank', 'text': '', 'actions': []} if recover and len(calls) == 3 else None
		if page is None and context_transition:
			raise RuntimeError({'code': -32000, 'message': 'Execution context was destroyed'})
		return {'result': {'value': page}}

	monkeypatch.setattr(browser, 'send', sample)
	if recover:
		assert browser.observe()['target_id'] == 'owned-tab'
		assert calls == ['Runtime.evaluate'] * 3
	else:
		with pytest.raises(engine.PageObservationUnavailable, match='Browser document is unavailable'):
			browser.observe()
		assert calls
	bind.assert_awaited_once()


@pytest.mark.parametrize('terminal', [False, True])
def test_post_action_observation_failure_does_not_replay_an_action(monkeypatch, terminal):
	from browser_use.benchmark import engine

	document = {'target_id': 'owned-tab', 'document_id': 10.5, 'url': 'about:blank'}
	run = object.__new__(BrowserUseRun)
	run._state = {
		'status': 'predicted',
		'decision': {
			'document_guard': document,
			'document_stable_during_capture': True,
			'target_guard': None,
			'operation': 'finish' if terminal else 'click',
			'target': '',
			'native_action': {},
		},
		'history': [],
	}
	run._pending_observation = None
	run._observe_failures = 0
	run._observe_failed_since = None
	run._check_cancelled = lambda: None
	run._should_cancel = lambda: None
	run._deadline = None
	monkeypatch.setattr(run, '_browser', SimpleNamespace(native=object()), raising=False)
	monkeypatch.setattr(run, '_bridge', SimpleNamespace(run=lambda call, **kwargs: asyncio.run(call)), raising=False)
	run._stale_streak = []
	run._started = 0
	emitted = []
	run._emit = lambda name, **fields: emitted.append((name, fields))
	run._act = AsyncMock(return_value=[{'is_done': terminal, 'success': True, 'extracted_content': 'Recorded'}])
	run.finish_execution = lambda: None
	run.snapshot = lambda: run._state
	run._choose = lambda: pytest.fail('An incomplete observation should not trigger another prediction or action')
	observations = []

	def observe(phase: str = 'step', reason: str | None = None, *, include_preview: bool = True) -> None:
		observations.append(phase)
		if len(observations) == 1:
			raise engine.PageObservationUnavailable('Browser document is unavailable', 'owned-tab')

	run.observe = observe
	monkeypatch.setattr(engine, 'read_document', AsyncMock(return_value=document))
	run._execute(None)
	assert run._state['status'] == ('done' if terminal else 'ready')
	assert [event for event, _ in emitted][-2:] == ['action_result', 'observation_error']
	run.command('tick')
	run._act.assert_awaited_once()
	assert observations == (['step'] if terminal else ['step', 'step'])


def test_workbench_explains_prediction_deadline_before_dispatch(monkeypatch):
	def expire(operation, **_kwargs):
		operation.close()
		raise TimeoutError

	run = object.__new__(BrowserUseRun)
	run._native = None
	monkeypatch.setattr(run, '_bridge', SimpleNamespace(run=expire), raising=False)
	run._state = {'decision_rounds': 0, 'model_calls': []}
	run._should_cancel = None
	run._deadline = None
	with pytest.raises(TimeoutError, match='prediction timed out before dispatch'):
		run._choose()
	assert run._state['decision_rounds'] == 0


@pytest.fixture
def vision_warnings(caplog):
	with capture_logger(caplog, 'browser_use.agent.jev.views', logging.WARNING):
		yield caplog


def test_modes_and_model_profiles_are_independent(monkeypatch, tmp_path: Path, vision_warnings):
	for name in ('TYPESAFE_API_KEY', 'REPORT_TEXT_MODEL', 'REPORT_TEXT_MODEL_BASE_URL', 'REPORT_TEXT_MODEL_REASONING'):
		monkeypatch.delenv(name, raising=False)
	monkeypatch.setenv('PLANNER_API_KEY', 'mock-plan-key')
	monkeypatch.setenv('TYPESAFE_API_KEY', '')
	monkeypatch.setenv('TEXT_MODEL_API_KEY', 'mock-eval-key')
	monkeypatch.setenv('REPORT_TEXT_MODEL_API_KEY', 'mock-report-key')
	assert runtime_settings().execution_mode == 'direct'
	with pytest.raises(ValueError, match='直接执行'):
		runtime_settings(mode='direct', screenshot_policy='always')
	with pytest.raises(ValueError, match='直接执行'):
		runtime_settings(mode='direct', screenshot_policy='smart')
	with pytest.raises(ValueError, match='TYPESAFE_API_KEY'):
		runtime_settings(mode='isolated')
	path = tmp_path / 'profile.env'
	path.write_text('TYPESAFE_API_KEY=mock-local-key\nUNRELATED_CONFIG=ignored\n', encoding='utf-8')
	load_profile_environment(path)
	for mode in ('isolated', 'collaborative'):
		for policy in ('off', 'always', 'smart'):
			assert runtime_settings('jev', mode, screenshot_policy=policy).screenshot_policy == policy
		for profile in ('debug', 'final_report'):
			settings = runtime_settings('jev', mode, model_profile=profile)
			assert settings.execution_mode == mode and settings.profile == profile
			assert settings.jev is not None
			assert settings.system1_config()['provider'] == 'jev' and settings.jev.api_key == 'mock-local-key'
			public = json.dumps(settings.model_dump())
			assert all(key not in public for key in ('mock-local-key', 'mock-plan-key', 'mock-eval-key', 'mock-report-key'))
	assert runtime_settings().system1_config()['provider'] == 'browser_use'
	settings = runtime_settings('jev', 'isolated', screenshot_policy='smart', vision_escalation=True)
	config = {name: getattr(settings, name) for name in RunSettings.model_fields}
	assert RunSettings.model_validate({**config, 'vision_escalation': None}) == settings
	assert 'vision_escalation' not in settings.model_dump()
	assert vision_warnings.messages.count('Ignoring removed vision_escalation setting.') == 2


def test_workbench_probability_floors_can_be_set_to_zero(monkeypatch):
	monkeypatch.setenv('PLANNER_API_KEY', 'mock-plan-key')
	monkeypatch.setenv('TEXT_MODEL_API_KEY', 'mock-text-key')
	monkeypatch.setenv('TYPESAFE_API_KEY', 'mock-jev-key')
	operation = 'BROWSER_USE_BENCHMARK_JEV_MIN_OPERATION_PROBABILITY'
	target = 'BROWSER_USE_BENCHMARK_JEV_MIN_TARGET_PROBABILITY'
	monkeypatch.delenv(operation, raising=False)
	monkeypatch.delenv(target, raising=False)
	assert runtime_settings('jev', 'isolated').jev_probability_options() == {
		'min_operation_probability': 0.8,
		'min_target_probability': 0.8,
	}
	monkeypatch.setenv(operation, '0')
	monkeypatch.setenv(target, '0')
	assert runtime_settings('jev', 'isolated').jev_probability_options() == {
		'min_operation_probability': 0.0,
		'min_target_probability': 0.0,
	}
	monkeypatch.setenv(operation, '0.8')
	assert runtime_settings('jev', 'isolated').jev_probability_options() == {
		'min_operation_probability': 0.8,
		'min_target_probability': 0.0,
	}
	assert runtime_settings().jev_probability_options() == {}
	monkeypatch.setenv(target, '1.1')
	with pytest.raises(ValidationError, match='min_target_probability'):
		runtime_settings('jev', 'isolated')


def test_baseline_archives_jev_policy_frames_and_report_column(tmp_path, monkeypatch, vision_warnings):
	for name in ('PLANNER_API_KEY', 'TEXT_MODEL_API_KEY', 'TYPESAFE_API_KEY'):
		monkeypatch.setenv(name, 'mock-benchmark-key')
	manager = BaselineManager(tmp_path, 'http://127.0.0.1:8824')
	monkeypatch.setattr(manager, 'work', lambda *_: None)
	manager.start([manager.tasks[0]['id']], 1, 'jev', 'isolated', screenshot_policy='always', vision_escalation=True)
	assert vision_warnings.messages.count('Ignoring removed vision_escalation setting.') == 1
	batch = manager.batch
	assert batch and batch['screenshot_policy'] == 'always' and batch['screenshot_mode']
	run_id = batch['id']
	folder = manager.folder(run_id)
	manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
	assert manifest['screenshot_policy'] == 'always' and manifest['jev_model'] == batch['system1']['model']
	assert 'vision_escalation' not in manifest
	provenance = manifest['source_provenance']
	assert provenance['process_started_at']
	assert len(provenance['process_sources_sha256']) == len(provenance['batch_sources_sha256']) == 64
	assert provenance['sources_match']
	assert len(provenance['git_head']) == 40
	assert isinstance(provenance['git_status'], list)
	assert len(provenance['git_diff_head_sha256']) == 64
	assert provenance['bu_version'] != 'unknown'
	row = batch['attempts'][0]
	assert row['screenshot_policy'] == 'always' and row['jev_model'] == manifest['jev_model']
	assert row['vision_disabled'] is None
	assert all(record['min_read_operation_probability'] == 0.6 for record in (manifest, batch, row))
	row['vision_requests'] = 3
	manager.write_summary(batch)
	with (folder / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
		summary = next(csv.DictReader(stream))
		assert summary['vision_requests'] == '3' and summary['vision_disabled'] == ''
	assert '带图请求' in (folder / 'report.zh.md').read_text(encoding='utf-8')
	name = 'system1_images/2-3.jpg'
	frame = manager.attempt_folder(run_id, row['id']) / name
	frame.parent.mkdir(parents=True)
	frame.write_bytes(b'archived model frame')
	assert manager.frame(run_id, row['id'], name) == frame.read_bytes()
	with pytest.raises(ValueError, match='Invalid screenshot name'):
		manager.frame(run_id, row['id'], 'system1_images/../trace.json')


def test_workbench_reads_legacy_screenshot_counts_without_optional_fields(tmp_path, monkeypatch):
	for name in ('PLANNER_API_KEY', 'TEXT_MODEL_API_KEY', 'TYPESAFE_API_KEY'):
		monkeypatch.setenv(name, 'mock-benchmark-key')
	manager = BaselineManager(tmp_path, 'http://127.0.0.1:8824')
	monkeypatch.setattr(manager, 'work', lambda *_: None)
	batch = manager.start([manager.tasks[0]['id']], 1, 'jev', 'isolated', screenshot_policy='smart')['batch']
	run_id = batch['id']
	folder = manager.folder(run_id)
	archive = folder / 'summary.json'
	legacy = json.loads(archive.read_bytes())
	legacy['vision_escalation'] = True
	row = legacy['attempts'][0]
	row.update(vision_escalation=True, escalations=2, escalations_by_reason={'no_effect': 2})
	archive.write_text(json.dumps(legacy), encoding='utf-8')
	before = archive.read_bytes()
	manager.batch = None

	read = manager.read_run(run_id)
	assert read['escalations'] == 2 and read['escalations_by_reason'] == {'no_effect': 2}
	snapshot = manager.read_attempt(run_id, row['id'])
	assert snapshot['vision_escalation'] is True
	assert 'escalations_executed' not in snapshot['baseline_attempt']
	assert archive.read_bytes() == before

	manager.write_summary(read)
	with (folder / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
		archived = next(csv.DictReader(stream))
	assert archived['escalations'] == '2' and archived['escalations_by_reason'] == 'no_effect:2'
	report = (folder / 'report.zh.md').read_text(encoding='utf-8')
	assert '运行时升级' in report and '| 2 | — | no_effect:2 |' in report


def test_server_accepts_visual_presets_and_ignores_legacy_vision_setting(tmp_path, monkeypatch, vision_warnings):
	from browser_use.benchmark import server

	for name in ('PLANNER_API_KEY', 'TEXT_MODEL_API_KEY', 'TYPESAFE_API_KEY'):
		monkeypatch.setenv(name, 'local-key')
	manager = BaselineManager(tmp_path, server.ORIGIN)
	monkeypatch.setattr(manager, 'work', lambda *_: None)
	monkeypatch.setattr(server, 'BASELINE', manager)
	monkeypatch.setattr(server, 'AGENT', None)
	monkeypatch.setattr(server, 'CHROME', None)
	opened = []

	def open_run(url, goal, settings, **kwargs):
		assert 'vision_escalation' not in settings.model_dump()
		opened.append((url, settings.screenshot_policy))
		return SimpleNamespace(snapshot=lambda: {}, close=lambda: None)

	monkeypatch.setattr(server, 'BrowserUseRun', open_run)
	preset_ids = ['112_visual_cards', '113_visual_icons', '114_visual_cards_plain', '115_scroll_panel', '116_dense']
	for task in (task for task in manager.tasks if task['id'] in preset_ids):
		scenario = task['url'].split('scenario=')[-1]
		server.command(
			'reset',
			{
				'scenario': scenario,
				'goal': task['goal'],
				'execution_mode': 'isolated',
				'screenshot_policy': 'smart',
				'vision_escalation': False,
			},
		)
	assert opened == [
		(server.ORIGIN + '/fixture.html?scenario=' + scene, 'smart')
		for scene in ('visual-cards', 'visual-icons', 'visual-cards-plain', 'scroll-panel', 'dense')
	]
	batch = server.command(
		'baseline/start',
		{'task_ids': preset_ids, 'execution_mode': 'isolated', 'screenshot_policy': 'smart', 'vision_escalation': False},
	)['batch']
	manifest = json.loads((manager.folder(batch['id']) / 'manifest.json').read_bytes())
	assert manager._settings is not None and manager._settings.screenshot_policy == 'smart'
	assert all('vision_escalation' not in record for record in (manifest, batch, *batch['attempts']))
	assert vision_warnings.messages.count('Ignoring removed vision_escalation setting.') == len(preset_ids) + 1
	assert manifest['suite_version'] == '2026-11-26.1'


@pytest.mark.parametrize(
	('policy', 'pipeline', 'effective'),
	[
		('off', None, 'pr5_with_regions'),
		('always', None, 'extended'),
		('off', 'extended', 'extended'),
		('smart', 'pr5', 'pr5'),
	],
)
def test_batch_api_freezes_candidate_pipeline(tmp_path, monkeypatch, policy, pipeline, effective):
	from browser_use.benchmark import server

	for name in ('PLANNER_API_KEY', 'TEXT_MODEL_API_KEY', 'TYPESAFE_API_KEY'):
		monkeypatch.setenv(name, 'local-test-key')
	manager = BaselineManager(tmp_path, server.ORIGIN)
	monkeypatch.setattr(manager, 'work', lambda *_: None)
	monkeypatch.setattr(server, 'BASELINE', manager)
	monkeypatch.setattr(server, 'CHROME', None)
	monkeypatch.setattr(server, 'AGENT', None)
	body = {'task_ids': ['116_dense'], 'execution_mode': 'isolated', 'system1_provider': 'jev', 'screenshot_policy': policy}
	if pipeline is not None:
		body['candidate_pipeline'] = pipeline
	batch = server.command('baseline/start', body)['batch']
	manifest = json.loads((manager.folder(batch['id']) / 'manifest.json').read_bytes())
	assert manager._settings is not None and manager._settings.effective_candidate_pipeline == effective
	assert manager._settings.model_dump()['effective_candidate_pipeline'] == effective
	assert manifest['candidate_pipeline_requested'] == pipeline
	assert all(row['candidate_pipeline'] == effective for row in (manifest, batch, batch['attempts'][0]))


def test_jev_retry_and_legacy_token_totals():
	legacy = {'kind': 'jev', 'response': {'usage': {'input_tokens': 7}}}
	new = {
		'kind': 'jev',
		'role': 'system1',
		'attempts': [{'status': 429}, {'status': 200}],
		'response': {'usage': {'input_tokens': 11, 'output_tokens': 3}},
	}
	usage = token_usage([legacy, new])
	assert usage['jev_input_tokens'] == 18 and usage['jev_output_tokens'] == 3 and usage['jev_total_tokens'] == 21
	assert usage['missing_usage_calls'] == 1
	archived = token_usage([legacy])
	del archived['jev_output_tokens']
	assert aggregate_token_usage([{'token_usage': archived}, {'token_usage': usage}])['jev_output_tokens'] == 3


_VISUAL_REASON = 'Find Save beside the current record using its row on screen.'


def _save_work_fixture(
	httpserver,
	httpserver_ipv4,
	tmp_path,
	monkeypatch,
	policy,
	*,
	image_error=None,
	initial_screenshot=False,
	planner_parse_failures=0,
	hold_planner_retry=None,
	omit_first_parse_usage=False,
	redelegate=False,
	planner_timeouts=0,
	system1_delay=0.0,
	unverified_requirements=None,
	extra_markup='',
):
	# Windows may supply a system proxy for localhost. The model server and page both run inside this test.
	monkeypatch.setenv('NO_PROXY', 'localhost,127.0.0.1,::1')
	httpserver.expect_request('/task').respond_with_data(
		'<link rel="icon" href="data:,"><title>Save work</title>'
		"<button id=\"save\" onclick=\"document.querySelector('output').textContent='Saved'; "
		"fetch('/save',{method:'POST'})\">Save</button><button>Cancel</button><output>Ready</output>" + extra_markup,
		content_type='text/html',
	)
	saved = []

	def save(_):
		saved.append(True)
		return Response('ok')

	httpserver.expect_request('/save', method='POST').respond_with_handler(save)
	declarations = iter(
		(
			{
				'screenshot_required': initial_screenshot,
				'screenshot_reason': _VISUAL_REASON if initial_screenshot else 'The Save label is enough.',
			},
			{},
			{'screenshot_required': True, 'screenshot_reason': _VISUAL_REASON},
		)
	)

	planner_timeouts_remaining = planner_timeouts

	def completion(request):
		nonlocal planner_parse_failures, omit_first_parse_usage
		nonlocal planner_timeouts_remaining
		body = request.get_json()
		assert not any(
			part.get('type') == 'image_url'
			for message in body['messages']
			if isinstance(message.get('content'), list)
			for part in message['content']
		)
		if 'tool_choice' not in body:
			if body['messages'][-1]['content'].startswith('# User instruction:'):
				assert not body.get('tools')
				return Response(
					json.dumps(
						{
							'choices': [
								{
									'message': {'role': 'assistant', 'content': 'Evidence before interruption.'},
									'finish_reason': 'stop',
								}
							],
							'usage': {'prompt_tokens': 24, 'completion_tokens': 4, 'total_tokens': 28},
						}
					),
					mimetype='application/json',
				)
			evidence = json.loads(body['messages'][-1]['content'])['independent_evidence']
			final = evidence['samples'][-1]['evidence']['sampled_page']
			text = evidence['texts'][final['text']['text_ref']]['text']
			verdict = {'verdict': 'met' if 'Saved' in text else 'not_met', 'reason': text}
			return Response(
				json.dumps({'choices': [{'message': {'content': json.dumps(verdict)}, 'finish_reason': 'stop'}]}),
				mimetype='application/json',
			)
		tool = body['tool_choice']['function']['name']
		if tool != 'AnswerReply' and hold_planner_retry is not None and planner_parse_failures == 0:
			retry_started, release_retry = hold_planner_retry
			retry_started.set()
			release_retry.wait(timeout=30)
		if tool != 'AnswerReply' and planner_parse_failures > 0:
			planner_parse_failures -= 1
			action = None
		elif tool == 'AnswerReply':
			action = {'text': 'The page shows Saved.'}
		elif redelegate and (
			handbacks := [
				message
				for message in body['messages']
				if message['role'] == 'user' and '<system1_handback>' in str(message['content'])
			]
		):
			if 'sg2' in str(handbacks[-1]['content']):
				action = {'action': [{'finish': {'success': True, 'reason': 'Observed Saved'}}]}
			else:
				action = {
					'action': [
						{
							'delegate_subgoal': {
								'objective': 'Verify the save',
								'completion': 'Saved is visible',
								'reason': 'Check the result',
							}
						}
					]
				}
		elif planner_timeouts:
			if planner_timeouts_remaining:
				planner_timeouts_remaining -= 1
				time.sleep(1.5)
			action = {'action': [{'finish': {'success': True, 'reason': 'Observed Ready'}}]}
		elif (policy != 'smart' or saved) and any(
			message['role'] == 'user' and '<system1_handback>' in str(message['content']) for message in body['messages']
		):
			action = {'action': [{'finish': {'success': True, 'reason': 'Observed Saved'}}]}
		else:
			action = {
				'action': [
					{
						'delegate_subgoal': {
							'objective': 'Save the record',
							'completion': 'The page shows Saved',
							'reason': 'Apply the requested change',
							'requires_action': True,
							'may_submit': True,
							**(next(declarations) if policy == 'smart' else {}),
						}
					}
				]
			}
		if unverified_requirements and action:
			actions = action.get('action')
			if isinstance(actions, list) and actions and (finish := actions[0].get('finish')):
				finish['unverified_requirements'] = unverified_requirements
		response = {
			'id': 'local',
			'object': 'chat.completion',
			'created': 1,
			'model': 'mock',
			'choices': [
				{
					'index': 0,
					'finish_reason': 'tool_calls',
					'message': {
						'role': 'assistant',
						'tool_calls': [
							{
								'id': 'step',
								'type': 'function',
								'function': {
									'name': tool,
									'arguments': json.dumps(action) if action is not None else '{"action":[',
								},
							}
						],
					},
				}
			],
			'usage': {'prompt_tokens': 12, 'completion_tokens': 3, 'total_tokens': 15},
		}
		if action is None and omit_first_parse_usage:
			response.pop('usage')
			omit_first_parse_usage = False
		return Response(json.dumps(response), mimetype='application/json')

	requests = []

	def choose(request):
		if request.mimetype == 'multipart/form-data':
			assert policy != 'off'
			data = json.loads(request.form['request'])
			jpeg = request.files['page-screenshot'].read()
			assert jpeg.startswith(b'\xff\xd8') and request.headers['TypeSafe-Danger-Zone-Images'] == 'true'
		else:
			assert request.mimetype == 'application/json' and (policy != 'always' or image_error)
			data, jpeg = request.get_json(), None
		requests.append((data, jpeg))
		if system1_delay:
			time.sleep(system1_delay)
		if jpeg and image_error:
			message = 'Image input rejected' if image_error == 415 else 'Authentication failed'
			return Response(json.dumps({'error': message}), status=image_error, mimetype='application/json')
		questions = data['questions']
		answers = {}
		for name, question in questions.items():
			if question['type'] == 'noul':
				answers[name] = {'noul': 0.0}
				continue
			criteria = question['criteria']
			if name == 'operation':
				choice = 'STEP_DONE' if 'Saved' in data['state']['page']['text'] else 'CLICK'
				if policy == 'smart' and not jpeg:
					choice = 'UNABLE'
			elif name == 'click_target':
				choice = next(k for k, v in criteria.items() if '"Save"' in v['element'])
			else:
				choice = next(iter(criteria))
			assert choice in criteria
			probabilities = {k: float(k == choice) for k in criteria}
			if name == 'operation' and choice == 'CLICK':
				probabilities.update(CLICK=0.75, UNABLE=0.25)
			elif name == 'click_target':
				other = next(k for k, v in criteria.items() if '"Cancel"' in v['element'])
				probabilities.update({choice: 0.65, other: 0.35})
			answers[name] = {'choice': choice, 'confidence': probabilities[choice], 'probabilities': probabilities}
		return Response(
			json.dumps(
				{
					'model': 'local-jev',
					'answers': answers,
					'usage': {'input_tokens': 25, 'output_tokens': 2},
					'provider_metadata': {'round_trip': 'fixture', 'echoed_key': 'dummy-jev-key'},
				}
			),
			mimetype='application/json',
		)

	httpserver_ipv4.expect_request('/chat/completions', method='POST').respond_with_handler(completion)
	httpserver_ipv4.expect_request('/v1/systemone', method='POST').respond_with_handler(choose)
	endpoint = dict(model='mock', base_url=httpserver_ipv4.url_for('/').rstrip('/'), api_key='dummy-llm-key')
	settings = RunSettings(
		profile='debug',
		execution_mode='isolated',
		screenshot_policy=policy,
		execution=ExecutionModel(**endpoint, timeout=10, max_tokens=500),
		evaluation=EvaluationModel.model_validate({**endpoint, 'reasoning': {}}),
		jev=ModelEndpoint(model='local-jev', base_url=httpserver_ipv4.url_for('/').rstrip('/'), api_key='dummy-jev-key'),
		min_operation_probability=0,
		min_target_probability=0,
		headless=True,
		user_data_dir=str(tmp_path / 'profile'),
	)
	return settings, saved, requests


@pytest.mark.parametrize(('policy', 'redelegate'), [('off', False), ('always', False), ('off', True)])
def test_workbench_real_page_repredicts_and_keeps_per_role_evidence(
	httpserver: HTTPServer, httpserver_ipv4: HTTPServer, tmp_path: Path, monkeypatch, policy, redelegate
):
	settings, saved, requests = _save_work_fixture(
		httpserver, httpserver_ipv4, tmp_path, monkeypatch, policy, redelegate=redelegate
	)
	seen_events: list[RunEvent] = []
	run = BrowserUseRun(
		httpserver.url_for('/task'),
		'Press Save and report the outcome.',
		settings,
		on_event=seen_events.append,
		jev_artifact_dir=tmp_path / 'attempt',
	)
	try:
		assert run._native is not None
		predict = run._native._get_next_action
		timeout = True

		async def time_out_once(summary):
			nonlocal timeout
			if timeout:
				timeout = False
				raise TimeoutError('simulated planner call timeout')
			await predict(summary)

		monkeypatch.setattr(run._native, '_get_next_action', time_out_once)
		first = run.command('tick')
		assert not timeout
		assert first['history'][-1]['operation'] == 'delegate_subgoal'
		run.record_timeout_evidence()
		partial = run.snapshot()
		assert not partial.get('result')
		assert 'Save work' in partial['partial_result']['markdown'] or 'Ready' in partial['partial_result']['markdown']
		discarded = run.command('predict')['decision']
		assert discarded['decision_source'] == 'system1'
		assert discarded['operation_probabilities']['CLICK'] == 0.75 and discarded['target_confidence'] == 0.65
		run._browser.evaluate("history.replaceState(null,'','?after=stale')")
		retry = run.command('act')
		assert retry['stale_retries'] == 1 and not saved
		run.command('tick')
		if redelegate:
			run.command('tick')
		final = run.command('tick')
		assert final['replans'] == int(redelegate)
		assert final['status'] == 'done' and final['result']['markdown'] == 'The page shows Saved.' and len(saved) == 1
		assert run._browser.evaluate("document.querySelector('output').textContent") == 'Saved'
		sample = CaseProbe({}).inspect(run._browser.evaluate, run._browser.observe())
		context = build_context(
			final, [{'phase': 'final', **sample}], task_started_at=None, task_ended_at=None, execution_status='done'
		)
		evidence = context['independent_evidence']
		native = evidence['final_native_dom']
		assert 'Saved' in evidence['texts'][native['text']['text_ref']]['text']
		assert final['execution_mode'] == 'isolated' and final['system1_provider'] == 'jev'
		calls = {c['id']: c for c in final['model_calls']}
		assert final['screenshot_policy'] == policy and final['screenshot_mode'] == (policy == 'always')
		assert final['vision_disabled'] is None
		jev_calls = [call for call in calls.values() if call['kind'] == 'jev']
		assert jev_calls
		for call in jev_calls:
			assert call['raw_response']['provider_metadata'] == {'round_trip': 'fixture', 'echoed_key': '[REDACTED]'}
			assert call['response']['answers'] == call['raw_response']['answers']
		assert any(event.name == 'model_end' and 'raw_response' in event.payload['call'] for event in seen_events)
		assert len(jev_calls) == len(requests) == (4 if redelegate else 3)
		for call, (body, jpeg) in zip(jev_calls, requests, strict=True):
			assert call['request'] == body
			assert call['vision'] == (policy == 'always')
			if jpeg:
				ref = body['state']['page']['screenshot']
				assert body['assets'][ref]['part'] == 'page-screenshot'
				name = call['request_images']['page-screenshot']
				assert name == f'system1_images/{call["bu_step"]}-{call["id"]}.jpg'
				assert (tmp_path / 'attempt' / name).read_bytes() == run.request_image(ref) == jpeg
			else:
				assert not call['request_images'] and 'assets' not in body
		assert calls[discarded['model_call_id']]['decision']['stale_reason'] == 'document_changed'
		for decision in final['decisions']:
			expected_role = 'system1' if decision['decision_source'] == 'system1' else 'planner'
			assert calls[decision['model_call_id']]['role'] == expected_role
		answer_call = next(c for c in calls.values() if c['role'] == 'answer')
		assert 'decision' not in answer_call
		roles = final['jev_usage_by_role']
		if redelegate:
			assert (roles['planner']['calls'], roles['system1']['calls'], roles['answer']['calls']) == (3, 4, 1)
			assert roles['system1']['prompt_tokens'] == 100 and final['token_usage']['jev_total_tokens'] == 108
		else:
			assert (roles['planner']['calls'], roles['system1']['calls'], roles['answer']['calls']) == (2, 3, 1)
			assert roles['system1']['prompt_tokens'] == 75 and final['token_usage']['jev_total_tokens'] == 81
		assert roles['system1']['vision_requests'] == (len(requests) if policy == 'always' else 0)
		events = [json.loads(line) for line in Path(final['jev_trace_path']).read_text(encoding='utf-8').splitlines()]
		assert events[-1]['event'] == 'usage_summary'
		assert [e['status'] for e in events if e['event'] == 'action_result'] == ['discarded', 'executed_ok']
		assert all(secret not in json.dumps(final) for secret in ('dummy-llm-key', 'dummy-jev-key'))
	finally:
		run.close()


def test_workbench_reobserves_after_two_planner_timeouts(httpserver, tmp_path, monkeypatch):
	with HTTPServer(host='127.0.0.1', threaded=True) as model_server:
		settings, _, _ = _save_work_fixture(httpserver, model_server, tmp_path, monkeypatch, 'off', planner_timeouts=2)
		events: list[RunEvent] = []
		run = BrowserUseRun(
			httpserver.url_for('/task'),
			'Report the visible page state.',
			settings.model_copy(update={'time_limit_seconds': 45}),
			on_event=events.append,
			jev_artifact_dir=tmp_path / 'attempt',
		)
		try:
			assert run._native is not None
			run._native.settings.llm_timeout = 1
			state = run.command('tick')
			assert state['status'] == 'done'
			assert [event.payload['reason'] for event in events if event.name == 'prediction_retry'] == ['model_timeout'] * 2
			assert any(event.name == 'action_executed' and event.payload['action']['operation'] == 'finish' for event in events)
		finally:
			run.close()


@pytest.fixture
def report_adapter(monkeypatch):
	"""Exercise the local adapter when available and stub only its prompt formatting on CI."""
	from browser_use.benchmark import limit_report
	from browser_use.llm.messages import UserMessage

	if Path(limit_report.__file__).with_name('ultron_report.js').is_file():
		return

	async def generate(packet, complete):
		text = await complete([UserMessage(content='# User instruction: ' + packet['task'])])
		return {'markdown': text}

	monkeypatch.setattr('browser_use.benchmark.engine.generate_report', generate)


def test_workbench_deadline_cancels_system1_prediction(report_adapter, httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, _, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off', system1_delay=6)
	run = BrowserUseRun(
		httpserver.url_for('/task'),
		'Press Save and report the outcome.',
		settings,
		jev_artifact_dir=tmp_path / 'attempt',
	)
	try:
		assert run.command('tick')['history'][-1]['operation'] == 'delegate_subgoal'
		# Exclude browser startup and delegation so this deadline falls inside the System1 request.
		run._deadline = time.monotonic() + 5
		state = run.command('predict')
		assert state['status'] == 'blocked' and state['conclusion']['reason'] == 'time_budget'
		assert state['conclusion']['late'] and state['conclusion']['route'] == 'summarize'
		assert state['result']['markdown'] == 'Evidence before interruption.'
		assert state['planner_steps'] == 1
		assert [c['role'] for c in state['model_calls']] == ['planner', 'system1', 'answer']
		assert state['model_calls'][-1]['response']['usage']['prompt_tokens'] == 24
		assert run.command('tick')['model_calls'] == state['model_calls']
		assert len(requests) == 1
	finally:
		run.close()


def test_workbench_deadline_cancels_running_action(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	monkeypatch.setenv('NO_PROXY', 'localhost,127.0.0.1,::1')
	httpserver.expect_request('/task').respond_with_data(
		'<link rel="icon" href="data:,"><title>Wait fixture</title><p>Ready</p>', content_type='text/html'
	)

	def completion(request):
		tool = request.get_json()['tool_choice']['function']['name']
		message = {
			'role': 'assistant',
			'tool_calls': [
				{'id': 'step', 'type': 'function', 'function': {'name': tool, 'arguments': '{"action":[{"wait":{"seconds":9}}]}'}}
			],
		}
		return Response(
			json.dumps({'choices': [{'message': message, 'finish_reason': 'tool_calls'}]}),
			mimetype='application/json',
		)

	httpserver_ipv4.expect_request('/chat/completions', method='POST').respond_with_handler(completion)
	endpoint = dict(model='deepseek-flash', base_url=httpserver_ipv4.url_for('/'), api_key='local-test')
	settings = RunSettings(
		profile='debug',
		execution=ExecutionModel(**endpoint, timeout=10, max_tokens=300),
		evaluation=EvaluationModel.model_validate({**endpoint, 'reasoning': {}}),
		headless=True,
		user_data_dir=str(tmp_path / 'profile'),
	)
	events: list[RunEvent] = []
	run = BrowserUseRun(httpserver.url_for('/task'), 'Wait on the page.', settings, on_event=events.append)
	try:
		assert run.command('predict')['decision']['operation'] == 'wait'
		run._deadline = time.monotonic() + 5
		with pytest.raises(RunCancelled, match='^timeout$'):
			run.command('act')
		assert any(event.name == 'action_started' and event.payload['action']['operation'] == 'wait' for event in events)
		assert not any(event.name == 'action_executed' for event in events)
	finally:
		run.close()


@pytest.mark.parametrize(
	('llm_override', 'http_override', 'expected_llm', 'expected_http'), [(None, None, 120, 120), (7, 9, 7, 9)]
)
def test_workbench_applies_optional_llm_timeout_overrides(
	httpserver, httpserver_ipv4, tmp_path, monkeypatch, llm_override, http_override, expected_llm, expected_http
):
	from browser_use.llm.deepseek.chat import ChatDeepSeek

	settings, _, _ = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')
	settings = RunSettings(
		profile='debug',
		execution_mode='isolated',
		execution=settings.execution.model_copy(update={'timeout': http_override}),
		evaluation=settings.evaluation,
		jev=settings.jev,
		headless=True,
		user_data_dir=settings.user_data_dir,
		time_limit_seconds=120,
		llm_timeout_seconds=llm_override,
	)
	run = BrowserUseRun(httpserver.url_for('/task'), 'Read the page.', settings, jev_artifact_dir=tmp_path / 'attempt')
	try:
		agent = run._native
		assert agent is not None and agent._jev is not None
		assert agent.settings.llm_timeout == expected_llm
		assert agent._jev.helpers.timeout == expected_llm
		assert agent._jev.settings.answer_timeout == 120
		assert isinstance(agent.llm, ChatDeepSeek)
		assert agent.llm.timeout == expected_http
	finally:
		run.close()


def test_workbench_delegates_on_the_current_document(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, _, _ = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')
	httpserver.expect_request('/next').respond_with_data(
		'<link rel="icon" href="data:,"><title>Next</title><p>New document</p>', content_type='text/html'
	)
	events: list[RunEvent] = []
	run = BrowserUseRun(
		httpserver.url_for('/task'),
		'Press Save and report the outcome.',
		settings,
		on_event=events.append,
		jev_artifact_dir=tmp_path / 'attempt',
	)
	try:
		old, new = httpserver.url_for('/task'), httpserver.url_for('/next')
		assert run.command('predict')['decision']['operation'] == 'delegate_subgoal'
		native = run._browser.native
		assert native is not None
		run._bridge.run(native.navigate_to(new))
		state = run.command('act')
		assert state['stale_retries'] == 0
		assert state['history'][-1]['operation'] == 'delegate_subgoal'
		assert state['history'][-1]['stale_ignored'] == 'document_changed'
		assert state['history'][-1]['source_url'] == old
		assert state['history'][-1]['current_url'] == new
		assert any(
			event.name == 'action_executed' and event.payload['action']['operation'] == 'delegate_subgoal' for event in events
		)
	finally:
		run.close()


def _run_save_batch(httpserver, tmp_path, monkeypatch, settings):
	monkeypatch.setattr('browser_use.benchmark.baseline.runtime_settings', lambda *args, **kwargs: settings)
	running_status = []

	def open_run(*args, on_event, **kwargs):
		def observe(event):
			call = event.payload.get('call', {})
			if event.name == 'model_start' and call.get('kind') == 'jev':
				running_status.append((call['vision'], event.snapshot['vision_disabled']))
			on_event(event)

		return BrowserUseRun(*args, on_event=observe, **kwargs)

	manager = BaselineManager(tmp_path / 'batches', httpserver.url_for('/'), run_factory=open_run)
	task = {
		'id': 'save_fixture',
		'name': 'Save work',
		'url': httpserver.url_for('/task'),
		'goal': 'Press Save and report the outcome.',
	}
	manager.tasks = [task]
	initial = manager.start(
		['save_fixture'],
		1,
		'jev',
		'isolated',
		screenshot_policy=settings.screenshot_policy,
	)
	assert manager.thread is not None
	manager.thread.join(timeout=90)
	assert not manager.thread.is_alive()
	return manager, manager.read_run(initial['batch']['id']), running_status


@contextmanager
def _open_inspector(manager, settings, tmp_path, monkeypatch):
	from browser_use.benchmark import server

	monkeypatch.setenv('TYPESAFE_API_KEY', 'dummy-local-key')
	monkeypatch.setattr(server, 'BASELINE', manager)
	with server.InspectorServer(('127.0.0.1', 0), server.Handler) as httpd:
		port = httpd.server_address[1]
		origin = f'http://127.0.0.1:{port}'
		monkeypatch.setattr(server, 'ORIGIN', origin)
		monkeypatch.setattr(server, 'PORT', port)
		thread = threading.Thread(target=httpd.serve_forever, daemon=True)
		thread.start()
		try:
			viewer = BrowserUseRun(
				origin + '/#baseline',
				'Inspect the saved run.',
				settings.model_copy(
					update={
						'execution_mode': 'direct',
						'jev': None,
						'screenshot_policy': 'off',
						'user_data_dir': str(tmp_path / 'inspector-profile'),
					}
				),
			)
			try:
				deadline = time.monotonic() + 10
				while not viewer._browser.evaluate("Boolean(document.querySelector('#history .trace-row'))"):
					assert time.monotonic() < deadline, 'Inspector did not render the archived model calls'
					time.sleep(0.05)
				yield viewer._browser.evaluate
			finally:
				viewer.close()
		finally:
			httpd.shutdown()
			thread.join()


@pytest.mark.parametrize(('delay_ms', 'retries'), [(2800, 0), (6200, 1)])
def test_workbench_waits_for_body_of_new_tab(httpserver, httpserver_ipv4, tmp_path, monkeypatch, delay_ms, retries):
	from browser_use.browser.events import SwitchTabEvent

	settings, _, _ = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')
	events = []
	run = BrowserUseRun(httpserver.url_for('/task'), 'Observe the newly opened tab.', settings, on_event=events.append)
	browser = run._browser.native
	assert browser is not None
	original_target = browser.agent_focus_target_id

	async def focus_new_tab():
		async with asyncio.timeout(5):
			while True:
				target = next((t for t in browser.session_manager.get_all_page_targets() if t.target_id != original_target), None)
				if target:
					return await browser.on_SwitchTabEvent(SwitchTabEvent(target_id=target.target_id))
				await asyncio.sleep(0.02)

	try:
		run._browser.evaluate("setTimeout(() => window.open('about:blank', '_blank'), 25)")
		target = run._bridge.run(focus_new_tab())
		run._bridge.run(run._browser.bind())
		assert run._browser.evaluate(
			"""(() => {
				const body = document.body;
				body.remove();
				body.textContent = 'Delayed tab document is ready';
				setTimeout(() => document.documentElement.append(body), DELAY_MS);
				return true;
			})()""".replace('DELAY_MS', str(delay_ms))
		)
		run.observe()
		page = run.snapshot()['page']
		assert page['target_id'] == target and 'Delayed tab document is ready' in page['text']
		assert page['browser_state']['tab_count'] >= 2
		assert page['browser_state']['visibility'] in {'visible', 'hidden'}
		assert isinstance(page['browser_state']['has_focus'], bool)
		timeline = [event.payload for event in events if event.name == 'browser_tab_event']
		assert any(event['kind'] == 'created' and event['target_id'] == target for event in timeline)
		assert any(event['kind'] == 'focused' and event['target_id'] == target for event in timeline)
		assert all(event['browser_event_at'] for event in timeline)
		retry_events = [event.payload for event in events if event.name == 'observation_retry']
		assert len(retry_events) == retries
		assert all(event['target_id'] == target for event in retry_events)
		assert run._observe_failures == 0 and run._observe_failed_since is None
	finally:
		run.close()


def test_baseline_recovers_after_jev_rejects_image(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'always', image_error=415)
	manager, batch, running_status = _run_save_batch(httpserver, tmp_path, monkeypatch, settings)
	run_id = batch['id']
	row = batch['attempts'][0]
	assert row['status'] == 'passed' and saved == [True]
	assert row['vision_disabled'] == 415 and row['vision_requests'] == 1
	assert running_status == [(True, None), (False, 415), (False, 415)]
	snapshot = manager.read_attempt(run_id, row['id'])
	assert snapshot['vision_disabled'] == 415
	assert row['within_time_limit'] is True and row['execution_elapsed_ms'] < 300_000
	run_config = json.loads(Path(snapshot['jev_trace_path']).read_text(encoding='utf-8').splitlines()[0])
	assert 0 < run_config['time_budget_seconds'] <= 300
	assert 'wrap_up_seconds' not in run_config and 'answer_reserve_seconds' not in run_config
	assert snapshot['jev_usage_by_role']['system1']['decisions'] == 2
	calls = snapshot['model_calls']
	rejected, fallback, done = (call for call in calls if call['kind'] == 'jev')
	assert rejected['status'] == 'error' and rejected['vision_rejected'] is True and rejected['attempts'][-1]['status'] == 415
	assert fallback['id'] == rejected['id'] + 1 and fallback['observation_index'] == rejected['observation_index']
	assert fallback['status'] == done['status'] == 'success'
	assert fallback['response']['answers']['operation']['choice'] == 'CLICK'
	assert done['response']['answers']['operation']['choice'] == 'STEP_DONE'
	assert sum(call['role'] == 'planner' for call in calls if 'role' in call) == 2
	assert [body for body, _ in requests] == [call['request'] for call in (rejected, fallback, done)]
	image, text, later = (jpeg for _, jpeg in requests)
	assert text is None and later is None
	assert image == manager.frame(run_id, row['id'], rejected['request_images']['page-screenshot'])
	folder = manager.folder(run_id)
	manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
	assert manifest['chrome']['version']['product'].startswith('Chrome/')
	assert any(arg.startswith('--remote-debugging-port=') for arg in manifest['chrome']['command_line'])
	assert [row['llm_time_by_role'][role]['calls'] for role in ('planner', 'system1', 'verify')] == [2, 3, 1]
	assert row['llm_time_by_role']['planner']['latency_ms'] == sum(
		call['latency_ms'] for call in calls if call.get('role') == 'planner'
	)
	assert row['llm_time_by_role']['verify']['calls'] == 1
	assert 0 <= row['non_llm_ms'] <= row['execution_elapsed_ms']
	assert row['planner_timeouts'] == row['stale_ignored'] == row['direct_value_inputs'] == row['merged_choices'] == 0
	with (folder / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
		assert next(csv.DictReader(stream))['vision_disabled'] == '415'
	assert '| 415 |' in (folder / 'report.zh.md').read_text(encoding='utf-8')
	with _open_inspector(manager, settings, tmp_path, monkeypatch) as evaluate:
		hint = "document.querySelector('#screenshot-mode-hint').textContent"
		assert '415' not in evaluate(hint)
		evaluate(f'document.querySelector(\'[data-call-id="{rejected["id"]}"]\').click()')
		assert 'HTTP 415' in evaluate(hint)
		evaluate(
			"const mode=document.querySelector('#execution-mode'); mode.value='isolated'; mode.dispatchEvent(new Event('change')); document.querySelector('#screenshot-smart').click()"
		)
		assert evaluate(hint) == 'Planner 在复盘时决定是否向 Jev 提交截图。'


def test_workbench_records_action_metadata_without_noul_question(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')
	assert settings.confidence_check == 'record' and settings.record_candidate_diagnostics is True
	run = BrowserUseRun(
		httpserver.url_for('/task'),
		'Press Save and report the outcome.',
		settings,
		jev_artifact_dir=tmp_path / 'attempt',
	)
	try:
		run.command('tick')
		state = run.command('tick')
		assert state['history'][-1]['operation'] == 'click'
		assert saved == [True]
		metadata = state['history'][-1]['result'][-1]['metadata']
		assert metadata['action_path'] == 'mouse_dispatch'
		assert metadata['hit']['id'] == 'save'
		body, _ = requests[0]
		assert 'target_offered' not in body['questions']
	finally:
		run.close()


def test_workbench_archives_candidates_and_offscreen_omissions(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	markup = (
		'<div id="hidden" style="content-visibility:hidden"><input placeholder="Save hidden"></div>'
		'<div id="transparent" style="opacity:0"><input placeholder="Save transparent"></div>'
		'<div style="height:1600px"></div><button id="below">Export appendix</button>'
	)
	settings, _, _ = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off', extra_markup=markup)
	run = BrowserUseRun(
		httpserver.url_for('/task'),
		'Press Save and report the outcome.',
		settings,
		jev_artifact_dir=tmp_path / 'attempt',
	)
	try:
		run.command('tick')
		state = run.command('predict')
		assert state['decision']['operation'] == 'click'
		run._bridge.run(asyncio.sleep(0.8))
		trace = [json.loads(line) for line in Path(state['jev_trace_path']).read_text(encoding='utf-8').splitlines()]
		omissions = next(record for record in trace if record['event'] == 'candidate_omissions')
		assert omissions['counts']['outside_viewport'] >= 1
		below = next(row for row in omissions['omitted'] if row['label'] == 'Export appendix')
		assert below['reason'] == 'outside_viewport' and below['direction'] == 'below'
		assert below['rect']['y'] >= 780
		details = next(record for record in trace if record['event'] == 'candidate_detail')
		save = next(node for node in details['nodes'] if node['attributes'].get('id') == 'save')
		assert save['name'] == 'Save' and save['name_source'] and save['backend_node_id']
		live = next(record for record in trace if record['event'] == 'candidate_detail_live')
		assert any(probe.get('visible') and probe.get('hit', {}).get('id') == 'save' for probe in live['nodes'])
	finally:
		run.close()


def test_workbench_decision_ledger_matches_the_archived_decisions(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	from browser_use.benchmark.ledger import decision_rows, write_ledger

	settings, saved, _ = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')
	manager, batch, _ = _run_save_batch(httpserver, tmp_path, monkeypatch, settings)
	attempt = manager.attempt_folder(batch['id'], batch['attempts'][0]['id'])
	raw_trace = [json.loads(line) for line in (attempt / 'jev_trace.jsonl').read_text(encoding='utf-8').splitlines()]
	rows = decision_rows(attempt)
	assert len(rows) == sum(event['event'] == 'system1_decision' for event in raw_trace) == 2
	click, handback = rows
	assert saved == [True] and click.operation == 'CLICK' and click.action_status == 'executed_ok'
	assert click.selected_target and click.top_candidates[0]['name'] == 'Save'
	assert click.top_candidates[0]['role'] == 'button' and 'context' in click.top_candidates[0]
	assert click.candidate_count == 2 and click.target_offered is None
	assert click.model_call_id is not None and click.action_trace_line is not None
	assert handback.operation == 'STEP_DONE' and handback.handback_reason == 'step_done'
	assert handback.action_status is None
	output = tmp_path / 'decision-ledger.csv'
	assert write_ledger([attempt], output) == 2
	with output.open(encoding='utf-8-sig', newline='') as stream:
		table = csv.DictReader(stream)
		archived = list(table)
	assert len(archived) == 2 and table.fieldnames is not None
	assert {'target_in_candidates', 'choice_correct', 'error_layer'} <= set(table.fieldnames)
	assert all(not archived[0][key] for key in ('target_in_candidates', 'choice_correct', 'error_layer'))


def test_batch_records_unverified_requirements(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	missing = ['Confirm the saved receipt.', 'Check the date.']
	settings, _, _ = _save_work_fixture(
		httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off', unverified_requirements=missing
	)
	manager, batch, _ = _run_save_batch(httpserver, tmp_path, monkeypatch, settings)
	row = batch['attempts'][0]
	assert row['execution_status'] == 'blocked'
	assert row['blocked_reason'] == 'unverified_requirements'
	assert row['unverified_requirements'] == missing
	folder = manager.folder(batch['id'])
	with (folder / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
		row = next(csv.DictReader(stream))
	assert row['blocked_reason'] == 'unverified_requirements'
	assert json.loads(row['unverified_requirements']) == missing
	report = (folder / 'report.zh.md').read_text(encoding='utf-8')
	assert all(item in report for item in missing)


def test_smart_batch_counts_reviews_and_displays_planner_declarations(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'smart')
	manager, batch, running_status = _run_save_batch(httpserver, tmp_path, monkeypatch, settings)
	row = batch['attempts'][0]
	assert row['status'] == 'passed' and saved == [True]
	assert running_status == [(False, None), (False, None), (True, None), (True, None)]
	assert [bool(image) for _, image in requests] == [False, False, True, True]
	snapshot = manager.read_attempt(batch['id'], row['id'])
	jev = [c for c in snapshot['model_calls'] if c['kind'] == 'jev']
	assert [c['vision_trigger'] for c in jev] == [None, None, 'planner', 'planner']
	assert jev[-2]['request']['state']['current_subgoal']['screenshot_guidance']['reason'] == _VISUAL_REASON
	counts = {'planner_screenshot_requests': 1, 'review_delegations': 2, 'screenshot_decisions_missing': 1}
	folder = manager.folder(batch['id'])
	with (folder / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
		csv_row = next(csv.DictReader(stream))
	for key, count in counts.items():
		assert snapshot[key] == row[key] == batch[key] == int(csv_row[key]) == count
	report = (folder / 'report.zh.md').read_text(encoding='utf-8')
	assert 'Planner 请求截图 | 复盘委托 | 复盘漏填' in report and '| 1 | 2 | 1 |' in report
	with _open_inspector(manager, settings, tmp_path, monkeypatch) as evaluate:
		kinds = evaluate("[...document.querySelectorAll('#history .trace-kind')].map(e => e.textContent)")
		assert kinds.count('Jev（截图·Planner）') == 2
		assert 'Planner 请求截图 1 · 复盘委托 2 · 复盘漏填 1' in evaluate(
			"document.querySelector('#baseline-summary').textContent"
		)
		declarations = evaluate("[...document.querySelectorAll('.screenshot-declaration')].map(e => e.innerText)")
		assert ['screenshot_required: ' + label for label in ('false', '未填', 'true')] == [
			d.splitlines()[0] for d in declarations
		]
		assert _VISUAL_REASON in declarations[-1]


def test_workbench_auth_failure_is_not_an_image_rejection(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'always', image_error=401)
	manager, batch, running_status = _run_save_batch(httpserver, tmp_path, monkeypatch, settings)
	row = batch['attempts'][0]
	assert row['vision_disabled'] is None and not saved and running_status == [(True, None)]
	snapshot = manager.read_attempt(batch['id'], row['id'])
	(jev,) = (call for call in snapshot['model_calls'] if call['kind'] == 'jev')
	assert jev['status'] == 'error' and jev['attempts'][-1]['status'] == 401 and not jev.get('vision_rejected')
	assert len(requests) == 1 and requests[0][1]


def test_workbench_recovers_planner_parse_error_with_l1(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, requests = _save_work_fixture(
		httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'smart', planner_parse_failures=1, initial_screenshot=True
	)
	manager, batch, _ = _run_save_batch(httpserver, tmp_path, monkeypatch, settings)
	row = batch['attempts'][0]
	assert row['status'] == 'passed' and saved == [True]
	snapshot = manager.read_attempt(batch['id'], row['id'])
	folder = manager.folder(batch['id'])
	manifest = json.loads((folder / 'manifest.json').read_bytes())
	legacy_fields = {'vision_escalation', 'escalations', 'escalations_executed', 'escalations_by_reason'}
	assert all(legacy_fields.isdisjoint(level) for level in (manifest, batch, row, snapshot))
	assert [bool(image) for _, image in requests] == [True, True]
	calls = snapshot['model_calls']
	image, done = (call for call in calls if call['kind'] == 'jev')
	assert image['vision_trigger'] == done['vision_trigger'] == 'planner'
	assert all({'escalated_from_call_id', 'escalation_from'}.isdisjoint(call) for call in (image, done))
	assert image['response']['answers']['operation']['choice'] == 'CLICK'
	assert snapshot['history'][-1]['model_call_id'] == image['id']
	first, corrected, finish = (c for c in calls if c['kind'] == 'planner')
	(failure,) = first['parse_failures']
	assert first['status'] == 'error' and failure['raw_text'] == '{"action":[' and failure['planner_feedback_retry']
	assert manifest['limits']['planner_decisions'] == 50 and 'decision_rounds' not in manifest['limits']
	assert snapshot['planner_steps'] == row['planner_steps'] == 2
	assert row['planner_calls'] == 3 and row['planner_step_limit'] == 50
	assert snapshot['max_steps'] == 50
	assert failure['role'] == 'planner' and not {'attempts', 'retried', 'same_as_previous'}.intersection(failure)
	assert 'Return a valid JSON action' in str(corrected['request']['messages'][-1]['content'])
	assert corrected['status'] == finish['status'] == 'success'
	assert [call['response']['usage']['prompt_tokens'] for call in (first, corrected, finish)] == [12, 12, 12]
	assert snapshot['token_usage']['planner_input_tokens'] == snapshot['jev_usage_by_role']['planner']['prompt_tokens'] == 36
	events = [json.loads(line) for line in Path(snapshot['jev_trace_path']).read_text(encoding='utf-8').splitlines()]
	assert not any(event['event'] == 'vision_escalation' or 'vision_escalation' in event for event in events)
	(logged,) = (event for event in events if event['event'] == 'llm_output_parse_error')
	assert all(logged[key] == value for key, value in failure.items())
	with (folder / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
		archived = next(csv.DictReader(stream))
	assert legacy_fields.isdisjoint(archived)
	assert (archived['planner_steps'], archived['planner_step_limit'], archived['planner_calls']) == ('2', '50', '3')
	assert '| 2/50 |' in (folder / 'report.zh.md').read_text(encoding='utf-8')
	assert '运行时升级' not in (folder / 'report.zh.md').read_text(encoding='utf-8')
	with _open_inspector(manager, settings, tmp_path, monkeypatch) as evaluate:
		assert evaluate("document.querySelector('#vision-escalation') === null")
		evaluate(
			"const mode=document.querySelector('#execution-mode'); mode.value='isolated'; mode.dispatchEvent(new Event('change')); document.querySelector('#screenshot-smart').click()"
		)
		assert evaluate("document.querySelector('#screenshot-smart').getAttribute('aria-pressed')") == 'true'
		kinds = evaluate("[...document.querySelectorAll('#history .trace-kind')].map(e => e.textContent)")
		assert [kind for kind in kinds if kind.startswith('Jev')] == ['Jev（截图·Planner）', 'Jev（截图·Planner）']
		notes = evaluate("[...document.querySelectorAll('#history .trace-note')].map(e => e.textContent)")
		assert notes == ['解析失败 1 次，已重试']
		evaluate(f'document.querySelector(\'[data-call-id="{first["id"]}"]\').click()')
		assert json.loads(evaluate("document.querySelector('#model-output').textContent"))['parse_failures'] == [failure]


def test_exhausted_planner_parse_attempts_are_archived(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, _ = _save_work_fixture(
		httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off', planner_parse_failures=2, omit_first_parse_usage=True
	)
	manager, batch, _ = _run_save_batch(httpserver, tmp_path, monkeypatch, settings)
	row = batch['attempts'][0]
	assert row['execution_status'] == 'blocked' and not saved
	snapshot = manager.read_attempt(batch['id'], row['id'])
	first, second = (call for call in snapshot['model_calls'] if call['kind'] == 'planner')
	assert first['status'] == second['status'] == 'error'
	assert [call['parse_failures'][0]['planner_feedback_retry'] for call in (first, second)] == [True, False]
	assert first['parse_failures'][0]['usage'] is None
	assert second['response']['usage']['prompt_tokens'] == snapshot['token_usage']['planner_input_tokens'] == 12
	assert snapshot['token_usage']['missing_usage_calls'] == snapshot['jev_usage_by_role']['planner']['missing_usage_calls'] == 1
	assert not snapshot['token_usage']['complete']
	with _open_inspector(manager, settings, tmp_path, monkeypatch) as evaluate:
		assert '解析失败，已放弃' in evaluate("[...document.querySelectorAll('#history .trace-note')].map(e => e.textContent)")


def test_cancelled_planner_retry_keeps_earlier_raw_reply_and_usage(httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	retry_started, release_retry = threading.Event(), threading.Event()
	settings, saved, _ = _save_work_fixture(
		httpserver,
		httpserver_ipv4,
		tmp_path,
		monkeypatch,
		'off',
		planner_parse_failures=1,
		hold_planner_retry=(retry_started, release_retry),
	)
	run = BrowserUseRun(
		httpserver.url_for('/task'),
		'Press Save and report the outcome.',
		settings,
		jev_artifact_dir=tmp_path / 'attempt',
	)
	try:

		async def cancel_second_attempt():
			prediction = asyncio.create_task(run._predict())
			try:
				assert await asyncio.to_thread(retry_started.wait, 25)
			finally:
				prediction.cancel()
				with pytest.raises(asyncio.CancelledError):
					await prediction
				release_retry.set()

		run._bridge.run(cancel_second_attempt(), timeout=35)
		snapshot = run.snapshot()
		planner, cancelled = snapshot['model_calls']
		assert (
			not saved
			and planner['status'] == 'error'
			and cancelled['status'] == 'error'
			and cancelled['error'] == 'CancelledError'
		)
		(failure,) = planner['parse_failures']
		assert failure['planner_feedback_retry'] and failure['raw_text'] == '{"action":['
		assert planner['response']['usage']['prompt_tokens'] == snapshot['token_usage']['planner_input_tokens'] == 12
		assert snapshot['jev_usage_by_role']['planner']['prompt_tokens'] == 12
		assert snapshot['token_usage']['missing_usage_calls'] == 1
	finally:
		release_retry.set()
		run.close()


@pytest.mark.parametrize('start', [47, 48])
def test_planner_decision_budget_on_handback(httpserver, httpserver_ipv4, tmp_path, monkeypatch, start):
	settings, saved, requests = _save_work_fixture(
		httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off', planner_parse_failures=1
	)
	run = BrowserUseRun(httpserver.url_for('/task'), 'Save work.', settings, jev_artifact_dir=tmp_path / 'attempt')
	try:
		assert run._native and run._native._jev
		ex = run._native._jev
		ex.usage.roles['planner'].decisions = start
		ex._budget_warned = start >= 48  # Seed the previous decisions, including the reminder at 48.
		run._state['decision_rounds'] = 100
		state = run.command('tick')
		assert state['planner_steps'] == start + 1
		assert state['history'][-1]['operation'] == 'delegate_subgoal'
		assert ex.active_run and ex.active_run.max_actions == ex.settings.default_max_actions
		planner = [c for c in state['model_calls'] if c['role'] == 'planner']
		assert len(planner) == 2 and planner[0]['status'] == 'error'
		assert all(f'Step{start + 1} maximum:50' in str(c['request']['messages']) for c in planner)
		assert ('Only 3 Planner decisions remain' in str(planner[0]['request'])) == (start == 47)
		state = run.command('tick')
		assert len(requests) == 1 and saved
		assert state['decision_rounds'] == 102 and state['planner_steps'] == start + 1
		state = run.command('tick')
		assert state['status'] == 'done' and state['planner_steps'] == start + 2
		assert ex.usage.roles['planner'].decisions == start + 2
		assert state['jev_usage_by_role']['planner']['calls'] == 3
		assert state['jev_usage_by_role']['system1']['calls'] == 2
		last = [c for c in state['model_calls'] if c['role'] == 'planner'][-1]
		assert ('Only the finish action is valid' in str(last['request'])) == (start == 48)
		events = [json.loads(line) for line in Path(state['jev_trace_path']).read_text(encoding='utf8').splitlines()]
		assert [x['decision'] for x in events if x['event'] == 'planner_decision'] == [start + 1, start + 2]
		assert [x['decision'] for x in events if x['event'] == 'planner_budget_warning'] == ([48] if start == 47 else [])
		if start == 47:
			ex._planner()
			assert ex.finish_only and ex.planner_steps == 50
	finally:
		run.close()


def test_planner_decision_budget_blocks_51st_decision(report_adapter, httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')
	run = BrowserUseRun(httpserver.url_for('/task'), 'Save work.', settings, jev_artifact_dir=tmp_path / 'attempt')
	try:
		assert run._native and run._native._jev
		run._native._jev.usage.roles['planner'].decisions = 50
		state = run.command('tick')
		assert state['status'] == 'blocked' and state['stop_reason'] == 'planner_step_limit'
		assert not saved and not requests and not state['history']
		assert [c['role'] for c in state['model_calls']] == ['answer']
		assert state['conclusion']['reason'] == 'planner_step_limit'
	finally:
		run.close()


def test_planner_decision_budget_repairs_last_decision(report_adapter, httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')
	run = BrowserUseRun(httpserver.url_for('/task'), 'Save work.', settings, jev_artifact_dir=tmp_path / 'attempt')
	try:
		assert run._native and run._native._jev
		run._native._jev.usage.roles['planner'].decisions = 49
		state = run.command('tick')
		assert state['status'] == 'blocked' and state['planner_steps'] == 50
		assert [c['role'] for c in state['model_calls']] == ['planner', 'planner', 'answer']
		assert state['result']['markdown'] == 'Evidence before interruption.'
		assert not saved and not requests and not state['history']
	finally:
		run.close()


def test_limit_report_persisted_and_timeout_not_scored(report_adapter, httpserver, httpserver_ipv4, tmp_path, monkeypatch):
	settings, saved, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')

	def expire(run):
		run._deadline = time.monotonic() - 1
		run._check_cancelled()

	monkeypatch.setattr(BrowserUseRun, '_choose', expire)
	manager, batch, _ = _run_save_batch(httpserver, tmp_path, monkeypatch, settings)
	row = batch['attempts'][0]
	assert row['execution_status'] == row['status'] == 'timeout'
	assert not row['within_time_limit'] and not row['within_scoring_limit']
	assert not requests and not saved
	folder = manager.attempt_folder(batch['id'], row['id'])
	assert (folder / 'result.md').read_text(encoding='utf8') == 'Evidence before interruption.'
	assert (folder / 'partial-result.md').is_file()
	assert row['conclusion']['route'] == 'summarize' and row['conclusion']['late']
	assert row['token_usage']['other_input_tokens'] == 24
	assert row['token_usage']['other_output_tokens'] == 4
	assert row['planner_steps'] == 0
	assert row['execution_elapsed_ms'] >= row['report_elapsed_ms'] > 0
	assert row['delivery_elapsed_ms'] >= row['action_elapsed_ms']


@pytest.mark.parametrize('case', ['direct', 'predicted', 'cancelled', 'missing_node', 'inflight_stop', 'failed_answer'])
def test_limit_report_stop_paths(httpserver, httpserver_ipv4, tmp_path, monkeypatch, case, request):
	if case in ('inflight_stop', 'failed_answer'):
		request.getfixturevalue('report_adapter')
	settings, saved, requests = _save_work_fixture(httpserver, httpserver_ipv4, tmp_path, monkeypatch, 'off')
	run = BrowserUseRun(httpserver.url_for('/task'), 'Save work.', settings, jev_artifact_dir=tmp_path / 'attempt')
	try:
		assert run._native and run._native._jev
		run._deadline = time.monotonic() - 1
		if case == 'direct':
			run._state['result'] = {'markdown': 'Already written.'}
			state = run.command('tick')
			assert state['result']['markdown'] == 'Already written.' and state['conclusion']['route'] == 'direct'
		elif case == 'predicted':
			run._state['decision'] = {'operation': 'finish', 'native_action': {'finish': {'answer': 'Verified response.'}}}
			state = run.command('tick')
			assert state['result']['markdown'] == 'Verified response.' and state['conclusion']['route'] == 'direct'
			assert state['decision'] is None
		elif case == 'failed_answer':
			stub = AsyncMock(side_effect=RuntimeError('private transport detail'))
			monkeypatch.setattr(run._native._jev, 'invoke_llm', stub)
			state = run.command('tick')
			assert state['conclusion']['route'] == 'fallback'
			assert 'private transport detail' not in state['result']['markdown']
			assert 'Ready' in state['result']['markdown']
			assert stub.await_count == 1
		elif case == 'missing_node':
			monkeypatch.setattr('browser_use.benchmark.limit_report.shutil.which', lambda *args: None)
			state = run.command('tick')
			assert state['conclusion']['route'] == 'fallback' and state['result']['markdown']
		else:
			stopped = threading.Event()
			if case == 'inflight_stop':

				async def interrupt(*args, **kwargs):
					stopped.set()
					await asyncio.sleep(10)

				monkeypatch.setattr(run._native._jev, 'invoke_llm', interrupt)
			else:
				stopped.set()
			run._should_cancel = lambda: 'cancelled' if stopped.is_set() else 'timeout'
			with pytest.raises(RunCancelled, match='cancelled'):
				run.command('tick')
			assert not run.snapshot().get('result')
		assert not saved and not requests and not run.snapshot()['model_calls']
	finally:
		run.close()


async def test_limit_report_original_sources_and_evidence():
	from browser_use.benchmark import limit_report
	from browser_use.benchmark.limit_report import evidence_packet, generate_report

	if not Path(limit_report.__file__).with_name('ultron_report.js').is_file():
		pytest.skip('Requires the optional local Ultron report build')

	notes = [dict(url='https://example.org/a', title='A', text=f'Original {i}', summary='partial') for i in range(11)]
	notes.append(dict(url='', title='Summary', text='summary only'))
	packet = evidence_packet('Collect', notes, [], {}, [], reason='time_budget', date='2026-12-22', interrupted='click')

	async def complete(msg):
		body = msg[-1].content
		assert 'Original 0' in body and 'Original 10' in body
		assert 'outcome of the interrupted click action is unknown' in body
		return 'Material [^1^] [^2^]'

	output = await generate_report(packet, complete)
	assert output['reference'].strip() == '[1] [A](https://example.org/a)'
	assert '[^2^]' not in output['answer'] and '[^1^]' in output['answer']


def test_limit_report_keeps_progress_when_last_page_fails():
	from browser_use.benchmark.limit_report import evidence_packet

	history = [dict(step=i, model_call_id=i, operation='delegate_subgoal') for i in (1, 2, 3, 4)]
	calls = [
		dict(id=i, role='planner', status='success', response={'completion': {'memory': msg}})
		for i, msg in enumerate(['open', 'candidate dates', 'retrying', '404'], 1)
	]
	notes = [dict(step=2, url='https://example.org', title='A', text='original')]
	packet = evidence_packet('Collect', notes, history, {}, calls, reason='time_budget', date='2026-12-22')
	assert packet['summary'].splitlines() == ['candidate dates', '404']
	assert len(packet['note']) == 1 and packet['note'][0]['information'] == 'original'
	assert packet['note'][0]['webpageUrl'] == 'https://example.org'
