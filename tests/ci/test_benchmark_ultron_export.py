import json
from pathlib import Path

from browser_use.benchmark import ultron_export


def read(path):
	return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def test_formal_export_contains_all_tasks_and_missing_run(tmp_path):
	attempts = tmp_path / 'attempts.json'
	write(attempts, [])
	out = tmp_path / 'export'
	ultron_export.main(['--attempts', str(attempts), '--out', str(out)])
	queries = [json.loads(line) for line in (out / 'query.json').read_text(encoding='utf-8').splitlines()]
	assert len({task['id'] for task in queries}) == 99
	assert all(isinstance(task['id'], str) for task in queries)
	case = out / '57_2_2'
	assert (case / 'trace.md').read_text(encoding='utf-8').strip() == '未执行：无运行产物'
	assert not (case / 'answer.md').exists()
	assert not (out / 'query_analysis.json').exists()
	assert read(case / 'execution_metrics.json')['latency']['total_seconds'] is None
	assert read(out / 'export_manifest.json')['batch_kind'] == 'formal_eval'


def test_attempt_exports_selected_actions_and_execution_metrics(tmp_path):
	case_id = '73_xiaoyi_57_2_5'
	attempt = tmp_path / 'batch' / case_id / 'attempt-01'
	fixture = Path(__file__).parent / 'fixtures' / 'ultron_73.json'
	sample = read(fixture)
	write(attempt / 'trace.json', sample['trace'])
	(attempt / 'jev_trace.jsonl').write_text('\n'.join(json.dumps(e) for e in sample['events']), encoding='utf-8')
	(attempt / 'result.md').write_bytes('完成\r\n'.encode())
	write(
		attempt.parents[1] / 'summary.json',
		{
			'attempts': [
				{'task_id': case_id, 'repeat': 1, 'execution_elapsed_ms': 52100},
				{'task_id': case_id, 'repeat': 2, 'execution_elapsed_ms': 65000},
			]
		},
	)
	write(tmp_path / 'attempts.json', [{'case_id': case_id, 'attempt_dir': str(attempt)}])
	out = tmp_path / 'out'
	ultron_export.main(['--attempts', str(tmp_path / 'attempts.json'), '--out', str(out)])
	folder = out / '57_2_5'
	trace = (folder / 'trace.md').read_text(encoding='utf-8')
	assert trace.count('步骤 ') == 7
	assert '使用页面顶部的邮件搜索框' in trace and '会议' in trace and '非星标邮件' in trace
	assert all(
		word not in trace
		for word in ('SECRET_DOM', 'independent_sample', 'facts', 'form_state', 'operation_probability', 'target_probability')
	)
	assert (folder / 'answer.md').read_bytes() == '完成\r\n'.encode()
	metrics = read(folder / 'execution_metrics.json')
	assert metrics['latency']['total_seconds'] == 52.1
	assert metrics['tokens']['total_tokens'] == 47128
	assert metrics['jev_tokens']['jev_total_tokens'] == 136623


def make_archive(root):
	from browser_use.benchmark.tasks import TASKS

	for task in TASKS:
		if not (uid := task.get('ultron_case_id')):
			continue
		folder = root / '1' / uid
		write(folder / 'result.json', {'task': f'历史题面 {uid}'})
		write(folder / 'subjective_score.json', {'category': 'operation'})
		description = '完成任务'
		if uid in ('65_5_1', '65_5_2', '65_3_1', '65_3_2'):
			site = 'wj.qq.com.fc56' if uid.startswith('65_5') else 'wj.qq.com.3y5g'
			description = (
				f'必须使用 https://40wq4sm89342.vicp.fun/job/WebAgent_Daily_Test/ws/daily_report/resources/{site}/index.html'
			)
		elif uid == '5_23':
			description = '上传 /storage/Users/currentUser/appdata/el2/base/com.haitai.htbrowser/haps/eval.txt'
		elif uid == '57_3_1_2':
			description = '次日即2026年11月28日20:00'
		criteria = json.dumps([{'description': description}], ensure_ascii=False)
		(folder / 'step3_prompt.txt').write_text(
			f'任务描述：历史题目\n\n判定标准：\n{criteria}\n\n## Agent执行轨迹\n...', encoding='utf-8'
		)


def test_adapted_export_matches_local_catalog_and_flags_run_dates(tmp_path):
	root, out = tmp_path / 'ultron', tmp_path / 'out'
	make_archive(root)
	write(tmp_path / 'attempts.json', [])
	ultron_export.main(
		[
			'--attempts',
			str(tmp_path / 'attempts.json'),
			'--out',
			str(out),
			'--ultron-trace',
			str(root),
			'--criteria-mode',
			'ultron-1127-adapted',
			'--origin',
			'http://localhost:9000',
			'--eval-file',
			'D:/case/eval.txt',
		]
	)
	analysis = {a['task_id']: a for a in read(out / 'query_analysis.json')}
	assert len(analysis) == 99 and all(isinstance(uid, str) for uid in analysis)
	for uid in ('65_5_1', '65_5_2', '65_3_1', '65_3_2'):
		assert 'http://localhost:9000/mirrors/' in analysis[uid]['criteria'][0]['description']
	assert 'D:/case/eval.txt' in analysis['5_23']['criteria'][0]['description']
	assert 'D:/case/eval.txt' in analysis['5_23']['task']
	assert read(out / 'export_manifest.json')['date_hardcoded_criteria_ids'] == ['57_3_1_2']


def test_reexport_preserves_existing_answers_and_judgments(tmp_path):
	import pytest

	case_id = '73_xiaoyi_57_2_5'
	folder = tmp_path / case_id / 'attempt-01'
	write(folder / 'trace.json', {'goal': 'test', 'history': []})
	result = folder / 'result.md'
	result.write_text('old', encoding='utf-8')
	source = tmp_path / 'attempts.json'
	write(source, [{'case_id': case_id, 'attempt_dir': str(folder)}])
	out = tmp_path / 'out'
	args = ['--attempts', str(source), '--out', str(out)]
	ultron_export.main(args)
	ultron_export.main(args)
	for value in ('', 'changed'):
		result.write_text(value, encoding='utf-8')
		with pytest.raises(SystemExit):
			ultron_export.main(args)
		assert (out / '57_2_5' / 'answer.md').read_bytes() == b'old'
	result.write_text('old', encoding='utf-8')
	write(out / '57_2_5' / 'judge.json', {'status': 'partial'})
	with pytest.raises(SystemExit):
		ultron_export.main(args)
	write(source, read(source) * 2)
	with pytest.raises(SystemExit):
		ultron_export.main(['--attempts', str(source), '--out', str(tmp_path / 'unused')])
	assert not (tmp_path / 'unused').exists()


ULTRON_ARCHIVE = Path(r'C:/Users/GTH/Desktop/jev-work/cost-vs-ultron/compare-ultron-20261127/trace/regroup_merge')


def test_ultron_summary_reproduces_november_baseline(tmp_path):
	from browser_use.benchmark import ultron_summary
	from browser_use.benchmark.tasks import TASKS

	archive = ULTRON_ARCHIVE
	if not archive.is_dir():
		archive = tmp_path / 'archive'
		ids = [t['ultron_case_id'] for t in TASKS if t.get('ultron_case_id')]
		for uid, status in zip(ids, ['success'] * 80 + ['partial'] * 2 + ['failure'] * 17, strict=True):
			folder = archive / '9' / uid
			write(folder / 'judge.json', {'task_id': uid, 'status': status})
			write(
				folder / 'execution_metrics.json',
				{'task_id': uid, 'latency': {'available': True, 'total_seconds': 334.11 if uid == '9' else 5}},
			)
	out = tmp_path / 'report'
	ultron_summary.main(['--ultron', str(archive), '--out', str(out)])
	report = read(out / 'summary.json')
	stats = report['ultron']
	assert (stats['effective_success'], stats['effective_partial'], stats['effective_failure']) == (80, 2, 17)
	assert stats['main_rate'] == 82 / 99 and stats['max_seconds'] == 334.11 and stats['max_seconds_task_id'] == '9'
	assert stats['over_345s_count'] == stats['timeout_degraded_count'] == stats['judge_failure'] == 0
	assert len(report['cases']) == 99 and '82.83%' in (out / 'summary.md').read_text(encoding='utf-8')


def test_historical_backfill_keeps_blocked_attempt_and_passes_prepared_contract(tmp_path, monkeypatch):
	import importlib
	import os

	import pytest

	root, out = tmp_path / 'ultron', tmp_path / 'out'
	make_archive(root)
	folder = tmp_path / 'blocked' / 'attempt-01'
	write(
		folder / 'trace.json',
		{'goal': '实际执行题面', 'history': [{'step': i, 'operation': 'delegate_subgoal'} for i in range(1, 4)]},
	)
	(folder / 'result.md').write_text(' \n', encoding='utf-8')
	sample = read(Path(__file__).parent / 'fixtures' / 'ultron_73.json')
	normal = tmp_path / 'normal' / 'attempt-01'
	write(normal / 'trace.json', sample['trace'])
	source = tmp_path / 'ours.json'
	write(
		source,
		[
			{'case_id': '11_xiaohongshu_outfits', 'trace': None},
			{'case_id': '29_xiaoyi_sina_scheduled_mail', 'included': False, 'trace': None},
			{'case_id': '85_xiaoyi_65_1_2', 'included': False, 'trace': str(folder / 'trace.json'), 'elapsed_s': 37.078},
			{'case_id': '73_xiaoyi_57_2_5', 'trace': str(normal / 'trace.json'), 'elapsed_s': 56.75},
		],
	)
	ultron_export.main(['--from-ours-cases', str(source), '--ultron-trace', str(root), '--out', str(out)])
	m = read(out / 'export_manifest.json')
	assert m['batch_kind'] == 'historical_backfill' and m['counts']['real_traces'] == 2
	assert m['skipped_unaligned'] == ['11_xiaohongshu_outfits']
	assert (out / '65_1_2' / 'trace.md').read_text(encoding='utf-8').count('步骤 ') == 3 and not (
		out / '65_1_2' / 'answer.md'
	).exists()
	assert read(out / '65_1_2' / 'execution_metrics.json')['latency']['total_seconds'] == 37.078
	assert read(out / '57_2_5' / 'execution_metrics.json')['latency']['total_seconds'] == 56.75
	assert read(out / '57_2_2' / 'execution_metrics.json')['latency']['available'] is False
	snapshot = Path(
		os.environ.get(
			'ULTRON_EVAL_SNAPSHOT', r'C:/Users/GTH/Desktop/jev-work/eval-align/_ultron-eval-jinyucn-snapshot/evaluation'
		)
	)
	if not snapshot.is_dir():
		pytest.skip('Set ULTRON_EVAL_SNAPSHOT to enable the external prepared adapter check')
	monkeypatch.syspath_prepend(str(snapshot))
	adapter = importlib.import_module('judger.traces.prepared').PreparedTraceAdapter
	assert adapter(out / '65_1_2').prepare(out / '65_1_2') == 'reused'
	queries = [json.loads(line) for line in (out / 'query.json').read_text(encoding='utf-8').splitlines()]
	summary = importlib.import_module('judger.traces.prepare').prepare_traces(out, queries, agent='prepared')
	assert summary.prepared_count == summary.metrics_count == 99
	assert not summary.invalid and not summary.missing


def test_paired_summary_applies_timeout_and_reports_all_incomplete_judgments(tmp_path, capsys):
	import pytest

	from browser_use.benchmark import ultron_summary
	from browser_use.benchmark.tasks import TASKS

	bu, ultron, out = tmp_path / 'bu', tmp_path / 'ultron', tmp_path / 'out'
	ids = [t['ultron_case_id'] for t in TASKS if t.get('ultron_case_id')]
	special = [('success', 345.001), ('failure', 346), ('partial', 345), ('failure', None), ('partial', 346)]
	for i, uid in enumerate(ids):
		status, seconds = special[i] if i < len(special) else ('success', 10)
		for root in (bu, ultron / '9'):
			write(root / uid / 'judge.json', {'task_id': uid, 'status': status, 'models': {'judge_A': {}}})
			write(
				root / uid / 'execution_metrics.json', {'latency': {'available': seconds is not None, 'total_seconds': seconds}}
			)
	write(bu / 'export_manifest.json', {'batch_kind': 'formal_eval', 'counts': {'goal_mismatch_vs_ultron': 5}, 'cases': []})
	args = ['--bu', str(bu), '--ultron', str(ultron), '--out', str(out)]
	ultron_summary.main(args)
	report = read(out / 'summary.json')
	assert report['bu']['over_345s_count'] == 3 and report['bu']['timeout_degraded_count'] == 2
	assert report['bu']['main_rate'] == 95 / 99 and report['bu']['judge_keys'] == ['judge_A']
	assert report['batch_kind'] == 'formal_eval' and '历史回填' not in report['batch_note']
	assert report['cases'][2]['ultron']['effective_status'] == 'partial' and report['cases'][3]['bu']['seconds'] is None
	write(bu / 'extra' / ids[0] / 'judge.json', {'status': 'success'})
	with pytest.raises(SystemExit):
		ultron_summary.main(args)
	assert ids[0] in capsys.readouterr().err
	(ultron / '9' / ids[1] / 'judge.json').unlink()
	write(ultron / '9' / ids[2] / 'judge.json', {'status': 'judge_failure'})
	with pytest.raises(SystemExit):
		ultron_summary.main(['--ultron', str(ultron), '--out', str(tmp_path / 'invalid')])
	error = capsys.readouterr().err
	assert ids[1] in error and ids[2] in error and not (tmp_path / 'invalid').exists()
