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
			'--allow-date-anchored-criteria',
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
	write(
		bu / 'export_manifest.json',
		{
			'batch_kind': 'formal_eval',
			'counts': {'goal_mismatch_vs_ultron': 5},
			'cases': [
				{
					'case_id': t['id'],
					'ultron_case_id': t['ultron_case_id'],
					'has_trace': t['ultron_case_id'] != ids[3],
					'goal_matches_catalog': True,
				}
				for t in TASKS
				if t.get('ultron_case_id')
			],
		},
	)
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


def test_unmeasured_attempt_preserves_timing_and_input_provenance(tmp_path):
	import hashlib

	case_id = '73_xiaoyi_57_2_5'
	folder = tmp_path / 'batch' / case_id / 'attempt-01'
	trace = folder / 'trace.json'
	write(trace, {'goal': '旧题面', 'elapsed_ms': 350000, 'history': []})
	source = tmp_path / 'attempts.json'
	write(source, [{'case_id': case_id, 'attempt_dir': str(folder)}])
	for variant in ('missing', 'no-match', 'matched'):
		if variant != 'missing':
			write(
				folder.parents[1] / 'summary.json',
				{
					'attempts': [
						{'task_id': case_id, 'repeat': 2 if variant == 'no-match' else 1, 'started_at': '2026-11-26T18:00:00Z'}
					]
				},
			)
			write(folder.parents[1] / 'manifest.json', {'suite_version': 'earlier'})
		out = tmp_path / variant
		ultron_export.main(['--attempts', str(source), '--out', str(out)])
		manifest = read(out / 'export_manifest.json')
		case = next(c for c in manifest['cases'] if c['has_trace'])
		metric = read(out / '57_2_5' / 'execution_metrics.json')['latency']
		assert metric['total_seconds'] is None and metric['available'] is False
		assert case['elapsed_source'] is None
		reason = {
			'missing': 'summary.json not found',
			'no-match': 'No matching attempt',
			'matched': 'execution_elapsed_ms missing',
		}[variant]
		assert reason in metric['unavailable_reason'] == case['elapsed_unavailable_reason']
		assert case['executed_suite_version'] == ('unknown' if variant == 'missing' else 'earlier')
		assert case['input_sha256']['trace.json'] == hashlib.sha256(trace.read_bytes()).hexdigest()
		assert case['run_date'] == ('2026-11-27' if variant == 'matched' else None)
		assert manifest['query_source_by_case']['57_2_5'] == 'catalog'
		assert case['executed_goal'] == '旧题面' and case['catalog_task'] != '旧题面'


def test_criteria_dates_compare_to_original_question_and_actual_run_day(tmp_path, capsys):
	import pytest

	from browser_use.benchmark.tasks import TASKS

	root, out = tmp_path / 'archive', tmp_path / 'out'
	make_archive(root)
	ids = ['65_5_2', '65_3_2', '65_7_2', '65_8_2', '65_1_1', '65_3_1', '57_3_1_2']

	def seed(uid, task, description):
		folder = root / '1' / uid
		write(folder / 'result.json', {'task': task})
		p = folder / 'step3_prompt.txt'
		before, rest = p.read_text(encoding='utf-8').split('判定标准：\n')
		criteria, tail = rest.split('\n\n## Agent执行轨迹')
		items = json.loads(criteria)
		items.append({'description': description})
		p.write_text(
			before + '判定标准：\n' + json.dumps(items, ensure_ascii=False) + '\n\n## Agent执行轨迹' + tail, encoding='utf-8'
		)

	seed(ids[0], '只填11-20题', '跳过1-10，基准日期2026/11/27')
	seed(ids[1], '只填9-16题', '跳过1-8')
	seed(ids[2], '填2016年4月2日与8月11号', '2016-04-02 和8月11日')
	seed(ids[3], '2026年1月1日', '20260101')
	seed(ids[4], '1980年2月3号', '1980/02/03')
	seed(ids[5], '2026年8月15号', '2026-08-15')
	seed('9', '12月1日', '必须是2030-12-01')
	rows = []
	for uid, stamp in [(ids[0], '2026-11-26T14:00:00Z'), (ids[-1], '2026-11-26T18:00:00Z')]:
		task = next(t for t in TASKS if t.get('ultron_case_id') == uid)
		folder = tmp_path / uid / task['id'] / 'attempt-01'
		write(folder / 'trace.json', {'goal': '实际题面', 'history': []})
		write(folder.parents[1] / 'summary.json', {'attempts': [{'task_id': task['id'], 'repeat': 1, 'started_at': stamp}]})
		rows.append({'case_id': task['id'], 'attempt_dir': str(folder)})
	source = tmp_path / 'attempts.json'
	write(source, rows)
	args = ['--attempts', str(source), '--ultron-trace', str(root), '--criteria-mode', 'ultron-1127-adapted', '--out', str(out)]
	with pytest.raises(SystemExit):
		ultron_export.main(args)
	err = capsys.readouterr().err
	assert '65_5_2' in err and '57_3_1_2' in err and '--criteria-mode none' in err
	assert not out.exists()
	ultron_export.main([*args, '--allow-date-anchored-criteria'])
	m = read(out / 'export_manifest.json')
	assert set(m['date_hardcoded_criteria_ids']) == {'65_5_2', '57_3_1_2', '9'}
	assert m['date_anchored_criteria_allowed'] and m['run_dates'] == ['2026-11-26', '2026-11-27']
	assert m['run_date_mismatch_ids'] == ['65_5_2'] and '跨日' in ' '.join(m['warnings'])


def test_bu_requires_complete_manifest_and_gates_unknown_latency(tmp_path, capsys):
	import pytest

	from browser_use.benchmark import ultron_summary
	from browser_use.benchmark.tasks import TASKS

	bu, out = tmp_path / 'bu', tmp_path / 'report'
	cases = [
		{'ultron_case_id': t['ultron_case_id'], 'case_id': t['id'], 'has_trace': True} for t in TASKS if t.get('ultron_case_id')
	]
	first, second, placeholder = (c['ultron_case_id'] for c in cases[:3])
	cases[2]['has_trace'] = False
	for c in cases:
		uid = c['ultron_case_id']
		known = uid not in (first, placeholder)
		write(bu / uid / 'judge.json', {'status': 'failure' if uid == placeholder else 'success'})
		write(bu / uid / 'execution_metrics.json', {'latency': {'available': known, 'total_seconds': 2 if known else None}})
	args = ['--bu', str(bu), '--out', str(out)]
	with pytest.raises(SystemExit):
		ultron_summary.main(args)
	assert 'export_manifest.json' in capsys.readouterr().err
	manifest = {'batch_kind': 'historical_backfill', 'cases': cases, 'run_date_mismatch_ids': [second], 'warnings': ['跨日测试']}
	write(bu / 'export_manifest.json', {**manifest, 'cases': cases[1:] + [cases[1]]})
	with pytest.raises(SystemExit):
		ultron_summary.main(args)
	err = capsys.readouterr().err
	assert first in err and second in err
	write(bu / 'export_manifest.json', manifest)
	write(bu / second / 'judge.json', {'status': 'judge_failure'})
	with pytest.raises(SystemExit):
		ultron_summary.main(args)
	err = capsys.readouterr().err
	assert first in err and second in err and not out.exists()
	write(bu / second / 'judge.json', {'status': 'partial'})
	# Older prepared exports labeled post-evaluation elapsed_ms as available.
	write(
		bu / first / 'execution_metrics.json',
		{
			'latency': {'available': True, 'total_seconds': 350},
			'sources': [{'kind': 'trace.elapsed_ms_fallback', 'includes_post_execution_eval': True}],
		},
	)
	with pytest.raises(SystemExit):
		ultron_summary.main(args)
	assert first in capsys.readouterr().err
	ultron_summary.main(args + ['--allow-unknown-latency'])
	report = read(out / 'summary.json')
	assert report['unknown_latency_case_ids'] == [first]
	assert report['cases'][0]['bu']['seconds'] is None and report['cases'][0]['bu']['effective_status'] == 'success'
	assert report['run_date_mismatch_ids'] == [second] and report['warnings'] == ['跨日测试']
	header = (out / 'summary.md').read_text(encoding='utf8').split('| 指标')[0]
	assert first in header and second in header and '跨日测试' in header
	write(bu / 'export_manifest.json', {**manifest, 'batch_kind': 'formal_eval'})
	with pytest.raises(SystemExit):
		ultron_summary.main(args + ['--allow-unknown-latency'])
	assert 'historical_backfill' in capsys.readouterr().err


def test_formal_summary_rejects_attempts_that_ran_a_different_goal(tmp_path, capsys):
	import pytest

	from browser_use.benchmark import ultron_summary

	catalog = {t['id']: t['goal'] for t in ultron_export.aligned_tasks()}
	same, changed, unknown = '73_xiaoyi_57_2_5', '109_xiaoyi_5_19', '72_xiaoyi_57_2_4'
	rows = []
	for case_id, goal in [(same, catalog[same]), (changed, '旧题面：填写就好，不要发布。'), (unknown, None)]:
		folder = tmp_path / 'runs' / case_id / 'attempt-01'
		write(folder / 'trace.json', {**({'goal': goal} if goal else {}), 'history': []})
		rows.append({'case_id': case_id, 'attempt_dir': str(folder), 'elapsed_s': 10})
	write(tmp_path / 'attempts.json', rows)
	bu, out = tmp_path / 'bu', tmp_path / 'report'
	ultron_export.main(['--attempts', str(tmp_path / 'attempts.json'), '--out', str(bu)])
	cases = {c['ultron_case_id']: c for c in read(bu / 'export_manifest.json')['cases']}
	assert (cases['57_2_5']['goal_matches_catalog'], cases['5_19']['goal_matches_catalog']) == (True, False)
	assert cases['57_2_4']['goal_matches_catalog'] is None and cases['57_2_2']['goal_matches_catalog'] is None
	for uid in cases:
		write(bu / uid / 'judge.json', {'task_id': uid, 'status': 'success'})
	args = ['--bu', str(bu), '--out', str(out)]
	with pytest.raises(SystemExit):
		ultron_summary.main(args)
	err = capsys.readouterr().err
	listed = err.split(': ', 1)[1].split(', ')
	assert sorted(x.strip() for x in listed) == ['57_2_4', '5_19'] and '--origin' in err
	assert not out.exists()
	ultron_summary.main(args + ['--allow-goal-mismatch'])
	report = read(out / 'summary.json')
	assert sorted(report['goal_mismatch_case_ids']) == ['57_2_4', '5_19']
	header = (out / 'summary.md').read_text(encoding='utf-8').split('| 指标')[0]
	assert '非正式可比' in header and '5_19' in header


def test_trailing_finish_and_interrupted_action_are_appended(tmp_path):
	def click(call, step, index):
		return {
			'kind': 'click',
			'operation': 'click',
			'model_call_id': call,
			'label': str(index),
			'native_action': {'click': {'index': index}},
			'source_url': 'https://mail.example/',
			'step': step,
		}

	done = click(1, 1, 10)
	cut = {**click(2, 2, 20), 'operation': 'input', 'native_action': {'input': {'index': 20, 'text': '会议', 'clear': True}}}
	finish = {
		'kind': 'finish',
		'operation': 'finish',
		'model_call_id': 3,
		'native_action': {'finish': {'success': True, 'reason': '已取消星标'}},
		'source_url': 'https://mail.example/',
		'step': 2,
	}
	finished = [('action_started', finish, None), ('action_result', finish, None)]
	runs = {
		'73_xiaoyi_57_2_5': [('action_started', done, None), ('action_result', done, None), ('action_started', cut, 'timeout')],
		'72_xiaoyi_57_2_4': [('action_started', done, None), ('action_result', done, None), *finished],
		'75_xiaoyi_57_2_8': [
			('action_started', done, None),
			('action_result', done, None),
			('action_started', finish, 'timeout'),
		],
		'74_xiaoyi_57_2_7': [('action_started', done, None), ('action_result', done, None)],
	}
	rows = []
	for case_id, events in runs.items():
		folder = tmp_path / 'runs' / case_id / 'attempt-01'
		write(folder / 'trace.json', {'goal': 'g', 'history': [{**done, 'result': [{}]}]})
		lines = []
		for name, action, error in events:
			lines.append(json.dumps({'event': name, 'action': action}, ensure_ascii=False))
			if error:
				lines.append(json.dumps({'event': 'action_result', 'action': action, 'error': error}, ensure_ascii=False))
		(folder / 'events.jsonl').write_text('\n'.join(lines), encoding='utf-8')
		write(
			folder / 'jev_trace.jsonl',
			{'event': 'system1_decision', 'outcome': 'execute', 'step': 2, 'target_label': '[20] textbox "正文"'},
		)
		rows.append({'case_id': case_id, 'attempt_dir': str(folder), 'elapsed_s': 1})
	write(tmp_path / 'attempts.json', rows)
	out = tmp_path / 'out'
	ultron_export.main(['--attempts', str(tmp_path / 'attempts.json'), '--out', str(out)])
	cut_trace = (out / '57_2_5' / 'trace.md').read_text(encoding='utf-8')
	assert cut_trace.count('步骤 ') == 2
	assert (
		'步骤 2:' in cut_trace
		and 'input [20] textbox "正文" {"text": "会议", "clear": true}（运行中断，结果未确认）' in cut_trace
	)
	finished_trace = (out / '57_2_4' / 'trace.md').read_text(encoding='utf-8')
	assert finished_trace.count('步骤 ') == 2 and '运行中断' not in finished_trace
	assert finished_trace.rstrip().endswith('推理: success: True reason: 已取消星标' + chr(10) + '  动作: finish')
	assert (out / '57_2_8' / 'trace.md').read_text(encoding='utf-8').rstrip().endswith('动作: finish（运行中断，结果未确认）')
	untouched = (out / '57_2_7' / 'trace.md').read_text(encoding='utf-8')
	assert untouched.count('步骤 ') == 1 and 'finish' not in untouched
	manifest = read(out / 'export_manifest.json')
	cases = {c['ultron_case_id']: c for c in manifest['cases']}
	assert cases['57_2_5']['appended_step'] == {'step': 2, 'operation': 'input', 'completed': False}
	assert cases['57_2_4']['appended_step'] == {'step': 2, 'operation': 'finish', 'completed': True}
	assert cases['57_2_7']['appended_step'] is None and 'events.jsonl' in cases['57_2_7']['input_sha256']
	assert (manifest['counts']['finish_steps_appended'], manifest['counts']['interrupted_steps_appended']) == (2, 2)


def test_selected_labels_allows_stale_retry_after_discarded_execute(tmp_path):
	import pytest

	folder = tmp_path / 'retry'
	folder.mkdir()
	events = [
		{'event': 'system1_decision', 'outcome': 'execute', 'step': 2, 'target_label': '[543] combobox "旧占位"'},
		{'event': 'action_result', 'status': 'discarded', 'step': 2, 'record_step': 2},
		{'event': 'system1_decision', 'outcome': 'execute', 'step': 2, 'target_label': '[543] combobox "新占位"'},
		{'event': 'system1_decision', 'outcome': 'execute', 'step': 3, 'target_label': '[700] button "废弃"'},
		{'event': 'action_result', 'status': 'discarded', 'step': 3, 'record_step': 3},
	]
	(folder / 'jev_trace.jsonl').write_text('\n'.join(json.dumps(e, ensure_ascii=False) for e in events), encoding='utf-8')
	hashes: dict[str, str] = {}
	labels = ultron_export.selected_labels(folder, hashes)
	assert labels == {2: '[543] combobox "新占位"'}
	assert 'jev_trace.jsonl' in hashes

	ambiguous = tmp_path / 'ambiguous'
	ambiguous.mkdir()
	dup = [
		{'event': 'system1_decision', 'outcome': 'execute', 'step': 4, 'target_label': '[1] button "A"'},
		{'event': 'system1_decision', 'outcome': 'execute', 'step': 4, 'target_label': '[2] button "B"'},
	]
	(ambiguous / 'jev_trace.jsonl').write_text('\n'.join(json.dumps(e, ensure_ascii=False) for e in dup), encoding='utf-8')
	with pytest.raises(ValueError, match='ambiguous execute event for step 4'):
		ultron_export.selected_labels(ambiguous, {})


def test_upload_file_preserves_full_path_for_judging(tmp_path):
	upload_path = r'C:\case\fixtures\eval.txt'
	folder = tmp_path / 'runs' / '33_xiaoyi_baidu_upload' / 'attempt-01'
	write(
		folder / 'trace.json',
		{
			'goal': f'上传文件{upload_path}',
			'history': [
				{
					'step': 1,
					'operation': 'upload_file',
					'native_action': {'upload_file': {'index': 9, 'path': upload_path}},
					'source_url': 'https://pan.baidu.com/disk/main',
					'result': [{}],
				}
			],
		},
	)
	attempts = tmp_path / 'attempts.json'
	write(attempts, [{'case_id': '33_xiaoyi_baidu_upload', 'attempt_dir': str(folder), 'elapsed_s': 5}])
	out = tmp_path / 'out'
	ultron_export.main(['--attempts', str(attempts), '--eval-file', upload_path, '--out', str(out)])
	trace_md = (out / '5_23' / 'trace.md').read_text(encoding='utf-8')
	assert json.dumps({'path': upload_path}, ensure_ascii=False) in trace_md


def test_trailing_action_handles_unicode_line_separators_in_events_jsonl(tmp_path):
	folder = tmp_path / 'unicode_sep'
	folder.mkdir()
	finish = {
		'kind': 'finish',
		'operation': 'finish',
		'model_call_id': 7,
		'native_action': {'finish': {'success': True, 'reason': '段落一\u2028段落二\u2029完成'}},
		'source_url': 'https://weibo.com/',
		'step': 2,
	}
	raw_events = (
		json.dumps({'event': 'action_started', 'action': finish}, ensure_ascii=False)
		+ '\r\n'
		+ json.dumps({'event': 'action_result', 'action': finish}, ensure_ascii=False)
		+ '\n'
	)
	(folder / 'events.jsonl').write_text(raw_events, encoding='utf-8')
	hashes: dict[str, str] = {}
	trailing = ultron_export.trailing_action(folder, [], hashes)
	assert trailing == (finish, True)
	assert 'events.jsonl' in hashes


def test_unified_review_uses_execution_date_and_isolates_old_judgments(tmp_path, monkeypatch):
	import pytest

	from browser_use.benchmark import ultron_evaluate

	case = '73_xiaoyi_57_2_5'
	uid = '57_2_5'
	attempt = tmp_path / case / 'attempt-01'
	write(attempt / 'trace.json', {'goal': 'actual goal', 'history': []})
	(attempt / 'result.md').write_text('done')
	write(
		tmp_path / 'summary.json',
		{'attempts': [{'task_id': case, 'repeat': 1, 'started_at': '2026-12-16T18:00:00Z', 'execution_elapsed_ms': 346000}]},
	)
	write(tmp_path / 'attempts.json', [{'case_id': case, 'attempt_dir': str(attempt)}])
	(tmp_path / 'context.txt').write_text('stale date\nkeep')
	(tmp_path / 'context_judge.txt').write_text('policy')
	(tmp_path / 'judger').mkdir()
	(tmp_path / 'judger/llm_client.py').touch()
	(tmp_path / 'config.yaml').touch()
	opts = ['--eval-dir', str(tmp_path)]
	first = tmp_path / 'first'
	ultron_evaluate.main([*opts, '--attempts', str(tmp_path / 'attempts.json'), '--out', str(first)])
	day = '2026-12-17'
	group = first / 'assessment' / day
	assert read(group / 'query.json') == {'id': uid, 'task': 'actual goal'}
	assert (group / 'context.txt').read_text(encoding='utf-8').endswith(day + '\nkeep')
	assert not (first / 'verdicts.json').exists()
	write(first / 'prepared' / uid / 'judge.json', {'status': 'failure'})
	write(group / 'query_analysis.json', [{'task_id': uid, 'criteria': [{'key': 'a'}]}])
	opts += [
		'--prepared',
		str(first / 'prepared'),
		'--reuse',
		str(first),
		'--ids',
		uid,
		'--judge',
		'--config',
		str(tmp_path / 'config.yaml'),
	]
	models = {'a': {'status': 'success'}, 'b': {'status': 'partial'}}

	def simulate(command, check, cwd):
		target = cwd / 'assessment' / day
		assert check and not (target / uid / 'judge.json').exists()
		assert read(target / 'query_analysis.json') == read(group / 'query_analysis.json')
		write(target / uid / 'judge.json', {'status': 'partial', 'models': models})

	monkeypatch.setattr(ultron_evaluate.subprocess, 'run', simulate)
	second = tmp_path / 'second'
	ultron_evaluate.main([*opts, '--out', str(second)])
	assert read(second / 'verdicts.json')[0]['effective_status'] == 'failure'
	assert not (second / 'report').exists()
	with pytest.raises(FileExistsError):
		ultron_evaluate.main([*opts, '--out', str(second)])
	models.pop('b')
	with pytest.raises(ValueError, match='incomplete dual verdict'):
		ultron_evaluate.main([*opts, '--out', str(tmp_path / 'missing')])
	(tmp_path / 'context_judge.txt').write_text('changed')
	with pytest.raises(ValueError, match='changed policy'):
		ultron_evaluate.main([*opts, '--out', str(tmp_path / 'changed')])
