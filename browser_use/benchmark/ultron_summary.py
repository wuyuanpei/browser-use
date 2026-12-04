"""Summarize prepared BU and Ultron judger results on the fixed aligned task set."""

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from .ultron_export import aligned_tasks, case_directories, json_bytes, read_json

STATUSES = ('success', 'partial', 'failure')


def read_verdict(folder, uid, side):
	judge = read_json(folder / 'judge.json')
	metrics = read_json(folder / 'execution_metrics.json')
	for artifact in (judge, metrics):
		if str(artifact.get('task_id', uid)) != uid:
			raise ValueError('task_id does not match directory')
	status = judge['status']
	if status not in STATUSES:
		raise ValueError(f'invalid judge status {status!r}')
	latency = metrics['latency']
	seconds = latency['total_seconds'] if latency['available'] else None
	# Pre-fix BU exports marked the post-evaluation clock as a measured duration.
	if side == 'bu' and any(source.get('kind') == 'trace.elapsed_ms_fallback' for source in metrics.get('sources', [])):
		seconds = None
	if seconds is not None and (type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0):
		raise ValueError(f'invalid duration {seconds!r}')
	over = seconds is not None and seconds > 345
	return {
		'raw_status': status,
		'effective_status': 'failure' if over else status,
		'seconds': seconds,
		'over_345s': over,
		'timeout_degraded': over and status in ('success', 'partial'),
		'judge_keys': sorted(judge.get('models', {})),
	}


def read_side(root, ids, errors, side):
	folders = case_directories(root, ids, ('judge.json', 'execution_metrics.json'))
	results = {}
	for uid in ids:
		try:
			if uid not in folders:
				raise ValueError('missing judge.json')
			results[uid] = read_verdict(folders[uid], uid, side)
		except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
			errors.append(f'{side}/{uid}: {exc}')
	return results


def statistics(results):
	raw = Counter(v['raw_status'] for v in results.values())
	effective = Counter(v['effective_status'] for v in results.values())
	durations = {uid: v['seconds'] for uid, v in results.items() if v['seconds'] is not None}
	max_uid = max(durations, key=lambda uid: durations[uid]) if durations else None
	return {
		'denominator': 99,
		'main_rate': (effective['success'] + effective['partial']) / 99,
		'full_success_rate': effective['success'] / 99,
		**{f'raw_{k}': raw[k] for k in STATUSES},
		**{f'effective_{k}': effective[k] for k in STATUSES},
		'judge_failure': 0,
		'over_345s_count': sum(v['over_345s'] for v in results.values()),
		'timeout_degraded_count': sum(v['timeout_degraded'] for v in results.values()),
		'latency_available_count': len(durations),
		'mean_seconds': mean(durations.values()) if durations else None,
		'median_seconds': median(durations.values()) if durations else None,
		'max_seconds_task_id': max_uid,
		'max_seconds': durations.get(max_uid),
		'judge_keys': sorted({key for v in results.values() for key in v['judge_keys']}),
	}


def markdown(report, sides):
	lines = ['# Ultron 99 题评测汇总', '']
	if report['batch_note']:
		lines.extend([report['batch_note'], ''])
	for label, key in [
		('真实轨迹耗时未知（历史演练放行）', 'unknown_latency_case_ids'),
		('执行题面与正式题集不同或未知（非正式可比）', 'goal_mismatch_case_ids'),
		('执行日期与判据基准日不同', 'run_date_mismatch_ids'),
	]:
		if report[key]:
			lines.extend([f'{label}：' + ', '.join(report[key]), ''])
	for warning in report['warnings']:
		lines.extend([warning, ''])
	lines.extend(['| 指标 | ' + ' | '.join(sides) + ' |', '| --- |' + ' ---: |' * len(sides)])
	fields = [
		('主指标', 'main_rate'),
		('完全成功率', 'full_success_rate'),
		('完全成功', 'effective_success'),
		('部分成功', 'effective_partial'),
		('失败', 'effective_failure'),
		('原判完全成功', 'raw_success'),
		('原判部分成功', 'raw_partial'),
		('原判失败', 'raw_failure'),
		('超过 345 秒', 'over_345s_count'),
		('超时降级', 'timeout_degraded_count'),
		('有效耗时题数', 'latency_available_count'),
		('平均耗时（秒）', 'mean_seconds'),
		('中位耗时（秒）', 'median_seconds'),
		('最长耗时（秒）', 'max_seconds'),
		('最长耗时题号', 'max_seconds_task_id'),
		('评委配置键', 'judge_keys'),
	]
	for label, key in fields:
		values = []
		for side in sides:
			value = report[side][key]
			if key.endswith('rate'):
				values.append(f'{value:.2%}')
			elif isinstance(value, list):
				values.append(', '.join(value) or 'N/A')
			elif isinstance(value, float):
				values.append(f'{value:.3f}'.rstrip('0').rstrip('.'))
			else:
				values.append(str(value) if value is not None else 'N/A')
		lines.append('| ' + ' | '.join([label, *values]) + ' |')
	columns = ['case_id', 'ultron_case_id']
	for side in sides:
		columns.extend([f'{side} 原判', f'{side} 有效状态', f'{side} 秒'])
	if 'bu' in sides:
		columns.append('BU deepseek 内部参考')
	lines.extend(['', '| ' + ' | '.join(columns) + ' |', '|' + ' --- |' * len(columns)])
	for row in report['cases']:
		values = [row['case_id'], row['ultron_case_id']]
		for side in sides:
			result = row[side]
			values.extend(
				[
					result['raw_status'],
					result['effective_status'],
					str(result['seconds']) if result['seconds'] is not None else 'N/A',
				]
			)
		if 'bu' in sides:
			values.append(row.get('bu_deepseek_verdict') or 'N/A')
		lines.append('| ' + ' | '.join(values) + ' |')
	return '\n'.join(lines) + '\n'


def catalog_match(case):
	if 'goal_matches_catalog' in case:
		return case['goal_matches_catalog']
	executed = case.get('executed_goal')  # Manifests exported before goal_matches_catalog existed.
	return executed == case.get('catalog_task') if executed else None


def bu_manifest(root, tasks):
	path = root / 'export_manifest.json'
	manifest = read_json(path)
	if not isinstance(manifest, dict) or not isinstance(manifest.get('cases'), list):
		raise ValueError(f'{path}: expected cases array')
	expected = {t['ultron_case_id']: t['id'] for t in tasks}
	seen = set()
	problems = []
	for row in manifest['cases']:
		uid = row.get('ultron_case_id') if isinstance(row, dict) else None
		if not isinstance(uid, str) or uid not in expected:
			problems.append(f'unknown case {uid!r}')
			continue
		if uid in seen:
			problems.append(f'duplicate {uid}')
		seen.add(uid)
		if row.get('case_id') != expected[uid] or type(row.get('has_trace')) is not bool:
			problems.append(f'{uid}: invalid case_id or has_trace')
	problems.extend(f'missing {uid}' for uid in expected if uid not in seen)
	if problems:
		raise ValueError(f'{path}: ' + ', '.join(problems))
	return manifest


def summarize(args):
	if not (args.bu or args.ultron):
		raise ValueError('Specify --bu or --ultron')
	tasks = aligned_tasks()
	ids = [t['ultron_case_id'] for t in tasks]
	errors = []
	sides = {name: read_side(root, ids, errors, name) for name, root in [('bu', args.bu), ('ultron', args.ultron)] if root}
	manifest = bu_manifest(args.bu, tasks) if args.bu else {}
	unknown = [
		c['ultron_case_id']
		for c in manifest.get('cases', [])
		if c['has_trace'] and c['ultron_case_id'] in sides['bu'] and sides['bu'][c['ultron_case_id']]['seconds'] is None
	]
	if args.allow_unknown_latency and manifest.get('batch_kind') != 'historical_backfill':
		errors.append('--allow-unknown-latency requires a BU historical_backfill manifest')
	if unknown and not args.allow_unknown_latency:
		errors.append('BU real attempts with unknown latency: ' + ', '.join(unknown))
	# A formal score is comparable only if the agent received the catalog question.
	goal_mismatch = (
		[c['ultron_case_id'] for c in manifest['cases'] if c['has_trace'] and catalog_match(c) is not True]
		if manifest.get('batch_kind') == 'formal_eval'
		else []
	)
	if goal_mismatch and not args.allow_goal_mismatch:
		errors.append(
			'BU formal attempts whose executed goal differs from the catalog or is unknown '
			'(check that --origin and --eval-file match the run): ' + ', '.join(goal_mismatch)
		)
	if errors:
		raise ValueError('\n'.join(errors))
	count = manifest.get('counts', {}).get('goal_mismatch_vs_ultron')
	batch = manifest.get('batch_kind')
	note = '历史回填演练，不能作为新版 99 题正式对标结果。' if batch == 'historical_backfill' else ''
	if count is not None:
		note += f'执行题面与 Ultron 原文不同的有 {count} 题。'
	report: dict = {name: statistics(rows) for name, rows in sides.items()}
	report.update(
		batch_kind=batch,
		batch_note=note,
		goal_mismatch_vs_ultron=count,
		unknown_latency_case_ids=unknown,
		goal_mismatch_case_ids=goal_mismatch,
		run_date_mismatch_ids=manifest.get('run_date_mismatch_ids', []),
		warnings=manifest.get('warnings', []),
	)
	references = {row['case_id']: row for row in manifest.get('cases', [])}
	if args.from_ours_cases or args.attempts:
		for row in read_json(args.from_ours_cases or args.attempts):
			references[row['case_id']] = row
	rows = []
	for task in tasks:
		uid = task['ultron_case_id']
		row = {'case_id': task['id'], 'ultron_case_id': uid, **{name: results[uid] for name, results in sides.items()}}
		if 'bu' in sides:
			ref = references.get(task['id'], {})
			verdict = ref.get('deepseek_verdict', ref.get('verdict'))
			if 'deepseek_verdict' not in ref and verdict is None:
				trace_path = ref.get('trace')
				if not trace_path and ref.get('attempt_dir'):
					trace_path = Path(ref['attempt_dir']) / 'trace.json'
				if trace_path:
					base = (args.attempts or args.from_ours_cases).parent if args.attempts or args.from_ours_cases else args.bu
					verdict = (read_json(base / trace_path).get('evaluation') or {}).get('verdict')
			row['bu_deepseek_verdict'] = verdict
		rows.append(row)
	report['cases'] = rows
	args.out.mkdir(parents=True, exist_ok=True)
	with TemporaryDirectory(dir=args.out) as staging:
		for name, data in [('summary.json', json_bytes(report)), ('summary.md', markdown(report, sides).encode())]:
			path = Path(staging) / name
			path.write_bytes(data)
			path.replace(args.out / name)


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		'--allow-unknown-latency',
		action='store_true',
		help='Allow real attempts with unknown latency in BU historical backfills only.',
	)
	parser.add_argument(
		'--allow-goal-mismatch',
		action='store_true',
		help='Score formal attempts whose executed goal differs from the catalog; they are listed as not comparable.',
	)
	parser.add_argument('--bu', type=Path)
	parser.add_argument('--ultron', type=Path)
	inputs = parser.add_mutually_exclusive_group()
	inputs.add_argument('--from-ours-cases', type=Path)
	inputs.add_argument('--attempts', type=Path)
	parser.add_argument('--out', type=Path, required=True)
	try:
		summarize(parser.parse_args(argv))
	except (ValueError, OSError, KeyError) as exc:
		parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
	main()
