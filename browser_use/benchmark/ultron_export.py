"""Export BU benchmark attempts for the Ultron prepared-trace judger."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, Field, NonNegativeFloat

from .tasks import FIXTURE_FILES, TASKS, VERSION, task_catalog

DEFAULT_ORIGIN = 'http://127.0.0.1:8824'


def read_json(path: Path):
	return json.loads(path.read_text(encoding='utf-8-sig'))


def json_bytes(value) -> bytes:
	return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def aligned_tasks(origin: str = DEFAULT_ORIGIN) -> list[dict]:
	tasks = [task for task in task_catalog(origin) if task.get('ultron_case_id')]
	if len(tasks) != 99 or len({task['ultron_case_id'] for task in tasks}) != 99:
		raise ValueError('Expected 99 unique Ultron task IDs')
	return tasks


class Attempt(BaseModel):
	case_id: str
	attempt_dir: Path | None
	elapsed_s: NonNegativeFloat | None = Field(default=None, allow_inf_nan=False)
	execution_elapsed_ms: NonNegativeFloat | None = Field(default=None, allow_inf_nan=False)
	verdict: str | None = None
	excluded_reason: str | None = None


def load_attempts(args, tasks):
	path = args.attempts or args.from_ours_cases
	rows = read_json(path)
	if not isinstance(rows, list):
		raise ValueError(f'Expected an array in {path}')
	aligned = {t['id'] for t in tasks}
	known = {t['id'] for t in TASKS}
	attempts = {}
	skipped = []
	for row in rows:
		if args.from_ours_cases:
			if row['case_id'] in known - aligned:
				skipped.append(row['case_id'])
				continue
			row = {**row, 'attempt_dir': Path(row['trace']).parent if row['trace'] else None, 'excluded_reason': row.get('excl')}
		attempt = Attempt.model_validate(row)
		if attempt.case_id not in aligned or attempt.case_id in attempts:
			raise ValueError(f'Unknown, unaligned or duplicate case: {attempt.case_id}')
		if attempt.attempt_dir is not None:
			attempt.attempt_dir = (path.parent / attempt.attempt_dir).resolve()
		attempts[attempt.case_id] = attempt
	return attempts, skipped


def read_input(path: Path, hashes: dict[str, str]) -> bytes:
	data = path.read_bytes()
	hashes[path.name] = hashlib.sha256(data).hexdigest()
	return data


def selected_labels(folder, hashes):
	labels = {}
	events = folder / 'jev_trace.jsonl'
	if events.is_file():
		digest = hashlib.sha256()
		with events.open('rb') as stream:
			for line in stream:
				digest.update(line)
				if not line.strip():
					continue
				event = json.loads(line)
				if event.get('event') == 'action_result' and event.get('status') == 'discarded':
					step = event.get('record_step')
					if step is None:
						step = event.get('step')
					labels.pop(step, None)
				elif event.get('event') == 'system1_decision' and event.get('outcome') == 'execute':
					step = event['step']
					if step in labels:
						raise ValueError(f'{events}: ambiguous execute event for step {step}')
					labels[step] = event.get('target_label')
		hashes[events.name] = digest.hexdigest()
	return labels


ACTION_FIELDS = {
	'input': ('text', 'clear'),
	'send_keys': ('keys',),
	'scroll': ('down', 'pages'),
	'scroll_region': ('down', 'key'),
	'wait': ('seconds',),
	'switch': ('tab_id', 'target_id', 'tab'),
}


INTERRUPTED_SUFFIX = '（运行中断，结果未确认）'


def action_key(action):
	return str(action.get('model_call_id')), action.get('operation'), json.dumps(action.get('native_action'), sort_keys=True)


def trailing_action(folder, history, hashes):
	"""Return (action, completed) for the last started action missing from history, else None.

	history records neither the planner's finish nor an action cut off by the run budget, yet
	Ultron's trace ends with its FINISH step and an interrupted action may still have changed
	the page. Only the final started action is considered.
	"""
	events = folder / 'events.jsonl'
	if not events.is_file():
		return None
	started = None
	completed = set()
	for line in read_input(events, hashes).decode('utf-8-sig').splitlines():
		if not line.strip():
			continue
		event = json.loads(line)
		action = event.get('action')
		if not isinstance(action, dict):
			continue
		if event.get('event') == 'action_started':
			started = action
		elif event.get('event') == 'action_result' and not event.get('error'):
			completed.add(action_key(action))
	if started is None:
		return None
	key = action_key(started)
	if key in {action_key(entry) for entry in history}:
		return None
	if started.get('operation') == 'finish':
		return started, key in completed
	# A completed non-finish action absent from history is unexpected; never guess its place.
	return None if key in completed else (started, False)


def trace_markdown(history, labels, header, trailing=None):
	blocks = []
	extra, completed = trailing or (None, True)
	entries = [*history, *([extra] if extra else [])]
	for number, entry in enumerate(entries, 1):
		op = entry['operation']
		params = (entry.get('native_action') or {}).get(op, {})
		step = entry.get('step')
		step = int(step) if isinstance(step, str) and step.isdigit() else step
		result = (entry.get('result') or [{}])[0]
		note = None
		reason = ''
		action = op
		if op == 'delegate_subgoal':
			reason = ' '.join(
				f'{key}: {params[key]}' for key in ('objective', 'completion', 'reason', 'inputs') if params.get(key)
			)
			note = params.get('review_note') or entry.get('review_note')
			action = f'{op} {params.get("objective", "")}'
		elif op == 'finish':
			# The planner's own completion claim, as Ultron's FINISH step carries its explain/answer.
			reason = ' '.join(f'{key}: {params[key]}' for key in ('success', 'reason') if key in params)
		else:
			if op == 'collect_page':
				note = result.get('long_term_memory')
			label = labels.get(step) or entry.get('label') or entry.get('target')
			if not label and op in ('click', 'input'):
				label = result.get('extracted_content')
			business = {key: params[key] for key in ACTION_FIELDS.get(op, ()) if key in params}
			if op == 'upload_file' and params.get('path'):
				business['file'] = Path(params['path']).name
			action = ' '.join(filter(None, [op, str(label or ''), json.dumps(business, ensure_ascii=False) if business else '']))
		if entry is extra and not completed:
			action += INTERRUPTED_SUFFIX
		fields = [
			('URL', entry.get('source_url', '')),
			('观察', ''),
			('总结', ''),
			('笔记', note or 'None'),
			('推理', reason),
			('动作', action),
		]
		blocks.append('\n'.join([f'步骤 {number}:'] + [f'  {k}: {" ".join(str(v).splitlines())}' for k, v in fields]))
	return header + ('\n\n'.join(blocks) or '未记录执行步骤') + '\n'


def run_timing(attempt, trace, hashes):
	folder = attempt.attempt_dir
	row = {}
	reason = 'No run artifacts.'
	if folder is not None:
		summary = folder.parent.parent / 'summary.json'
		reason = 'summary.json not found.'
		if summary.is_file():
			repeat = folder.name.removeprefix('attempt-')
			candidates = [r for r in json.loads(read_input(summary, hashes))['attempts'] if r['task_id'] == attempt.case_id]
			if repeat.isdigit():
				candidates = [r for r in candidates if str(r.get('repeat')) == str(int(repeat))]
			if len(candidates) > 1:
				raise ValueError(f'Ambiguous attempt in {summary}: {attempt.case_id}/{folder.name}')
			row = next(iter(candidates), {})
			reason = 'execution_elapsed_ms missing in summary row.' if row else 'No matching attempt in summary.json.'
		for source, value, scale in [
			('manifest', attempt.execution_elapsed_ms, 1000),
			('manifest', attempt.elapsed_s, 1),
			('trace.execution_elapsed_ms', trace.get('execution_elapsed_ms'), 1000),
			('run_summary.execution_elapsed_ms', row.get('execution_elapsed_ms'), 1000),
		]:
			if value is not None:
				if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
					raise ValueError(f'Invalid elapsed time for {attempt.case_id}: {value}')
				return value / scale, source, row, None
	return None, None, row, reason


def execution_metrics(uid, trace, elapsed, source, run_row, has_trace, unavailable_reason):
	usage = trace.get('token_usage') or {}
	roles = trace.get('jev_usage_by_role') or {}

	def combined(field):
		planner = usage.get(f'planner_{field}_tokens')
		other = usage.get(f'other_{field}_tokens')
		return planner + other if planner is not None and other is not None else None

	prompt, completion = combined('input'), combined('output')
	total = usage.get('llm_total_tokens')
	if total is None and prompt is not None and completion is not None:
		total = prompt + completion
	available = bool(total)
	tools = Counter(step['operation'] for step in trace.get('history', []) if step['operation'] != 'delegate_subgoal')
	calls = sum(v['calls'] for k, v in roles.items() if k not in ('other', 'verify') and 'calls' in v) if roles else None
	models = list(dict.fromkeys(m for m in (trace.get('text_model'), trace.get('system1_model')) if m))
	return {
		'schema_version': '1.0',
		'producer': 'bu-jev',
		'task_id': uid,
		'models': models,
		'latency': {
			'available': elapsed is not None,
			'total_seconds': elapsed,
			'started_at': run_row.get('started_at'),
			'ended_at': run_row.get('execution_ended_at'),
			'components_seconds': {},
			'unavailable_reason': unavailable_reason,
		},
		'tokens': {
			'available': available,
			'prompt_tokens': prompt if available else None,
			'completion_tokens': completion if available else None,
			'total_tokens': total if available else None,
			'cache_read_input_tokens': usage.get('other_cached_input_tokens') if available else None,
			'cache_creation_input_tokens': None,
			'records': sum(v.get('calls', 0) for k, v in roles.items() if k not in ('system1', 'other', 'verify')),
			'unavailable_reason': None if available else 'No measured LLM usage.',
		},
		'jev_tokens': {k: usage.get(k) for k in ('jev_input_tokens', 'jev_output_tokens', 'jev_total_tokens')},
		'calls': {
			'available': has_trace,
			'model_calls': calls,
			'tool_calls': tools.total() if has_trace else None,
			'browser_tool_calls': tools.total() if has_trace else None,
			'tool_breakdown': dict(tools),
			'basis': 'Execution roles and history excluding delegate_subgoal.' if has_trace else None,
			'unavailable_reason': None if has_trace else 'No run artifacts.',
		},
		'sources': ([{'kind': source, 'includes_post_execution_eval': False}] if source else [])
		+ ([{'kind': 'trace.token_usage', 'cache_read_basis': 'other_cached_input_tokens'}] if usage else []),
	}


def render_case(task, attempt, files, include_header):
	uid = task['ultron_case_id']
	folder = attempt.attempt_dir
	hashes = {}
	trace = json.loads(read_input(folder / 'trace.json', hashes)) if folder is not None else {}
	elapsed, source, run_row, reason = run_timing(attempt, trace, hashes)
	version = trace.get('suite_version') or run_row.get('suite_version')
	if folder is not None and not version:
		manifest = folder.parent.parent / 'manifest.json'
		if manifest.is_file():
			version = json.loads(read_input(manifest, hashes)).get('suite_version')
	run_date = None
	if started := run_row.get('started_at'):
		beijing = timezone(timedelta(hours=8))
		stamp = datetime.fromisoformat(started)
		run_date = (stamp if stamp.tzinfo else stamp.replace(tzinfo=beijing)).astimezone(beijing).date().isoformat()
	header = ''
	if include_header and run_row.get('started_at'):
		header = f'执行时间: {run_row["started_at"]} — {run_row.get("execution_ended_at") or "未知"}\n\n'
	answer = b''
	trailing = None
	if folder is not None:
		trailing = trailing_action(folder, trace['history'], hashes)
		markdown = trace_markdown(trace['history'], selected_labels(folder, hashes), header, trailing)
		result = folder / 'result.md'
		if result.is_file():
			answer = read_input(result, hashes)
	else:
		markdown = '未执行：无运行产物\n'
	has_answer = bool(answer.decode('utf-8-sig').strip())
	if has_answer:
		files[Path(uid, 'answer.md')] = answer
	files[Path(uid, 'trace.md')] = markdown.encode()
	files[Path(uid, 'execution_metrics.json')] = json_bytes(
		execution_metrics(uid, trace, elapsed, source, run_row, folder is not None, reason)
	)
	return {
		'case_id': task['id'],
		'ultron_case_id': uid,
		'has_trace': folder is not None,
		'has_answer': has_answer,
		'excluded_reason': attempt.excluded_reason,
		'executed_goal': trace.get('goal'),
		'catalog_task': task['goal'],
		'elapsed_seconds': elapsed,
		'elapsed_source': source,
		'elapsed_unavailable_reason': reason,
		'run_date': run_date,
		'executed_suite_version': version or 'unknown',
		'input_sha256': hashes,
		'appended_step': (
			{'step': trailing[0].get('step'), 'operation': trailing[0].get('operation'), 'completed': trailing[1]}
			if trailing
			else None
		),
		'deepseek_verdict': (trace.get('evaluation') or {}).get('verdict', attempt.verdict),
		'attempt_dir': str(folder) if folder is not None else None,
	}


def case_directories(root: Path, ids, markers):
	"""Index case folders with artifacts, including folders inside numeric groups."""
	found = {}
	for marker in markers:
		for pattern in (f'*/{marker}', f'*/*/{marker}'):
			for artifact in root.glob(pattern):
				folder = artifact.parent
				uid = folder.name
				if uid not in ids or not artifact.is_file():
					continue
				if uid in found and found[uid] != folder:
					raise ValueError(f'Duplicate case {uid}: {found[uid]}, {folder}')
				found[uid] = folder
	return found


DATE_PATTERN = re.compile(
	r'(?<!\d)(?:(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]'
	r'|(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)|(\d{4})(\d{2})(\d{2})(?!\d))'
)


def concrete_dates(text):
	"""Normalize calendar dates while retaining whether the year was specified."""
	values = set()
	for match in DATE_PATTERN.finditer(text):
		parts = match.groups()
		year, month, day = next(group for group in (parts[:3], parts[3:6], parts[6:]) if group[1] is not None)
		try:
			parsed = date(int(year or 2000), int(month), int(day))
		except ValueError:
			continue
		values.add((int(year) if year else None, parsed.month, parsed.day))
	return values


def adds_calendar_date(criteria, original_task):
	original = concrete_dates(original_task)
	for year, month, day in concrete_dates(json.dumps(criteria, ensure_ascii=False)):
		if not any((month, day) == (m, d) and (year == y or year is None) for y, m, d in original):
			return True
	return False


OLD_UPLOAD = '/storage/Users/currentUser/appdata/el2/base/com.haitai.htbrowser/haps/eval.txt'
MIRROR_PREFIX = 'https://40wq4sm89342.vicp.fun/job/WebAgent_Daily_Test/ws/daily_report/resources/'


def read_criteria(folder, task, original_task, mode, eval_file):
	prompt = (folder / 'step3_prompt.txt').read_text(encoding='utf-8-sig')
	_, marker, body = prompt.partition('\n判定标准：\n')
	if not marker:
		raise ValueError(f'{folder}: missing criteria section')
	criteria, end = json.JSONDecoder().raw_decode(body)
	if not isinstance(criteria, list) or not criteria or not body[end:].startswith('\n\n## Agent执行轨迹'):
		raise ValueError(f'{folder}: malformed criteria section')
	category = read_json(folder / 'subjective_score.json')['category']
	has_date = adds_calendar_date(criteria, original_task)
	if mode == 'ultron-1127-adapted':
		old = new = None
		uid = task['ultron_case_id']
		if uid in ('65_5_1', '65_5_2', '65_3_1', '65_3_2'):
			old = MIRROR_PREFIX + task['url'].split('/mirrors/')[1]
			new = task['url']
		elif uid == '5_23':
			old, new = OLD_UPLOAD, eval_file
		if old and new:
			if not any(old in c['description'] for c in criteria):
				raise ValueError(f'{folder}: missing expected environment reference {old}')
			for criterion in criteria:
				criterion['description'] = criterion['description'].replace(old, new)
	return category, criteria, has_date


def export(args):
	tasks = aligned_tasks(args.origin)
	batch = args.batch_kind or ('historical_backfill' if args.from_ours_cases else 'formal_eval')
	mode = args.criteria_mode or ('ultron-1127' if batch == 'historical_backfill' else 'none')
	query_source = args.query_source or ('ultron' if batch == 'historical_backfill' else 'catalog')
	if mode == 'ultron-1127' and batch != 'historical_backfill':
		raise ValueError('ultron-1127 requires historical_backfill; use --criteria-mode none for formal evaluation')
	if (mode != 'none' or query_source == 'ultron') and not args.ultron_trace:
		raise ValueError('--ultron-trace is required for historical criteria or Ultron query text')
	if args.from_ours_cases and batch != 'historical_backfill':
		raise ValueError('--from-ours-cases is a historical_backfill')
	archive = {}
	if args.ultron_trace:
		archive = case_directories(args.ultron_trace, {t['ultron_case_id'] for t in tasks}, ['result.json'])
		missing = [t['ultron_case_id'] for t in tasks if t['ultron_case_id'] not in archive]
		if missing:
			raise ValueError(f'Missing Ultron cases: {", ".join(missing)}')
	files = {}
	queries = []
	cases = []
	analyses = []
	date_ids = []
	attempts, skipped = load_attempts(args, tasks)
	for task in tasks:
		uid = task['ultron_case_id']
		if uid == '5_23':
			task['goal'] = task['goal'].replace(str(FIXTURE_FILES / 'eval.txt'), args.eval_file)
		attempt = attempts.get(task['id']) or Attempt(case_id=task['id'], attempt_dir=None)
		case = render_case(task, attempt, files, args.include_run_date_header)
		ultron_task = read_json(archive[uid] / 'result.json')['task'] if uid in archive else None
		executed = case['executed_goal']
		case.update(
			ultron_task=ultron_task,
			goal_matches_ultron=(executed == ultron_task if executed and ultron_task else None),
			goal_matches_catalog=(executed == task['goal'] if executed else None),
		)
		cases.append(case)
		query = {'ultron': ultron_task, 'catalog': task['goal'], 'executed': executed or task['goal']}[query_source]
		queries.append({'id': uid, 'task': query})
		if mode != 'none':
			category, criteria, has_date = read_criteria(archive[uid], task, ultron_task, mode, args.eval_file)
			analyses.append({'task_id': uid, 'task': query, 'category': category, 'criteria': criteria})
			if has_date:
				date_ids.append(uid)
	if mode == 'ultron-1127-adapted' and date_ids and not args.allow_date_anchored_criteria:
		raise ValueError(
			f'Date-anchored criteria in {", ".join(date_ids)}. Use --criteria-mode none or explicitly pass --allow-date-anchored-criteria.'
		)
	run_dates = sorted({c['run_date'] for c in cases if c['run_date']})
	criteria_day = args.criteria_run_date.isoformat()
	mismatches = [
		c['ultron_case_id'] for c in cases if c['ultron_case_id'] in date_ids and c['run_date'] and c['run_date'] != criteria_day
	]
	warnings = []
	if batch == 'formal_eval' and len(run_dates) > 1:
		warnings.append('跨日批次：Step 1 对全部题目使用同一份 context.txt，请核对每题的日期基准。')
	if batch == 'formal_eval' and query_source == 'executed':
		changed = [c['ultron_case_id'] for c in cases if c['executed_goal'] and c['executed_goal'] != c['catalog_task']]
		if changed:
			warnings.append(
				'实际执行题面与正式题集不同，本批分数需核对题目等价性后才能用于正式对比。涉及题号 ' + ', '.join(changed)
			)
	if analyses:
		files[Path('query_analysis.json')] = json_bytes(analyses)
	files[Path('query.json')] = ''.join(json.dumps(q, ensure_ascii=False) + '\n' for q in queries).encode()
	real = sum(c['has_trace'] for c in cases)
	answers = sum(c['has_answer'] for c in cases)
	counts = {
		'total_aligned': len(tasks),
		'real_traces': real,
		'missing_placeholders': len(tasks) - real,
		'with_answer': answers,
		'without_answer': len(tasks) - answers,
		'skipped_unaligned': len(skipped),
		'goal_mismatch_vs_ultron': sum(c['goal_matches_ultron'] is False for c in cases) if archive else None,
		'goal_mismatch_vs_catalog': sum(c['executed_goal'] != c['catalog_task'] for c in cases if c['executed_goal']),
		'finish_steps_appended': sum((c['appended_step'] or {}).get('operation') == 'finish' for c in cases),
		'interrupted_steps_appended': sum((c['appended_step'] or {}).get('completed') is False for c in cases),
	}
	files[Path('export_manifest.json')] = json_bytes(
		{
			'schema_version': '1.0',
			'exporter_suite_version': VERSION,
			'batch_kind': batch,
			'criteria_mode': mode,
			'query_source': query_source,
			'query_source_by_case': {
				q['ultron_case_id']: ('catalog' if query_source == 'executed' and not q['executed_goal'] else query_source)
				for q in cases
			},
			'origin': args.origin,
			'eval_file': args.eval_file,
			'counts': counts,
			'date_hardcoded_criteria_ids': date_ids,
			'date_anchored_criteria_allowed': bool(args.allow_date_anchored_criteria and mode == 'ultron-1127-adapted'),
			'criteria_run_date': criteria_day if analyses else None,
			'run_dates': run_dates,
			'run_date_mismatch_ids': mismatches,
			'warnings': warnings,
			'skipped_unaligned': skipped,
			'cases': cases,
		}
	)
	publish_export(args.out, files)


def publish_export(root: Path, files: dict[Path, bytes]):
	"""Preflight the entire batch and publish complete files without replacing existing evidence."""
	root.parent.mkdir(parents=True, exist_ok=True)
	lock = root.with_name(f'.{root.name}.export-lock')
	try:
		lock.mkdir()
	except FileExistsError as exc:
		raise ValueError(f'Export lock exists: {lock}. Remove it manually only after confirming no export is running.') from exc
	try:
		if root.exists():
			for path in root.rglob('*'):
				if path.is_dir():
					continue
				key = path.relative_to(root)
				if key not in files or path.read_bytes() != files[key]:
					raise ValueError(f'{path}: existing or changed artifact; use a new --out directory')
		with TemporaryDirectory(dir=root.parent) as staging:
			batch = Path(staging) / 'batch'
			batch.mkdir()
			for name, data in files.items():
				if (root / name).exists():
					continue
				path = batch / name
				path.parent.mkdir(exist_ok=True, parents=True)
				path.write_bytes(data)
			if not root.exists():
				batch.rename(root)
			else:
				# For a pre-created directory, publish the input identity before case files.
				ordered = sorted(files, key=lambda key: key.name != 'export_manifest.json')
				for name in ordered:
					if (batch / name).is_file():
						target = root / name
						target.parent.mkdir(exist_ok=True, parents=True)
						(batch / name).rename(target)
	finally:
		lock.rmdir()


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	inputs = parser.add_mutually_exclusive_group(required=True)
	inputs.add_argument('--attempts', type=Path)
	inputs.add_argument('--from-ours-cases', type=Path)
	parser.add_argument('--batch-kind', choices=['formal_eval', 'historical_backfill'])
	parser.add_argument(
		'--criteria-mode',
		choices=['none', 'ultron-1127', 'ultron-1127-adapted'],
		help='none omits stored criteria. Supply the actual execution date in the judger Step 1 context.',
	)
	parser.add_argument(
		'--allow-date-anchored-criteria', action='store_true', help='Keep frozen dates when adapting historical criteria.'
	)
	parser.add_argument(
		'--criteria-run-date',
		type=date.fromisoformat,
		default=date(2026, 11, 27),
		help='Reference day of the criteria archive (YYYY-MM-DD); does not rewrite frozen criteria.',
	)
	parser.add_argument('--query-source', choices=['ultron', 'catalog', 'executed'])
	parser.add_argument('--eval-file', default=str(FIXTURE_FILES / 'eval.txt'))
	parser.add_argument('--ultron-trace', type=Path)
	parser.add_argument('--include-run-date-header', action='store_true')
	parser.add_argument(
		'--out', type=Path, required=True, help='Judge with --query <out>/query.json --trace <out> to reuse exported criteria.'
	)
	parser.add_argument('--origin', default=DEFAULT_ORIGIN)
	try:
		export(parser.parse_args(argv))
	except (ValueError, OSError, KeyError) as exc:
		parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
	main()
