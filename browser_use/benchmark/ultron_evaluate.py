"""Export and stage BU attempts for isolated dual judging. Model calls require --judge."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

from . import ultron_export, ultron_summary
from .ultron_export import json_bytes, read_json


def fingerprint(path):
	return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(source, out, selected, policy):
	manifest = ultron_summary.bu_manifest(source, ultron_export.aligned_tasks())
	cases = {row['ultron_case_id']: row for row in manifest['cases']}
	ids = set(selected or [uid for uid, row in cases.items() if row['has_trace']])
	if not ids:
		raise ValueError('No executed cases')
	if ids - cases.keys():
		raise ValueError(f'Unknown Ultron IDs: {ids - cases.keys()}')
	groups = {}
	for uid in sorted(ids):
		row = cases[uid]
		goal = row['executed_goal']
		if not row['has_trace'] or not goal or not row['run_date']:
			raise ValueError(f'{uid}: missing trace, executed goal or run date')
		day = date.fromisoformat(row['run_date']).isoformat()
		groups.setdefault(day, []).append({'id': uid, 'task': goal})
		folder = out / day / uid
		folder.mkdir(parents=True)
		for name in ['trace.md', 'execution_metrics.json'] + (['answer.md'] if row['has_answer'] else []):
			shutil.copyfile(source / uid / name, folder / name)
		if not (folder / 'trace.md').read_text(encoding='utf-8').strip():
			raise ValueError(f'{uid}: empty trace')
	for day, tasks in groups.items():
		root = out / day
		context = f'Agent 实际执行日期（北京时间）：{day}'
		defaults = (policy / 'context.txt').read_text(encoding='utf-8-sig').partition('\n')[2]
		(root / 'context.txt').write_text(context + '\n' + defaults, encoding='utf-8')
		shutil.copyfile(policy / 'context_judge.txt', root / 'context_judge.txt')
		(root / 'query.json').write_bytes(b''.join(json.dumps(t, ensure_ascii=False).encode() + b'\n' for t in tasks))
	(out / 'export_manifest.json').write_bytes(
		json_bytes(
			{
				'batch_kind': manifest['batch_kind'],
				'query_source': 'executed',
				'run_dates': sorted(groups),
				'cases': [cases[i] for i in sorted(ids)],
			}
		)
	)
	return groups


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	source = parser.add_mutually_exclusive_group(required=True)
	source.add_argument('--attempts', type=Path)
	source.add_argument('--prepared', type=Path)
	parser.add_argument('--out', required=True, type=Path)
	parser.add_argument('--eval-dir', required=True, type=Path, help='Directory containing judger/ and context files')
	parser.add_argument('--policy-dir', type=Path)
	parser.add_argument('--origin', default=ultron_export.DEFAULT_ORIGIN)
	parser.add_argument('--ids', nargs='+', help='Ultron IDs for targeted review, without a full-suite score')
	parser.add_argument('--reuse', type=Path, help='Prior run with matching date, policy and task')
	parser.add_argument('--judge', action='store_true')
	parser.add_argument('--judge-python', type=Path, default=Path(sys.executable))
	parser.add_argument('--config', type=Path)
	parser.add_argument('--client', type=Path, help='Optional compatible streaming llm_client.py')
	args = parser.parse_args(argv)
	if args.judge and not args.config:
		parser.error('--judge requires --config')
	out = args.out.resolve()
	out.mkdir(parents=True, exist_ok=False)
	prepared = args.prepared
	if args.attempts:
		prepared = out / 'prepared'
		ultron_export.main(
			['--attempts', str(args.attempts), '--out', str(prepared), '--origin', args.origin, '--query-source', 'executed']
		)
	scored = out / 'assessment'
	groups = stage(prepared, scored, args.ids, args.policy_dir or args.eval_dir)
	if args.reuse:
		for day, tasks in groups.items():
			old = args.reuse / 'assessment' / day
			target = scored / day
			for name in ('context.txt', 'context_judge.txt'):
				if fingerprint(old / name) != fingerprint(target / name):
					raise ValueError(f'{day}: changed policy or date')
			with (old / 'query.json').open(encoding='utf-8') as f:
				previous = {q['id']: q['task'] for q in map(json.loads, f)}
			analyses = read_json(old / 'query_analysis.json')
			reused = []
			for task in tasks:
				uid = task['id']
				if previous.get(uid) != task['task']:
					raise ValueError(f'{uid}: changed task')
				(analysis,) = (item for item in analyses if item['task_id'] == uid)
				reused.append(analysis)
			(target / 'query_analysis.json').write_bytes(json_bytes(reused))
	engine = args.eval_dir.resolve() / 'judger'
	worker = Path(__file__).with_name('_ultron_judge.py')
	files = [p for p in scored.rglob('*') if p.is_file()]
	provenance = {
		'source_manifest': fingerprint(prepared / 'export_manifest.json'),
		'inputs': {p.relative_to(scored).as_posix(): fingerprint(p) for p in files},
		'engine': {p.relative_to(engine).as_posix(): fingerprint(p) for p in engine.rglob('*') if p.suffix in {'.py', '.txt'}},
		'client': fingerprint(args.client or engine / 'llm_client.py'),
		'worker': fingerprint(worker),
		'entry': fingerprint(Path(__file__)),
		'exporter': fingerprint(Path(ultron_export.__file__)),
		'config': fingerprint(args.config) if args.config else None,
	}
	(out / 'inputs.json').write_bytes(json_bytes(provenance))
	if not args.judge:
		return
	command = [
		str(args.judge_python.resolve()),
		'-I',
		'-X',
		'utf8',
		'-B',
		str(worker),
		str(engine.parent),
		str(args.config.resolve()),
		str(scored),
	]
	if args.client:
		command.append(str(args.client.resolve()))
	subprocess.run(command, check=True, cwd=out)
	rows = []
	for day, tasks in groups.items():
		for task in tasks:
			uid = task['id']
			folder = scored / day / uid
			verdict = ultron_summary.read_verdict(folder, uid, 'bu')
			models = read_json(folder / 'judge.json')['models']
			if len(models) != 2 or any(
				m['status'] not in ultron_summary.STATUSES or m.get('reason') == '解析失败' for m in models.values()
			):
				raise ValueError(f'{uid}: incomplete dual verdict')
			rows.append({'id': uid, **verdict})
	(out / 'evidence.json').write_bytes(
		json_bytes(
			{
				p.relative_to(scored).as_posix(): fingerprint(p)
				for p in scored.rglob('*')
				if p.name in {'judge.json', 'query_analysis.json', 'step3_prompt.txt'}
			}
		)
	)
	(out / 'verdicts.json').write_bytes(json_bytes(rows))
	if not args.ids and len(rows) == len(ultron_export.aligned_tasks()):
		ultron_summary.main(['--bu', str(scored), '--out', str(out / 'report')])


if __name__ == '__main__':
	main()
