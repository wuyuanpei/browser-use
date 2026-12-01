import csv
import json
import subprocess
import sys
from pathlib import Path


def test_timeline_merges_calls_across_windows_and_marks_rate_limits(tmp_path: Path):
	archive = tmp_path / 'runs'
	output = tmp_path / 'analysis'
	for window, batch, kind, start, end, status, extra in (
		('left', 'batch-a', 'planner', '00.000', '04.000', 'success', {}),
		('right', 'batch-b', 'verify', '01.000', '03.000', 'error', {'http_status': 429}),
	):
		attempt = archive / window / batch / 'case' / 'attempt-01'
		attempt.mkdir(parents=True)
		start_call = {'id': 1, 'kind': kind, 'status': 'pending'}
		end_call = {**start_call, 'status': status, 'model': 'local', **extra}
		events = [
			{'event': 'model_start', 'time': f'2026-11-30T19:00:{start}+08:00', 'call': start_call},
			{'event': 'model_end', 'time': f'2026-11-30T19:00:{end}+08:00', 'call': end_call},
		]
		(attempt / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
		(attempt.parent.parent / 'manifest.json').write_text(json.dumps({'run_id': batch}), encoding='utf-8')

	completed = subprocess.run(
		[sys.executable, '-m', 'browser_use.benchmark.timeline', str(archive), '--output-dir', str(output)],
		capture_output=True,
		text=True,
		timeout=30,
	)
	assert completed.returncode == 0, completed.stderr
	with (output / 'timeline.csv').open(newline='', encoding='utf-8-sig') as stream:
		planner, verifier = list(csv.DictReader(stream))
	assert (planner['window'], planner['batch'], planner['role'], planner['in_flight_at_start']) == (
		'left',
		'batch-a',
		'planner',
		'1',
	)
	assert (verifier['window'], verifier['batch'], verifier['role'], verifier['in_flight_at_start']) == (
		'right',
		'batch-b',
		'verify',
		'2',
	)
	assert (planner['latency_ms'], verifier['latency_ms'], verifier['status']) == ('4000', '2000', 'error')
	with (output / 'timeline-minute.csv').open(newline='', encoding='utf-8-sig') as stream:
		(minute,) = list(csv.DictReader(stream))
	assert minute['max_in_flight_at_start'] == '2'
	assert minute['verify_429'] == '1'
	assert minute['verify_429_at'] == '2026-11-30T19:00:03.000+08:00'
