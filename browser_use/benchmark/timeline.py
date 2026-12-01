"""Merge measurement events from separate benchmark windows without modifying the archives."""

import argparse
import csv
import json
import re
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class ModelSpan(BaseModel):
	window: str
	batch: str
	attempt: str
	call_id: str
	role: str
	model: str
	started_at: datetime
	ended_at: datetime | None
	latency_ms: int | None
	status: str
	verify_429: bool


def model_role(call: dict[str, Any]) -> str:
	role = call.get('role')
	if isinstance(role, str) and role:
		return role
	kind = str(call['kind'])
	return {'jev': 'system1', 'browser_use': 'planner'}.get(kind, kind)


def _span(window: str, batch: str, attempt: str, start: dict[str, Any], end: dict[str, Any] | None) -> ModelSpan:
	started_at = datetime.fromisoformat(start['time'])
	ended_at = datetime.fromisoformat(end['time']) if end else None
	call = {**start['call'], **(end['call'] if end else {})}
	role = model_role(call)
	latency_ms = call.get('latency_ms')
	if latency_ms is None and ended_at is not None:
		latency_ms = round((ended_at - started_at).total_seconds() * 1000)
	rate_limited = (
		call.get('http_status') == 429
		or any(item.get('http_status') == 429 for item in call.get('transport_attempts', []))
		or bool(re.search(r'\bHTTP(?:\s+status)?\s+429\b', str(call.get('error', '')), flags=re.IGNORECASE))
	)
	return ModelSpan(
		window=window,
		batch=batch,
		attempt=attempt,
		call_id=str(call['id']),
		role=role,
		model=call.get('model') or '',
		started_at=started_at,
		ended_at=ended_at,
		latency_ms=latency_ms,
		status=call.get('status', 'unknown') if end else 'unmatched_start',
		verify_429=role == 'verify' and rate_limited,
	)


def read_spans(root: Path) -> list[ModelSpan]:
	spans: list[ModelSpan] = []
	for path in sorted(root.rglob('events.jsonl')):
		attempt = path.parent
		if not attempt.name.startswith('attempt-'):
			continue
		batch = attempt.parent.parent
		window = batch.parent.relative_to(root).as_posix() if batch.parent.is_relative_to(root) else '.'
		starts: dict[str, dict[str, Any]] = {}
		with path.open(encoding='utf-8-sig') as stream:
			for line in stream:
				if not line.strip():
					continue
				event = json.loads(line)
				name = event.get('event')
				if name == 'model_start':
					starts[str(event['call']['id'])] = event
				elif name == 'model_end' and (start := starts.pop(str(event['call']['id']), None)) is not None:
					spans.append(_span(window, batch.name, attempt.relative_to(batch).as_posix(), start, event))
		spans.extend(_span(window, batch.name, attempt.relative_to(batch).as_posix(), start, None) for start in starts.values())
	return sorted(spans, key=lambda span: span.started_at)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
	with path.open('w', newline='', encoding='utf-8-sig') as stream:
		writer = csv.DictWriter(stream, fieldnames=fields)
		writer.writeheader()
		writer.writerows(rows)


def write_timeline(root: Path, output_dir: Path) -> tuple[int, int]:
	spans = read_spans(root)
	output_dir.mkdir(parents=True, exist_ok=True)
	pairs = [(span.started_at, span.ended_at) for span in spans if span.ended_at is not None]
	starts = [start for start, _ in pairs]
	ends = sorted(end for _, end in pairs)
	rows = []
	minutes: dict[datetime, dict[str, Any]] = {}

	def minute_of(time: datetime) -> dict[str, Any]:
		minute = time.replace(second=0, microsecond=0)
		return minutes.setdefault(
			minute,
			{
				'minute': minute.isoformat(),
				'calls_started': 0,
				'calls_ended': 0,
				'max_in_flight_at_start': 0,
				'verify_429': 0,
				'verify_429_at': '',
			},
		)

	for span in spans:
		# In-flight counts are based on known half-open intervals. An unmatched start still counts itself.
		in_flight = bisect_right(starts, span.started_at) - bisect_right(ends, span.started_at)
		in_flight += int(span.ended_at is None or span.ended_at == span.started_at)
		row = span.model_dump()
		row['started_at'] = span.started_at.isoformat(timespec='milliseconds')
		row['ended_at'] = span.ended_at.isoformat(timespec='milliseconds') if span.ended_at is not None else ''
		rows.append({**row, 'in_flight_at_start': in_flight})
		minute = minute_of(span.started_at)
		minute['calls_started'] += 1
		minute['max_in_flight_at_start'] = max(minute['max_in_flight_at_start'], in_flight)
		if span.ended_at is not None:
			finished = minute_of(span.ended_at)
			finished['calls_ended'] += 1
			if span.verify_429:
				finished['verify_429'] += 1
				finished['verify_429_at'] = ' | '.join(filter(None, [finished['verify_429_at'], row['ended_at']]))

	_write_csv(output_dir / 'timeline.csv', [*ModelSpan.model_fields, 'in_flight_at_start'], rows)
	minute_fields = ['minute', 'calls_started', 'calls_ended', 'max_in_flight_at_start', 'verify_429', 'verify_429_at']
	_write_csv(output_dir / 'timeline-minute.csv', minute_fields, [minutes[key] for key in sorted(minutes)])
	return len(spans), sum(span.verify_429 for span in spans)


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('archive', type=Path)
	parser.add_argument('--output-dir', type=Path, default=Path.cwd())
	args = parser.parse_args()
	if not args.archive.is_dir():
		parser.error('The archive path must be an existing directory.')
	calls, rate_limits = write_timeline(args.archive.resolve(), args.output_dir)
	print(f'{calls} model calls, {rate_limits} verification rate limits. CSVs written to {args.output_dir}')


if __name__ == '__main__':
	main()
