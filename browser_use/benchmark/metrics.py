"""Summarize completed model calls and execution timing outside the action loop."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .timeline import model_role

MODEL_ROLES = ('planner', 'text', 'summary', 'answer', 'system1', 'verify')


def summarize_model_timing(
	model_calls: list[dict[str, Any]], intervals: list[tuple[float, float]], started: float, ended: float
) -> dict[str, Any]:
	by_role = {role: {'calls': 0, 'latency_ms': 0} for role in MODEL_ROLES}
	for call in model_calls:
		if (role := model_role(call)) in by_role:
			by_role[role]['calls'] += 1
			by_role[role]['latency_ms'] += call.get('latency_ms') or 0
	# Merge overlapping time intervals so concurrent model calls count only once in elapsed time.
	model_seconds = 0.0
	cursor = started
	for start, end in sorted(intervals):
		available = max(start, cursor)
		clipped_end = min(end, ended)
		if clipped_end > available:
			model_seconds += clipped_end - available
			cursor = clipped_end
	execution_ms = max(0, round((ended - started) * 1000))
	model_ms = round(model_seconds * 1000)
	return {
		'llm_time_by_role': by_role,
		'non_llm_ms': execution_ms - model_ms,
		'llm_share': model_ms / execution_ms if execution_ms else None,
	}


def count_jev_choices(trace: Path) -> Counter[str]:
	counts: Counter[str] = Counter()
	if not trace.is_file():
		return counts
	with trace.open(encoding='utf-8-sig') as stream:
		for line in stream:
			if not line.strip():
				continue
			try:
				event = json.loads(line)
			except json.JSONDecodeError:
				continue
			if event.get('event') == 'merged_choice':
				counts['merged_choices'] += 1
			elif event.get('event') == 'text_value_source' and event.get('source') == 'inputs_literal':
				counts['direct_value_inputs'] += 1
	return counts
