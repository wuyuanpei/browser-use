"""Build an offline CSV decision ledger from Jev benchmark attempt archives."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class DecisionRow(BaseModel):
	attempt_dir: str
	task_id: str
	step: int
	subgoal_id: str | None
	objective: str | None
	decision_attempt: int | None
	outcome: str | None
	operation: str | None
	operation_probabilities: dict[str, float] | None
	operation_probability: float | None
	operation_confidence: float | None
	candidate_count: int | None
	candidate_counts: dict[str, int] | None
	top_candidates: list[dict[str, Any]] = Field(default_factory=list)
	top_candidates_by_question: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
	selected_target: dict[str, Any] | None
	target_confidence: float | None
	would_block: list[dict[str, Any]] = Field(default_factory=list)
	target_offered: float | None
	action_status: str | None
	page_changed: bool | None
	verified: bool | None
	handback_reason: str | None
	vision: bool | None
	latency_ms: int | None
	decision_trace_line: int
	model_call_id: int | None
	action_trace_line: int | None
	handback_trace_line: int | None
	target_in_candidates: str = ''
	choice_correct: str = ''
	error_layer: str = ''


def _read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
	if not path.is_file():
		return []
	with path.open(encoding='utf-8-sig') as stream:
		return [(line_no, json.loads(line)) for line_no, line in enumerate(stream, 1) if line.strip()]


def _candidate_name(label: str) -> str:
	match = re.match(r'\[[^\]]+\] [^"]+(".*)', label)
	if match:
		try:
			name, _ = json.JSONDecoder().raw_decode(match[1])
			return str(name)
		except ValueError:
			pass
	return label


# Compact details store the element name and string context as JSON strings.
# Match whole quoted values so text inside a label cannot become another field.
_QUOTED = re.compile(r'(?:^| )(?:(\w+)=)?("(?:[^"\\]|\\.)*")(?= |$)')


def _compact_candidate(key: str, text: str, section: str | None) -> dict[str, Any]:
	if key == 'page' or key.startswith('tab:'):
		return {'element': text, 'role': 'page' if key == 'page' else 'tab'}
	if key.startswith('__'):
		return {'element': text}
	role, _, fields = text.partition(' ')
	name = '""'
	context = {}
	for match in _QUOTED.finditer(fields):
		field, quoted = match.groups()
		if not field:
			if match.start() == 0:
				name = quoted
			continue
		if field in ('placeholder', 'hint', 'value'):
			continue
		try:
			value = json.loads(quoted)
		except ValueError:
			continue
		if field == 'col' and 'row' in context:
			context['table_row'] = context.pop('row')
			field = 'table_column'
		if field == 'section' and value == '@' and section:
			value = section
		context[field] = value
	return {'element': f'[{key}] {role} {name}', 'role': role, 'context': context}


def _candidate(
	key: str, criteria: dict[str, Any], probability: float | None, details: dict[str, dict[str, Any]], section: str | None = None
) -> dict[str, Any]:
	criterion = criteria.get(key, {})
	if isinstance(criterion, str):
		criterion = _compact_candidate(key, criterion, section)
	elif not isinstance(criterion, dict):
		criterion = {'element': str(criterion)}
	label = criterion.get('element') or ''
	detail = details.get(key, {})
	ax = detail.get('ax') or {}
	return {
		'key': key,
		'name': detail.get('name') or _candidate_name(label),
		'role': criterion.get('role') or ax.get('role'),
		'context': criterion.get('context') or {},
		'probability': probability,
		**({'name_source': detail.get('name_source'), 'backend_node_id': detail.get('backend_node_id')} if detail else {}),
	}


def decision_rows(folder: Path) -> list[DecisionRow]:
	folder = folder.resolve()
	jev = _read_jsonl(folder / 'jev_trace.jsonl')
	events = _read_jsonl(folder / 'events.jsonl')
	trace_path = folder / 'trace.json'
	trace = json.loads(trace_path.read_text(encoding='utf-8-sig')) if trace_path.is_file() else {}
	task = next((event['task'] for _, event in events if event['event'] == 'attempt_start'), {})
	task_id = task.get('id') or folder.parent.name
	calls: dict[int, dict[str, Any]] = {}
	by_step: dict[int, list[int]] = defaultdict(list)
	for _, event in events:
		call = event.get('call') or {}
		if event.get('event') not in {'model_start', 'model_end'} or not (
			call.get('kind') == 'jev' or call.get('role') == 'system1'
		):
			continue
		call_id = call['id']
		calls.setdefault(call_id, {}).update(call)
		if event['event'] == 'model_start' and call.get('bu_step') is not None:
			by_step[call['bu_step']].append(call_id)

	execution = {
		row['model_call_id']: row
		for row in trace.get('history', [])
		if row.get('model_call_id') is not None and row.get('decision_source') == 'system1'
	}
	subgoals = {}
	details: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
	checks: dict[int, list[dict[str, Any]]] = defaultdict(list)
	actions: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
	handbacks: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
	decisions: dict[int, list[int]] = defaultdict(list)
	last_decision: dict[tuple[str, int], int] = {}
	for line, event in jev:
		kind = event['event']
		if kind == 'subgoal_start':
			subgoals[event['run_id']] = event.get('objective')
		elif kind == 'candidate_detail':
			key = (event.get('run_id'), event.get('step'), event.get('decision_attempt'), event.get('observation_fingerprint'))
			details[key] = {node['key']: node for node in event.get('nodes', []) if node.get('origin') != 'omitted'}
		elif kind == 'check' and event.get('outcome') == 'would_block':
			checks[event['step']].append({'line': line, 'name': event.get('name'), 'detail': event.get('detail')})
		elif kind == 'action_result':
			actions[(event['run_id'], event['record_step'])] = line, event
		elif kind == 'handback':
			handbacks[(event['run_id'], event['step'])] = line, event
		elif kind == 'system1_decision':
			decisions[event['step']].append(line)
			last_decision[(event['run_id'], event['step'])] = line

	# Old logs omit request IDs in Jev decisions. Pair in per-step order only when
	# both archives have the same number of calls for that step.
	call_ids = {
		line: call_id
		for step, lines in decisions.items()
		if len(lines) == len(by_step.get(step, []))
		for line, call_id in zip(lines, by_step[step], strict=True)
	}
	rows = []
	for line, event in jev:
		if event['event'] != 'system1_decision':
			continue
		step = event['step']
		subgoal: str = event['run_id']
		call_id = call_ids.get(line)
		call = calls.get(call_id, {}) if call_id is not None else {}
		reply = event.get('answers') or (call.get('response') or {}).get('answers') or {}
		request = call.get('request') or {}
		questions = request.get('questions') or {}
		section = ((request.get('state') or {}).get('page') or {}).get('section=@')
		op_answer = reply.get('operation') or {}
		operation = event.get('operation') or op_answer.get('choice')
		target_question = operation.lower() + '_target' if isinstance(operation, str) else ''
		target_answer = reply.get(target_question) or {}
		criteria = (questions.get(target_question) or {}).get('criteria') or {}
		probabilities = target_answer.get('probabilities') or {}
		snapshot = details.get((subgoal, step, event.get('decision_attempt'), event.get('observation_fingerprint')), {})
		by_question = {
			name: [
				_candidate(key, (questions.get(name) or {}).get('criteria') or {}, score, snapshot, section)
				for key, score in sorted(answer['probabilities'].items(), key=lambda item: -item[1])[:5]
			]
			for name, answer in reply.items()
			if name.endswith('_target') and isinstance(answer, dict) and isinstance(answer.get('probabilities'), dict)
		}
		target_key = event.get('target_key') or target_answer.get('choice')
		target = (
			_candidate(target_key, criteria, probabilities.get(target_key), snapshot, section) if target_key is not None else None
		)
		if target is not None and not target['name'] and event.get('target_label'):
			target['name'] = _candidate_name(event['target_label'])
		action_line, action = actions.get((subgoal, step), (None, {})) if event.get('outcome') == 'execute' else (None, {})
		native = execution.get(call_id) if call_id is not None else None
		status = action.get('status')
		if status is None and native and native.get('result'):
			status = 'executed_failed' if any(item.get('error') for item in native['result']) else 'executed_ok'
		handback_line, handback = (
			handbacks.get((subgoal, step), (None, {})) if last_decision.get((subgoal, step)) == line else (None, {})
		)
		action_observed_step = action.get('step')
		if not handback and action_observed_step is not None and (subgoal, action_observed_step) not in last_decision:
			handback_line, handback = handbacks.get((subgoal, action_observed_step), (None, {}))
		noul = event.get('target_offered')
		if noul is None:
			noul = (reply.get('target_offered') or {}).get('noul')
		rows.append(
			DecisionRow(
				attempt_dir=folder.as_posix(),
				task_id=task_id,
				step=step,
				subgoal_id=subgoal,
				objective=subgoals.get(subgoal)
				or ((call.get('request') or {}).get('state') or {}).get('current_subgoal', {}).get('objective'),
				decision_attempt=event.get('decision_attempt'),
				outcome=event.get('outcome'),
				operation=operation,
				operation_probabilities=op_answer.get('probabilities'),
				operation_probability=event.get('operation_probability'),
				operation_confidence=op_answer.get('confidence'),
				candidate_count=(event.get('candidate_counts') or {}).get(target_question, len(criteria) if call else None),
				candidate_counts=event.get('candidate_counts'),
				top_candidates=by_question.get(target_question, []),
				top_candidates_by_question=by_question,
				selected_target=target,
				target_confidence=target_answer.get('confidence'),
				would_block=checks.get(step, []),
				target_offered=noul,
				action_status=status,
				page_changed=action.get('page_changed'),
				verified=action.get('verified'),
				handback_reason=handback.get('reason'),
				vision=event.get('vision', call.get('vision')),
				latency_ms=event.get('latency_ms', call.get('latency_ms')),
				decision_trace_line=line,
				model_call_id=call_id,
				action_trace_line=action_line,
				handback_trace_line=handback_line,
			)
		)
	return rows


def write_ledger(attempts: list[Path], output: Path) -> int:
	source_filenames = {'jev_trace.jsonl', 'events.jsonl', 'trace.json'}
	if any(output.resolve().parent == attempt.resolve() and output.name in source_filenames for attempt in attempts):
		raise ValueError('Output must not overwrite an input artifact.')
	rows = [row for folder in attempts for row in decision_rows(folder)]
	output.parent.mkdir(parents=True, exist_ok=True)
	with output.open('w', encoding='utf-8-sig', newline='') as stream:
		writer = csv.DictWriter(stream, fieldnames=list(DecisionRow.model_fields))
		writer.writeheader()
		for row in rows:
			writer.writerow(
				{
					key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
					for key, value in row.model_dump().items()
				}
			)
	return len(rows)


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('attempts', nargs='+', type=Path, help='One or more directories containing archived decisions.')
	parser.add_argument('--output', type=Path, default=Path('decision-ledger.csv'))
	args = parser.parse_args()
	for path in args.attempts:
		if not path.is_dir():
			parser.error(f'Attempt directory does not exist: {path}')
	print(f'{write_ledger(args.attempts, args.output)} decision rows written to {args.output}')


if __name__ == '__main__':
	main()
