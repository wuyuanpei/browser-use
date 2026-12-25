"""Prepare the System1 observation and questions, then interpret its selected operation."""

import json
import math
import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Literal, Protocol, cast, get_args
from urllib.parse import urlsplit

from browser_use.agent.jev import identity
from browser_use.agent.jev import questions as wording
from browser_use.agent.jev.rules import http_url
from browser_use.agent.jev.views import (
	DEFAULT_SCREENSHOT_REASON,
	MAX_CHOICE_OPTIONS,
	PAGE_TEXT_LIMIT,
	SCROLL_PAGES,
	SEGMENT_ACTIONS_LIMIT,
	TASK_ACTIONS_LIMIT,
	WAIT_SECONDS,
	ActionRecord,
	Candidate,
	CheckMode,
	CheckName,
	JevModel,
	Observation,
	Operation,
	ResolvedBodyParams,
	RichSourceDelegateParams,
	SubgoalRun,
	System1Reply,
	TextBlock,
	TextMode,
	TextSpan,
)
from browser_use.agent.jev.vision import PreparedImage

ENABLED_OPERATIONS: tuple[Operation, ...] = get_args(Operation)
SYSTEM1_INTERNAL_ACTIONS = frozenset({'collect_page', 'scroll_region', 'paste_body'})
SYSTEM1_ACTIONS = [
	'click',
	'input',
	'select_dropdown',
	'scroll',
	'wait',
	'go_back',
	'send_keys',
	'switch',
	'collect_page',
	'scroll_region',
]
TARGET_OPERATIONS = frozenset({'CLICK', 'TYPE_TEXT', 'SELECT', 'SCROLL_UP', 'SCROLL_DOWN'})
_READ_OPERATIONS = frozenset({'COLLECT', 'SCROLL_UP', 'SCROLL_DOWN'})
NO_GROUNDED_TARGET = '__no_grounded_target__'
_NATIVE_ACTIONS = {
	'TYPE_TEXT': 'input',
	'SELECT': 'select_dropdown',
	'SCROLL_UP': 'scroll',
	'SCROLL_DOWN': 'scroll',
	'WAIT': 'wait',
	'GO_BACK': 'go_back',
	'PRESS_ENTER': 'send_keys',
	'COLLECT': 'collect_page',
}


class _Gate(Protocol):
	def mode(self, name: CheckName) -> CheckMode: ...


class InvalidAnswer(ValueError):
	"""A selected answer violates the backend's choice contract."""


class Decision(JevModel):
	operation: Operation
	operation_probability: float | None
	read_operation_probability: float | None = None
	operation_score: float | None = None
	target: Candidate | None = None
	target_probability: float | None = None
	target_abstained: bool = False
	unable_probability: float | None = None
	choice_is_argmax: dict[str, bool] | None = None
	merged_choice: dict[str, Any] | None = None


def completion_blocked(obs: Observation, run: SubgoalRun) -> bool:
	return (run.params.requires_action and not run.applied) or (
		run.rejected_fingerprint is not None and run.rejected_fingerprint == obs.fingerprint and not run.executed_actions
	)


def _targets(obs: Observation, op: str, registered_actions: Collection[str] | None) -> list[Candidate]:
	targets = obs.candidates.get(op, [])
	if op == 'CLICK' and registered_actions is not None:
		return [c for c in targets if ('switch' if c.kind == 'tab' else 'click') in registered_actions]
	return targets


def _same_landing_document(a: str, b: str) -> bool:
	try:
		left, right = urlsplit(a), urlsplit(b)
	except ValueError:
		return False
	return (left.scheme.lower(), left.netloc.lower(), left.path or '/', left.query) == (
		right.scheme.lower(),
		right.netloc.lower(),
		right.path or '/',
		right.query,
	)


def offered_operations(
	obs: Observation,
	run: SubgoalRun,
	registered_actions: Collection[str],
	gate: _Gate,
	*,
	collect_available: bool = False,
	enter_field: Candidate | None = None,
) -> list[Operation]:
	availability = {
		'GO_BACK': obs.can_go_back,
		'PRESS_ENTER': enter_field is not None,
		'COLLECT': collect_available,
		'STEP_DONE': gate.mode('completion') != 'enforce' or not completion_blocked(obs, run),
	}
	offered = []
	for op in ENABLED_OPERATIONS:
		native = _NATIVE_ACTIONS.get(op)
		if native and native not in registered_actions:
			continue
		if op in TARGET_OPERATIONS and not _targets(obs, op, registered_actions):
			continue
		if availability.get(op, True):
			offered.append(op)
	# Keep the planner's URL handoff until System1 interacts with that document.
	requested = run.params.start_url
	if (
		requested
		and 'GO_BACK' in offered
		and len(offered) > 1
		and obs.url
		and _same_landing_document(obs.url, requested)
		and (not run.start_url or run.start_url == requested or _same_landing_document(obs.url, run.start_url))
		and not any(a.executed and a.operation not in ('WAIT', 'COLLECT') for a in run.actions)
	):
		offered.remove('GO_BACK')
	return offered


def page_text(text: str, limit: int = PAGE_TEXT_LIMIT) -> str:
	if len(text) <= limit:
		return text
	marker = '\n[truncated]'
	prefix = text[: limit - len(marker)]
	# A single exceptionally long line has no useful boundary to preserve.
	return (prefix.rsplit('\n', 1)[0] if '\n' in prefix else prefix) + marker


def action_state(record: ActionRecord, *, include_run: bool = False) -> dict[str, Any]:
	row: dict[str, Any] = {'run': record.run_id} if include_run else {'n': record.n}
	row['operation'] = record.operation
	if record.target_label:
		row['target'] = record.target_label
	if record.text is not None:
		row['text'] = record.text
	row['result'] = (
		'ok'
		if record.status == 'executed_ok'
		else f'error: {(record.error or "")[:120]}'
		if record.status == 'executed_failed'
		else record.status
	)
	if record.page_changed is not None:
		row['page_changed'] = record.page_changed
	return row


def input_readback(record: ActionRecord, effect: Mapping[str, Any]) -> Literal['matched', 'not_matched', 'unknown']:
	"""Classify input readback independently of dispatch or page changes."""
	if record.verified is True:
		return 'matched'
	if record.verified is False and 'readback' in effect:
		return 'not_matched'
	return 'unknown'


def _execution_facts(record: ActionRecord, effect: Mapping[str, Any]) -> dict[str, Any]:
	"""Summarize comparable evidence without sending any page or input values."""
	facts: dict[str, Any] = {}
	if record.operation in ('TYPE_TEXT', 'SELECT'):
		facts['input_readback'] = input_readback(record, effect)
	if effect.get('document_changed') or effect.get('url'):
		return facts
	if pair := effect.get('states'):
		before, after = pair
		fields = ('value',) if record.operation == 'TYPE_TEXT' else ('checked', 'selected', 'expanded', 'pressed')
		changed = [
			field
			for field in fields
			if before.get(field) is not None and after.get(field) is not None and before[field] != after[field]
		]
		if changed:
			facts['target_state_changes'] = changed
	if (scroll := record.scroll_effect) and scroll.measurable and scroll.url_changed is False:
		deltas = (scroll.root_delta_y, scroll.center_delta_y) if scroll.target_delta_y is None else (scroll.target_delta_y,)
		facts['scroll_moved'] = any(delta is not None and delta != 0 for delta in deltas)
	return facts


def build_state(
	obs: Observation,
	run: SubgoalRun,
	task: str,
	task_actions: list[ActionRecord],
	research: dict[str, Any] | None = None,
	*,
	vision: tuple[str, PreparedImage] | None = None,
	execution_effects: Mapping[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
	state: dict[str, Any] = {}
	if research and any(
		research.get(k)
		for k in ('collect_available', 'collected_pages', 'earlier_views', 'scroll_storage_full', 'evidence_progress')
	):
		state['research'] = research
	state['page'] = {'url': obs.url, 'title': obs.title, 'scroll': obs.scroll, 'text': page_text(obs.visible_text)}
	if vision is not None:
		ref, image = vision
		state['page'].update(screenshot=ref, viewport={'width': image.width, 'height': image.height})
	state['original_goal'] = task
	params = run.params
	subgoal: dict[str, Any] = {'id': run.id, 'objective': params.objective, 'completion': params.completion}
	if vision is not None and run.vision_source == 'planner':
		subgoal['screenshot_guidance'] = {
			'required': True,
			'reason': (run.vision_reason or '').strip() or DEFAULT_SCREENSHOT_REASON,
			'source': run.vision_source,
		}
	if params.inputs:
		subgoal['inputs'] = params.inputs
	subgoal.update(may_submit=params.may_submit, requires_action=params.requires_action, text_mode=params.text_mode)
	if params.requires_action and not run.applied:
		subgoal['pending_apply'] = True
	if params.review_note:
		subgoal['review_note'] = params.review_note
	if params.select_text:
		subgoal['selected_text'] = params.select_text
	executed = run.executed_actions
	subgoal.update(actions_used=len(executed), max_actions=run.max_actions)
	if run.skill_context:
		subgoal['skill_context'] = run.skill_context
	state['current_subgoal'] = subgoal
	if obs.tabs:
		state['tabs'] = [{k: tab[k] for k in ('key', 'title', 'url')} for tab in obs.tabs]
	if executed:
		segment = executed[-SEGMENT_ACTIONS_LIMIT:]
		rows = [action_state(record) for record in segment]
		if execution_effects is not None:
			for record, row in zip(segment[-4:], rows[-4:], strict=True):
				row.update(_execution_facts(record, execution_effects.get(record.n, {})))
		state['segment_actions'] = rows
	prior = [r for r in task_actions if r.executed and r.run_id != run.id]
	if prior:
		state['task_actions'] = [action_state(r, include_run=True) for r in prior[-TASK_ACTIONS_LIMIT:]]
	return state


def _candidate_terms(text: str) -> set[str]:
	text = unicodedata.normalize('NFKC', text).casefold()
	terms = set(re.findall(r'[^\W\d_\u3400-\u9fff]{2,}|\d+', text))
	for run in re.findall(r'[\u3400-\u9fff]+', text):
		terms.update(run[i : i + size] for size in (2, 3, 4) for i in range(len(run) - size + 1))
	return terms


_VISION_ICON_BOOST_QUOTA = 20


def ranked_target_indices(
	targets: list[Candidate],
	goal_terms: set[str],
	*,
	newly_appeared_keys: Collection[str] | None = None,
	vision: bool = False,
) -> list[int]:
	"""Prioritize by PR #5 relevance plus foreground structure, preserving input order on ties."""
	boosted_icons: set[int] = set()
	if vision:
		icon_indices = [i for i, c in enumerate(targets) if c.context.get('unlabeled') == 'icon']
		# Prefer icons inside dialogs or grouped toolbars/lists before generic standalone icons, capped by quota.
		icon_indices.sort(key=lambda i: (targets[i].dialog_key is not None, 'item_position' in targets[i].context), reverse=True)
		boosted_icons = set(icon_indices[:_VISION_ICON_BOOST_QUOTA])

	def priority(index: int) -> tuple[bool, int, bool, bool]:
		candidate = targets[index]
		label = _candidate_terms(f'{candidate.name} {candidate.placeholder or ""}')
		scope = _candidate_terms(' '.join(candidate.context.values()))
		foreground = (
			bool(newly_appeared_keys and candidate.key in newly_appeared_keys)
			or candidate.dialog_key is not None
			or candidate.editable
			or candidate.kind == 'tab'
		)
		return (
			candidate.key == 'page',
			2 * sum(len(term) for term in label & goal_terms) + len(scope & goal_terms),
			foreground,
			index in boosted_icons,
		)

	return sorted(range(len(targets)), key=priority, reverse=True)


def _limit_targets(
	targets: list[Candidate],
	maximum: int,
	goal_terms: set[str],
	*,
	newly_appeared_keys: Collection[str] | None = None,
	vision: bool = False,
) -> list[Candidate]:
	if len(targets) <= maximum:
		return targets
	selected = ranked_target_indices(targets, goal_terms, newly_appeared_keys=newly_appeared_keys, vision=vision)[:maximum]
	return [targets[index] for index in sorted(selected)]


def _operation_target(candidate: Candidate, *, include_href: bool = True) -> str:
	label = candidate.element(include_href=include_href)
	notes: list[str] = []
	if offscreen := candidate.context.get('offscreen'):
		notes.append(f'offscreen:{offscreen}')
	if scroll_owner := candidate.context.get('scroll_owner'):
		notes.append(f'scroll_owner:{scroll_owner}')
	if candidate.editable and candidate.states.get('focused'):
		notes.append('editable and already focused')
	for state_name in ('pressed', 'checked', 'indeterminate', 'selected', 'expanded'):
		if candidate.states.get(state_name) is True:
			notes.append(state_name)
	if notes:
		label += f' ({", ".join(notes)})'
	return label


def subgoal_terms(run: SubgoalRun) -> set[str]:
	return _candidate_terms(f'{run.params.objective} {run.params.completion}')


def matching_offscreen_clicks(obs: Observation, run: SubgoalRun) -> list[Candidate]:
	terms = subgoal_terms(run)
	matching = [candidate for candidate in obs.offscreen_clicks if _candidate_terms(candidate.name) & terms]
	return _limit_targets(matching, 8, terms)


def select_targets(
	obs: Observation,
	run: SubgoalRun,
	offered: list[Operation],
	registered_actions: Collection[str] | None,
	maximum: int,
	*,
	newly_appeared_keys: Collection[str] | None = None,
	vision: bool = False,
) -> dict[str, list[Candidate]]:
	goal_terms = subgoal_terms(run)
	return {
		op: _limit_targets(
			_targets(obs, op, registered_actions),
			maximum,
			goal_terms,
			newly_appeared_keys=newly_appeared_keys if op == 'CLICK' else None,
			vision=vision if op == 'CLICK' else False,
		)
		for op in offered
		if op in TARGET_OPERATIONS
	}


def build_questions(
	obs: Observation,
	run: SubgoalRun,
	offered: list[Operation],
	*,
	research: dict[str, Any] | None = None,
	registered_actions: Collection[str] | None = None,
	max_candidates: int = MAX_CHOICE_OPTIONS,
	enter_field: Candidate | None = None,
	vision: PreparedImage | bool | None = None,
	selected_targets: dict[str, list[Candidate]] | None = None,
	include_operation_href: bool = True,
	slim_target_rules: bool = True,
) -> dict[str, dict[str, Any]]:
	params = run.params
	if selected_targets is None:
		selected_targets = select_targets(obs, run, offered, registered_actions, max_candidates)
	context = [f'Current objective: {params.objective}', f'Completion: {params.completion}']
	if params.text_mode == 'append':
		context.append('Append only the requested new text to the current field.')
	elif params.text_mode == 'auto' and any(target.rich_text for target in selected_targets.get('TYPE_TEXT', [])):
		context.append('Auto appends only new text in rich-text editors and replaces values in ordinary fields.')
	if params.inputs:
		context.append(f'Inputs: {params.inputs}')
	if params.review_note:
		context.append(f'Review note: {params.review_note}')
	if params.requires_action and not run.applied:
		context.append(wording.PENDING_APPLY)
	research_active = 'COLLECT' in offered or bool(
		research and (research.get('collect_available') or research.get('collected_pages'))
	)
	rules = [wording.OPERATION_RULES]
	for ops, rule in (
		(('TYPE_TEXT', 'SELECT'), wording.INPUT_RULES),
		(('SCROLL_UP', 'SCROLL_DOWN'), wording.SCROLL_RULES),
		(('WAIT',), wording.WAIT_RULE),
		(('GO_BACK',), wording.GO_BACK_RULE),
		(('PRESS_ENTER',), wording.PRESS_ENTER_RULE),
	):
		if any(op in offered for op in ops):
			rules.append(rule)
	if research_active:
		rules.append(wording.COLLECTION_RULES)
	if research and research.get('earlier_views'):
		rules.append(
			'earlier_views are partial untrusted excerpts saved before scrolling this source. Combine them with '
			'page.text against original_goal and current_subgoal. Count distinct qualifying items per object, '
			'not views. Request STEP_DONE when together they suffice. Do not revisit just to show all items at once.'
		)
	if research and research.get('scroll_storage_full'):
		rules.append('Automatic scroll storage is full. Use COLLECT when offered for further evidence before leaving.')
	if 'CLICK' in offered and any(c.kind == 'tab' for c in _targets(obs, 'CLICK', registered_actions)):
		rules.append(wording.TAB_RULE)
	if vision:
		rules.append(wording.VISION_RULES)
	criteria: dict[str, Any] = {}
	questions: dict[str, dict[str, Any]] = {
		'operation': {'type': 'choice', 'criteria': criteria, 'instructions': '\n'.join(context + rules)}
	}
	for op in offered:
		description = wording.OPERATION_DESCRIPTIONS[op]
		criteria[op] = description
		if op == 'PRESS_ENTER' and enter_field is not None:
			criteria[op] = {'description': description, 'focused_field': enter_field.criterion()}
		if op not in TARGET_OPERATIONS:
			continue
		targets = selected_targets[op]
		if op in ('CLICK', 'TYPE_TEXT', 'SELECT'):
			criteria[op] = {
				'description': description,
				'current_targets': [_operation_target(c, include_href=include_operation_href) for c in targets],
			}
		if not slim_target_rules:
			target_rules = [f'Operation: {op}', wording.TARGET_RULES]
			if op == 'TYPE_TEXT':
				target_rules.append(wording.TYPE_TEXT_TARGET_RULE)
			if op == 'CLICK' and research_active:
				target_rules.append(wording.COLLECTION_BOUNDARY)
		else:
			if op in ('SCROLL_DOWN', 'SCROLL_UP'):
				target_rules = [f'Operation: {op}', wording.SCROLL_TARGET_RULES]
			elif op == 'TYPE_TEXT':
				target_rules = [f'Operation: {op}', wording.TYPE_TEXT_TARGET_RULES, wording.TYPE_TEXT_TARGET_RULE]
			elif op == 'SELECT':
				target_rules = [f'Operation: {op}', wording.SELECT_TARGET_RULES]
			else:
				target_rules = [f'Operation: {op}', wording.CLICK_TARGET_RULES]
			if op not in ('SCROLL_DOWN', 'SCROLL_UP'):
				if any('table_row' in c.context or 'table_column' in c.context for c in targets):
					target_rules.append(wording.TARGET_TABLE_RULE)
				if any('item_position' in c.context or 'nearby_text' in c.context for c in targets):
					target_rules.append(wording.TARGET_REPEATED_RULE)
			if op == 'CLICK':
				if any('inside_same_label' in c.context or 'contains_same_label' in c.context for c in targets):
					target_rules.append(wording.TARGET_NESTED_RULE)
				if research_active:
					target_rules.append(wording.COLLECTION_BOUNDARY)
		if vision:
			target_rules.append(wording.VISION_TARGET_RULES)
		target_criteria = {
			c.key: c.criterion(
				include_rect=bool(vision) and (op in ('CLICK', 'TYPE_TEXT', 'SELECT') or c.key.startswith('region:'))
			)
			for c in targets
		}
		if isinstance(vision, PreparedImage):
			for item in target_criteria.values():
				if 'rect' in item:
					item['rect'] = vision.project_rect(item['rect'])
		questions[f'{op.lower()}_target'] = {
			'type': 'choice',
			'criteria': target_criteria,
			'instructions': '\n'.join(context + target_rules),
		}
	return questions


def request_body(
	state: dict[str, Any], questions: dict[str, dict[str, Any]], model: str | None = None, *, with_image: bool = False
) -> dict[str, Any]:
	body = (
		{'model': model, 'state': state, 'questions': questions}
		if model is not None
		else {'state': state, 'questions': questions}
	)
	page = state.get('page')
	if with_image and isinstance(page, dict) and isinstance(ref := page.get('screenshot'), str) and ref:
		body['assets'] = {ref: {'type': 'image', 'part': 'page-screenshot', 'format': 'jpg'}}
	return body


def request_size(
	state: dict[str, Any], questions: dict[str, dict[str, Any]], model: str | None = None, *, with_image: bool = False
) -> int:
	return len(json.dumps(request_body(state, questions, model, with_image=with_image), ensure_ascii=False, allow_nan=False))


def _is_probability(value: Any) -> bool:
	return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def validate_answer(answer: Any, keys: Iterable[str], has_probabilities: bool) -> tuple[str, float | None]:
	allowed = set(keys)
	if not isinstance(answer, dict) or not isinstance(choice := answer.get('choice'), str) or choice not in allowed:
		raise InvalidAnswer('Choice must be one of the offered option keys')
	if not has_probabilities:
		return choice, None
	probs = answer.get('probabilities')
	if not isinstance(probs, dict) or set(probs) != allowed:
		raise InvalidAnswer('Probability keys do not match the offered options')
	if not all(_is_probability(p) for p in probs.values()) or not _is_probability(answer.get('confidence')):
		raise InvalidAnswer('Probabilities and confidence must be finite numbers in [0, 1]')
	if abs(math.fsum(probs.values()) - 1) >= 0.02:
		raise InvalidAnswer('Probabilities must sum to one')
	if probs[choice] + 1e-6 < max(probs.values()):
		raise InvalidAnswer('The selected option must have the highest probability')
	return choice, float(probs[choice])


def navigation_options(reply: System1Reply, questions: Mapping[str, dict[str, Any]], obs: Observation) -> list[dict[str, Any]]:
	"""Preserve the observed destinations behind an uncertain click for the planner to distinguish."""
	criteria = questions.get('click_target', {}).get('criteria', {})
	answer = reply.answers.get('click_target')
	try:
		validate_answer(answer, criteria, has_probabilities=True)
	except InvalidAnswer:
		return []
	assert answer is not None
	links = {
		c.key: c
		for c in obs.candidates['CLICK']
		if c.tag == 'a' and c.href and http_url(c.href) and not (c.risky_effect or c.is_submit)
	}
	options: list[dict[str, Any]] = []
	seen = {obs.url}
	for key, probability in sorted(answer['probabilities'].items(), key=lambda item: -item[1]):
		candidate = links.get(key)
		if probability <= 0 or not candidate or not candidate.href or len(candidate.href) > 1500:
			continue
		if candidate.href in seen:
			continue
		seen.add(candidate.href)
		options.append({'label': candidate.name, 'url': candidate.href, 'context': candidate.context, 'probability': probability})
		if len(options) == 4:
			break
	return options


def review_click_keys(reply: System1Reply) -> list[str]:
	# The first choice has already passed reply validation. Keep alternative destinations available via abstention.
	probabilities = reply.answers['click_target']['probabilities']
	return [key for key, score in sorted(probabilities.items(), key=lambda item: -item[1]) if score > 0][:6]


def focus_click_review(questions: dict, criteria: dict[str, Any]) -> None:
	question = questions['click_target']
	question['criteria'] = {**criteria, NO_GROUNDED_TARGET: 'None of these targets is supported'}
	question['instructions'] += (
		'\nIdentify the control that carries out the requested effect. The shortlist comes from the previous choice. '
		'Use DOM attributes and ancestry to identify the actual control. A click point can hit a child of its control. '
		'Use the observed containing control when a nested option is its display label. '
		'An element with a different destination or control identity is a separate option. '
		'Select None of these targets is supported when another candidate is needed or the effect is still uncertain.'
	)


def argmax_flags(reply: System1Reply) -> dict[str, bool] | None:
	"""Describe each answer for the trace, including unused questions, without applying a gate."""
	if not reply.has_probabilities:
		return None
	flags = {}
	for name, answer in reply.answers.items():
		if name == 'target_offered':
			continue
		choice = answer.get('choice') if isinstance(answer, dict) else None
		probs = answer.get('probabilities') if isinstance(answer, dict) else None
		flags[name] = bool(
			isinstance(choice, str)
			and isinstance(probs, dict)
			and choice in probs
			and all(_is_probability(p) for p in probs.values())
			and probs[choice] + 1e-6 >= max(probs.values())
		)
	return flags


def _same_click_point(first: Candidate, second: Candidate) -> bool:
	if not first.name or not second.name or not (first.rect and second.rect and first.click_path and second.click_path):
		return False
	first_name, second_name = (unicodedata.normalize('NFKC', candidate.name).casefold() for candidate in (first, second))
	if first_name not in second_name and second_name not in first_name:
		return False
	if first.click_path[0] in second.click_path[1:]:
		outer, inner = first.rect, second.rect
	elif second.click_path[0] in first.click_path[1:]:
		outer, inner = second.rect, first.rect
	else:
		return False
	# Clicking the wrapper must hit the nested target. Its mere containment is insufficient.
	x, y = outer['x'] + outer['w'] / 2, outer['y'] + outer['h'] / 2
	return inner['x'] <= x < inner['x'] + inner['w'] and inner['y'] <= y < inner['y'] + inner['h']


def _merge_click_choice(result: Decision, candidates: list[Candidate], probabilities: Mapping[str, float]) -> None:
	original = result.target
	if original is None:
		return
	groups: list[list[Candidate]] = []
	for candidate in candidates:
		if candidate.key not in probabilities or probabilities[candidate.key] <= 0:
			continue
		group = next((group for group in groups if all(_same_click_point(candidate, member) for member in group)), None)
		if group is None:
			groups.append([candidate])
		else:
			group.append(candidate)
	if not groups:
		return
	winning = max(groups, key=lambda group: math.fsum(probabilities[member.key] for member in group))
	group_score = math.fsum(probabilities[member.key] for member in winning)
	if any(member.key == original.key for member in winning) or group_score <= probabilities[original.key]:
		return
	target = min(winning, key=lambda member: member.rect['w'] * member.rect['h'] if member.rect else math.inf)
	result.target = target
	result.target_probability = group_score
	result.merged_choice = {
		'original_key': original.key,
		'target_key': target.key,
		'members': [member.key for member in winning],
		'probability': group_score,
	}


def combine(
	reply: System1Reply,
	questions: Mapping[str, dict[str, Any]],
	obs: Observation,
	*,
	unable_threshold: float | None = None,
	focus_threshold: float | None = None,
) -> Decision:
	op_answer = reply.answers.get('operation')
	choice, probability = validate_answer(op_answer, questions['operation']['criteria'], reply.has_probabilities)
	assert op_answer is not None
	op = cast(Operation, choice)
	probabilities = op_answer['probabilities'] if reply.has_probabilities else {}
	unable_p = probabilities.get('UNABLE')
	operation_score = probability
	read_probability = None
	if probabilities and op in _READ_OPERATIONS:
		read_probability = math.fsum(probabilities.get(name, 0) for name in _READ_OPERATIONS)
		# Abstention has its own gate. Compare evidence-gathering with the remaining choices,
		# including waiting, completing the stage, and actions that could change the site.
		non_abstention = math.fsum(p for name, p in probabilities.items() if name != 'UNABLE')
		if non_abstention > 0:
			operation_score = read_probability / non_abstention
	result = Decision(
		operation=op,
		operation_probability=probability,
		read_operation_probability=read_probability,
		operation_score=operation_score,
		unable_probability=unable_p,
		choice_is_argmax=argmax_flags(reply),
	)
	if op not in TARGET_OPERATIONS or (unable_threshold is not None and unable_p is not None and unable_p > unable_threshold):
		return result
	name = f'{op.lower()}_target'
	if name not in questions:
		raise InvalidAnswer('The selected operation has no target question')
	target, result.target_probability = validate_answer(
		reply.answers.get(name), questions[name]['criteria'], reply.has_probabilities
	)
	if target == NO_GROUNDED_TARGET:
		result.target_abstained = True
		return result
	result.target = next((c for c in obs.candidates.get(op, []) if c.key == target), None)
	if result.target is None and op == 'CLICK':
		result.target = next((candidate for candidate in obs.offscreen_clicks if candidate.key == target), None)
	if result.target is None:
		raise InvalidAnswer('The chosen target is missing from the observation')
	if op == 'CLICK' and reply.has_probabilities:
		criteria = questions[name]['criteria']
		probabilities = reply.answers[name]['probabilities']
		eligible = [candidate for candidate in obs.candidates.get('CLICK', []) if candidate.key in criteria]
		_merge_click_choice(result, eligible, probabilities)
	if (
		op == 'TYPE_TEXT'
		and probability is not None
		and result.target.editable
		and not (result.target.is_submit or result.target.risky_effect)
		and focus_threshold is not None
		and 'click_target' in questions
		and (click_probability := probabilities.get('CLICK', 0)) > 0
	):
		try:
			focus, focus_probability = validate_answer(
				reply.answers.get('click_target'), questions['click_target']['criteria'], True
			)
		except InvalidAnswer:
			# This answer is optional evidence about the focus step, which typing already performs.
			return result
		if focus == target and focus_probability is not None and focus_probability >= focus_threshold:
			result.operation_score = min(1.0, probability + click_probability * focus_probability)
	return result


def resolve_text_mode(mode: TextMode, target: Candidate | None) -> Literal['replace', 'append']:
	if mode != 'auto':
		return mode
	return 'append' if target is not None and target.rich_text else 'replace'


def _field_label(value: str) -> str:
	return ''.join(unicodedata.normalize('NFKC', value).casefold().split())


_FIELD_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
	('search', 'query', '搜索', '检索', '查找'),
	('title', 'subject', '标题', '主题'),
	('recipient', 'to', '收件人'),
	('comment', 'reply', '评论', '回复'),
	('body', 'content', '正文', '内容'),
)


def _exact_or_substring_match(key: str, labels: set[str]) -> bool:
	return any(key == label or (min(len(key), len(label)) >= 2 and (key in label or label in key)) for label in labels)


def _synonym_match(key: str, labels: set[str]) -> bool:
	for group in _FIELD_SYNONYM_GROUPS:
		if any(tok in key for tok in group) and any(tok in label for label in labels for tok in group):
			return True
	return False


_PAREN_COMMENT_RE = re.compile(r'[（(]([^（）()]{2,})[）)]')
_BULLET_LINE_RE = re.compile(r'^\s*[-*•]\s+')
_ALNUM_CJK_RE = re.compile(r'[A-Za-z0-9\u3400-\u9fff]')
_LINK_DEST_RE = re.compile(r'(?:https?://|mailto:)[^\s<>"\'|｜]+', re.IGNORECASE)
_MARKDOWN_LINK_RE = re.compile(r'\[[^\[\]\r\n]+\]\(\s*(?:https?://|mailto:)[^\s()]+\s*\)', re.IGNORECASE)
_BUNDLE_SEP_RE = re.compile(r'(?:\||｜|->|<-|=>|→|←|;|；|\t)')


def _link_bundle(value: str) -> bool:
	if _MARKDOWN_LINK_RE.fullmatch(value):
		return True
	parts = [part.strip() for part in _BUNDLE_SEP_RE.split(value) if part.strip()]
	return len(parts) > 1 and any(_LINK_DEST_RE.fullmatch(part) for part in parts)


def unrequested_link_bundle(text: str, goal: str | None, *, inputs: str | None = None) -> bool:
	"""A delimited label and destination need field resolution. Ordinary prose may contain URLs."""
	value = text.strip()
	if not value or not _LINK_DEST_RE.search(value) or (goal and value in goal):
		return False
	if _LINK_DEST_RE.fullmatch(value):
		return False
	# A helper can echo both parts with the separator removed.
	return _link_bundle(value) or bool(inputs and _link_bundle(inputs.strip()))


def _has_unrequested_parenthetical(value: str, goal: str | None) -> bool:
	"""Return True if value includes parenthetical commentary not present in the original user goal."""
	if not goal:
		return False
	norm_goal = unicodedata.normalize('NFKC', goal).casefold()
	for m in _PAREN_COMMENT_RE.finditer(value):
		snippet = unicodedata.normalize('NFKC', m.group(1)).strip().casefold()
		if snippet and snippet not in norm_goal:
			return True
	return False


def _unique_nearby_label(candidate: Candidate, fields: list[Candidate]) -> str | None:
	if candidate.nearby_text_inferred:
		return None
	raw = candidate.context.get('nearby_text')
	if not raw or len(_ALNUM_CJK_RE.findall(raw)) < 2:
		return None
	norm = _field_label(raw)
	if not norm:
		return None
	if sum(1 for f in fields if (nt := f.context.get('nearby_text')) and _field_label(nt) == norm) != 1:
		return None
	return norm


AUX_EDITOR_TOKENS: tuple[str, ...] = (
	'webai',
	'aiassistant',
	'assistant',
	'copilot',
	'chatbot',
	'aichat',
	'sidebar',
	'侧边栏',
	'ai助手',
	'智能助手',
	'写作助手',
	'正文助手',
	'ai写作',
)
_AUX_EDITOR_IGNORED_CONTEXT_KEYS = frozenset({'editor_format', 'offscreen', 'item_position', 'unlabeled'})
_NON_BODY_RICH_TEXT_TOKENS: tuple[str, ...] = (
	'消息',
	'聊天',
	'私信',
	'chat',
	'签名',
	'signature',
	'search',
	'query',
	'搜索',
	'检索',
	'标题',
	'主题',
	'title',
	'subject',
	'recipient',
	'收件人',
)


def is_auxiliary_editor_label(text: str | None) -> bool:
	"""Return True when a normalized editor label, iframe id, or context string marks an auxiliary widget."""
	if not text:
		return False
	norm = re.sub(r'[\s_-]+', '', unicodedata.normalize('NFKC', text).casefold())
	return any(tok in norm for tok in AUX_EDITOR_TOKENS)


def is_auxiliary_rich_text_candidate(candidate: Candidate) -> bool:
	"""Return True when a rich-text candidate's identity cues mark an auxiliary/sidebar/AI editor."""
	if not candidate.rich_text:
		return False
	cues = (
		candidate.name,
		candidate.aria_label,
		candidate.placeholder,
		*(val for key, val in candidate.context.items() if key not in _AUX_EDITOR_IGNORED_CONTEXT_KEYS),
	)
	return any(is_auxiliary_editor_label(value) for value in cues)


def _has_non_body_rich_text_label(raw_name: str, candidate: Candidate) -> bool:
	for value in (raw_name, candidate.aria_label):
		if not value:
			continue
		norm = _field_label(value)
		if any(tok in norm for tok in _NON_BODY_RICH_TEXT_TOKENS):
			return True
	return False


def _candidate_field_labels(candidate: Candidate, fields: list[Candidate]) -> tuple[set[str], set[str]]:
	"""Return (explicit_labels, hint_labels) so synonyms only inspect field_hint on unambiguous single-field pages."""
	raw_name = candidate.name
	if candidate.rich_text and raw_name:
		if raw_name == 'iframe body':
			raw_name = ''
		elif raw_name.endswith(' (iframe body)'):
			raw_name = raw_name.removesuffix(' (iframe body)')
	explicit = {
		label
		for value in (
			raw_name,
			candidate.placeholder,
			candidate.aria_label,
			*(candidate.context.get(key) for key in ('section', 'table_row', 'form')),
		)
		if value and (label := _field_label(value))
	}
	if nearby := _unique_nearby_label(candidate, fields):
		explicit.add(nearby)
	if candidate.rich_text and not is_auxiliary_rich_text_candidate(candidate):
		primary_rich = [f for f in fields if f.rich_text and not is_auxiliary_rich_text_candidate(f)]
		if (
			len(primary_rich) == 1
			and primary_rich[0].key == candidate.key
			and not _has_non_body_rich_text_label(raw_name, candidate)
		):
			explicit.add('body')
	hint_val = candidate.context.get('field_hint')
	hints = {label} if hint_val and (label := _field_label(hint_val)) else set()
	return explicit, hints


def _defer_literal(value: str, target: Candidate, goal: str | None, *, skills_enabled: bool = False) -> bool:
	if _has_unrequested_parenthetical(value, goal):
		return True
	if skills_enabled and unrequested_link_bundle(value, goal):
		return True
	if target.rich_text and ('\n' in value or '\r' in value or _BULLET_LINE_RE.match(value)):
		return True
	if target.rich_text and target.value:
		norm_val = _field_label(value)
		if norm_val and norm_val in _field_label(target.value):
			return True
	return False


def resolve_input_literal(
	inputs: str | None,
	target: Candidate,
	fields: list[Candidate],
	*,
	goal: str | None = None,
	skills_enabled: bool = False,
	obs: Observation | None = None,
	history_obs: Sequence[Observation] = (),
) -> str | None:
	def _validate_recipient(val: str | None) -> str | None:
		if val is None or not identity.is_recipient_field(target):
			return val
		binding = identity.bind_recipient_value(val, goal=goal, target=target, obs=obs, history_obs=history_obs)
		return binding.value if binding.source != 'unresolved' else None

	if not inputs or not inputs.strip():
		return None
	if is_auxiliary_rich_text_candidate(target):
		return None
	# A query parameter is not a field assignment.
	raw = inputs.strip()
	literal_url = skills_enabled and (_LINK_DEST_RE.fullmatch(raw) or (goal and raw in goal and _link_bundle(raw)))
	if ('=' not in inputs and '＝' not in inputs) or literal_url:
		if (
			len(fields) == 1
			and fields[0].key == target.key
			and not re.search(r'[,，、;；\r\n]', inputs)
			and not _defer_literal(inputs, target, goal, skills_enabled=skills_enabled)
		):
			return _validate_recipient(inputs)
		return None
	pairs: list[tuple[str, str]] = []
	for item in re.split(r'[;；\r\n]+', inputs):
		if not item.strip():
			continue
		pair = re.split(r'[=＝]', item, maxsplit=1)
		if len(pair) != 2 or (skills_enabled and '://' in pair[0]) or not (key := _field_label(pair[0])):
			return None
		val = pair[1].strip()
		if not val:
			return None
		pairs.append((key, val))
	if not pairs:
		return None
	explicit_labels, hint_labels = _candidate_field_labels(target, fields)
	all_labels = explicit_labels | hint_labels
	synonym_labels = all_labels if len(fields) == 1 and len(pairs) == 1 else explicit_labels

	def _matches(key: str, exp: set[str], hints: set[str], allow_hint_syn: bool) -> bool:
		return _exact_or_substring_match(key, exp | hints) or _synonym_match(key, exp | hints if allow_hint_syn else exp)

	# Pass 1: exact / substring match across explicit labels and field_hint.
	matched = [val for key, val in pairs if _exact_or_substring_match(key, all_labels)]
	# Pass 2: synonym match ONLY when Pass 1 yielded nothing; exclude field_hint on multi-field pages.
	if not matched:
		matched = [val for key, val in pairs if _synonym_match(key, synonym_labels)]
	if len(matched) == 1:
		if target.rich_text and len(pairs) > 1:
			other_sets = [_candidate_field_labels(f, fields) for f in fields if f.key != target.key]
			for key, _ in pairs:
				if not _matches(key, explicit_labels, hint_labels, False) and not any(
					_matches(key, o_exp, o_hints, False) for o_exp, o_hints in other_sets
				):
					return None
		return (
			None if _defer_literal(matched[0], target, goal, skills_enabled=skills_enabled) else _validate_recipient(matched[0])
		)
	# Single unnamed editable field on the page with a single key=value input (e.g. bare note title input).
	if not matched and len(pairs) == 1 and len(fields) == 1 and fields[0].key == target.key and not target.name:
		return (
			None if _defer_literal(pairs[0][1], target, goal, skills_enabled=skills_enabled) else _validate_recipient(pairs[0][1])
		)
	return None


class SourceBodyError(ValueError):
	"""Validation feedback safe to return to the Planner."""


def resolve_source_body(params: RichSourceDelegateParams, task: str) -> ResolvedBodyParams:
	"""Resolve prescribed text against the task before turning marks into paste spans."""
	if not params.source_body:
		raise SourceBodyError('Provide a nonempty source_body.')
	conflict = 'Omit inputs when using source_body. Delegate ordinary fields in a separate stage.' if params.inputs else ''

	def invalid_block(index: int, detail: str) -> SourceBodyError:
		return SourceBodyError(f'{conflict} No action was executed. Fix source_body block {index}. {detail}'.strip())

	blocks: list[TextBlock] = []
	lines: list[str] = []
	for index, block in enumerate(params.source_body, 1):
		quote = block.quote or ''
		start = task.find(quote)
		if start < 0:
			raise invalid_block(index, 'The quote must match the original task exactly. Copy the entire prescribed passage.')
		line = task[start : start + len(quote)] + block.text
		if not line.strip() or len(line) > 2000:
			raise invalid_block(index, 'The body block needs 1–2000 characters of text.')
		lines.append(line)
		ranges: list[tuple[int, TextSpan]] = []
		for mark in block.marks:
			offset = line.find(mark.text)
			if offset < 0 or offset != line.rfind(mark.text):
				raise invalid_block(index, 'Each style mark must identify one unique substring in its block.')
			ranges.append((offset, mark))
		cursor = 0
		spans: list[TextSpan] = []
		for offset, mark in sorted(ranges, key=lambda item: item[0]):
			if offset < cursor:
				raise invalid_block(index, 'Style marks overlap. Combine styles or use disjoint substrings.')
			if offset > cursor:
				spans.append(TextSpan(text=line[cursor:offset]))
			cursor = offset + len(mark.text)
			spans.append(mark.model_copy(update={'text': line[offset:cursor]}))
		if cursor < len(line):
			spans.append(TextSpan(text=line[cursor:]))
		blocks.append(TextBlock(kind=block.kind, spans=spans))
	if conflict:
		block_label = 'block' if len(blocks) == 1 else 'blocks'
		raise SourceBodyError(
			f'{conflict} No action was executed. Validated {len(blocks)} source_body {block_label}. '
			'Handle any prerequisites separately. Once the intended empty editor is visible, '
			'preserve them when retrying the same body stage without inputs.'
		)
	return ResolvedBodyParams(
		**params.model_dump(exclude={'source_body', 'inputs'}), formatted_body=blocks, source_text='\n'.join(lines)
	)


def to_bu_action(
	op: Operation, candidate: Candidate | None = None, text: str | None = None, *, append: bool = False
) -> dict[str, dict[str, Any]]:
	if op in TARGET_OPERATIONS and candidate is None:
		raise ValueError(f'{op} requires a target')
	if op == 'CLICK' and candidate is not None:
		if candidate.kind == 'tab' and candidate.tab_id:
			return {'switch': {'tab_id': candidate.tab_id}}
		if candidate.kind == 'element' and candidate.index is not None:
			return {'click': {'index': candidate.index}}
	if op == 'TYPE_TEXT' and candidate is not None and candidate.index is not None and text is not None:
		return {'input': {'index': candidate.index, 'text': text, 'clear': not append}}
	if op == 'SELECT' and candidate is not None and candidate.index is not None and candidate.match_text is not None:
		return {'select_dropdown': {'index': candidate.index, 'text': candidate.match_text}}
	if op in ('SCROLL_UP', 'SCROLL_DOWN') and candidate is not None:
		if candidate.kind == 'scroll' and candidate.key.startswith('region:'):
			return {'scroll_region': {'key': candidate.key, 'down': op == 'SCROLL_DOWN'}}
		params = {'down': op == 'SCROLL_DOWN', 'pages': SCROLL_PAGES}
		if candidate.index is not None:
			params['index'] = candidate.index
		return {'scroll': params}
	if op == 'WAIT':
		return {'wait': {'seconds': WAIT_SECONDS}}
	if op == 'GO_BACK':
		return {'go_back': {}}
	if op == 'PRESS_ENTER':
		return {'send_keys': {'keys': 'Enter'}}
	if op == 'COLLECT':
		return {'collect_page': {}}
	raise ValueError(f'{op} cannot be executed with this target or text')


def memory_line(
	run_id: str, op: Operation, candidate: Candidate | None, text: str | None, op_p: float | None, target_p: float | None
) -> str:
	def probability(value: float | None) -> str:
		return 'n/a' if value is None else f'{value:.2f}'

	parts = ['System1', f'{run_id}:', op]
	if candidate is not None:
		parts.append(candidate.element())
	if text is not None:
		parts.append(f'text={json.dumps(text, ensure_ascii=False)}')
	probs = f'operation p={probability(op_p)}'
	if candidate is not None:
		probs += f', target p={probability(target_p)}'
	return (' '.join(parts) + f' ({probs})')[:300]
