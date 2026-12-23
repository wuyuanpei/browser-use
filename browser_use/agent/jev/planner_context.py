"""Optional Planner-only views. Keep full execution records for retries and compaction."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator

	from browser_use.agent.message_manager.views import HistoryItem

COLLECT_RULE = (
	'COLLECT saves the current viewport text, while browser_state can include other items offscreen. '
	'Use COLLECT only when the viewport shows requested item details or fields that would be lost after '
	'scrolling or navigating (skip bare search-result lists, unexpanded stubs, or tag-only posts without '
	'requested text). For multi-item reading, one stage may expand and COLLECT multiple qualifying items '
	'sequentially, and one capture can cover items visible together. Associate an expand control with its '
	'own item using its container or surrounding text.'
)
REVIEW_RULE = (
	'STEP_DONE is only a request. Verify completion against browser_state '
	'and put a concise one-sentence verification in the next action reason.'
)
REVIEW_RULE_OPTIONAL_REASON = (
	'STEP_DONE is only a request. Verify completion against browser_state '
	'and put a concise one-sentence verification in thinking (or action reason).'
)


@dataclass(frozen=True)
class PlannerContext:
	history: bool = False
	references: bool = False
	layout: bool = False
	finish: bool = False

	@classmethod
	def configured(cls, enabled: bool) -> PlannerContext:
		if not enabled:
			return cls()
		mode = os.getenv('BROWSER_USE_JEV_PLANNER_CONTEXT', 'all')
		if mode == 'off':
			return cls()
		parts = set(mode.split(',')) if mode != 'all' else set(cls.__dataclass_fields__)
		if parts - cls.__dataclass_fields__.keys():
			raise ValueError('Invalid BROWSER_USE_JEV_PLANNER_CONTEXT')
		return cls(**dict.fromkeys(parts, True))

	def extend_prompt(self, extension: str | None, *, optional_reason: bool = False) -> str | None:
		rules = []
		if self.layout:
			review_rule = REVIEW_RULE_OPTIONAL_REASON if optional_reason else REVIEW_RULE
			rules.extend([f'If COLLECT is available: {COLLECT_RULE}', f'On handback: {review_rule}'])
		if self.finish:
			rules.append(
				'For finish only, set memory to "". Keep concrete observations and any unverified requirements '
				'in finish.reason. For delegate_subgoal, keep memory as instructed.'
			)
		if not rules:
			return extension
		return '\n'.join([*([extension] if extension else []), *rules])


_SYSTEM1_MEMORY_RE = re.compile(r'^System1 (sg\d+): ([A-Z_]+)(.*)$', re.DOTALL)
_PROB_SUFFIX_RE = re.compile(r'\s*\(operation p=[^)]*\)\s*$')
_SCROLL_WAIT_OPS = frozenset({'SCROLL_DOWN', 'SCROLL_UP', 'WAIT'})
_ROUTINE_SYSTEM1_CLICK_RE = re.compile(r'^Result\nClicked [^\n]+$')
_CLICK_PROTECTED_TERMS = (
	'switched to',
	'new tab',
	'download',
	'error',
	'failed',
	'alert',
	'dialog',
	'warning',
	'not available',
	'⚠',
	'💡',
)
_ROUTINE_SYSTEM1_OTHER_RE = re.compile(
	r"^Result\n(?:Typed '[^\n']*'|Scrolled (?:down|up) (?:the page )?(?:\d+(?:\.\d+)? pages|\d+px)|Waited for \d+(?:\.\d+)? seconds)$"
)


def _is_routine_system1_result(action_results: str | None) -> bool:
	if not action_results:
		return False
	if _ROUTINE_SYSTEM1_OTHER_RE.fullmatch(action_results):
		return True
	if _ROUTINE_SYSTEM1_CLICK_RE.fullmatch(action_results):
		lower = action_results.lower()
		return not any(term in lower for term in _CLICK_PROTECTED_TERMS)
	return False


def fold_system1_enabled(enabled: bool) -> bool:
	if not enabled:
		return False
	mode = os.getenv('BROWSER_USE_JEV_HISTORY_FOLD', 'off').strip().lower()
	if mode in ('on', '1', 'true'):
		return True
	if mode in ('', 'off', '0', 'false'):
		return False
	raise ValueError('Invalid BROWSER_USE_JEV_HISTORY_FOLD')


def optional_delegate_reason_enabled(enabled: bool) -> bool:
	if not enabled:
		return False
	mode = os.getenv('BROWSER_USE_JEV_OPTIONAL_DELEGATE_REASON', 'off').strip().lower()
	if mode in ('on', '1', 'true'):
		return True
	if mode in ('', 'off', '0', 'false'):
		return False
	raise ValueError('Invalid BROWSER_USE_JEV_OPTIONAL_DELEGATE_REASON')


def delegation(item: HistoryItem) -> tuple[str, str] | None:
	# Errors and system messages replace the regular fields in HistoryItem.to_string().
	if item.error or item.system_message or not item.action_results:
		return None
	match = re.fullmatch(r'Result\nDelegated (sg\d+) to System1: (.+)', item.action_results, re.DOTALL)
	return (match[1], match[2]) if match else None


def compact_history(items: Iterable[HistoryItem]) -> Iterator[HistoryItem]:
	visible: dict[str, str] = {}
	for item in items:
		if not item.error and not item.system_message and (match := re.match(r'System1 (sg\d+): ', item.memory or '')):
			updates: dict[str, str | None] = {}
			if item.next_goal and visible.get(match[1]) == item.next_goal:
				updates['next_goal'] = None
			if item.memory:
				cleaned_mem = _PROB_SUFFIX_RE.sub('', item.memory)
				if cleaned_mem != item.memory:
					updates['memory'] = cleaned_mem
			if _is_routine_system1_result(item.action_results):
				updates['action_results'] = None
			if updates:
				item = item.model_copy(update=updates)
		if entry := delegation(item):
			visible[entry[0]] = entry[1]
		yield item


def _extract_error_note(action_results: str | None) -> str | None:
	if not action_results:
		return None
	for line in action_results.splitlines():
		stripped = line.strip()
		lower = stripped.lower()
		if lower.startswith(('error', 'failed', 'exception')) or 'error:' in lower:
			return stripped[:120]
	return None


def _summarize_system1_block(sg_id: str, block: list[HistoryItem], *, keep_goal: str | None) -> HistoryItem:
	from browser_use.agent.message_manager.views import HistoryItem

	scrolls = 0
	waits = 0
	key_actions: list[str] = []
	errors: list[str] = []
	for item in block:
		mem = item.memory or ''
		m = _SYSTEM1_MEMORY_RE.match(mem)
		if not m:
			continue
		op = m[2]
		rest = _PROB_SUFFIX_RE.sub('', m[3]).strip()
		err = _extract_error_note(item.action_results)
		if op in _SCROLL_WAIT_OPS and not err:
			if op == 'WAIT':
				waits += 1
			else:
				scrolls += 1
			continue
		entry = f'{op} {rest[:140]}'.strip() if rest else op
		if err:
			entry = f'{entry} [{err}]'
			errors.append(entry)
		key_actions.append(entry)

	if len(key_actions) > 14:
		head = key_actions[:4]
		tail = key_actions[-8:]
		mid_errors = [e for e in key_actions[4:-8] if e in errors]
		omitted = len(key_actions) - len(head) - len(tail) - len(mid_errors)
		key_actions = [*head, *mid_errors, *(f'(+{omitted} more)' if omitted > 0 else '' for _ in (0,) if omitted > 0), *tail]

	parts = list(key_actions)
	if scrolls:
		parts.append(f'scrolled x{scrolls}')
	if waits:
		parts.append(f'waited x{waits}')
	summary = '; '.join(parts) if parts else 'no actions'
	return HistoryItem(
		step_number=block[0].step_number,
		memory=f'System1 {sg_id} summary ({len(block)} actions): {summary}',
		next_goal=keep_goal,
	)


def fold_system1_history(
	items: Iterable[HistoryItem],
	*,
	active_handback_run_id: str | None = None,
) -> Iterator[HistoryItem]:
	"""Read-only Planner history view that folds System1 micro-steps into immutable subgoal summaries.

	- Preserves every Planner item and `Delegated sgX to System1: ...` verbatim.
	- Omits the trailing active handback subgoal's micro-steps ONLY when its delegation is visible
	  (so `<system1_handback>` is not duplicated in `<agent_history>` and prefix stays monotonic).
	- Collapses completed subgoals deterministically from their own block alone, preserving prefix cache.
	"""
	item_list = list(compact_history(items))
	visible_delegations: set[str] = set()
	n = len(item_list)
	i = 0
	while i < n:
		item = item_list[i]
		if entry := delegation(item):
			visible_delegations.add(entry[0])
			yield item
			i += 1
			continue
		if not item.error and not item.system_message and (m := _SYSTEM1_MEMORY_RE.match(item.memory or '')):
			sg_id = m[1]
			j = i + 1
			while j < n:
				nxt = item_list[j]
				if nxt.error or nxt.system_message:
					break
				nm = _SYSTEM1_MEMORY_RE.match(nxt.memory or '')
				if not nm or nm[1] != sg_id:
					break
				j += 1
			block = item_list[i:j]
			is_trailing = j == n
			has_visible_delegation = sg_id in visible_delegations
			if is_trailing and active_handback_run_id == sg_id and has_visible_delegation:
				# Full step-by-step action list is already attached in `<system1_handback>` on this turn.
				i = j
				continue
			keep_goal = None if has_visible_delegation else next((b.next_goal for b in block if b.next_goal), None)
			yield _summarize_system1_block(sg_id, block, keep_goal=keep_goal)
			i = j
			continue
		yield item
		i += 1
