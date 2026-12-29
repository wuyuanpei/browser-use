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
	'requested text). Do not use COLLECT to read form or questionnaire prompts/options you are filling on '
	'the current page; scroll within the requested question range and read browser_state instead. '
	'For multi-item reading, one stage may expand and COLLECT multiple qualifying items '
	'sequentially, and one capture can cover items visible together. Associate an expand control with its '
	'own item using its container or surrounding text.'
)
REVIEW_RULE = (
	'STEP_DONE is only a request. Verify completion against browser_state '
	'and put a concise one-sentence verification in the next action reason.'
)


@dataclass(frozen=True)
class PlannerOptions:
	history: bool = False
	references: bool = False
	layout: bool = False
	finish: bool = False

	@classmethod
	def configured(cls, enabled: bool) -> PlannerOptions:
		if not enabled:
			return cls()
		raw_options = os.getenv('BROWSER_USE_JEV_PLANNER_OPTIONS')
		if raw_options is not None:
			env_name, mode = 'BROWSER_USE_JEV_PLANNER_OPTIONS', raw_options
		else:
			env_name = 'BROWSER_USE_JEV_PLANNER_CONTEXT'
			mode = os.getenv(env_name, 'all')
		mode = mode.strip()
		if mode == 'off':
			return cls()
		parts = {part.strip() for part in mode.split(',')} if mode != 'all' else set(cls.__dataclass_fields__)
		if parts - cls.__dataclass_fields__.keys():
			raise ValueError(f'Invalid {env_name}')
		return cls(**dict.fromkeys(parts, True))

	def extend_prompt(
		self,
		extension: str | None,
		*,
		wave4_collection: bool = False,
		collection_skills: bool = False,
	) -> str | None:
		rules = []
		if self.layout:
			rules.append(f'If COLLECT is available: {COLLECT_RULE}')
			rules.append(f'On handback: {REVIEW_RULE}')
		if wave4_collection:
			rules.append(
				'Collection efficiency: When <viewport_links> already lists the requested item URLs alongside complete visible details, '
				'answer directly without opening each link. On filtered list pages (such as hotels, products, or rankings) where every '
				'requested field (names, prices, ratings) is already fully visible on the list cards, stop at the top of the filtered list '
				'and answer directly in list order without blindly scrolling or opening individual detail pages; if any requested detail '
				'(such as full post/answer text or recommendation reasons) is truncated or absent on the list, expand or open that item '
				'first and never infer missing text from memory. When <iframe_status> reports complete visible [iframe] text, treat those '
				'[iframe] lines as the full body and report them verbatim without extra scroll retries. Keep thinking, '
				'evaluation_previous_goal, next_goal, and reason ultra-brief (<=1 short phrase/sentence each, no repetition); keep '
				'objective, completion, and finish.answer complete and faithful to observed evidence.'
			)
		if wave4_collection and collection_skills:
			rules.append(
				'Copy ...<7hex> URL aliases verbatim. The system restores full URLs. Never edit or drop query parameters or tokens. '
				'Set requires_action=false for landing only when start_url/start_tab handles navigation and observation alone '
				'meets completion. Keep it true for any remaining action. Use plain values or field=value in inputs, preserving '
				'colons in times, URLs and text. Before editing relative dates, check task_date and checkout - checkin = nights. '
				'For top N, verify the first list item in <browser_state>. After changing a query or filter, confirm it in '
				'Verified URL filters or on the page. Report no match only if the task permits it, the full scope was searched '
				'with plain terms, stable results show an explicit empty state, count or end, every candidate was excluded by '
				'type or content, and nothing is loading, unvisited or on a next page.'
			)
		if self.finish:
			rules.append(
				'For finish only, set memory to "". Keep concrete observations and any unverified requirements '
				'in finish.reason. For delegate_subgoal, keep memory as instructed.'
			)
		if not rules:
			return extension
		return '\n'.join([*([extension] if extension else []), *rules])


_PROB_SUFFIX_RE = re.compile(r'\s*\(operation p=[^)]*\)\s*$')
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
