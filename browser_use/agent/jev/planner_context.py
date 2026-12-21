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
	'For multi-item reading, if the viewport contains an unsaved requested body, make saving it the '
	'next stage before scrolling to another item. One capture can cover items visible together. '
	'Associate an expand control with its own item using its container or surrounding text. '
	'For a truncated body, expand that item and save the newly revealed text.'
)
REVIEW_RULE = (
	'STEP_DONE is only a request. Verify the completion condition against the current browser_state, '
	'then write your verification first in the reason of your next action.'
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

	def extend_prompt(self, extension: str | None) -> str | None:
		rules = []
		if self.layout:
			rules.extend([f'If COLLECT is available: {COLLECT_RULE}', f'On handback: {REVIEW_RULE}'])
		if self.finish:
			rules.append(
				'For finish only, set memory to "". Keep concrete observations and any unverified requirements '
				'in finish.reason. For delegate_subgoal, keep memory as instructed.'
			)
		if not rules:
			return extension
		return '\n'.join([*([extension] if extension else []), *rules])


def delegation(item: HistoryItem) -> tuple[str, str] | None:
	# Errors and system messages replace the regular fields in HistoryItem.to_string().
	if item.error or item.system_message or not item.action_results:
		return None
	match = re.fullmatch(r'Result\nDelegated (sg\d+) to System1: (.+)', item.action_results, re.DOTALL)
	return (match[1], match[2]) if match else None


def compact_history(items: Iterable[HistoryItem]) -> Iterator[HistoryItem]:
	visible: dict[str, str] = {}
	for item in items:
		if item.next_goal and (match := re.match(r'System1 (sg\d+): ', item.memory or '')):
			if visible.get(match[1]) == item.next_goal:
				item = item.model_copy(update={'next_goal': None})
		if entry := delegation(item):
			visible[entry[0]] = entry[1]
		yield item
