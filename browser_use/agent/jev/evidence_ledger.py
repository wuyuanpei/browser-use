"""Wave-4a minimal object-to-evidence ledger over CaptureStore.

Design invariants:
- Never use document_key() as object identity (fragments distinguish SPA views such as mail messages).
- Bindings reference persistent Capture.id values, remaining valid across #42 epoch compaction.
- Updates render strictly append-only <evidence_update> blocks to preserve aligned KV-cache prefixes.
- Zero LLM calls: deterministic previews and identity matching only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

from browser_use.agent.jev.research import Capture
from browser_use.agent.jev.rules import content_lines

EvidenceTrigger = Literal['collect', 'scroll', 'pre_leave', 'handback']

_SAME_URL_OVERLAP_THRESHOLD = 0.35
_PREVIEW_CHARS = 100
_TITLE_CHARS = 80


def _json(value: Any) -> str:
	return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _clean_text(value: str, limit: int) -> str:
	collapsed = ' '.join(value.split())
	return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + '…'


def _content_anchor(text: str) -> str:
	lines = content_lines(text)[:6]
	return ' '.join(lines)[:320]


def _preview_for_capture(record: Capture) -> str:
	lines = content_lines(record.foreground_projection.body if record.foreground_projection else record.text)
	if not lines:
		return ''
	return _clean_text(' | '.join(lines[:3]), _PREVIEW_CHARS)


@dataclass
class CollectedObject:
	object_id: str
	identity_key: str
	url: str
	title: str
	kind: Literal['page', 'scroll_view']
	capture_ids: list[str] = field(default_factory=list)
	evidence_revision: int = 0
	first_step: int = 0
	last_step: int = 0
	text_chars: int = 0
	link_count: int = 0
	run_id: str | None = None
	anchor: str = ''
	foreground: bool = False
	object_identity: str | None = None


@dataclass(frozen=True)
class EvidenceBinding:
	binding_id: str
	object_id: str
	capture_id: str
	step: int
	run_id: str | None
	trigger: EvidenceTrigger
	text_chars: int
	url: str
	title: str
	link_count: int
	evidence_revision: int
	preview: str


class EvidenceLedger:
	"""Track many-to-many CollectedObject <-> Capture bindings without mutating prior history."""

	def __init__(self) -> None:
		self._objects: list[CollectedObject] = []
		self._bindings: list[EvidenceBinding] = []
		self._capture_to_binding: dict[str, EvidenceBinding] = {}

	@property
	def objects(self) -> list[CollectedObject]:
		return self._objects

	@property
	def bindings(self) -> list[EvidenceBinding]:
		return self._bindings

	def start_task(self) -> None:
		self._objects.clear()
		self._bindings.clear()
		self._capture_to_binding.clear()

	def _find_matching_object(self, record: Capture, anchor: str) -> CollectedObject | None:
		# Exact full URL including query and fragment (never strip fragment via document_key).
		exact_url = record.url
		if projection := record.foreground_projection:
			for obj in reversed(self._objects):
				if not obj.foreground or obj.url != exact_url or obj.object_identity != projection.object_identity:
					continue
				if projection.object_identity:
					return obj
				if record.scroll_start is not None:
					if obj.run_id != record.run_id:
						continue
					if record.scroll_start > 0:
						return obj
				if anchor and obj.anchor and SequenceMatcher(None, obj.anchor, anchor).ratio() >= _SAME_URL_OVERLAP_THRESHOLD:
					return obj
			return None
		title = _clean_text(record.title or '', _TITLE_CHARS)
		if record.scroll_start is not None:
			for obj in reversed(self._objects):
				if not obj.foreground and obj.url == exact_url and (obj.run_id == record.run_id or obj.title == title):
					return obj
			return None
		for obj in reversed(self._objects):
			if obj.foreground or obj.url != exact_url:
				continue
			if title and obj.title and obj.title != title:
				continue
			if not anchor or not obj.anchor:
				return obj
			if SequenceMatcher(None, obj.anchor, anchor).ratio() >= _SAME_URL_OVERLAP_THRESHOLD:
				return obj
		return None

	def bind(self, record: Capture, *, trigger: EvidenceTrigger) -> tuple[CollectedObject, EvidenceBinding, bool]:
		if existing := self._capture_to_binding.get(record.id):
			obj = next(o for o in self._objects if o.object_id == existing.object_id)
			return obj, existing, False
		anchor = _content_anchor(record.foreground_projection.body if record.foreground_projection else record.text)
		obj = self._find_matching_object(record, anchor)
		title = _clean_text(record.title or '', _TITLE_CHARS)
		if obj is None:
			object_id = f'o{len(self._objects) + 1}'
			obj = CollectedObject(
				object_id=object_id,
				identity_key=f'{record.url}||{title}||{object_id}',
				url=record.url,
				title=title,
				kind='scroll_view' if record.scroll_start is not None else 'page',
				capture_ids=[],
				evidence_revision=0,
				first_step=record.step,
				last_step=record.step,
				text_chars=0,
				link_count=0,
				run_id=record.run_id,
				anchor=anchor,
				foreground=record.foreground_projection is not None,
				object_identity=record.foreground_projection.object_identity if record.foreground_projection else None,
			)
			self._objects.append(obj)
		obj.capture_ids.append(record.id)
		obj.evidence_revision += 1
		obj.last_step = max(obj.last_step, record.step)
		obj.text_chars = max(obj.text_chars, len(record.text))
		obj.link_count = max(obj.link_count, len(record.links))
		if not obj.title and title:
			obj.title = title
		binding = EvidenceBinding(
			binding_id=f'b{len(self._bindings) + 1}',
			object_id=obj.object_id,
			capture_id=record.id,
			step=record.step,
			run_id=record.run_id,
			trigger=trigger,
			text_chars=len(record.text),
			url=record.url,
			title=title,
			link_count=len(record.links),
			evidence_revision=obj.evidence_revision,
			preview=_preview_for_capture(record),
		)
		self._bindings.append(binding)
		self._capture_to_binding[record.id] = binding
		return obj, binding, True

	def render_update(self, since_binding: int) -> tuple[str | None, int]:
		total = len(self._bindings)
		if since_binding >= total:
			return None, total
		delta = self._bindings[since_binding:]
		payload = {
			'objects': len(self._objects),
			'bindings': [
				{
					'b': b.binding_id,
					'obj': b.object_id,
					'cap': b.capture_id,
					'rev': b.evidence_revision,
					'trigger': b.trigger,
				}
				for b in delta
			],
		}
		return f'<evidence_update>\n{_json(payload)}\n</evidence_update>', total

	def summary_for_system1(self, limit: int = 8) -> list[dict[str, Any]]:
		if not self._objects:
			return []
		return [
			{
				'obj': o.object_id,
				'title': _clean_text(o.title, 60),
				'url': _clean_text(o.url, 120),
				'caps': len(o.capture_ids),
				'rev': o.evidence_revision,
			}
			for o in self._objects[-limit:]
		]

	def revision_for(self, url: str) -> tuple[str, int]:
		for obj in reversed(self._objects):
			if obj.url == url:
				return obj.object_id, obj.evidence_revision
		return url, 0
