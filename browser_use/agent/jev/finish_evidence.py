"""Local FINISH delivery checks and capture identity.

The explicit gap rule follows UltronBrowserAgent 7424514's requiredAnswerGap.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256

from browser_use.agent.jev.research import Capture
from browser_use.agent.jev.snapshot import PageFrame

_RESULT_FIELDS = (
	'价格',
	'票价',
	'日期',
	'时间',
	'地址',
	'电话',
	'链接',
	'标题',
	'作者',
	'评分',
	'price',
	'date',
	'time',
	'address',
	'phone',
	'link',
	'title',
	'author',
	'rating',
)
_COLLECTION = re.compile(
	r'收集|搜集|搜索|查询|查找|推荐|比较|对比|列出|返回|获取|collect|search|find|recommend|compare|list|return', re.I
)
_OUTPUT = re.compile(r'返回|列出|给出|提供|告诉我|return|list|provide', re.I)
_MISSING = re.compile(
	r'未(?:能|直接)?(?:显示|获取|查到|确认|取得|读取|找到)|尚未(?:获取|确认)|无法(?:获取|确认|读取)|'
	r'待(?:确认|核实)|缺少|缺失|not (?:shown|available|found|confirmed)|unavailable|missing',
	re.I,
)
_NEGATED = re.compile(r'(?:没有|无|并无)(?:任何)?缺失|not missing|no missing')
_HOW_TO = re.compile(r'如何|怎么|how to', re.I)
_URL = re.compile(r'https?://[^\s<>\[\]{}"“”‘’()（）,，。；;]+', re.I)
_FIELD_PATTERNS = {field: re.compile(rf'\b{field}s?\b', re.ASCII) for field in _RESULT_FIELDS if field.isascii()}
_QUOTED_TITLE = re.compile(r'《[^《》\n]+》|(?:title|标题)\s*[:：]\s*(?:"[^"\n]+"|“[^”\n]+”)', re.I)
_CLAUSE = re.compile(r'\.(?=\s|$)|[\n。；;!?，,]')


def _contains_field(text: str, field: str) -> bool:
	pattern = _FIELD_PATTERNS.get(field)
	return bool(pattern.search(text)) if pattern else field in text


def required_answer_gap(task: str, answer: str) -> str | None:
	"""Find a requested result field that the answer explicitly says it lacks."""
	if not _COLLECTION.search(task) or _HOW_TO.search(task):
		return None
	output = _OUTPUT.search(task)
	requested = (task[output.end() :] if output else task).lower()
	# A quoted work title may itself contain words like 'missing'.
	text = _QUOTED_TITLE.sub('', answer.lower())
	for clause in _CLAUSE.split(_URL.sub('', text)):
		clause = _NEGATED.sub('', clause)
		if _MISSING.search(clause):
			for field in _RESULT_FIELDS:
				if _contains_field(requested, field) and _contains_field(clause, field):
					return field
	return None


def answer_url_counts(answer: str, observed: set[str]) -> dict[str, int]:
	"""Observe exact URL coverage without retaining values or affecting delivery."""
	matches = [match.rstrip('.,') for match in _URL.findall(answer)]
	return {
		'url_count': len(matches),
		'unobserved_url_count': sum(url not in observed for url in matches),
	}


def _digest(value: object) -> bytes:
	return sha256(repr(value).encode()).digest()


@dataclass
class FinishEvidence:
	"""Keep only the identity needed for the saved-current reference."""

	committed: dict[int, tuple[bytes, bytes]] = field(default_factory=dict)
	pending: tuple[int, tuple[bytes, bytes]] | None = None
	retained: tuple[int, str] | None = None

	def prepare(self, step: int, frame: PageFrame, text: str, links: list[dict[str, str]]) -> None:
		self.pending = None
		if frame.document and not frame.unsafe:
			identity = _digest(frame), _digest((frame.document[2], text, links))
			self.pending = step, identity

	def commit(self) -> None:
		if self.pending:
			step, identity = self.pending
			self.committed[step] = identity
			if len(self.committed) > 12:
				del self.committed[next(iter(self.committed))]
		self.pending = None

	def saved_current(self, records: Sequence[Capture], step: int, *, save_requested: bool) -> str | None:
		"""Resolve a successful current save or a saved capture of the same observed frame."""
		if save_requested:
			return self.retained[1] if self.retained and self.retained[0] == step else None
		view = self.pending[1] if self.pending and self.pending[0] == step else self.committed.get(step)
		if view is None:
			return None
		return next(
			(
				record.id
				for record in reversed(records)
				if record.step < step
				and self.committed.get(record.step) == view
				and _digest((record.url, record.text, record.links)) == view[1]
			),
			None,
		)
