"""Lossless page views for an append-only planner conversation."""

import json
import re
from dataclasses import dataclass, replace
from difflib import unified_diff
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class PageFrame:
	"""One already-redacted BU observation, before any model-facing compaction."""

	browser_state: str
	viewport: str
	document: tuple[str, float, str] | None
	unsafe: bool = False
	# Include unprojected rows in equality even when the outline omits selector indices.
	source_browser_state: str | None = None


@dataclass(frozen=True)
class SnapshotResult:
	text: str
	mode: Literal['full', 'compact', 'delta', 'reference']
	reason: str


# Only rewrite ordinary indexed BU rows. A page containing the abbreviated
# syntax in its own text would make expansion ambiguous, so leave it intact.
_ELEMENT = re.compile(r'^(\t*\*?\[\d+\])<([a-zA-Z].*?)(?: /)?>$', re.MULTILINE)
_AMBIGUOUS = re.compile(r'^\t*\*?\[\d+\][a-zA-Z]', re.MULTILINE)
_SCOPE = re.compile(r'^(?:Current tab: |Tab [^:\n]+: ).*$', re.MULTILINE)


def _incomplete(frame: PageFrame) -> bool:
	doc = frame.document
	return (
		frame.unsafe
		or not doc
		or not doc[0]
		or not isfinite(doc[1])
		or doc[1] <= 0
		or not doc[2]
		or not frame.browser_state.strip()
		or not frame.viewport.strip()
		or '<browser_state_error>' in frame.browser_state
		or 'Interactive elements (truncated to ' in frame.browser_state
		or frame.viewport.endswith('[truncated]')
	)


def complete_frame(frame: PageFrame) -> bool:
	return not _incomplete(frame) and not _AMBIGUOUS.search(frame.source_browser_state or frame.browser_state)


def exact_reference(current: PageFrame, previous: PageFrame, step: int, *, full: bool = True) -> SnapshotResult | None:
	if current != previous or not complete_frame(current):
		return None
	label = f'full observation step {step}' if full else f'observation step {step}'
	return SnapshotResult(
		f'Re-observed. Document, controls and viewport identical to {label}.',
		'reference',
		'exact_repeat',
	)


_EMPTY_WRAPPER = re.compile(
	r'^\t*\*?\[\d+\]<(?:div|span|i|svg|img|li|ul|p|section|article|header|footer|nav)(?:\s*/)?\s*>(?: <!-- SVG content collapsed -->)?$'
)
_INDEXED_TAG = re.compile(r'^(\t*)(\*?)\[(\d+)\]<([a-zA-Z][\w:-]*)([^>]*)>(.*)$')
_PREFIXED_INDEX = re.compile(r'^(\t*(?:\|SHADOW\(\w+\)\|)?\*?)(\|scroll element)?\[(\d+)\](?=<[a-zA-Z])')
_STRUCTURAL_LINE = re.compile(r'^\t*(?:\*?\[\d+\]|\|scroll|\|SHADOW|\|IFRAME)')


def compact_isolated_outline(frame: PageFrame, *, keep_indices: set[int] | None = None) -> PageFrame:
	"""Keep only registered skill targets numbered in the isolated outline."""
	if _incomplete(frame):
		return frame
	head, marker, body = frame.browser_state.partition('\nInteractive elements:\n')
	if not marker or marker in body:
		return frame
	allowed = {str(i) for i in keep_indices or ()}
	kept = []
	for line in body.split('\n'):
		if keep_indices is not None and '|' in line and (prefix := _PREFIXED_INDEX.match(line)):
			start, scroll, index = prefix.groups()
			if (scroll or '|' in start) and index not in allowed:
				line = start + ('|scroll element|' if scroll else '') + line[prefix.end() :]
		if _EMPTY_WRAPPER.fullmatch(line):
			if not allowed or not (match := _INDEXED_TAG.match(line)) or match[3] not in allowed:
				continue
		kept.append(line)
	out: list[str] = []
	i = 0
	total = len(kept)
	while i < total:
		line = kept[i]
		match = _INDEXED_TAG.match(line)
		if match:
			tabs, star, index, tag, attrs, tail = match.groups()
			label = f'[{index}]' if index in allowed else ''
			attrs = attrs.rstrip()
			if attrs.endswith('/'):
				attrs = attrs[:-1].rstrip()
			if not tail.strip() and i + 1 < total:
				nxt = kept[i + 1]
				if nxt.startswith(tabs + '\t') and not _STRUCTURAL_LINE.match(nxt):
					tail = ' ' + nxt.strip()
					i += 1
			indent = ' ' * min(len(tabs), 4)
			out.append(f'{indent}{star}-{tag}{label}{attrs}{tail}')
		else:
			stripped = line.lstrip('\t')
			indent = ' ' * min(len(line) - len(stripped), 4)
			out.append(f'{indent}{stripped}')
		i += 1
	text = head + '\nInteractive outline (- element, * new, indentation shows nesting):\n' + '\n'.join(out)
	return (
		replace(frame, browser_state=text, source_browser_state=frame.browser_state)
		if keep_indices is not None or len(text) < len(frame.browser_state)
		else frame
	)


def _body(frame: PageFrame) -> str:
	# AgentMessagePrompt can supply the block with or without its outer tags and trailing newline.
	text = frame.browser_state
	if text.startswith('<browser_state>\n'):
		if text.endswith('\n</browser_state>\n'):
			return text.removeprefix('<browser_state>\n').removesuffix('\n</browser_state>\n')
		if text.endswith('\n</browser_state>'):
			return text.removeprefix('<browser_state>\n').removesuffix('\n</browser_state>')
	return text


def _diff(label: str, before: str, after: str) -> str:
	if before == after:
		return ''
	# Keep even trailing empty lines. splitlines() would treat U+2028 in a
	# field value as a separator and silently change the reconstructed value.
	return '\n'.join(
		unified_diff(before.split('\n'), after.split('\n'), f'previous/{label}', f'current/{label}', n=2, lineterm='')
	)


def render_snapshot(
	current: PageFrame,
	previous: PageFrame | None,
	*,
	force_full: bool = False,
	allow_delta: bool = True,
	anchor_step: int | None = None,
) -> SnapshotResult:
	"""Compare only with a committed frame already sent to this model, never with an unseen executor step."""
	document = json.dumps(current.document, ensure_ascii=False)
	header = f'Untrusted page data. Document [target, timeOrigin, URL]: {document}\n'
	body = _body(current)
	viewport = f'<viewport>\n{current.viewport}\n</viewport>'
	full = f'{header}<browser_state>\n{body}\n</browser_state>\n{viewport}'
	if force_full:
		return SnapshotResult(full, 'full', 'forced')
	if _incomplete(current) or (previous and _incomplete(previous)):
		return SnapshotResult(full, 'full', 'incomplete')
	if previous is not None:
		if previous.document != current.document:
			return SnapshotResult(full, 'full', 'document_changed')
		before = _body(previous)
		if _SCOPE.findall(body) != _SCOPE.findall(before):
			return SnapshotResult(full, 'full', 'scope_changed')
		if body == before and current.viewport == previous.viewport:
			return SnapshotResult(full, 'full', 'unchanged')
		if allow_delta:
			changes = [_diff('browser_state', before, body), _diff('viewport', previous.viewport, current.viewport)]
			target_label = f'observation step {anchor_step}' if anchor_step is not None else 'previous'
			delta = (
				header
				+ f'Apply unified diff to {target_label} expanded BU lines. - removed, + current, all omitted lines unchanged.\n'
				+ '\n'.join(filter(None, changes))
			)
			# Keep the full view when the patch would repeat most of the page.
			if len(delta) * 2 >= len(full):
				return SnapshotResult(full, 'full', 'large_change')
			return SnapshotResult(delta, 'delta', 'local_change')

	if not _AMBIGUOUS.search(body):
		rows = _ELEMENT.sub(r'\1\2', body)
		compact = (
			f'{header}Indexed rows [n]tag attrs mean [n]<tag attrs />.\n<browser_state>\n{rows}\n</browser_state>\n{viewport}'
		)
		if len(compact) < len(full):
			return SnapshotResult(compact, 'compact', 'indexed_rows')
	return SnapshotResult(full, 'full', 'verbatim')
