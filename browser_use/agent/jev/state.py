"""Project Browser Use's DOM snapshot into Jev's visible action candidates."""

from __future__ import annotations

import asyncio
import colorsys
import hashlib
import inspect
import json
import logging
import math
import re
import unicodedata
from base64 import b64encode
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, fields
from difflib import SequenceMatcher
from functools import partial
from math import isfinite
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

from browser_use.agent.jev import rules, scroll_regions
from browser_use.agent.jev.views import (
	VISIBLE_TEXT_LIMIT,
	Candidate,
	CandidateOmission,
	CheckMode,
	DiagnosticOmission,
	JevSettings,
	Observation,
	OmissionReason,
	Operation,
	ScrollBinding,
	ScrollEffect,
	ScrollObservation,
	ScrollRegion,
	TextBlock,
)
from browser_use.browser.session import BrowserSession
from browser_use.browser.views import BrowserStateSummary
from browser_use.dom.serializer.clickable_elements import _is_hidden_check_input, single_hidden_check_descendant
from browser_use.dom.views import EnhancedDOMTreeNode, NodeType, SerializedDOMState

logger = logging.getLogger(__name__)
_MIN_CENTER_SCROLL_PX = 2


def _supported_kwargs(method: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
	"""Keep optional browser arguments compatible with older method overrides."""
	try:
		parameters = inspect.signature(method).parameters
	except (TypeError, ValueError):
		return kwargs
	if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
		return kwargs
	return {name: value for name, value in kwargs.items() if name in parameters}


_VIEWPORT_TEXT_BODY = r"""((clip, limit = 50000, includeFrames = true) => {
	const LIMIT = limit;
	const vw = window.innerWidth || document.documentElement.clientWidth;
	const vh = window.innerHeight || document.documentElement.clientHeight;
	const SKIP = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'SVG']);
	const intersects = (rects, clip) => {
		for (const r of rects) {
			if (r.width > 0 && r.height > 0 && r.bottom > clip.top && r.right > clip.left
				&& r.top < clip.bottom && r.left < clip.right) return true;
		}
		return false;
	};
	const visibleTextStyle = (style) => style.visibility !== 'hidden' && style.visibility !== 'collapse';
	const topClip = clip || {left: 0, top: 0, right: vw, bottom: vh};
	const inViewport = (rects) => intersects(rects, topClip);
	const lines = [];
	let total = 0;
	const readDocument = (doc, clip, prefix) => {
		const root = doc.body || doc.documentElement;
		if (!root || total >= LIMIT) return;
		const win = doc.defaultView;
		const inlineDisplays = new Set(['inline', 'inline-block', 'inline-flex', 'inline-grid', 'contents']);
		const frames = new Set();
		let current = '';
		let currentBlock = null;
		const readText = (node, renderParent, block) => {
			const raw = node.nodeValue;
			if (!raw?.trim() || !visibleTextStyle(win.getComputedStyle(renderParent))) return;
			const range = doc.createRange();
			range.selectNodeContents(node);
			if (!intersects(range.getClientRects(), clip)) return;
			const text = raw.replace(/\s+/g, ' ').trim();
			if (block !== currentBlock) {
				if (current) lines.push(prefix + current);
				current = text;
				currentBlock = block;
				total += prefix.length;
			} else {
				current += ' ' + text;
			}
			total += text.length + 1;
		};
		const walk = (node, renderParent, block) => {
			if (node.nodeType === 3) {
				readText(node, renderParent, block);
				return;
			}
			if (node.nodeType !== 1) return;
			const tag = node.tagName.toUpperCase();
			if (SKIP.has(tag)) return;
			const display = win.getComputedStyle(node).display;
			if (display === 'none') return;
			if (tag === 'IFRAME' || tag === 'FRAME') {
				if (includeFrames) frames.add(node);
				return;
			}
			const shadow = node.shadowRoot;
			const nextBlock = inlineDisplays.has(display) ? (shadow || block) : node;
			let children = (shadow || node).childNodes;
			if (tag === 'SLOT' && typeof node.assignedNodes === 'function') {
				const assigned = node.assignedNodes({flatten: true});
				if (assigned.length) children = assigned;
			}
			for (const child of children) {
				if (total >= LIMIT) break;
				walk(child, node, nextBlock);
			}
		};
		walk(root, root, root);
		if (current) lines.push(prefix + current);
		for (const frame of frames) {
			if (total >= LIMIT) break;
			const rect = frame.getBoundingClientRect();
			if (!intersects([rect], clip) || !visibleTextStyle(win.getComputedStyle(frame))) continue;
			const left = rect.left + frame.clientLeft;
			const top = rect.top + frame.clientTop;
			const childClip = {
				left: Math.max(0, clip.left - left), top: Math.max(0, clip.top - top),
				right: Math.min(frame.clientWidth, clip.right - left),
				bottom: Math.min(frame.clientHeight, clip.bottom - top),
			};
			if (childClip.right <= childClip.left || childClip.bottom <= childClip.top) continue;
			try {
				const child = frame.contentDocument;
				if (child?.defaultView) readDocument(child, childClip, '[iframe] ');
			} catch (error) {
				if (error.name !== 'SecurityError') throw error;
			}
		}
	};
	readDocument(document, topClip, '');
"""
_VIEWPORT_BODY = (
	_VIEWPORT_TEXT_BODY
	+ r"""
	const links = [];
	for (const a of document.querySelectorAll('a[href]')) {
		if (links.length >= 200) break;
		if (!/^https?:/i.test(a.href) || !inViewport(a.getClientRects())) continue;
		const text = (a.innerText || a.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
		if (text) links.push({ text: text.slice(0, 300).toWellFormed(), url: a.href });
	}
	const html = document.documentElement;
	const nearestVerticalScroller = (hit) => {
		for (let el = hit; el; el = el.parentElement) {
			if (el === document.scrollingElement || !/^(auto|scroll)$/.test(getComputedStyle(el).overflowY)) continue;
			if (el.scrollHeight - el.clientHeight >= 1) return el;
		}
		return null;
	};
	const centerHit = document.elementFromPoint(vw / 2, vh / 2);
	const centerElement = nearestVerticalScroller(centerHit);
	const scrollAtCenter = centerElement ? [Math.max(0, centerElement.scrollTop),
		Math.max(0, centerElement.scrollHeight - centerElement.clientHeight - centerElement.scrollTop)] : null;
	// Browser Use's native scroll gesture uses the center of the layout viewport, excluding scrollbars.
	const gestureX = (html.clientWidth || vw) / 2, gestureY = (html.clientHeight || vh) / 2;
	const gestureHit = document.elementFromPoint(gestureX, gestureY);
	const gestureCenter = gestureHit === centerHit ? centerElement : nearestVerticalScroller(gestureHit);
	const rootStyle = getComputedStyle(html);
	const overflowFromBody = document.body && rootStyle.overflowX === 'visible' && rootStyle.overflowY === 'visible';
	const rootOverflowY = overflowFromBody ? getComputedStyle(document.body).overflowY : rootStyle.overflowY;
	const centerPath = [];
	for (let el = gestureCenter; el; el = el.parentElement) {
		let index = 0;
		for (let sibling = el.previousElementSibling; sibling; sibling = sibling.previousElementSibling) index++;
		centerPath.push(el.localName + ':' + index);
	}
	let centerEmbedded = false, centerEmbeddedOpaque = false;
	let centerEmbeddedCanScrollDown = false, centerEmbeddedCanScrollUp = false;
	let hit = gestureHit, hitDoc = document, hitX = gestureX, hitY = gestureY;
	for (let depth = 0; hit && depth < 16; depth++) {
		if (hit.shadowRoot) {
			centerEmbedded = centerEmbeddedOpaque = true;
			centerEmbeddedCanScrollDown = centerEmbeddedCanScrollUp = true;
			break;
		}
		if (!hit.matches('iframe,frame')) break;
		centerEmbedded = true;
		let childDoc = null;
		try {
			childDoc = hit.contentDocument;
		} catch (error) {
			if (error.name !== 'SecurityError') throw error;
		}
		if (!childDoc?.defaultView) {
			centerEmbeddedOpaque = true;
			centerEmbeddedCanScrollDown = centerEmbeddedCanScrollUp = true;
			break;
		}
		const rect = hit.getBoundingClientRect();
		if (hit.offsetWidth > 0 && Math.abs(rect.width - hit.offsetWidth) > 2) {
			centerEmbeddedOpaque = true;
			centerEmbeddedCanScrollDown = centerEmbeddedCanScrollUp = true;
			break;
		}
		const fWin = childDoc.defaultView;
		const fHtml = childDoc.documentElement;
		const fRoot = childDoc.scrollingElement || fHtml;
		if (fRoot && (hit.getAttribute('scrolling') || '').toLowerCase() !== 'no') {
			const fHtmlStyle = fHtml ? fWin.getComputedStyle(fHtml) : null;
			const fFromBody = childDoc.body && fHtmlStyle && fHtmlStyle.overflowX === 'visible' && fHtmlStyle.overflowY === 'visible';
			const fOverflowY = fFromBody ? fWin.getComputedStyle(childDoc.body).overflowY : (fHtmlStyle?.overflowY || '');
			if (!/^(hidden|clip)$/.test(fOverflowY)) {
				if (fRoot.scrollTop + fRoot.clientHeight < fRoot.scrollHeight - 2) centerEmbeddedCanScrollDown = true;
				if (fRoot.scrollTop > 2) centerEmbeddedCanScrollUp = true;
			}
		}
		hitX -= rect.left + hit.clientLeft;
		hitY -= rect.top + hit.clientTop;
		hitDoc = childDoc;
		hit = hitDoc.elementFromPoint(hitX, hitY);
		for (let el = hit; el && el !== fRoot; el = el.parentElement) {
			if (el.scrollHeight > el.clientHeight + 2 && /^(auto|scroll|overlay)$/.test(fWin.getComputedStyle(el).overflowY)) {
				if (el.scrollTop + el.clientHeight < el.scrollHeight - 2) centerEmbeddedCanScrollDown = true;
				if (el.scrollTop > 2) centerEmbeddedCanScrollUp = true;
			}
		}
	}
	const centerEmbeddedScrollable = centerEmbeddedCanScrollDown || centerEmbeddedCanScrollUp;
	const scrollDiagnostics = {rootOverflowY, centerY: gestureCenter?.scrollTop ?? null,
		centerMatchesCandidate: gestureCenter === centerElement,
		centerPath: gestureCenter ? centerPath.reverse().join('/') : null,
		centerEmbedded, centerEmbeddedOpaque, centerEmbeddedScrollable,
		centerEmbeddedCanScrollDown, centerEmbeddedCanScrollUp};
	const viewport = {centerScroll: scrollAtCenter, url: location.href, title: document.title.toWellFormed(), document: performance.timeOrigin,
		scroll: [scrollX, scrollY], text: lines.join('\n').slice(0, LIMIT).toWellFormed(), links, viewport: {width: vw, height: vh},
		scrollDiagnostics};
"""
)
VISIBLE_TEXT_SCRIPT = _VIEWPORT_BODY + 'return viewport; })()'
_VIEWPORT_WITH_REGIONS = (
	_VIEWPORT_BODY
	+ scroll_regions.OBSERVE_JS
	+ 'return [JSON.stringify({...viewport, regions}), centerElement, ...regionNodes]; })()'
)


_CROSS_ORIGIN_EDITOR_TEXT = (
	"""function(clip, limit) {
		if (!this.isConnected || this.ownerDocument.defaultView !== window) return '';
		try {
			void window.top.document;
			return '';
		} catch (error) {
			if (error.name !== 'SecurityError') throw error;
		}
		return """
	+ _VIEWPORT_TEXT_BODY
	+ r"""return lines.join('\n').slice(0, LIMIT).toWellFormed(); })(clip, limit, false);
	}"""
)


async def _legacy_viewport(cdp) -> dict:
	result = await cdp.cdp_client.send.Runtime.evaluate(
		params={'expression': VISIBLE_TEXT_SCRIPT, 'returnByValue': True}, session_id=cdp.session_id
	)
	value = result['result'].get('value')
	if not isinstance(value, dict) or 'text' not in value:
		raise ValueError('Invalid viewport response')
	return {**value, 'target_id': cdp.target_id}


async def read_visible_text(browser_session: BrowserSession, *, include_regions: bool = True) -> dict[str, Any]:
	"""Read visible text, including same-origin frames, and top-level links in one CDP request."""
	try:
		cdp = await browser_session.get_or_create_cdp_session()
		if not include_regions:
			return await _legacy_viewport(cdp)
		try:
			result = await cdp.cdp_client.send.Runtime.evaluate(
				params={
					'expression': _VIEWPORT_WITH_REGIONS,
					'serializationOptions': {'serialization': 'deep', 'maxDepth': 2, 'additionalParameters': {'maxNodeDepth': 0}},
				},
				session_id=cdp.session_id,
			)
		except Exception as exc:
			message = str(exc).lower()
			if any(name in message for name in ('serializationoptions', 'maxnodedepth')) and any(
				word in message for word in ('invalid', 'unknown', 'unsupported', 'not found', 'unrecognized')
			):
				return await _legacy_viewport(cdp)
			raise
		remote = result['result']
		try:
			items = remote.get('deepSerializedValue', {}).get('value', [])
			if items and 'exceptionDetails' not in result:
				value = json.loads(items[0]['value'])
				center = items[1].get('value') or {}
				value['centerBackendNodeId'] = center.get('backendNodeId')
				for region, item in zip(value['regions'], items[2:], strict=True):
					region['backendNodeId'] = (item.get('value') or {}).get('backendNodeId')
				return {**value, 'target_id': cdp.target_id}
		finally:
			if object_id := remote.get('objectId'):
				await cdp.cdp_client.send.Runtime.releaseObject(params={'objectId': object_id}, session_id=cdp.session_id)
		if 'exceptionDetails' not in result and 'deepSerializedValue' not in remote:
			# Older endpoints ignore the serialization option and return an ordinary array handle.
			return await _legacy_viewport(cdp)
		logger.debug('Could not read viewport: %s', result.get('exceptionDetails', {}).get('text'))
	except Exception as exc:
		logger.debug('Could not read viewport: %s', exc)
	return {'text': '', 'links': [], 'viewport': {'width': 0, 'height': 0}, 'url': '', 'title': ''}


def _center_scroll_pair(view: dict) -> tuple | list | None:
	center = view.get('centerScroll')
	return center if isinstance(center, (tuple, list)) and len(center) >= 2 else None


def _alignment(view: dict) -> dict:
	# The PR5 fields include the document identity. Only a region's node identity and scroll position
	# affect this comparison; labels, lazy-loaded dimensions and moving boxes can change independently.
	stable = {k: v for k, v in view.items() if k not in ('regions', 'scrollDiagnostics')}
	if (center := _center_scroll_pair(view)) is not None:
		# Preserve None vs int while stripping scrollHeight-dependent remaining distance (center[1]).
		stable['centerScroll'] = center[0]
	stable['regions'] = [(r['backendNodeId'], r['scrollTop']) for r in view.get('regions', []) if r.get('backendNodeId')]
	return stable


@dataclass(kw_only=True)
class UnalignedState(BrowserStateSummary):
	"""The two rejected comparisons belong to this exact failed observation."""

	alignment_attempts: list[dict[str, Any]]


def _alignment_attempt(attempt: int, before: dict, after: dict, summary_url: str) -> dict[str, Any]:
	old, new = _alignment(before), _alignment(after)
	components = sorted(
		k for k in old.keys() | new.keys() if k != 'regions' and (k not in old or k not in new or old[k] != new[k])
	)
	if ('url' not in components) and (not after.get('url') or (summary_url and summary_url != after['url'])):
		components.append('url')
	old_regions = {r['backendNodeId']: r for r in before.get('regions', []) if r.get('backendNodeId')}
	new_regions = {r['backendNodeId']: r for r in after.get('regions', []) if r.get('backendNodeId')}
	same_document = before.get('document') == after.get('document') and before.get('target_id') == after.get('target_id')
	if list(old_regions) != list(new_regions) or ((old_regions or new_regions) and not same_document):
		components.append('regions.identity')
	shared = old_regions.keys() & new_regions.keys() if same_document else set()
	ignored = []
	old_center, new_center = _center_scroll_pair(before), _center_scroll_pair(after)
	if (
		same_document
		and before.get('centerBackendNodeId') == after.get('centerBackendNodeId')
		and old_center is not None
		and new_center is not None
		and old_center[0] == new_center[0]
		and old_center[1] != new_center[1]
	):
		ignored.append('centerScroll.size')
	for name, keys in [
		('regions.scroll', ('scrollTop',)),
		('regions.name', ('name',)),
		('regions.size', ('scrollHeight', 'clientHeight')),
	]:
		if any(old_regions[node].get(k) != new_regions[node].get(k) for node in shared for k in keys):
			(components if name == 'regions.scroll' else ignored).append(name)
	removed = added = 0
	if 'text' in components:
		diff = SequenceMatcher(None, before.get('text', '').splitlines(), after.get('text', '').splitlines())
		for operation, i, j, k, end in diff.get_opcodes():
			if operation != 'equal':
				removed += j - i
				added += end - k
	result = {
		'attempt': attempt,
		'components': components,
		'ignored_components': ignored,
		'text': {'before_changed_lines': removed, 'after_changed_lines': added},
	}
	if 'centerScroll' in components or 'centerScroll.size' in ignored:
		result['center_scroll'] = {'before': before.get('centerScroll'), 'after': after.get('centerScroll')}
	return result


def _safe_links_equivalent(before_links: list[Any], after_links: list[Any]) -> bool:
	"""Allow link drift only when exact URLs match and link text differs solely in digits."""
	if len(before_links) != len(after_links):
		return False
	for old_link, new_link in zip(before_links, after_links, strict=True):
		if not isinstance(old_link, dict) or not isinstance(new_link, dict):
			return False
		if old_link.get('url') != new_link.get('url'):
			return False
		old_txt = re.sub(r'\d+', '#', str(old_link.get('text', '')))
		new_txt = re.sub(r'\d+', '#', str(new_link.get('text', '')))
		if old_txt != new_txt:
			return False
	return True


_LETTER_OR_CJK = re.compile(r'[A-Za-z\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]')
_TITLE_COUNTER_PREFIX = re.compile(r'^\s*[(\[（【]\s*\d+\+?\s*[)\]）】]\s*(.+)$')


def _has_meaningful_text(text: str) -> bool:
	return any(_LETTER_OR_CJK.search(line) is not None for line in progress_lines(text))


def _safe_title_drift(before_title: str, after_title: str) -> bool:
	"""Allow title drift only for badge counter prefixes or genuine cyclic marquees."""
	a = ' '.join(before_title.split())
	b = ' '.join(after_title.split())
	if a == b:
		return True
	if not a or not b:
		return False
	ma = _TITLE_COUNTER_PREFIX.match(a)
	mb = _TITLE_COUNTER_PREFIX.match(b)
	if ma or mb:
		base_a = ma.group(1).strip() if ma else a
		base_b = mb.group(1).strip() if mb else b
		if base_a == base_b and _LETTER_OR_CJK.search(base_a) is not None:
			return True
	if min(len(a), len(b)) < 6 or len(_LETTER_OR_CJK.findall(a)) < 3:
		return False
	a_words, b_words = a.split(), b.split()
	if len(a_words) == 2 and a_words[::-1] == b_words:
		return False
	if len(a) == len(b):
		return b in (a + a) or f'{b} ' in f'{a} ' * 2
	if abs(len(a) - len(b)) == 1:
		short, long = (a, b) if len(a) < len(b) else (b, a)
		return long in f'{short} ' * 2
	return False


def _counter_only_text_drift(before: dict, after: dict, comparison: dict) -> bool:
	"""Allow enforce-mode alignment when only digits/timers/safe title marquees changed without structural drift."""
	if not before.get('target_id') or before.get('document') is None:
		return False
	comps = set(comparison['components'])
	if not comps or comps - {'text', 'links', 'title'}:
		return False
	if 'text' in comps and progress_lines(before.get('text', '')) != progress_lines(after.get('text', '')):
		return False
	if 'links' in comps and not _safe_links_equivalent(before.get('links') or [], after.get('links') or []):
		return False
	if 'title' in comps and (
		not _has_meaningful_text(str(before.get('text', '')))
		or not _safe_title_drift(str(before.get('title', '')), str(after.get('title', '')))
	):
		return False
	return True


def _minor_alignment_drift(before: dict, after: dict, comparison: dict) -> bool:
	if not before.get('target_id') or before.get('document') is None:
		return False
	if set(comparison['components']) - {'links', 'text', 'scroll', 'regions.identity', 'regions.scroll', 'centerScroll'}:
		return False
	if 'centerScroll' in comparison['components']:
		old_center, new_center = _center_scroll_pair(before), _center_scroll_pair(after)
		if (
			before.get('centerBackendNodeId') != after.get('centerBackendNodeId')
			or old_center is None
			or new_center is None
			or type(old_center[0]) not in (int, float)
			or type(new_center[0]) not in (int, float)
			or not (abs(old_center[0] - new_center[0]) <= 100)
		):
			return False
	for old, new in zip(before.get('scroll', (0, 0)), after.get('scroll', (0, 0)), strict=True):
		if abs(old - new) > 100:
			return False
	old_positions = {r['backendNodeId']: r['scrollTop'] for r in before.get('regions', []) if r.get('backendNodeId')}
	if any(
		abs(r['scrollTop'] - old_positions[r['backendNodeId']]) > 100
		for r in after.get('regions', [])
		if r.get('backendNodeId') in old_positions
	):
		return False
	old_line_count = len(before.get('text', '').splitlines())
	line_limit = max(10, int(0.2 * old_line_count))
	return max(comparison['text'].values()) <= line_limit


def viewport_aligned(before: dict[str, Any] | None, after: dict[str, Any] | None) -> bool:
	"""Return True when two viewport snapshots represent the same aligned page state."""
	if not before or not after:
		return False
	if not before.get('url') or not after.get('url') or not before.get('target_id'):
		return False
	if before.get('target_id') != after.get('target_id'):
		return False
	if _alignment(before) == _alignment(after):
		return True
	comparison = _alignment_attempt(1, before, after, after.get('url', ''))
	return _counter_only_text_drift(before, after, comparison)


async def capture_aligned_state(
	browser: BrowserSession,
	*,
	include_recent_events: bool,
	include_regions: bool = True,
	include_screenshot: bool = True,
	alignment_mode: CheckMode = 'enforce',
	screenshot_format: Literal['png', 'jpeg'] = 'png',
	screenshot_quality: int | None = None,
) -> BrowserStateSummary:
	"""Bracket the native DOM capture with viewport reads to catch navigation and delayed content."""
	read = read_visible_text if include_regions else partial(read_visible_text, include_regions=False)
	before = await read(browser)
	rejected: list[dict[str, Any]] = []
	for attempt in range(1, 3):
		summary_kwargs: dict[str, Any] = {
			'include_screenshot': include_screenshot,
			'include_recent_events': include_recent_events,
		}
		if include_screenshot and screenshot_format != 'png':
			summary_kwargs['screenshot_format'] = screenshot_format
			if screenshot_quality is not None:
				summary_kwargs['screenshot_quality'] = screenshot_quality
		summary = await browser.get_browser_state_summary(**_supported_kwargs(browser.get_browser_state_summary, summary_kwargs))
		after = await read(browser)
		matches_url = not summary.url or summary.url == after['url']
		summary.jev_alignment_drift = None
		summary.jev_screenshot_deferred = not include_screenshot
		if matches_url and after['url'] and _alignment(before) == _alignment(after):
			summary.jev_viewport = after
			return summary
		comparison = _alignment_attempt(attempt, before, after, summary.url)
		safe_counter = matches_url and after['url'] and _counter_only_text_drift(before, after, comparison)
		if safe_counter and (
			subgoal_progress_lines(before.get('text', '')) != subgoal_progress_lines(after.get('text', ''))
			or _mask_live_title(str(before.get('title', ''))) != _mask_live_title(str(after.get('title', '')))
		):
			comparison['unmasked_numeric_drift'] = True
		minor = alignment_mode != 'enforce' and _minor_alignment_drift(before, after, comparison)
		if safe_counter or minor:
			summary.jev_viewport = after
			summary.jev_alignment_drift = comparison
			if not safe_counter and alignment_mode != 'enforce' and set(comparison['components']) - {'links'}:
				summary.screenshot = None
				summary.jev_screenshot_deferred = True
			return summary
		rejected.append(comparison)
		if (
			attempt == 1
			and before.get('target_id')
			and before.get('target_id') == after.get('target_id')
			and before.get('document') is not None
			and before.get('document') == after.get('document')
			and before.get('url')
			and before.get('url') == after.get('url')
		):
			await asyncio.sleep(0.25)
			before = await read(browser)
		else:
			before = after

	# These selectors must not survive a capture made across two versions of the page.
	browser.update_cached_selector_map({})
	detail = 'Page changed while taking its DOM snapshot. Observe again before choosing an element.'
	data = {f.name: getattr(summary, f.name) for f in fields(BrowserStateSummary)}
	data.update(
		dom_state=SerializedDOMState(_root=None, selector_map={}),
		screenshot=None,
		url=after['url'] or summary.url,
		title=after['title'] or summary.title,
		state_error=summary.state_error or detail,
		jev_viewport=None,
		jev_screenshot_deferred=False,
	)
	return UnalignedState(**data, alignment_attempts=rejected)


def _deferred_screenshot_aligned(viewport: dict[str, Any], sample: dict[str, Any]) -> bool:
	if _alignment(sample) == _alignment(viewport):
		return True
	comparison = _alignment_attempt(1, viewport, sample, viewport.get('url', ''))
	return bool(sample.get('url')) and _counter_only_text_drift(viewport, sample, comparison)


async def capture_deferred_screenshot(
	browser: BrowserSession,
	summary: BrowserStateSummary,
	*,
	include_regions: bool,
	screenshot_format: Literal['png', 'jpeg'] = 'png',
	screenshot_quality: int | None = None,
) -> str | None:
	viewport = summary.jev_viewport
	if viewport is None or summary.state_error or not viewport.get('target_id'):
		return None
	if viewport['target_id'] != browser.agent_focus_target_id:
		return None
	before = await read_visible_text(browser, include_regions=include_regions)
	if not _deferred_screenshot_aligned(viewport, before):
		return None
	screenshot_kwargs = {'format': screenshot_format, 'quality': screenshot_quality} if screenshot_format != 'png' else {}
	image = await browser.take_screenshot(**_supported_kwargs(browser.take_screenshot, screenshot_kwargs))
	after = await read_visible_text(browser, include_regions=include_regions)
	if not _deferred_screenshot_aligned(viewport, after):
		return None
	return b64encode(image).decode('ascii')


def captured_document(summary: BrowserStateSummary | None) -> tuple[str, float, str] | None:
	viewport = summary.jev_viewport if summary else None
	if viewport and (target := viewport.get('target_id')) and type(viewport.get('document')) in (int, float):
		return target, viewport['document'], viewport['url']
	return None


async def click_location(
	browser: BrowserSession, node: EnhancedDOMTreeNode, document: tuple[str, float, str]
) -> tuple[float, float, int] | None:
	"""Resolve the regular native click point without scrolling, focusing, or dispatching input."""
	target, epoch, url = document
	if browser.agent_focus_target_id != target or node.target_id != target:
		return None
	try:
		cdp = await browser.get_or_create_cdp_session(target, focus=False)
		send, session_id = cdp.cdp_client.send, cdp.session_id
		rect = await browser.get_element_coordinates(node.backend_node_id, cdp)
		if not rect or rect.width <= 0 or rect.height <= 0:
			return None
		x, y = rect.x + rect.width / 2, rect.y + rect.height / 2
		if not (isfinite(x) and isfinite(y) and rect.x >= 0 and rect.y >= 0):
			return None
		object_id = (await send.DOM.resolveNode(params={'backendNodeId': node.backend_node_id}, session_id=session_id))[
			'object'
		].get('objectId')
		if not object_id:
			return None
		try:
			tested = await send.Runtime.callFunctionOn(
				params={
					'objectId': object_id,
					'functionDeclaration': """function(x, y, right, bottom) {
						if (!this.isConnected || this.getRootNode() !== document || right > innerWidth || bottom > innerHeight)
							return null;
						const hit = document.elementFromPoint(x, y);
						return hit && this.contains(hit) ? [performance.timeOrigin, location.href] : null;
					}""",
					'arguments': [{'value': v} for v in (x, y, rect.x + rect.width, rect.y + rect.height)],
					'returnByValue': True,
				},
				session_id=session_id,
			)
			if tested['result'].get('value') != [epoch, url]:
				return None
			hit = await send.DOM.getNodeForLocation(params={'x': int(x), 'y': int(y)}, session_id=session_id)
			if browser.agent_focus_target_id != target or (node.frame_id and hit.get('frameId') != node.frame_id):
				return None
			return x, y, hit['backendNodeId']
		finally:
			await send.Runtime.releaseObject(params={'objectId': object_id}, session_id=session_id)
	except Exception as exc:
		logger.debug('Could not verify native click location for node %s: %s', node.backend_node_id, exc)
		return None


async def _read_node_value(
	browser: BrowserSession, node: EnhancedDOMTreeNode, function: str, arguments: list | None = None
) -> str | None:
	"""Read a live node in the CDP session that owns its backend ID."""
	try:
		cdp = await browser.cdp_client_for_node(node)
		send, session_id = cdp.cdp_client.send, cdp.session_id
		resolved = await send.DOM.resolveNode(params={'backendNodeId': node.backend_node_id}, session_id=session_id)
		object_id = resolved['object'].get('objectId')
		if not object_id:
			return None
		try:
			result = await send.Runtime.callFunctionOn(
				params={
					'objectId': object_id,
					'functionDeclaration': function,
					'arguments': arguments or [],
					'returnByValue': True,
				},
				session_id=session_id,
			)
			value = result['result'].get('value')
			return value if isinstance(value, str) and 'exceptionDetails' not in result else None
		finally:
			await send.Runtime.releaseObject(params={'objectId': object_id}, session_id=session_id)
	except Exception as exc:
		logger.debug('Could not read live text for node %s: %s', node.backend_node_id, type(exc).__name__)
		return None


async def paste_empty_editor(browser: BrowserSession, node: EnhancedDOMTreeNode, blocks: list[TextBlock]) -> bool:
	"""Use the editor's paste handler. Never touch the system clipboard or replace existing content."""
	result = await _read_node_value(
		browser,
		node,
		r"""function(blocks) {
			const doc = this.ownerDocument, win = doc.defaultView;
			const empty = () => this.isConnected && this.isContentEditable && !this.parentElement?.isContentEditable &&
				!this.textContent.replace(/[\u200b\ufeff]/g, '') &&
				!this.querySelector('img,video,audio,canvas,iframe,table,hr,[contenteditable="false"]');
			if (!empty()) return '';
			const fragment = doc.createElement('div'), lines = [];
			let list = null;
			for (const block of blocks) {
				const tag = block.kind === 'bullet' ? 'ul' : block.kind === 'number' ? 'ol' : null;
				if (!tag) list = null;
				else if (list?.localName !== tag) {
					list = doc.createElement(tag);
					fragment.append(list);
				}
				const row = doc.createElement(list ? 'li' : 'p');
				for (const span of block.spans) {
					let parent = row;
					if (span.color || span.font_size_pt || span.font_family) {
						parent = parent.appendChild(doc.createElement('span'));
						if (span.color) parent.style.color = span.color;
						if (span.font_size_pt) parent.style.fontSize = span.font_size_pt + 'pt';
						if (span.font_family) parent.style.fontFamily = '"' + span.font_family + '"';
					}
					for (const tag of [span.bold && 'strong', span.italic && 'em']) {
						if (tag) parent = parent.appendChild(doc.createElement(tag));
					}
					parent.append(doc.createTextNode(span.text));
				}
				lines.push(row.textContent);
				(list || fragment).append(row);
			}
			const data = new win.DataTransfer();
			data.setData('text/plain', lines.join('\n'));
			data.setData('text/html', fragment.innerHTML);
			this.focus({preventScroll:true});
			if (!empty() || doc.activeElement !== this) return '';
			const event = new win.ClipboardEvent('paste', {clipboardData:data, bubbles:true, cancelable:true});
			this.dispatchEvent(event);
			return event.defaultPrevented || this.textContent.trim() ? 'sent' : '';
		}""",
		[{'value': [block.model_dump() for block in blocks]}],
	)
	return result == 'sent'


async def read_formatted_input(
	browser: BrowserSession, node: EnhancedDOMTreeNode, blocks: list[TextBlock]
) -> tuple[str | None, bool]:
	"""Check the rendered runs on the original target, including editors that split or merge spans."""
	raw = await _read_node_value(
		browser,
		node,
		r"""function(blocks) {
			if (!this.isConnected) return null;
			const doc = this.ownerDocument, win = doc.defaultView;
			const clean = s => s.replace(/[\s\u200b-\u200d\ufeff]/g, '');
			const walker = doc.createTreeWalker(this, win.NodeFilter.SHOW_TEXT);
			const probe = doc.createElement('span');
			let node, text = '', offset = 0, style;
			const matches = () => {
				for (const block of blocks) {
					let item = null;
					for (const span of block.spans) {
						const expected = clean(span.text);
						if (span.color) probe.style.color = span.color;
						for (let pos = 0; pos < expected.length;) {
							while (offset === text.length) {
								node = walker.nextNode();
								if (!node) return false;
								text = clean(node.data);
								offset = 0;
								style = win.getComputedStyle(node.parentElement);
							}
							const count = Math.min(text.length - offset, expected.length - pos);
							if (text.slice(offset, offset + count) !== expected.slice(pos, pos + count)) return false;
							if (span.bold && !(parseInt(style.fontWeight, 10) >= 600)) return false;
							if (span.italic && !/^(italic|oblique)/.test(style.fontStyle)) return false;
							if (span.color && style.color !== probe.style.color) return false;
							if (span.font_size_pt && Math.abs(parseFloat(style.fontSize) - span.font_size_pt * 4 / 3) > 0.05) return false;
							const font = style.fontFamily.split(',')[0].replace(/["']/g, '').trim();
							if (span.font_family && font.toLowerCase() !== span.font_family.trim().toLowerCase()) return false;
							if (block.kind !== 'paragraph') {
								const li = node.parentElement.closest('li');
								if (!li || !this.contains(li) || (item && item !== li)) return false;
								if (li.parentElement?.localName !== (block.kind === 'bullet' ? 'ul' : 'ol')) return false;
								item = li;
							}
							pos += count;
							offset += count;
						}
					}
				}
				return true;
			};
			return JSON.stringify([this.innerText, matches()]);
		}""",
		[{'value': [block.model_dump() for block in blocks]}],
	)
	if not raw:
		return None, False
	text, matched = json.loads(raw)
	return text, matched


async def typed_target_value(browser: BrowserSession, node: EnhancedDOMTreeNode) -> str | None:
	"""Read the target itself, even when input moved focus elsewhere."""
	return await _read_node_value(
		browser,
		node,
		"""function() {
			if (!this.isConnected) return null;
			return typeof this.value === 'string' ? this.value : this.innerText;
		}""",
	)


_RGB_RE = re.compile(r'rgba?\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)(?:\s*,\s*(\d*\.?\d+))?\s*\)')
_HEX_RE = re.compile(r'#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b')
_BG_STYLE_RE = re.compile(r'background(?:-color)?\s*:\s*([^;]+)', re.IGNORECASE)


def _parse_css_rgb(raw: str | None) -> tuple[int, int, int] | None:
	if not raw:
		return None
	text = raw.strip().lower()
	if not text or text in {'transparent', 'none', 'inherit', 'initial', 'unset'}:
		return None
	if m := _RGB_RE.search(text):
		alpha = float(m.group(4)) if m.group(4) is not None else 1.0
		if alpha <= 0.05:
			return None
		r, g, b = (max(0, min(255, int(round(float(m.group(i)))))) for i in (1, 2, 3))
		return r, g, b
	if m := _HEX_RE.search(text):
		h = m.group(1)
		if len(h) == 3:
			h = ''.join(ch * 2 for ch in h)
		return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
	return None


def _rgb_color_name(r: int, g: int, b: int) -> str:
	h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
	if v < 0.14:
		return 'black'
	if s < 0.12:
		return 'white' if v > 0.90 else 'gray'
	deg = h * 360.0
	if deg < 14 or deg >= 345:
		return 'pink' if v > 0.75 and s < 0.45 else 'red'
	if deg < 44:
		return 'brown' if v < 0.48 else 'orange'
	if deg < 70:
		return 'olive' if v < 0.45 else 'yellow'
	if deg < 165:
		return 'green'
	if deg < 200:
		return 'cyan'
	if deg < 258:
		return 'blue'
	if deg < 305:
		return 'purple'
	return 'pink' if v > 0.65 else 'magenta'


async def read_rich_text_format(browser: BrowserSession, node: EnhancedDOMTreeNode) -> str | None:
	"""Read a concise, bounded summary of active caret style, inline formatting runs, links, lists, tables, and images."""
	raw = await _read_node_value(
		browser,
		node,
		"""function() {
			if (!this.isConnected) return null;
			const root = this;
			const doc = root.ownerDocument || document;
			const win = doc.defaultView || window;
			const rootStyle = win.getComputedStyle(root);
			const rootColor = rootStyle.color || '';
			const rootBg = rootStyle.backgroundColor || '';
			const rootSize = rootStyle.fontSize || '';
			const rootFont = (rootStyle.fontFamily || '').split(',')[0].replace(/['"]/g, '').trim();
			const isTransparent = (c) => !c || c === 'transparent' || /rgba\\([^)]*,\\s*0(?:\\.0+)?\\s*\\)/.test(c);
			const walker = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT);
			const runs = [];
			let visited = 0;
			let totalChars = 0;
			while (visited < 140 && totalChars < 320) {
				const tn = walker.nextNode();
				if (!tn) break;
				visited += 1;
				const txt = (tn.nodeValue || '').replace(/[\\u200b-\\u200d\\ufeff]/g, '').replace(/\\s+/g, ' ').trim();
				if (!txt) continue;
				const el = tn.parentElement;
				if (!el) continue;
				if (el.closest('[contenteditable="false"],[aria-hidden="true"]')) continue;
				const cs = win.getComputedStyle(el);
				if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') continue;
				const fw = parseInt(cs.fontWeight, 10);
				const bold = !isNaN(fw) ? fw >= 600 : (cs.fontWeight === 'bold' || (cs.fontWeight !== 'normal' && Boolean(el.closest('b, strong'))));
				const italic = cs.fontStyle ? /^(italic|oblique)/i.test(cs.fontStyle) : Boolean(el.closest('i, em'));
				const deco = (cs.textDecorationLine || cs.textDecoration || '').toLowerCase();
				const underline = deco.includes('underline') || Boolean(el.closest('u'));
				const strike = deco.includes('line-through') || Boolean(el.closest('s, del, strike'));
				const color = cs.color && cs.color !== rootColor ? cs.color : '';
				const bg = cs.backgroundColor && !isTransparent(cs.backgroundColor) && cs.backgroundColor !== rootBg ? cs.backgroundColor : '';
				const size = cs.fontSize && cs.fontSize !== rootSize ? cs.fontSize : '';
				const ff = (cs.fontFamily || '').split(',')[0].replace(/['"]/g, '').trim();
				const font = ff && ff !== rootFont ? ff : '';
				const anchor = el.closest('a[href]');
				const link = anchor ? (anchor.getAttribute('href') || '').trim().slice(0, 80) : '';
				const headingEl = el.closest('h1, h2, h3, h4, h5, h6');
				const heading = headingEl ? headingEl.tagName.toLowerCase() : '';
				const inList = Boolean(el.closest('li'));
				if (inList && !bold && !italic && !underline && !strike && !color && !bg && !size && !font && !link && !heading) continue;
				const last = runs[runs.length - 1];
				if (last && last.b === bold && last.i === italic && last.u === underline && last.st === strike && last.c === color && last.bg === bg && last.s === size && last.f === font && last.l === link && last.h === heading) {
					last.t += txt;
				} else {
					runs.push({b: bold, i: italic, u: underline, st: strike, c: color, bg, s: size, f: font, l: link, h: heading, t: txt});
				}
				totalChars += txt.length;
			}
			const ul = Array.from(root.querySelectorAll('ul li')).map(li => (li.innerText || '').trim()).filter(Boolean).slice(0, 6);
			const ol = Array.from(root.querySelectorAll('ol li')).map(li => (li.innerText || '').trim()).filter(Boolean).slice(0, 6);
			const tables = Array.from(root.querySelectorAll('table')).slice(0, 3).map(tb => {
				const rows = tb.querySelectorAll('tr');
				const cols = rows.length ? Math.max(...Array.from(rows).map(r => r.querySelectorAll('td,th').length)) : 0;
				return [rows.length, cols];
			});
			const imgs = root.querySelectorAll('img').length;
			let caret = null;
			try {
				const sel = doc.getSelection();
				if (sel && sel.rangeCount > 0 && sel.anchorNode && root.contains(sel.anchorNode)) {
					const ancestor = sel.anchorNode.nodeType === Node.ELEMENT_NODE ? sel.anchorNode : sel.anchorNode.parentElement;
					if (ancestor) {
						const cs = win.getComputedStyle(ancestor);
						const qState = (cmd) => { try { return Boolean(doc.queryCommandState(cmd)); } catch { return false; } };
						const qVal = (cmd) => { try { return String(doc.queryCommandValue(cmd) || '').trim(); } catch { return ''; } };
						const fw = parseInt(cs.fontWeight, 10);
						const cb = qState('bold') || (!isNaN(fw) && fw >= 600) || cs.fontWeight === 'bold';
						const ci = qState('italic') || cs.fontStyle === 'italic' || cs.fontStyle === 'oblique';
						const cu = qState('underline') || (cs.textDecorationLine || '').includes('underline');
						const cst = qState('strikeThrough') || (cs.textDecorationLine || '').includes('line-through');
						const qColor = qVal('foreColor');
						const cc = (qColor && qColor !== rootColor) ? qColor : (cs.color && cs.color !== rootColor ? cs.color : '');
						const csize = cs.fontSize && cs.fontSize !== rootSize ? cs.fontSize : '';
						const cff = (cs.fontFamily || '').split(',')[0].replace(/['"]/g, '').trim();
						const cfont = cff && cff !== rootFont ? cff : '';
						if (cb || ci || cu || cst || cc || csize || cfont) {
							caret = {b: cb, i: ci, u: cu, st: cst, c: cc, s: csize, f: cfont};
						}
					}
				}
			} catch {}
			return JSON.stringify({runs: runs.slice(0, 8), ul, ol, tables, imgs, caret});
		}""",
	)
	if not raw:
		return None
	try:
		data = json.loads(raw)
	except ValueError:
		return None
	runs = data.get('runs') or []
	ul = data.get('ul') or []
	ol = data.get('ol') or []
	tables = data.get('tables') or []
	imgs = int(data.get('imgs') or 0)
	caret = data.get('caret')
	has_styled = any(
		r.get('b')
		or r.get('i')
		or r.get('u')
		or r.get('st')
		or r.get('c')
		or r.get('bg')
		or r.get('s')
		or r.get('f')
		or r.get('l')
		or r.get('h')
		for r in runs
	)
	if not has_styled and not ul and not ol and not tables and not imgs and not caret:
		return None
	parts: list[str] = []
	if isinstance(caret, dict):
		ctags: list[str] = []
		if caret.get('b'):
			ctags.append('bold')
		if caret.get('i'):
			ctags.append('italic')
		if caret.get('u'):
			ctags.append('underline')
		if caret.get('st'):
			ctags.append('strike')
		if caret.get('c'):
			rgb = _parse_css_rgb(str(caret['c']))
			ctags.append(f'color={_rgb_color_name(*rgb)}' if rgb else f'color={caret["c"]}')
		if caret.get('s'):
			ctags.append(f'size={caret["s"]}')
		if caret.get('f'):
			ctags.append(f'font={_short(str(caret["f"]), 24)}')
		if ctags:
			parts.append(f'caret=[{"+".join(ctags)}]')
	for run in runs:
		tags: list[str] = []
		if run.get('h'):
			tags.append(str(run['h']))
		if run.get('b'):
			tags.append('bold')
		if run.get('i'):
			tags.append('italic')
		if run.get('u'):
			tags.append('underline')
		if run.get('st'):
			tags.append('strike')
		if run.get('c'):
			rgb = _parse_css_rgb(run['c'])
			tags.append(f'color={_rgb_color_name(*rgb)}' if rgb else f'color={run["c"]}')
		if run.get('bg'):
			rgb = _parse_css_rgb(run['bg'])
			tags.append(f'bg={_rgb_color_name(*rgb)}' if rgb else f'bg={run["bg"]}')
		if run.get('s'):
			tags.append(f'size={run["s"]}')
		if run.get('f'):
			tags.append(f'font={_short(str(run["f"]), 24)}')
		if run.get('l'):
			tags.append(f'link={_short(str(run["l"]), 40)}')
		label = '+'.join(tags) if tags else 'plain'
		text = _short(str(run.get('t') or ''), 60)
		if text:
			parts.append(f'{label}="{text}"')
	if ul:
		items = ', '.join(f'"{_short(item, 30)}"' for item in ul)
		parts.append(f'unordered_list({len(ul)})=[{items}]')
	if ol:
		items = ', '.join(f'"{_short(item, 30)}"' for item in ol)
		parts.append(f'ordered_list({len(ol)})=[{items}]')
	if tables:
		parts.append('tables=[' + ', '.join(f'{r}x{c}' for r, c in tables) + ']')
	if imgs:
		parts.append(f'images={imgs}')
	return '; '.join(parts)[:420] or None


def is_date_range_input(node: EnhancedDOMTreeNode) -> bool:
	"""Two-input range editors (e.g. Element-Plus daterange) should not be blurred between start and end."""
	return 'el-range-input' in node.attributes.get('class', '').split() or any(
		{'el-range-input', 'el-range-editor'}.intersection(parent.attributes.get('class', '').split())
		for parent in _control_ancestors(node)
	)


def is_date_input(node: EnhancedDOMTreeNode) -> bool:
	if node.tag_name != 'input':
		return False
	kind = node.attributes.get('type', 'text').lower()
	return kind in {'date', 'datetime-local'} or (
		kind == 'text'
		and any(
			{'el-date-editor', 'el-range-input'}.intersection(parent.attributes.get('class', '').split())
			for parent in _control_ancestors(node)
		)
	)


def same_document_instance(a: tuple[str, float, str], b: tuple[str, float, str]) -> bool:
	"""Check whether two captured document tokens refer to the same live DOM document (invariant to SPA hash/query changes)."""
	if a[:2] != b[:2]:
		return False
	pa, pb = urlsplit(a[2]), urlsplit(b[2])
	return (pa.scheme.lower(), pa.netloc.lower(), pa.path) == (pb.scheme.lower(), pb.netloc.lower(), pb.path)


async def same_live_document(browser: BrowserSession, document: tuple[str, float, str]) -> bool:
	"""Verify the live focused tab still hosts the same document instance independent of snapshot alignment."""
	target, epoch, url = document
	if browser.agent_focus_target_id != target:
		return False
	try:
		tab = await browser.get_or_create_cdp_session(target, focus=False)
		page = await tab.cdp_client.send.Runtime.evaluate(
			params={'expression': '[performance.timeOrigin, location.href]', 'returnByValue': True}, session_id=tab.session_id
		)
		val = page['result'].get('value')
		if not isinstance(val, list) or len(val) != 2 or not isinstance(val[1], str):
			return False
		return same_document_instance(document, (target, val[0], val[1]))
	except Exception as exc:
		logger.debug('Could not verify live document for target %s: %s', target, exc)
		return False


async def commit_date_input(browser: BrowserSession, node: EnhancedDOMTreeNode, document: tuple[str, float, str]) -> bool:
	if not await still_focused(browser, node, document):
		return False
	try:
		cdp = await browser.cdp_client_for_node(node)
		send, session_id = cdp.cdp_client.send, cdp.session_id
		object_id = (await send.DOM.resolveNode(params={'backendNodeId': node.backend_node_id}, session_id=session_id))[
			'object'
		].get('objectId')
		if not object_id:
			return False
		cleanup = None
		try:
			result = await send.Runtime.callFunctionOn(
				params={
					'objectId': object_id,
					'functionDeclaration': """function() {
						if (!this.isConnected || this.ownerDocument.activeElement !== this) return null;
						const view = this.ownerDocument.defaultView;
						const form = this.form;
						// Keep the date control's key event, but suppress implicit form submission.
						const preventSubmit = event => {
							if (event.target === form) {
								event.preventDefault();
								event.stopImmediatePropagation();
							}
						};
						view.addEventListener('submit', preventSubmit, true);
						return () => view.removeEventListener('submit', preventSubmit, true);
					}""",
				},
				session_id=session_id,
			)
			cleanup = result['result'].get('objectId')
			if not cleanup:
				return False
			for key_event in ('keyDown', 'keyUp'):
				await send.Input.dispatchKeyEvent(
					params={'type': key_event, 'key': 'Enter', 'code': 'Enter', 'windowsVirtualKeyCode': 13},
					session_id=session_id,
				)
			if not is_date_range_input(node):
				await asyncio.sleep(0.05)
				await send.Runtime.callFunctionOn(
					params={
						'objectId': object_id,
						'functionDeclaration': """function() {
							if (!this.isConnected) return;
							this.dispatchEvent(new Event('change', {bubbles: true}));
							if (this.ownerDocument.activeElement === this) this.blur();
						}""",
						'returnByValue': True,
					},
					session_id=session_id,
				)
				await asyncio.sleep(0.08)
			return True
		finally:
			try:
				if cleanup is not None:
					await send.Runtime.callFunctionOn(
						params={'objectId': cleanup, 'functionDeclaration': 'function() { this(); }'}, session_id=session_id
					)
					await send.Runtime.releaseObject(params={'objectId': cleanup}, session_id=session_id)
			finally:
				await send.Runtime.releaseObject(params={'objectId': object_id}, session_id=session_id)
	except Exception as exc:
		logger.debug('Could not commit date input for node %s: %s', node.backend_node_id, exc)
		return False


def _clean_label(value: str | None, limit: int = 120) -> str:
	"""Strip Private Use Area iconfont glyphs (e.g. \\ue630) before normalizing a control label."""
	if not value:
		return ''
	cleaned = ''.join('�' if '\ud800' <= ch <= '\udfff' else ch for ch in value if unicodedata.category(ch) != 'Co')
	return ' '.join(cleaned.split())[:limit]


async def live_click_name(
	browser: BrowserSession,
	node: EnhancedDOMTreeNode,
	*,
	prefer_title: bool = False,
	name_source: str | None = None,
) -> str | None:
	"""Read the click target's current label without treating editable content as a label."""
	if node.tag_name in {'html', 'body'} and (
		_states(node).get('editable')
		or node.attributes.get('contenteditable', 'false').lower() != 'false'
		or _role(node) in {'textbox', 'searchbox'}
	):
		if frame := _owning_frame(node):
			# The observed editor name belongs to the embedding element, even for an OOPIF.
			title = await _read_node_value(
				browser,
				frame,
				r"""function() {
					if (!this.isConnected) return null;
					const clean = v => (typeof v === 'string' ? v.replace(/\p{Co}/gu, '').replace(/\s+/g, ' ').trim() : '');
					return clean(this.title) || clean(this.name);
				}""",
			)
			return (_clean_label(title, 104) or 'iframe body') if title is not None else None

	raw = await _read_node_value(
		browser,
		node,
		r"""function(preferTitle, nameSource) {
			if (!this.isConnected) return null;
			const clean = v => (typeof v === 'string' ? v.replace(/\p{Co}/gu, '').replace(/\s+/g, ' ').trim() : '');
			if (preferTitle) {
				const directTitle = clean(this.getAttribute('title'));
				if (directTitle) return directTitle;
			}
			const root = this.getRootNode();
			const labelledBy = clean((this.getAttribute('aria-labelledby') || '').split(/\s+/)
				.map(id => (root.getElementById?.(id) || this.ownerDocument.getElementById(id))?.textContent || '')
				.join(' '));
			const explicit = labelledBy || clean(this.getAttribute('aria-label'));
			if (explicit) return explicit;
			const labels = clean(Array.from(this.labels || [])
				.map(label => label.innerText || label.textContent || '').join(' '));
			if (labels) return labels;
			const hint = clean(this.getAttribute('placeholder')) || clean(this.getAttribute('title'));
			const alt = clean(this.getAttribute('alt'));
			const isInputButton = this.tagName === 'INPUT' &&
				['button', 'submit', 'reset', 'image'].includes((this.type || '').toLowerCase());
			const role = (this.getAttribute('role') || '').toLowerCase();
			if (!isInputButton && (this.isContentEditable || this.tagName === 'TEXTAREA' || this.tagName === 'INPUT' ||
					role === 'textbox' || role === 'searchbox')) return hint || alt;
			if (isInputButton && (alt || clean(this.value))) return alt || clean(this.value);
			if (this.tagName === 'IMG' && alt) return alt;

			if (nameSource === 'text') {
				// describe_name() only reached 'text' when own attributes were empty; surface newly added direct attrs first.
				if (hint) return hint;
				if (alt) return alt;
				// Mirror EnhancedDOMTreeNode.get_all_children_text(max_depth=3) (light-DOM childNodes, node depth <= 3)
				// so static non-AX containers (e.g. vue-multiselect div[role="combobox"] with nested <input aria-label>)
				// match describe_name() instead of pulling descendant aria-label, img alt, or depth>=4 text.
				const textParts = [];
				const collectText = (n, depth) => {
					if (depth > 3) return;
					if (n.nodeType === 3) {
						if (n.nodeValue) textParts.push(n.nodeValue);
					} else if (n.nodeType === 1) {
						for (const child of n.childNodes) collectText(child, depth + 1);
					}
				};
				collectText(this, 0);
				return clean(textParts.join(' '));
			}

			const words = [];
			const seen = new Set();
			const visit = (el, depth) => {
				if (!el || depth > 16 || seen.has(el)) return;
				seen.add(el);
				const tag = (el.tagName || '').toUpperCase();
				if (['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE'].includes(tag) ||
						el.getAttribute?.('aria-hidden') === 'true') return;
				const style = getComputedStyle(el);
				if (style.display === 'none') return;
				const visible = style.visibility !== 'hidden' && style.visibility !== 'collapse';
				if (el !== this && !['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) {
					const ariaLabel = clean(el.getAttribute?.('aria-label'));
					if (visible && ariaLabel) {
						words.push(ariaLabel);
						return;
					}
				}
				if (tag === 'SVG') {
					if (visible) {
						const titleEl = Array.from(el.children || []).find(c => (c.tagName || '').toLowerCase() === 'title');
						const svgTitle = clean(titleEl?.textContent);
						if (svgTitle) words.push(svgTitle);
					}
					return;
				}
				if (tag === 'IMG' || (tag === 'INPUT' && el.type === 'image')) {
					const imageRole = (el.getAttribute('role') || '').toLowerCase();
					if (visible && imageRole !== 'presentation' && imageRole !== 'none' &&
							(!el.checkVisibility || el.checkVisibility({checkVisibilityCSS: true}))) {
						const imgAlt = clean(el.getAttribute('alt'));
						if (imgAlt) words.push(imgAlt);
					}
					return;
				}
				if (el.shadowRoot) {
					for (const child of el.shadowRoot.childNodes) {
						if (child.nodeType === 1) visit(child, depth + 1);
						else if (visible && child.nodeType === 3) words.push(child.nodeValue);
					}
					return;
				}
				const nodes = tag === 'SLOT' && el.assignedNodes ? el.assignedNodes({flatten: true}) : el.childNodes;
				for (const child of nodes) {
					if (child.nodeType === 1) visit(child, depth + 1);
					else if (visible && child.nodeType === 3) words.push(child.nodeValue);
				}
			};
			if (!this.closest('[aria-hidden="true"]')) visit(this, 0);
			return clean(words.join(' ')) || hint || alt;
		}""",
		arguments=[{'value': prefer_title}, {'value': name_source or ''}],
	)
	return _clean_label(raw, 200) if raw is not None else None


async def still_focused(browser: BrowserSession, node: EnhancedDOMTreeNode, document: tuple[str, float, str]) -> bool:
	"""A key goes to the actual focus, so verify the typed element again just before dispatch."""
	target, epoch, url = document
	if browser.agent_focus_target_id != target:
		return False
	try:
		tab = await browser.get_or_create_cdp_session(target, focus=False)
		page = await tab.cdp_client.send.Runtime.evaluate(
			params={'expression': '[performance.timeOrigin, location.href]', 'returnByValue': True}, session_id=tab.session_id
		)
		if page['result'].get('value') != [epoch, url]:
			return False
		cdp = await browser.cdp_client_for_node(node)
		resolved = await cdp.cdp_client.send.DOM.resolveNode(
			params={'backendNodeId': node.backend_node_id}, session_id=cdp.session_id
		)
		object_id = resolved['object'].get('objectId')
		if not object_id:
			return False
		try:
			result = await cdp.cdp_client.send.Runtime.callFunctionOn(
				params={
					'objectId': object_id,
					'functionDeclaration': """function() {
						if (!this.isConnected || !this.ownerDocument.hasFocus()) return false;
						let node = this;
						while (node.getRootNode().activeElement === node) {
							const host = node.getRootNode().host;
							if (!host) return true;
							node = host;
						}
						return false;
					}""",
					'returnByValue': True,
				},
				session_id=cdp.session_id,
			)
			return result['result'].get('value') is True and browser.agent_focus_target_id == target
		finally:
			await cdp.cdp_client.send.Runtime.releaseObject(params={'objectId': object_id}, session_id=cdp.session_id)
	except Exception as exc:
		logger.debug('Could not verify focus for node %s: %s', node.backend_node_id, exc)
		return False


_STATES = frozenset({'checked', 'selected', 'expanded', 'pressed', 'disabled', 'required', 'readonly', 'focused'})
_HEADINGS = frozenset({'h1', 'h2', 'h3', 'h4', 'h5', 'h6'})
_TEXT_INPUTS = frozenset({'text', 'search', 'email', 'url', 'tel', 'number'})


def _short(value: str | None, limit: int) -> str:
	return ' '.join((value or '').split())[:limit]


def _role(node: EnhancedDOMTreeNode) -> str:
	role = node.ax_node.role if node.ax_node else None
	if role and role not in {'none', 'generic'}:
		return role
	tag, attrs = node.tag_name, node.attributes
	if tag == 'input':
		kind = attrs.get('type', 'text').lower()
		if kind in {'checkbox', 'radio'}:
			return kind
		return 'button' if kind in {'button', 'reset', 'submit', 'image'} else 'textbox'
	if 'contenteditable' in attrs:
		return 'textbox'
	if tag == 'a' and attrs.get('href'):
		return 'link'
	return {'textarea': 'textbox', 'select': 'combobox'}.get(tag, tag)


_FIELD_HINT_KEYWORDS = frozenset(
	{'search', 'query', 'title', 'subject', 'comment', 'message', 'recipient', 'editor', 'note', 'date'}
)
_PROXY_SKIP_TAGS = frozenset(
	{'input', 'textarea', 'select', 'button', 'a', 'li', 'tr', 'ul', 'ol', 'form', 'nav', 'main', 'body', 'html'}
)
_PROXY_SKIP_ROLES = frozenset({'menuitem', 'option', 'treeitem', 'listitem', 'row', 'button', 'link', 'textbox', 'combobox'})


def _hidden_for_targets(selector_map: dict[int, EnhancedDOMTreeNode]) -> dict[int, EnhancedDOMTreeNode]:
	"""Map visible <label for="X"> nodes in selector_map to their hidden native radio/checkbox <input id="X">."""
	labels = [node for node in selector_map.values() if node.tag_name == 'label' and node.attributes.get('for')]
	if not labels:
		return {}
	by_root: dict[int, dict[str, EnhancedDOMTreeNode]] = {}
	result: dict[int, EnhancedDOMTreeNode] = {}
	for label in labels:
		root = label
		while root.parent is not None:
			if root.node_type == NodeType.DOCUMENT_FRAGMENT_NODE and root.shadow_root_type is not None:
				break
			if root.node_type == NodeType.DOCUMENT_NODE:
				break
			if root.parent.tag_name in {'iframe', 'frame'}:
				break
			root = root.parent
		inputs_by_id = by_root.get(id(root))
		if inputs_by_id is None:
			inputs_by_id = {}
			stack = list(reversed(root.children))
			while stack:
				curr = stack.pop()
				if (
					curr.node_type == NodeType.DOCUMENT_NODE
					or (curr.node_type == NodeType.DOCUMENT_FRAGMENT_NODE and curr.shadow_root_type is not None)
					or curr.tag_name in {'iframe', 'frame'}
				):
					continue
				if curr.tag_name == 'input' and (input_id := curr.attributes.get('id')) and _is_hidden_check_input(curr):
					inputs_by_id.setdefault(input_id, curr)
				stack.extend(reversed(curr.children))
			by_root[id(root)] = inputs_by_id
		if (target := inputs_by_id.get(label.attributes['for'])) is not None:
			result[id(label)] = target
	return result


def _hidden_control_target(
	node: EnhancedDOMTreeNode, for_targets: dict[int, EnhancedDOMTreeNode] | None = None
) -> EnhancedDOMTreeNode | None:
	"""Bind a visible <label> or visual checkbox box to its single hidden native checkbox/radio input."""
	if node.tag_name in _PROXY_SKIP_TAGS or node.attributes.get('role') in _PROXY_SKIP_ROLES:
		return None
	if for_targets and (target := for_targets.get(id(node))) is not None:
		return target
	if target := single_hidden_check_descendant(node):
		return target
	# Custom UI kits often put <span class="...__inner"> beside the hidden <input> inside a <label>.
	if node.tag_name == 'span' and not _short(node.get_all_children_text(max_depth=2), 20):
		parent = node.parent
		for _ in range(2):
			if parent is None:
				break
			if parent.tag_name in {'label', 'span'}:
				if target := single_hidden_check_descendant(parent):
					return target
				if parent.tag_name == 'label':
					break
			parent = parent.parent
	return None


def _field_hint(node: EnhancedDOMTreeNode, name: str, placeholder: str | None) -> str:
	"""Extract stable structural semantics (id/name/role classes) for editable fields with volatile/empty placeholders."""
	attrs = node.attributes
	raw_parts: list[str] = []
	for attr in ('id', 'name'):
		val = (attrs.get(attr) or '').strip()
		if val and len(val) <= 48 and re.search(r'[A-Za-z]', val) and not re.fullmatch(r'[0-9a-fA-F_-]{8,}', val):
			raw_parts.append(val)
	if not raw_parts:
		class_tokens: list[str] = []
		for scope in (node, *list(_control_ancestors(node))[:3]):
			for cls in scope.attributes.get('class', '').split():
				parts = [p.lower() for p in re.split(r'[-_]+', cls) if p]
				if any(p in _FIELD_HINT_KEYWORDS for p in parts):
					class_tokens.append(cls)
					break
			if class_tokens:
				break
		raw_parts.extend(class_tokens[:1])
	hint = _short(' '.join(dict.fromkeys(raw_parts)), 60)
	if not hint:
		return ''
	norm_hint = hint.casefold()
	if norm_hint in (name or '').casefold() or norm_hint in (placeholder or '').casefold():
		return ''
	return hint


def describe_name(node: EnhancedDOMTreeNode, for_targets: dict[int, EnhancedDOMTreeNode] | None = None) -> tuple[str, str]:
	attrs = node.attributes
	for source, value in (
		('ax_name', node.ax_node.name if node.ax_node else None),
		('aria-label', attrs.get('aria-label')),
		('placeholder', attrs.get('placeholder')),
		('title', attrs.get('title')),
		('alt', attrs.get('alt')),
	):
		if cleaned := _clean_label(value, 120):
			if source == 'ax_name':
				for attr_src in ('aria-label', 'placeholder', 'title', 'alt'):
					if (attr_val := attrs.get(attr_src)) and _clean_label(attr_val, 120) == cleaned:
						return cleaned, attr_src
			return cleaned, source
	if node.tag_name == 'input' and _role(node) == 'button' and (cleaned := _clean_label(attrs.get('value'), 120)):
		return cleaned, 'value'
	if text := _clean_label(node.get_all_children_text(max_depth=3), 120):
		return text, 'text'
	role = _role(node)
	if role not in {'checkbox', 'radio'} and (proxy := _hidden_control_target(node, for_targets)) is not None:
		role = _role(proxy)
	if role in {'checkbox', 'radio'}:
		for row in _option_rows(node):
			if text := _scope_text(row, exclude=node, skip_controls=True):
				return text, 'row_text'
	return '', 'text'


def _name(node: EnhancedDOMTreeNode, for_targets: dict[int, EnhancedDOMTreeNode] | None = None) -> str:
	return describe_name(node, for_targets)[0]


def _states(node: EnhancedDOMTreeNode) -> dict[str, bool]:
	states: dict[str, bool] = {}
	if node.ax_node:
		for prop in node.ax_node.properties or []:
			if prop.name not in _STATES:
				continue
			text_val = str(prop.value).lower()
			if prop.name == 'checked' and text_val == 'mixed':
				states['checked'] = False
				states['indeterminate'] = True
			else:
				states[prop.name] = prop.value is True or text_val == 'true'
	if node.attributes.get('aria-checked', '').lower() == 'mixed':
		states['checked'] = False
		states['indeterminate'] = True
	if (
		node.tag_name in {'html', 'body'}
		and node.ax_node
		and any(
			prop.name == 'editable' and str(prop.value).lower() in {'true', 'richtext', 'plaintext'}
			for prop in node.ax_node.properties or []
		)
	):
		states['editable'] = True
	for attr in ('disabled', 'readonly', 'required'):
		if attr in node.attributes:
			states[attr] = True
	aria_current = node.attributes.get('aria-current', '').strip().lower()
	if aria_current and aria_current != 'false':
		states['current'] = True
	return states


def _descendants(node: EnhancedDOMTreeNode) -> Iterator[EnhancedDOMTreeNode]:
	pending = list(reversed(node.children))
	while pending:
		child = pending.pop()
		yield child
		pending.extend(reversed(child.children))


def _heading(node: EnhancedDOMTreeNode) -> bool:
	return node.tag_name in _HEADINGS or node.attributes.get('role') == 'heading'


def _same_tree_descendants(node: EnhancedDOMTreeNode) -> Iterator[EnhancedDOMTreeNode]:
	pending = list(reversed(node.children))
	while pending:
		child = pending.pop()
		if (
			child.node_type == NodeType.DOCUMENT_NODE
			or (child.node_type == NodeType.DOCUMENT_FRAGMENT_NODE and child.shadow_root_type is not None)
			or child.tag_name in {'iframe', 'frame'}
		):
			continue
		yield child
		pending.extend(reversed(child.children))


def _document_key(node: EnhancedDOMTreeNode) -> tuple[str, int] | None:
	"""Identify the enclosing document without conflating distinct iframes or outer hosts."""
	cur = node.parent
	while cur is not None:
		if cur.node_type == NodeType.DOCUMENT_NODE or cur.tag_name in {'iframe', 'frame'}:
			return (str(cur.target_id or ''), cur.backend_node_id or id(cur))
		cur = cur.parent
	return None


def _context(node: EnhancedDOMTreeNode) -> tuple[dict[str, str], str | None, str | None]:
	"""Name scopes using the same tree that produced the executable action index."""
	context: dict[str, str] = {}
	form = dialog = group = table = row = cell = None
	same_tree = True
	tree_root: EnhancedDOMTreeNode | None = None
	child, parent, depth = node, node.parent, 0
	while parent:
		tag, attrs = parent.tag_name, parent.attributes
		if same_tree and (
			parent.node_type == NodeType.DOCUMENT_NODE
			or (parent.node_type == NodeType.DOCUMENT_FRAGMENT_NODE and parent.shadow_root_type is not None)
			or tag in {'iframe', 'frame'}
		):
			same_tree = False
			tree_root = parent
		if dialog is None and (tag == 'dialog' or attrs.get('role') in {'dialog', 'alertdialog'}):
			dialog = parent
		if same_tree:
			if form is None and tag == 'form':
				form = parent
			if group is None and (tag == 'fieldset' or attrs.get('role') in {'group', 'radiogroup'}):
				group = parent
			if cell is None and tag in {'td', 'th'}:
				cell = parent
			if row is None and tag == 'tr':
				row = parent
			if table is None and tag == 'table':
				table = parent
			if depth < 12 and 'section' not in context:
				siblings = parent.children
				idx = next((i for i, item in enumerate(siblings) if item is child), 0)
				prior_heading = next((s for s in reversed(siblings[max(0, idx - 15) : idx]) if _heading(s)), None)
				if prior_heading:
					context['section'] = _short(prior_heading.get_all_children_text(), 80)
		child, parent = parent, parent.parent
		depth += 1
	if 'form' in node.attributes:
		form_id = node.attributes['form']
		if form_id:
			first = next((n for n in _same_tree_descendants(tree_root or child) if n.attributes.get('id') == form_id), None)
			form = first if first is not None and first.tag_name == 'form' else None
		else:
			form = None
	if form:
		context['form'] = _short(
			form.attributes.get('aria-label') or form.attributes.get('name') or form.attributes.get('id'), 60
		)
	if dialog:
		label = dialog.attributes.get('aria-label')
		if not label:
			header = next((el for el in _descendants(dialog) if _heading(el)), None)
			label = header.get_all_children_text() if header else None
		context['dialog'] = _short(label, 60)
	if group:
		legend = next((el for el in group.children if el.tag_name == 'legend'), None)
		context['group'] = _short(legend.get_all_children_text() if legend else group.attributes.get('aria-label'), 60)
	if row and table and cell:
		cells = [el for el in row.children if el.tag_name in {'th', 'td'}]
		label_cell = next((el for el in cells if el.tag_name == 'th'), cells[0] if cells else None)
		if label_cell and label_cell is not cell:
			context['table_row'] = _short(label_cell.get_all_children_text(), 60)
		col = next((i for i, el in enumerate(cells) if el is cell), -1)
		headers_row = next(
			(el for el in _descendants(table) if el.tag_name == 'tr' and any(c.tag_name == 'th' for c in el.children)), None
		)
		if headers_row:
			headers = [el for el in headers_row.children if el.tag_name in {'th', 'td'}]
			if 0 <= col < len(headers) and headers[col].tag_name == 'th':
				context['table_column'] = _short(headers[col].get_all_children_text(), 60)
	return (
		{k: v for k, v in context.items() if v},
		str(form.backend_node_id) if form else None,
		str(dialog.backend_node_id) if dialog else None,
	)


def _scope_text(
	scope: EnhancedDOMTreeNode,
	*,
	exclude: EnhancedDOMTreeNode | None = None,
	skip_controls: bool = False,
	viewport: tuple[int, int] | None = None,
	skip_nodes: set[int] | None = None,
	skip_foreign_label_for: str | None = None,
) -> str:
	parts = []
	length = 0
	pending = [scope]
	width, height = viewport or (0, 0)
	clip = width > 0 and height > 0
	for _ in range(80):
		if not pending or length >= 120:
			break
		node = pending.pop()
		rect = node.absolute_position
		# BU also marks boxless wrappers (e.g. display: contents) as invisible;
		# traverse them unless CSS explicitly hides the element.
		styles = node.snapshot_node.computed_styles if node.snapshot_node else None
		hidden_style = bool(styles and (styles.get('display') == 'none' or styles.get('visibility') in {'hidden', 'collapse'}))
		boxless_wrapper = node.tag_name != '#text' and rect is None and bool(node.children) and not hidden_style
		if (
			(exclude is not None and node is exclude)
			or (skip_nodes is not None and node is not scope and id(node) in skip_nodes)
			or (
				skip_foreign_label_for is not None
				and node.tag_name.lower() == 'label'
				and bool(for_id := (node.attributes.get('for') or '').strip())
				and for_id != skip_foreign_label_for
			)
			or (node.is_visible is False and not boxless_wrapper)
			or 'hidden' in node.attributes
			or node.attributes.get('aria-hidden') == 'true'
			or node.attributes.get('role') == 'tooltip'
		):
			continue
		if clip and node is not scope and rect and rect.width > 0 and rect.height > 0:
			if rect.x >= width or rect.y >= height or rect.x + rect.width <= 0 or rect.y + rect.height <= 0:
				continue
		if (
			skip_controls
			and node is not scope
			and (
				node.tag_name in {'button', 'input', 'select', 'textarea', 'a'}
				or node.attributes.get('role') in {'button', 'checkbox', 'radio'}
			)
		):
			continue
		if node.tag_name == '#text':
			if text := _short(node.node_value, 120):
				parts.append(text)
				length += len(text) + 1
		elif node.tag_name not in {'script', 'style', 'noscript', 'template'}:
			pending.extend(reversed(node.children[:80]))
	return ' '.join(parts)[:120]


def _control_ancestors(node: EnhancedDOMTreeNode, *, limit: int = 12) -> Iterator[EnhancedDOMTreeNode]:
	parent = node.parent
	for _ in range(limit):
		if parent is None or parent.tag_name in {'body', 'html', '#document'}:
			return
		yield parent
		parent = parent.parent


def _option_rows(node: EnhancedDOMTreeNode) -> Iterator[EnhancedDOMTreeNode]:
	for depth, parent in enumerate(_control_ancestors(node)):
		if depth == 3:
			return
		if parent.tag_name in {'li', 'tr'} or parent.attributes.get('role') in {'option', 'menuitem', 'treeitem'}:
			yield parent


_GENERIC_FIELD_NAMES = frozenset(
	{
		'请输入',
		'请填写',
		'请输入内容',
		'请输入文字',
		'请填写内容',
		'输入内容',
		'输入',
		'填写',
		'请输入答案',
		'请填写答案',
		'搜索',
		'请选择',
		'search',
		'enter',
		'input',
		'type here',
		'enter text',
		'please enter',
		'select',
	}
)
_URL_PREFIX_ONLY_RE = re.compile(r'^(?:https?://)?[a-z0-9.-]+\.[a-z]{2,}(?:/\S*)?$', re.I)
_FIELD_LABEL_STOP_TAGS = frozenset({'form', 'dialog', 'table', 'tbody', 'main', 'body', 'html', '#document'})
_FIELD_LABEL_STOP_ROLES = frozenset({'form', 'dialog', 'alertdialog', 'table', 'grid', 'main'})
_FIELD_LABEL_SIBLING_TAGS = frozenset(
	{'#text', 'label', 'span', 'div', 'p', 'dt', 'th', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'legend'}
)


def _is_form_control_node(node: EnhancedDOMTreeNode) -> bool:
	tag = node.tag_name.lower()
	if tag == 'input':
		return node.attributes.get('type', 'text').lower() != 'hidden'
	if tag in {'textarea', 'select'}:
		return True
	if (
		node.attributes.get('contenteditable', '').lower() in {'', 'true', 'plaintext-only'}
		and 'contenteditable' in node.attributes
	):
		return True
	return node.attributes.get('role') in {'textbox', 'combobox', 'searchbox', 'spinbutton'}


def _container_control_counts(scope: EnhancedDOMTreeNode) -> tuple[int, int, bool]:
	"""Return (form_control_count, nav_or_button_count, complete) inside scope, failing closed on truncation."""
	controls = 0
	buttons = 0
	if len(scope.children) > 80:
		return controls, buttons, False
	stack = list(scope.children)
	visited = 0
	while stack and visited < 200:
		cur = stack.pop()
		visited += 1
		tag = cur.tag_name.lower()
		if tag in {'script', 'style', 'noscript', 'template'}:
			continue
		if _is_form_control_node(cur):
			controls += 1
			if controls > 1:
				return controls, buttons, True
			continue
		if tag in {'a', 'button'} or cur.attributes.get('role') in {'button', 'link'}:
			buttons += 1
			if buttons > 4:
				return controls, buttons, True
		if cur.children:
			if len(cur.children) > 40:
				return controls, buttons, False
			stack.extend(cur.children)
	return controls, buttons, not stack


def _inspect_label_for_binding(scope: EnhancedDOMTreeNode, target_id: str) -> tuple[list[EnhancedDOMTreeNode], bool, bool]:
	"""Return (matching_labels, has_foreign_for, complete) for <label for=...> descendants in scope."""
	matching: list[EnhancedDOMTreeNode] = []
	has_foreign = False
	stack = [scope]
	visited = 0
	while stack and visited < 80:
		cur = stack.pop()
		visited += 1
		tag = cur.tag_name.lower()
		if tag in {'script', 'style', 'noscript', 'template'}:
			continue
		if tag == 'label':
			for_id = (cur.attributes.get('for') or '').strip()
			if for_id:
				if target_id and for_id == target_id:
					matching.append(cur)
				else:
					has_foreign = True
		if cur.children:
			if len(cur.children) > 40:
				return matching, has_foreign, False
			stack.extend(cur.children)
	return matching, has_foreign, not stack


def _exclusive_field_label(node: EnhancedDOMTreeNode, *, exclude_name: str = '') -> tuple[str, bool]:
	"""Walk up to 4 exclusive ancestor levels to recover a field's preceding row/question label and explicit-for flag."""
	cur = node
	norm_exclude = exclude_name.strip().casefold()
	node_id = (node.attributes.get('id') or '').strip()
	for _ in range(4):
		parent = cur.parent
		if parent is None:
			return '', False
		if parent.tag_name.lower() in _FIELD_LABEL_STOP_TAGS or parent.attributes.get('role') in _FIELD_LABEL_STOP_ROLES:
			return '', False
		controls, buttons, complete = _container_control_counts(parent)
		if not complete or controls > 1 or buttons > 4:
			return '', False
		try:
			branch_idx = parent.children.index(cur)
		except ValueError:
			return '', False
		for sib in reversed(parent.children[:branch_idx]):
			if sib.tag_name.lower() not in _FIELD_LABEL_SIBLING_TAGS or sib.has_js_click_listener:
				continue
			matching_labels, has_foreign_for, binding_complete = _inspect_label_for_binding(sib, node_id)
			if not binding_complete:
				return '', False
			if has_foreign_for and not matching_labels:
				return '', False
			if matching_labels:
				explicit_parts = [
					part for lbl in matching_labels if (part := _short(_scope_text(lbl, exclude=node, skip_controls=True), 80))
				]
				text = _short(' '.join(explicit_parts), 80)
			else:
				text = _short(
					_scope_text(sib, exclude=node, skip_controls=True, skip_foreign_label_for=node_id),
					80,
				)
			if not text:
				continue
			cleaned = text.strip(' *:：•·\t\r\n')
			if not cleaned or not any(ch.isalnum() for ch in cleaned):
				continue
			if _URL_PREFIX_ONLY_RE.fullmatch(cleaned):
				continue
			if norm_exclude and cleaned.casefold() == norm_exclude:
				continue
			return text, bool(matching_labels)
		cur = parent
	return '', False


def _needs_field_identity(field: Candidate, name_counts: Counter[str]) -> bool:
	if field.index is None:
		return False
	if not (field.editable or field.role in {'textbox', 'combobox', 'searchbox', 'spinbutton'}):
		return False
	if any(k in field.context for k in ('nearby_text', 'table_row', 'row')):
		return False
	raw_name = (field.name or '').strip()
	if not raw_name:
		return True
	if raw_name.casefold() in _GENERIC_FIELD_NAMES:
		return True
	placeholder = (field.placeholder or '').strip()
	if placeholder and raw_name == placeholder and name_counts[raw_name] > 1:
		return True
	return False


def _describe_unlabeled_fields(fields: list[Candidate], nodes: dict[int, EnhancedDOMTreeNode]) -> None:
	"""Attach preceding exclusive-row labels to unlabeled or generic-placeholder input controls."""
	unique: list[Candidate] = []
	seen_ids: set[int] = set()
	for field in fields:
		if id(field) not in seen_ids:
			seen_ids.add(id(field))
			unique.append(field)
	name_counts = Counter(
		(f.name or '').strip()
		for f in unique
		if f.index is not None and (f.editable or f.role in {'textbox', 'combobox', 'searchbox', 'spinbutton'}) and f.name
	)
	for field in unique:
		if not _needs_field_identity(field, name_counts):
			continue
		assert field.index is not None
		node = nodes.get(field.index)
		if node is None:
			continue
		label, is_explicit = _exclusive_field_label(node, exclude_name=field.name)
		if label:
			field.context['nearby_text'] = label
			field.nearby_text_inferred = not is_explicit


def _form_row_label(node: EnhancedDOMTreeNode) -> str:
	for row in _control_ancestors(node):
		classes = row.attributes.get('class', '').split()
		if not {'el-form-item', 'el-row'}.intersection(classes):
			continue
		for child in row.children:
			if child.tag_name == 'label' or 'el-form-item__label' in child.attributes.get('class', '').split():
				if text := _scope_text(child, exclude=node, skip_controls=True):
					return _short(text, 80)
	if node.parent is not None:
		for sibling in node.parent.children:
			if sibling is not node and sibling.tag_name in {'#text', 'label', 'span'} and not sibling.has_js_click_listener:
				if text := _scope_text(sibling, exclude=node, skip_controls=True):
					return _short(text, 80)
	return ''


_SEMANTIC_ICON_DATA_ATTRS = (
	'data-tooltip',
	'title',
	'data-action',
	'data-cmd',
	'data-icon',
	'data-icon-name',
	'data-lucide',
	'data-e2e',
	'data-testid',
	'data-name',
)
_ICON_PREFIX_CLASS_RE = re.compile(
	r'^(?:[A-Z]{2,5}--|woo-font--|el-icon-|anticon-|ant-icon-|lucide-|fa-|bi-|ri-|mdi-|ti-|ql-|cke_button__|tox-|edui-for-|w-e-icon-|nui-ico-|ico-|icon-|i-)([A-Za-z][A-Za-z0-9_-]{1,30})$'
)
_SAFE_ICON_ACTION_STEMS = re.compile(
	r'(?:barchart|poll|vote|hash|topic|emo(?:ji)?|image|photo|video|camera|close|search|like|heart|star|'
	r'collect|bookmark|share|comment|chat|edit|pencil|delete|trash|plus|add|minus|bold|italic|underline|'
	r'strike|color|forecolor|backcolor|hilite|highlight|font|size|align|indent|outdent|quote|heading|'
	r'bullet|number|clear|eraser|format|list|link|table|upload|download|send|setting|gear|menu|more|'
	r'arrow|caret|chevron|check|calendar|clock|bell|mail|user|profile|filter|sort|refresh|undo|redo|insert)',
	re.IGNORECASE,
)


def _extract_semantic_icon_hint(node: EnhancedDOMTreeNode, descendants: list[EnhancedDOMTreeNode]) -> str:
	for attr in _SEMANTIC_ICON_DATA_ATTRS:
		if val := _short(node.attributes.get(attr), 40):
			return val
	for child in descendants:
		if child.tag_name == 'title':
			if title_text := _short(child.get_all_children_text(max_depth=1), 40):
				return title_text
		if child.tag_name == 'use':
			href = child.attributes.get('href') or child.attributes.get('xlink:href') or ''
			if symbol := href.lstrip('#').removeprefix('icon-').strip():
				return _short(symbol, 40)
	cls_blob = ' '.join(part for elem in (node, *descendants[:4]) if (part := elem.attributes.get('class', ''))).lower()
	if any(token in cls_blob for token in ('split-btn-right', 'dropdown-trigger', 'down-icon', 'arrow-down', 'caret')):
		return 'dropdown'
	for elem in (node, *descendants[:4]):
		if elem is not node and elem.tag_name not in {'svg', 'i', 'span', 'use'}:
			continue
		for token in elem.attributes.get('class', '').split():
			m = _ICON_PREFIX_CLASS_RE.match(token)
			if not m:
				continue
			stem = re.sub(r'(?:Fill|Line|Outline|Solid)?\d{1,2}$', '', m.group(1)).strip('-_')
			if len(stem) >= 2 and _SAFE_ICON_ACTION_STEMS.search(stem):
				return _short(stem, 40)
	return ''


def _has_icon_indicator(node: EnhancedDOMTreeNode, descendants: list[EnhancedDOMTreeNode]) -> bool:
	if any(child.tag_name == 'svg' for child in descendants):
		return True
	if any(node.attributes.get(attr) for attr in _SEMANTIC_ICON_DATA_ATTRS):
		return True
	# Recognize iconfont buttons whose visible text was purely PUA glyphs stripped by _clean_label.
	raw_text = node.get_all_children_text(max_depth=2)
	if raw_text and any(unicodedata.category(ch) == 'Co' for ch in raw_text):
		return True
	return any(
		child.tag_name in {'i', 'span'}
		and any(_ICON_PREFIX_CLASS_RE.match(tok) for tok in child.attributes.get('class', '').split())
		for child in descendants[:4]
	)


def _describe_unlabeled_icons(clicks: list[Candidate], nodes: dict[int, EnhancedDOMTreeNode]) -> None:
	scopes: dict[int, list[Candidate]] = defaultdict(list)
	for field in clicks:
		if field.index is None:
			continue
		node = nodes[field.index]
		scope = next(
			(
				parent
				for parent in _control_ancestors(node)
				if parent.tag_name in {'tr', 'li'}
				or parent.attributes.get('role') in {'toolbar', 'row', 'listitem'}
				or any('toolbar' in part.split('-') for part in parent.attributes.get('class', '').split())
			),
			None,
		)
		if scope is not None:
			scopes[id(scope)].append(field)
	scoped_keys: set[str] = set()
	for group in scopes.values():
		for ordinal, field in enumerate(group, 1):
			if field.name or field.index is None:
				continue
			node = nodes[field.index]
			descendants = list(_descendants(node))
			if _has_icon_indicator(node, descendants):
				field.context['unlabeled'] = 'icon'
				field.context['item_position'] = f'{ordinal} of {len(group)}'
				if hint := _extract_semantic_icon_hint(node, descendants):
					field.context['icon_hint'] = hint
				scoped_keys.add(field.key)
	for field in clicks:
		if field.key in scoped_keys or field.name or field.index is None or field.editable:
			continue
		node = nodes[field.index]
		descendants = list(_descendants(node))
		if _has_icon_indicator(node, descendants):
			field.context['unlabeled'] = 'icon'
			if hint := _extract_semantic_icon_hint(node, descendants):
				field.context['icon_hint'] = hint


_TOOLBAR_ACTIVE_TOKENS = frozenset(
	{
		'active',
		'is-active',
		'ql-active',
		'btn-active',
		'pressed',
		'is-pressed',
		'selected',
		'is-selected',
		'checked',
		'cke_button_on',
		'tox-tbtn--enabled',
		'w-e-active',
		'ui-split-btn-selected',
		'ui-btn-selected',
		'btn-selected',
	}
)
_TOOLBAR_ACTIVE_TOKEN_RE = re.compile(r'(?:^|[-_])(active|pressed|selected|checked|enabled)(?:$|[-_])', re.IGNORECASE)
_COLOR_CONTROL_RE = re.compile(r'(?:color|forecolor|backcolor|hilite|highlight|颜色|色)', re.IGNORECASE)
_BORDER_BOTTOM_COLOR_RE = re.compile(r'border-bottom(?:-color)?\s*:\s*([^;]+)', re.IGNORECASE)
_FILL_STYLE_RE = re.compile(r'\bfill\s*:\s*([^;]+)', re.IGNORECASE)
_CSS_HASH_CLASS_RE = re.compile(r'^(?:css|sc|emotion)-[0-9a-zA-Z]+$|^(?=.*\d)[A-Za-z0-9]{12,}$|^[A-Za-z0-9]{18,}$')


def _is_toolbar_scope(node: EnhancedDOMTreeNode) -> bool:
	if node.attributes.get('role') == 'toolbar':
		return True
	classes = node.attributes.get('class', '').lower().split()
	return any(
		'toolbar' in part or part in {'ql-formats', 'format-bar'} or 'format-bar' in part or 'editor-menus' in part
		for part in classes
	)


def _node_has_active_toolbar_attr(node: EnhancedDOMTreeNode) -> bool:
	attrs = node.attributes
	if attrs.get('aria-pressed') == 'true' or attrs.get('aria-selected') == 'true' or attrs.get('data-active') == 'true':
		return True
	if (attrs.get('data-state') or '').lower() in {'on', 'active', 'checked'}:
		return True
	tokens = {part.lower() for part in attrs.get('class', '').split()}
	return bool(tokens & _TOOLBAR_ACTIVE_TOKENS or any(_TOOLBAR_ACTIVE_TOKEN_RE.search(t) for t in tokens))


def _extract_toolbar_indicator_rgb(node: EnhancedDOMTreeNode) -> tuple[int, int, int] | None:
	"""Read an active color indicator bar (background/border-bottom/svg fill) inside a color toolbar button."""
	for elem in (node, *list(_descendants(node))[:12]):
		style = elem.attributes.get('style') or ''
		for pat in (_BG_STYLE_RE, _BORDER_BOTTOM_COLOR_RE, _FILL_STYLE_RE):
			if m := pat.search(style):
				if rgb := _parse_css_rgb(m.group(1)):
					return rgb
		if fill := elem.attributes.get('fill'):
			if rgb := _parse_css_rgb(fill):
				return rgb
		styles = elem.snapshot_node.computed_styles if elem.snapshot_node else None
		if styles:
			for prop in ('border-bottom-color', 'background-color'):
				if rgb := _parse_css_rgb(styles.get(prop)):
					# Ignore neutral white/near-white toolbar chrome backgrounds.
					if rgb[0] < 235 or rgb[1] < 235 or rgb[2] < 235:
						return rgb
	return None


def _describe_toolbar_toggles(clicks: list[Candidate], nodes: dict[int, EnhancedDOMTreeNode]) -> None:
	"""Expose toggle pressed state, current color indicator, and split-button ownership on toolbar controls."""
	scopes: dict[int, list[tuple[Candidate, EnhancedDOMTreeNode]]] = defaultdict(list)
	split_groups: dict[int, list[tuple[Candidate, EnhancedDOMTreeNode]]] = defaultdict(list)
	for field in clicks:
		if field.index is None or field.editable:
			continue
		node = nodes[field.index]
		if node.tag_name not in {'button', 'div', 'span', 'a', 'li'} and field.role != 'button':
			continue
		matching_scopes = [parent for parent in _control_ancestors(node) if _is_toolbar_scope(parent)]
		if not matching_scopes:
			continue
		scope = matching_scopes[-1]
		if node.parent is not None and any(
			kw in node.parent.attributes.get('class', '').lower() for kw in ('split-btn', 'splitbutton', 'split_btn')
		):
			split_groups[id(node.parent)].append((field, node))
		if 'pressed' not in field.states:
			if _node_has_active_toolbar_attr(node) or any(
				_node_has_active_toolbar_attr(child) for child in node.children[:3] if child.tag_name != '#text'
			):
				field.states['pressed'] = True
			else:
				scopes[id(scope)].append((field, node))
		label_blob = f'{field.name} {field.context.get("icon_hint", "")} {node.attributes.get("class", "")}'
		if _COLOR_CONTROL_RE.search(label_blob) and 'current_color' not in field.context:
			if rgb := _extract_toolbar_indicator_rgb(node):
				cname = _rgb_color_name(*rgb)
				field.context['current_color'] = f'{cname} (#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x})'

	# Propagate split-button group labels (e.g. parent title="字体颜色" -> unlabeled dropdown sibling).
	for members in split_groups.values():
		if len(members) != 2:
			continue
		parent = members[0][1].parent
		parent_label = ''
		if parent is not None:
			for attr in ('title', 'aria-label', 'data-tooltip'):
				if val := _short(parent.attributes.get(attr), 40):
					parent_label = val
					break
		named = next((f.name for f, _ in members if f.name), '')
		owner_label = parent_label or named
		if not owner_label:
			continue
		for field, _ in members:
			if not field.name and 'toolbar_control' not in field.context:
				field.context['toolbar_control'] = owner_label

	for group in scopes.values():
		if len(group) < 3:
			continue
		# Group homogeneous sibling toggle buttons by stable non-hash base classes + tag (subpixel-safe).
		by_base: dict[tuple[str, tuple[str, ...]], list[tuple[Candidate, EnhancedDOMTreeNode, tuple[str, ...]]]] = defaultdict(
			list
		)
		for field, node in group:
			if not field.rect or (not field.name and not field.context.get('unlabeled')):
				continue
			classes = node.attributes.get('class', '').split()
			if not classes:
				continue
			base = tuple(sorted(c for c in classes if not _CSS_HASH_CLASS_RE.match(c)))
			if not base:
				continue
			sig = tuple(sorted(classes))
			by_base[(node.tag_name, base)].append((field, node, sig))
		for peers in by_base.values():
			if len(peers) < 3:
				continue
			sig_counts = Counter(sig for _, _, sig in peers)
			if len(sig_counts) >= 2:
				default_sig, default_n = sig_counts.most_common(1)[0]
				if default_n >= 2 and default_n / len(peers) >= 0.55:
					for field, _, sig in peers:
						field.states['pressed'] = sig != default_sig
					continue
			# Fallback for CSS-in-JS / inline-styled homogeneous toolbar toggles with identical class names.
			style_sigs: list[tuple[Candidate, tuple[str, str]]] = []
			for field, node, _ in peers:
				cs = node.snapshot_node.computed_styles if node.snapshot_node else None
				if cs:
					style_sigs.append((field, (cs.get('background-color') or '', cs.get('color') or '')))
			if len(style_sigs) == len(peers):
				st_counts = Counter(st for _, st in style_sigs)
				if len(st_counts) >= 2:
					default_st, default_n = st_counts.most_common(1)[0]
					if default_n >= 2 and default_n / len(peers) >= 0.65:
						for field, st in style_sigs:
							if st != default_st:
								field.states['pressed'] = True


def _swatch_rgb(node: EnhancedDOMTreeNode) -> tuple[int, int, int] | None:
	"""Extract an opaque swatch RGB color from the element or up to 3 levels of inner swatch children."""
	queue: list[tuple[EnhancedDOMTreeNode, int]] = [(node, 0)]
	seen = 0
	while queue and seen < 8:
		elem, depth = queue.pop(0)
		seen += 1
		style = elem.attributes.get('style') or ''
		for pat in (_BG_STYLE_RE, _FILL_STYLE_RE):
			if m := pat.search(style):
				if rgb := _parse_css_rgb(m.group(1)):
					return rgb
		if fill := elem.attributes.get('fill'):
			if rgb := _parse_css_rgb(fill):
				return rgb
		styles = elem.snapshot_node.computed_styles if elem.snapshot_node else None
		if styles:
			if rgb := _parse_css_rgb(styles.get('background-color')):
				return rgb
		if depth < 3:
			for child in elem.children[:2]:
				if child.tag_name != '#text':
					queue.append((child, depth + 1))
	return None


def _describe_color_swatches(clicks: list[Candidate], nodes: dict[int, EnhancedDOMTreeNode]) -> None:
	"""Annotate small color-palette swatch controls with semantic color names, hex codes, and selected state."""
	by_parent: dict[int, list[tuple[Candidate, EnhancedDOMTreeNode, tuple[int, int, int], bool]]] = defaultdict(list)
	tagged: list[tuple[Candidate, tuple[int, int, int], bool]] = []
	palette_groups: dict[int, list[tuple[Candidate, bool]]] = defaultdict(list)
	for field in clicks:
		if field.index is None or not field.rect or field.editable:
			continue
		if field.name and _parse_css_rgb(field.name) is None:
			continue
		w, h = field.rect['w'], field.rect['h']
		if not (8 <= w <= 48 and 8 <= h <= 48 and max(w, h) <= 2.2 * min(w, h)):
			continue
		node = nodes[field.index]
		has_svg = any(child.tag_name == 'svg' for child in _descendants(node))
		rgb = _swatch_rgb(node)
		if rgb is None:
			continue
		anc_classes = ' '.join(
			part for elem in (node, *list(_control_ancestors(node))[:2]) if (part := elem.attributes.get('class', ''))
		).lower()
		is_palette_anc = any(kw in anc_classes for kw in ('color', 'palette', 'swatch'))
		if is_palette_anc:
			tagged.append((field, rgb, has_svg))
			if node.parent is not None:
				palette_groups[id(node.parent)].append((field, has_svg))
		elif not has_svg and node.parent is not None:
			by_parent[id(node.parent)].append((field, node, rgb, has_svg))
	for pid, group in by_parent.items():
		if len(group) >= 4 and len({rgb for _, _, rgb, _ in group}) >= 3:
			for field, _, rgb, has_svg in group:
				tagged.append((field, rgb, has_svg))
				palette_groups[pid].append((field, has_svg))
	for group in palette_groups.values():
		svg_items = [field for field, has_svg in group if has_svg]
		if len(group) >= 4 and len(svg_items) == 1 and 'selected' not in svg_items[0].states:
			svg_items[0].states['selected'] = True
	for field, (r, g, b), _ in tagged:
		name = _rgb_color_name(r, g, b)
		field.context['color'] = f'{name} (#{r:02x}{g:02x}{b:02x})'
		if 'icon_hint' not in field.context:
			field.context['icon_hint'] = name


def _describe_table_grid_cells(clicks: list[Candidate], nodes: dict[int, EnhancedDOMTreeNode]) -> None:
	"""Annotate uniform unlabeled rectangular grid pickers (e.g. insert-table MxN cell grids) with 1-based rxc labels."""
	by_scope: dict[int, list[Candidate]] = defaultdict(list)
	for field in clicks:
		if field.name or field.index is None or not field.rect or field.editable or field.context.get('color'):
			continue
		w, h = field.rect['w'], field.rect['h']
		if not (10 <= w <= 38 and 10 <= h <= 38 and max(w, h) <= 1.8 * min(w, h)):
			continue
		node = nodes[field.index]
		if any(child.tag_name == 'svg' for child in _descendants(node)):
			continue
		parent = node.parent
		if parent is not None and parent.tag_name == 'tr' and parent.parent is not None:
			scope = parent.parent
		else:
			scope = parent
		if scope is not None:
			by_scope[id(scope)].append(field)
	for group in by_scope.values():
		if len(group) < 9:
			continue
		rows: list[list[Candidate]] = []
		for item in sorted(group, key=lambda c: (c.rect['y'], c.rect['x'])):  # type: ignore[index]
			if rows and abs(item.rect['y'] - rows[-1][0].rect['y']) <= 3:  # type: ignore[index]
				rows[-1].append(item)
			else:
				rows.append([item])
		if len(rows) < 3:
			continue
		col_counts = {len(r) for r in rows}
		if len(col_counts) != 1 or next(iter(col_counts)) < 3:
			continue
		for r_idx, row in enumerate(rows, 1):
			row.sort(key=lambda c: c.rect['x'])  # type: ignore[index]
			for c_idx, cell in enumerate(row, 1):
				cell.context['grid_cell'] = f'{r_idx}x{c_idx}'
				if 'icon_hint' not in cell.context:
					cell.context['icon_hint'] = f'table {r_idx}x{c_idx}'


def _item_shape(node: EnhancedDOMTreeNode) -> tuple[str, str | None, tuple[str, ...] | None]:
	identity = (node.tag_name, node.attributes.get('role'))
	if node.tag_name in {'article', 'li', 'tr'} or identity[1] in {'article', 'listitem', 'row'}:
		return (*identity, None)
	return (*identity, tuple(child.tag_name for child in node.children if child.tag_name != '#text'))


def _describe_repeated_controls(
	clicks: list[Candidate], nodes: dict[int, EnhancedDOMTreeNode], *, viewport: tuple[int, int] | None = None
) -> None:
	"""Use exclusive item branches to tell equal-label controls apart, without merging their identities."""
	groups: dict[tuple[str, str], list[tuple[Candidate, EnhancedDOMTreeNode]]] = defaultdict(list)
	name_counts = Counter(field.name for field in clicks if field.name and field.index is not None)
	indexed = {id(nodes[field.index]): field for field in clicks if field.index is not None and field.name}
	for field in clicks:
		if field.index is not None and field.name:
			node = nodes[field.index]
			groups[field.role, field.name].append((field, node))
			if name_counts[field.name] > 1 and (label := _form_row_label(node)) and label != field.name:
				field.context['row'] = label
			for ancestor in _control_ancestors(node):
				if (container := indexed.get(id(ancestor))) and container.name == field.name:
					field.context['inside_same_label'] = 'true'
					container.context['contains_same_label'] = 'true'
					break
	for group in groups.values():
		if len(group) < 2:
			continue
		# Disambiguate identically named parent vs leaf controls in multi-column cascaders/trees.
		branch_flags: list[bool] = []
		for _, node in group:
			is_parent = False
			for scope in (node, *list(_control_ancestors(node))[:3]):
				if scope.tag_name == 'li' or scope.attributes.get('role') in {'menuitem', 'treeitem', 'option'}:
					if scope.attributes.get('aria-haspopup') == 'true' or bool(scope.attributes.get('aria-owns')):
						is_parent = True
					break
			branch_flags.append(is_parent)
		if any(branch_flags) and not all(branch_flags):
			for (field, _), is_parent in zip(group, branch_flags, strict=True):
				field.context['cascader_role'] = 'parent (has submenu)' if is_parent else 'leaf'
		paths = [list(_control_ancestors(node)) for _, node in group]
		counts = Counter(id(parent) for path in paths for parent in path)
		positions: dict[tuple, dict[int, int]] = {}
		for (field, node), path in zip(group, paths, strict=True):
			fallback = ''
			for scope in path:
				if counts[id(scope)] != 1:
					break  # A shared container can leak a neighboring item's content.
				text = _scope_text(scope, exclude=node, viewport=viewport)
				if text == field.name:
					text = ''
				shape = _item_shape(scope)
				if text:
					fallback = text if shape[2] is None else fallback or text
				parent = scope.parent
				if parent is None or counts[id(parent)] < 2:
					continue
				position_key = (id(parent), shape)
				if position_key not in positions:
					peers = [
						child
						for child in parent.children
						if 'hidden' not in child.attributes
						and child.attributes.get('aria-hidden') != 'true'
						and _item_shape(child) == shape
					]
					positions[position_key] = (
						{id(child): ordinal for ordinal, child in enumerate(peers, 1)}
						if sum(counts[id(child)] == 1 for child in peers) > 1
						else {}
					)
				peers_by_id = positions[position_key]
				if id(scope) in peers_by_id:
					# Preserve an item's ordinal when its text scrolls away. Purely visual
					# items have no text evidence at any scroll position.
					if not text and _scope_text(scope, exclude=node) in ('', field.name):
						continue
					field.context['item_position'] = f'{peers_by_id[id(scope)]} of {len(peers_by_id)}'
					fallback = text or fallback
					break
			if fallback:
				field.context['nearby_text'] = fallback
				field.nearby_text_inferred = True


def _covers_click(surface: EnhancedDOMTreeNode, clicked: EnhancedDOMTreeNode) -> bool:
	area, rect = clicked.absolute_position, surface.absolute_position
	if not area or not rect:
		return False
	x, y = area.x + area.width / 2, area.y + area.height / 2
	return rect.x < x < rect.x + rect.width and rect.y < y < rect.y + rect.height


def _has_only_layout_attributes(node: EnhancedDOMTreeNode) -> bool:
	# Vue inserts an empty scope attribute for CSS. Other data attributes can carry delegated action parameters.
	return all(
		name in {'class', 'style'} or (not value and re.fullmatch(r'data-v-[0-9a-f]{8}', name) is not None)
		for name, value in node.attributes.items()
	)


def same_click_surface(first: EnhancedDOMTreeNode, second: EnhancedDOMTreeNode) -> bool:
	"""Require one containing control and a passive path to the nested label."""
	for child, container in ((first, second), (second, first)):
		while child is not None and child is not container:
			if child.tag_name not in {'div', 'span'} or child.has_js_click_listener or not _has_only_layout_attributes(child):
				break
			child = child.parent
		if child is container:
			return True
	return False


_GENERIC_CONTAINER_TAGS = frozenset(
	{'div', 'span', 'section', 'main', 'article', 'form', 'header', 'footer', 'nav', 'aside', 'ul', 'ol'}
)
_GENERIC_CONTAINER_ROLES = frozenset({'div', 'span', 'generic', 'none', 'presentation', 'group', 'region', 'toolbar', 'list'})

_ACTION_WORDS = {
	'like': {'like', 'liked', 'praise', 'upvote'},
	'bookmark': {'collect', 'collected', 'favorite', 'favourites', 'bookmark', 'bookmarked'},
	'comment': {'comment', 'comments', 'reply', 'chat'},
	'share': {'share', 'forward', 'repost'},
}
_ACTION_BAR_WORDS = {'engage', 'interact', 'action', 'toolbar', 'footer', 'ops'}
_COUNT_LABEL = re.compile(r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[万千wkm]?\+?', re.IGNORECASE)
_IDENTIFIER_WORDS = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+')


def _identifier_words(value: str) -> list[str]:
	return [word.lower() for word in _IDENTIFIER_WORDS.findall(value)]


def _has_click_handler(node: EnhancedDOMTreeNode) -> bool:
	# BU includes cursor:pointer guesses in has_js_click_listener. DOMSnapshot's isClickable
	# corroborates a listener; pointer styling alone also occurs on passive number displays.
	return 'onclick' in node.attributes or bool(
		node.has_js_click_listener and node.snapshot_node and node.snapshot_node.is_clickable
	)


def _owns_click(node: EnhancedDOMTreeNode) -> bool:
	return (
		_has_click_handler(node)
		or node.tag_name in {'button', 'a', 'input', 'select', 'textarea'}
		or node.attributes.get('role') in {'button', 'link', 'tab', 'menuitem'}
	)


def _count_action_hint(node: EnhancedDOMTreeNode, name: str) -> str | None:
	"""Resolve an icon/count to one action without borrowing labels from nested controls."""
	clean_name = ''.join(rules.strip_icon_glyphs(name).split())
	if clean_name and not _COUNT_LABEL.fullmatch(clean_name):
		return None
	if not (_has_click_handler(node) or node.tag_name == 'button' or _role(node) == 'button') and not any(
		_ACTION_BAR_WORDS.intersection(_identifier_words(p.attributes.get('class', ''))) for p in _control_ancestors(node)
	):
		return None
	hints: set[str] = set()
	pending = [(node, 0)]
	while pending:
		current, depth = pending.pop()
		keys = ['class', 'data-testid', 'data-e2e']
		if current.tag_name == 'use':
			keys.extend(('href', 'xlink:href'))
		for key in keys:
			if not (value := current.attributes.get(key)):
				continue
			words = _identifier_words(value.rsplit('#', 1)[-1] if key in {'href', 'xlink:href'} else value)
			hints.update(hint for hint, synonyms in _ACTION_WORDS.items() if synonyms.intersection(words))
			if any(a in {'thumb', 'thumbs'} and b == 'up' for a, b in zip(words, words[1:])):
				hints.add('like')
		if len(hints) > 1:
			return None
		if depth < 3:
			pending.extend((child, depth + 1) for child in current.children if not _owns_click(child))
	return next(iter(hints), None)


def _in_navigation(node: EnhancedDOMTreeNode) -> bool:
	return any(
		p.tag_name == 'nav' or p.attributes.get('role') in {'navigation', 'tablist', 'menubar'}
		for p in _control_ancestors(node, limit=32)
	)


def _clipped_area(outer: dict[str, int], inner: dict[str, int]) -> int:
	x1 = max(outer['x'], inner['x'])
	y1 = max(outer['y'], inner['y'])
	x2 = min(outer['x'] + outer['w'], inner['x'] + inner['w'])
	y2 = min(outer['y'] + outer['h'], inner['y'] + inner['h'])
	return max(0, x2 - x1) * max(0, y2 - y1)


def _has_own_media(node: EnhancedDOMTreeNode, exclude_ids: set[int]) -> bool:
	stack = [child for child in node.children if id(child) not in exclude_ids]
	seen = 0
	while stack and seen < 60:
		cur = stack.pop()
		seen += 1
		if cur.tag_name in {'img', 'video', 'canvas'}:
			rect = cur.absolute_position
			if rect and rect.width >= 48 and rect.height >= 48:
				return True
			continue
		for child in cur.children:
			if id(child) not in exclude_ids:
				stack.append(child)
	return False


def _drop_click_wrappers(
	clicks: list[Candidate],
	nodes: dict[int, EnhancedDOMTreeNode],
	viewport: tuple[int, int] | None = None,
	for_targets: dict[int, EnhancedDOMTreeNode] | None = None,
) -> list[Candidate]:
	# Nested layout elements can describe the same click several times. Keep the inner
	# surface only when the outer candidate's click point is already inside it.
	indexed = {id(nodes[candidate.index]): candidate for candidate in clicks if candidate.index is not None}
	wrappers: dict[int, Candidate] = {}
	removed: set[str] = set()
	for candidate in clicks:
		if candidate.index is None or not candidate.name:
			continue
		node = nodes[candidate.index]
		parent = node.parent
		# A bare hash link can be the text surface of a clickable list item.
		# Keep links with their own navigation or handlers as separate controls.
		if (
			node.tag_name == 'a'
			and candidate.role == 'link'
			and node.attributes.get('href') == '#'
			and not node.has_js_click_listener
			and not {'target', 'download'} & node.attributes.keys()
			and parent is not None
			and parent.tag_name == 'li'
			and parent.has_js_click_listener
			and (owner := indexed.get(id(parent))) is not None
			and owner.role == 'listitem'
			and owner.name == candidate.name
			and _covers_click(node, parent)
		):
			removed.add(candidate.key)
		hint_only_risk = bool(candidate.risky_effect and candidate.risky_effect == candidate.context.get('action_hint'))
		if (
			candidate.role in {'div', 'span'}
			and node.tag_name == candidate.role
			and not node.has_js_click_listener
			and not (node.snapshot_node and node.snapshot_node.is_clickable)
			and not {'role', 'tabindex', 'aria-label', 'aria-labelledby'} & node.attributes.keys()
			and not (
				candidate.editable or candidate.states or (candidate.risky_effect and not hint_only_risk) or candidate.is_submit
			)
		):
			wrappers[id(node)] = candidate
	for candidate in wrappers.values():
		assert candidate.index is not None
		node = nodes[candidate.index]
		parent = node.parent
		while parent is not None and (outer := wrappers.get(id(parent))) is not None:
			if outer.name == candidate.name and outer.role == candidate.role and _covers_click(node, parent):
				removed.add(outer.key)
			parent = parent.parent
		# Text drawn inside an interactive layout surface can enter the selector map on its own.
		# Ancestry and a passive path distinguish such labels from a separate same-named control.
		if not _has_only_layout_attributes(node):
			continue
		parent = node.parent
		while parent is not None and parent.tag_name in {'div', 'span'}:
			if parent.has_js_click_listener or (parent.snapshot_node and parent.snapshot_node.is_clickable):
				owner = indexed.get(id(parent))
				if (
					owner
					and owner.name == candidate.name
					and (not candidate.risky_effect or owner.risky_effect == candidate.risky_effect)
					and _covers_click(parent, node)
				):
					removed.add(candidate.key)
				break
			if not _has_only_layout_attributes(parent):
				break
			parent = parent.parent
	risky_or_hinted_owners = {nid: c for nid, c in indexed.items() if c.context.get('action_hint') or c.risky_effect}
	# The same click can be offered on the icon, any retained count, and the listener that owns them.
	# Stop at the nearest independent control so neighboring/nested actions keep their own effect.
	for child in clicks if risky_or_hinted_owners else ():
		if child.index is None or child.key in removed:
			continue
		node = nodes[child.index]
		icon = not child.name and (
			node.tag_name in {'svg', 'path', 'i', 'img'}
			or (node.tag_name in {'span', 'em'} and _has_only_layout_attributes(node))
		)
		if not (icon or (node.tag_name in {'span', 'em', 'div'} and child.name)) or _owns_click(node):
			continue
		parent = next((p for p in _control_ancestors(node) if _owns_click(p)), None)
		owner = risky_or_hinted_owners.get(id(parent))
		if not parent or not owner or not _covers_click(parent, node):
			continue
		if icon:
			removed.add(child.key)
		elif child.name == owner.name or (owner.name and child.name in owner.name):
			if hint := owner.context.get('action_hint'):
				child.context['action_hint'] = hint
			if owner.risky_effect and not child.risky_effect:
				child.risky_effect = owner.risky_effect
	# Collapse duplicate visible proxies bound to the same hidden native checkbox/radio input.
	proxy_groups: dict[int, list[Candidate]] = defaultdict(list)
	for candidate in clicks:
		if candidate.key in removed or candidate.index is None:
			continue
		if (
			candidate.role in {'checkbox', 'radio'}
			and (proxy := _hidden_control_target(nodes[candidate.index], for_targets)) is not None
		):
			proxy_groups[id(proxy)].append(candidate)
	for group in proxy_groups.values():
		if len(group) < 2:
			continue

		def _proxy_rank(c: Candidate) -> tuple[bool, bool, bool, int]:
			n = nodes[c.index] if c.index is not None else None
			area = (c.rect['w'] * c.rect['h']) if c.rect else 0
			return (
				n is not None and n.tag_name == 'label',
				bool(n and n.has_js_click_listener),
				bool(n and n.snapshot_node and n.snapshot_node.is_clickable),
				area,
			)

		best = max(group, key=_proxy_rank)
		for other in group:
			if other.key != best.key:
				removed.add(other.key)
	# Collapse single-branch concentric unlabeled icon wrappers (e.g. div > div > div > svg/image)
	# without ever collapsing a container that holds multiple distinct sibling controls.
	remaining = [c for c in clicks if c.key not in removed]
	unlabeled_ids = {
		id(nodes[c.index]): c
		for c in remaining
		if c.index is not None
		and not c.name
		and not (c.editable or c.is_submit or (c.risky_effect and c.risky_effect != c.context.get('action_hint')))
		and nodes[c.index].tag_name not in {'input', 'textarea', 'select'}
	}
	if len(unlabeled_ids) >= 2:
		descendant_counts: Counter[int] = Counter()
		for c in remaining:
			if c.index is None:
				continue
			ancestor = nodes[c.index].parent
			while ancestor is not None:
				if id(ancestor) in unlabeled_ids:
					descendant_counts[id(ancestor)] += 1
				ancestor = ancestor.parent
		parent_of: dict[int, int] = {}
		children_of: dict[int, list[int]] = defaultdict(list)
		for nid, cand in unlabeled_ids.items():
			ancestor = nodes[cand.index].parent if cand.index is not None else None
			while ancestor is not None:
				if id(ancestor) in unlabeled_ids:
					parent_of[nid] = id(ancestor)
					children_of[id(ancestor)].append(nid)
					break
				ancestor = ancestor.parent
		visited_chains: set[int] = set()
		for nid in unlabeled_ids:
			if nid in parent_of or nid in visited_chains:
				continue
			# Walk single-branch chain from root down.
			chain = [nid]
			curr = nid
			while len(children_of[curr]) == 1:
				nxt = children_of[curr][0]
				# Ensure curr does not also wrap any OTHER named/interactive candidate outside this chain.
				if descendant_counts[curr] != descendant_counts[nxt] + 1:
					break
				nxt_idx = unlabeled_ids[nxt].index
				curr_idx = unlabeled_ids[curr].index
				if (
					nxt_idx is None
					or curr_idx is None
					or not (_covers_click(nodes[nxt_idx], nodes[curr_idx]) and _covers_click(nodes[curr_idx], nodes[nxt_idx]))
				):
					break
				chain.append(nxt)
				curr = nxt
			visited_chains.update(chain)
			if len(chain) < 2:
				continue

			def _icon_rank(node_id: int) -> tuple[bool, bool, bool, bool, bool, int]:
				c = unlabeled_ids[node_id]
				n = nodes[c.index] if c.index is not None else None
				area = (c.rect['w'] * c.rect['h']) if c.rect else 10**9
				semantic_control = bool(
					n
					and (
						(n.tag_name == 'a' and n.attributes.get('href'))
						or n.tag_name == 'button'
						or n.attributes.get('role') in {'button', 'link', 'menuitem'}
					)
				)
				return (
					bool(c.risky_effect),
					semantic_control,
					bool(n and n.has_js_click_listener),
					bool(n and n.snapshot_node and n.snapshot_node.is_clickable),
					bool(n and n.tag_name not in {'svg', 'img', 'image', 'path'}),
					-area,
				)

			keep_id = max(chain, key=_icon_rank)
			for node_id in chain:
				if node_id != keep_id:
					removed.add(unlabeled_ids[node_id].key)
	# Drop unlabeled generic layout containers wrapping multiple clickable controls when either:
	# (a) the container spans most of the viewport (clicking its center blindly hits an inner control), or
	# (b) its clickable descendants partition >=85% of its area and cover its center (e.g. split-button wrappers).
	post_chain = [c for c in clicks if c.key not in removed and c.index is not None]
	direct_clickable_descendants: dict[int, list[Candidate]] = defaultdict(list)
	post_by_id = {id(nodes[c.index]): c for c in post_chain if c.index is not None}
	for c in post_chain:
		assert c.index is not None
		ancestor = nodes[c.index].parent
		while ancestor is not None:
			if id(ancestor) in post_by_id:
				direct_clickable_descendants[id(ancestor)].append(c)
				break
			ancestor = ancestor.parent
	vw, vh = viewport or (0, 0)
	for nid, container in post_by_id.items():
		if (
			container.editable
			or container.risky_effect
			or container.context.get('action_hint')
			or container.is_submit
			or container.rect is None
			or container.index is None
		):
			continue
		node = nodes[container.index]
		if node.tag_name not in _GENERIC_CONTAINER_TAGS or container.role not in _GENERIC_CONTAINER_ROLES:
			continue
		kids = [k for k in direct_clickable_descendants.get(nid, ()) if k.rect is not None and k.index is not None]
		if len(kids) < 2:
			continue
		c_area = container.rect['w'] * container.rect['h']
		if c_area <= 0:
			continue
		has_explicit_label = bool(
			node.attributes.get('aria-label')
			or node.attributes.get('aria-labelledby')
			or node.attributes.get('title')
			or node.attributes.get('data-tooltip')
		)
		oversized = (
			not has_explicit_label and vw > 0 and vh > 0 and container.rect['w'] >= 0.6 * vw and container.rect['h'] >= 0.45 * vh
		)
		kid_ids = {id(nodes[k.index]) for k in kids if k.index is not None}
		container_clickable = node.has_js_click_listener or bool(node.snapshot_node and node.snapshot_node.is_clickable)
		control_kid_ids = {
			id(nodes[k.index])
			for k in kids
			if k.index is not None
			and (
				(
					nodes[k.index].has_js_click_listener
					and not (
						nodes[k.index].tag_name == 'span'
						and not _has_click_handler(nodes[k.index])
						and _has_only_layout_attributes(nodes[k.index])
					)
				)
				or nodes[k.index].tag_name in {'button', 'input', 'select', 'textarea', 'a'}
				or nodes[k.index].attributes.get('role') in {'button', 'link', 'menuitem', 'option', 'tab', 'checkbox', 'radio'}
				or (not container_clickable and (snap := nodes[k.index].snapshot_node) is not None and bool(snap.is_clickable))
			)
		}
		has_own_text = bool(_scope_text(node, exclude=None, skip_controls=True, skip_nodes=control_kid_ids))
		has_own_media = node.has_js_click_listener and _has_own_media(node, kid_ids)
		# Protect clickable cards (e.g. <section onclick="open()"><img/><a/><button/></section>):
		# if the container carries its own JS click listener AND its own media surface, only drop it
		# when clickable descendants tightly partition >=85% of its area and cover its center.
		tight_partition = True
		if has_own_media:
			cx = container.rect['x'] + container.rect['w'] / 2
			cy = container.rect['y'] + container.rect['h'] / 2
			center_covered = any(
				k.rect is not None
				and k.rect['x'] <= cx <= k.rect['x'] + k.rect['w']
				and k.rect['y'] <= cy <= k.rect['y'] + k.rect['h']
				for k in kids
			)
			covered_area = sum(_clipped_area(container.rect, k.rect) for k in kids if k.rect is not None)
			tight_partition = center_covered and covered_area >= 0.85 * c_area
		unlabeled_delegated = (
			not has_explicit_label and not container.states and (not container.name or not has_own_text) and tight_partition
		)
		if oversized or unlabeled_delegated:
			removed.add(container.key)
	return [candidate for candidate in clicks if candidate.key not in removed]


def _options(node: EnhancedDOMTreeNode) -> list[EnhancedDOMTreeNode]:
	options = []
	for child in node.children:
		if child.tag_name == 'option':
			options.append(child)
		elif child.tag_name == 'optgroup':
			options.extend(opt for opt in child.children if opt.tag_name == 'option')
	return options


def _option_text(node: EnhancedDOMTreeNode) -> str:
	return ' '.join(''.join(child.node_value for child in node.children if child.tag_name == '#text').split())


async def selected_option(
	browser_session: BrowserSession,
	node: EnhancedDOMTreeNode,
	*,
	live: bool = False,
	include_value: bool = False,
) -> tuple[int, str] | tuple[int, str, str] | None:
	"""Read the one-based selection, allowing change handlers to settle for verification."""
	if not live:
		for ordinal, option in enumerate(_options(node), 1):
			if _states(option).get('selected'):
				text = _option_text(option)
				return (ordinal, text, option.attributes.get('value') or text) if include_value else (ordinal, text)
	# Collapsed native selects can omit option AX nodes. Read the DOM property rather
	# than the selected HTML attribute, which describes the initial selection.
	try:
		cdp = await browser_session.cdp_client_for_node(node)
		resolved = await cdp.cdp_client.send.DOM.resolveNode(
			params={'backendNodeId': node.backend_node_id}, session_id=cdp.session_id
		)
		object_id = resolved['object'].get('objectId')
		if not object_id:
			return None
		try:
			result = await cdp.cdp_client.send.Runtime.callFunctionOn(
				params={
					'objectId': object_id,
					'functionDeclaration': """
						async function(waitForChange) {
							// Run on the same timer queue as delayed change handlers before verifying.
							if (waitForChange) await new Promise(resolve => setTimeout(resolve, 100));
							if (!this.isConnected || this.selectedIndex < 0) return null;
							const index = this.selectedIndex;
							const opt = this.options[index];
							return [index + 1, opt.text, opt.value];
						}
					""",
					'arguments': [{'value': live}],
					'awaitPromise': True,
					'returnByValue': True,
				},
				session_id=cdp.session_id,
			)
			value = result['result'].get('value')
			if isinstance(value, list) and len(value) >= 2:
				ordinal = int(value[0])
				text = ' '.join(str(value[1]).split())
				if include_value:
					opt_val = str(value[2]) if len(value) >= 3 and value[2] is not None else text
					return ordinal, text, opt_val
				return ordinal, text
		finally:
			await cdp.cdp_client.send.Runtime.releaseObject(params={'objectId': object_id}, session_id=cdp.session_id)
	except Exception as exc:
		logger.debug('Could not read selection for node %s: %s', node.backend_node_id, exc)
	return None


def _visibility_omission(node: EnhancedDOMTreeNode, width: int, height: int) -> OmissionReason | None:
	# BU already applied the frame and scroll offsets to absolute_position.
	rect = node.absolute_position
	if rect is None or rect.width <= 0 or rect.height <= 0:
		return 'no_rect'
	attrs = node.attributes
	is_text_field = node.tag_name == 'textarea' or (
		node.tag_name == 'input' and attrs.get('type', 'text').lower() in _TEXT_INPUTS
	)
	if is_text_field and attrs.get('aria-hidden') == 'true' and attrs.get('tabindex') == '-1':
		return 'not_visible'
	ancestor: EnhancedDOMTreeNode | None = node
	while ancestor is not None and ancestor.tag_name != '#document':
		styles = ancestor.snapshot_node.computed_styles if ancestor.snapshot_node else None
		if styles and (float(styles.get('opacity') or '1') <= 0 or styles.get('content-visibility') == 'hidden'):
			return 'not_visible'
		if (
			ancestor is node
			and styles
			and (styles.get('display') == 'none' or styles.get('visibility') in {'hidden', 'collapse'})
		):
			return 'not_visible'
		ancestor = ancestor.parent
	if rect.x >= width or rect.y >= height or rect.x + rect.width <= 0 or rect.y + rect.height <= 0:
		return 'outside_viewport'
	return 'not_visible' if node.is_visible is False else None


def _visible(node: EnhancedDOMTreeNode, width: int, height: int) -> bool:
	return _visibility_omission(node, width, height) is None


def diagnostic_rect(node: EnhancedDOMTreeNode) -> dict[str, float] | None:
	r = node.absolute_position
	return {'x': r.x, 'y': r.y, 'width': r.width, 'height': r.height} if r is not None else None


def _offscreen_direction(rect: dict[str, float], width: int, height: int) -> Literal['above', 'below', 'left', 'right'] | None:
	if rect['y'] + rect['height'] <= 0:
		return 'above'
	if rect['y'] >= height:
		return 'below'
	if rect['x'] + rect['width'] <= 0:
		return 'left'
	if rect['x'] >= width:
		return 'right'
	return None


def add_candidate_omission(
	audit: list[CandidateOmission],
	text: str,
	operation: Operation,
	key: str,
	label: str,
	reason: OmissionReason,
	*,
	diagnostics: list[DiagnosticOmission] | None = None,
	node: EnhancedDOMTreeNode | None = None,
	viewport: tuple[int, int] | None = None,
	rect: dict[str, float] | None = None,
) -> None:
	if diagnostics is not None:
		rect = diagnostic_rect(node) if node is not None else rect
		direction = None
		if reason == 'outside_viewport' and rect is not None and viewport is not None:
			direction = _offscreen_direction(rect, *viewport)
		diagnostics.append(
			DiagnosticOmission(
				operation=operation, key=key, label=label[:200], reason=reason, rect=rect, direction=direction, node=node
			)
		)
	if len(audit) < 20 and label and label in text:
		audit.append(CandidateOmission(operation=operation, key=key, label=label, reason=reason))


def _audit_unindexed_controls(
	summary: BrowserStateSummary,
	audit: list[CandidateOmission],
	text: str,
	width: int,
	height: int,
	diagnostics: list[DiagnosticOmission] | None = None,
) -> None:
	# BU may reject a disabled control or an offscreen control before assigning an index.
	# Read the original nodes of this same snapshot so the omission still has a source.
	root = summary.dom_state._root
	if root is None or (not text and diagnostics is None):
		return
	indexed = {(node.target_id, node.backend_node_id) for node in summary.dom_state.selector_map.values()}
	pending = [root.original_node]
	while pending and (diagnostics is not None or len(audit) < 20):
		node = pending.pop()
		if node.content_document:
			pending.append(node.content_document)
		pending.extend(reversed(node.children_and_shadow_roots))
		if (node.target_id, node.backend_node_id) in indexed:
			continue
		if node.tag_name not in {'button', 'input', 'textarea', 'select', 'a'} and node.attributes.get('role') != 'button':
			continue
		label = _name(node)
		if diagnostics is None and (not label or label not in text):
			continue
		reason = _visibility_omission(node, width, height)
		if reason is None and _states(node).get('disabled'):
			reason = 'disabled'
		if reason is not None:
			key = f'dom:{node.target_id}:{node.backend_node_id}'
			add_candidate_omission(
				audit,
				text,
				'SELECT' if node.tag_name == 'select' else 'CLICK',
				key,
				label,
				reason,
				diagnostics=diagnostics,
				node=node,
				viewport=(width, height),
			)


def _owning_frame(node: EnhancedDOMTreeNode) -> EnhancedDOMTreeNode | None:
	parent = node.parent
	while parent is not None and parent.tag_name not in {'iframe', 'frame'}:
		parent = parent.parent
	return parent


def _viewport_origin(node: EnhancedDOMTreeNode) -> tuple[float, float] | None:
	if (rect := node.absolute_position) is None:
		return None
	x, y = rect.x, rect.y
	# BU adds each iframe's border-box origin. Its document starts inside the border.
	parent = node.parent
	while parent is not None:
		if parent.tag_name in {'iframe', 'frame'} and parent.snapshot_node and (client := parent.snapshot_node.clientRects):
			x += client.x
			y += client.y
		parent = parent.parent
	return x, y


def _viewport_rect(node: EnhancedDOMTreeNode, width: int, height: int) -> dict[str, int] | None:
	rect, origin = node.absolute_position, _viewport_origin(node)
	if rect is None or origin is None:
		return None
	x, y = origin
	left, top = max(0, math.floor(x)), max(0, math.floor(y))
	right, bottom = min(width, math.ceil(x + rect.width)), min(height, math.ceil(y + rect.height))
	if left >= right or top >= bottom:
		return None
	return {'x': left, 'y': top, 'w': right - left, 'h': bottom - top}


def _rich_text_value(node: EnhancedDOMTreeNode, limit: int = 120) -> str:
	"""Extract bounded visible text inside a contenteditable node, skipping aria-hidden/placeholder nodes."""
	parts: list[str] = []
	chars = 0
	visited = 0
	stack = list(reversed(node.children))
	while stack and visited < 200 and chars < limit + 16:
		cur = stack.pop()
		visited += 1
		if cur.tag_name == '#text':
			cleaned = re.sub(r'[\u200b-\u200d\ufeff]', '', cur.node_value or '')
			if cleaned.strip():
				parts.append(cleaned)
				chars += len(cleaned)
			continue
		attrs = cur.attributes
		if attrs.get('aria-hidden') == 'true' or 'hidden' in attrs:
			continue
		classes = attrs.get('class', '').lower()
		if 'placeholder' in classes:
			continue
		if cur.children:
			stack.extend(reversed(cur.children))
	return ' '.join(' '.join(parts).split())[:limit]


def _element(
	index: int,
	node: EnhancedDOMTreeNode,
	url: str,
	settings: JevSettings,
	width: int,
	height: int,
	for_targets: dict[int, EnhancedDOMTreeNode] | None = None,
) -> Candidate:
	attrs, tag, role, states = node.attributes, node.tag_name, _role(node), _states(node)
	if role not in {'checkbox', 'radio'} and (proxy := _hidden_control_target(node, for_targets)) is not None:
		role = _role(proxy)
		for state_key, state_val in _states(proxy).items():
			if state_key in {'checked', 'indeterminate', 'disabled', 'required'}:
				states[state_key] = state_val
	context, form_key, dialog_key = _context(node)
	kind = attrs.get('type', 'text').lower() if tag == 'input' else None
	content_editable = 'contenteditable' in attrs and attrs['contenteditable'].lower() != 'false'
	editable = (
		kind != 'password'
		and not (states.get('disabled') or states.get('readonly'))
		and (
			tag == 'textarea'
			or kind in _TEXT_INPUTS
			or states.get('editable')
			or content_editable
			or (tag != 'select' and role in {'textbox', 'searchbox'})
		)
	)
	rich_text = editable and tag not in {'input', 'textarea'} and bool(content_editable or states.get('editable'))
	try:
		href = urljoin(url, attrs['href']) if attrs.get('href') else None
	except ValueError:
		href = None
	name, name_source = describe_name(node, for_targets)
	placeholder = _short(attrs.get('placeholder'), 80) or None
	if editable and tag in {'html', 'body'}:
		role = 'textbox'
		frame = _owning_frame(node)
		if frame:
			title = _clean_label(frame.attributes.get('title'), 104) or _clean_label(frame.attributes.get('name'), 104)
			name = f'{title} (iframe body)' if title else 'iframe body'
			name_source = 'iframe_host'
	if (editable or tag == 'select') and (hint := _field_hint(node, name, placeholder)):
		context['field_hint'] = hint
	action_hint = None
	if tag in {'span', 'div', 'i', 'button'} and not editable and not href and role not in {'link', 'tab', 'navigation'}:
		action_hint = _count_action_hint(node, name)
		if action_hint:
			context['action_hint'] = action_hint
	risky_effect = None
	if settings.checks.mode('risky_action') != 'off':
		risky_effect = rules.risky_effect(
			role, name, settings.risky_action_labels, action_hint=action_hint, in_nav=_in_navigation(node)
		)
	field_value: str | None = None
	if tag in {'textarea', 'input'}:
		field_value = '***' if kind == 'password' else attrs.get('value', '')[:120]
	elif rich_text:
		field_value = _rich_text_value(node)
	return Candidate(
		key=str(index),
		kind='element',
		index=index,
		role=role,
		name=name,
		tag=tag,
		input_type=kind,
		value=field_value,
		states=states,
		placeholder=placeholder,
		aria_label=attrs.get('aria-label'),
		href=href[:200] if href and rules.http_url(href) else None,
		context=context,
		rect=_viewport_rect(node, width, height),
		click_path=(id(node), *(id(parent) for parent in _control_ancestors(node))),
		editable=editable,
		rich_text=rich_text,
		is_submit=rules.is_ordinary_submit(tag, kind, attrs.get('type'), bool(form_key or 'form' in attrs)),
		risky_effect=risky_effect,
		form_key=form_key,
		dialog_key=dialog_key,
		document_key=_document_key(node),
		name_source=name_source,
	)


async def _add_options(browser: BrowserSession, node: EnhancedDOMTreeNode, field: Candidate, candidates: list[Candidate]) -> int:
	options = _options(node)
	pairs = [(_option_text(option), option.attributes.get('value')) for option in options]
	selection = await selected_option(browser, node)
	excluded = 0
	for k, option in enumerate(options):
		states = _states(option)
		if states.get('disabled') or (
			option.parent and option.parent.tag_name == 'optgroup' and 'disabled' in option.parent.attributes
		):
			continue
		match = rules.select_match_text(pairs, k)
		if match is None:
			excluded += 1
			continue
		text, _ = pairs[k]
		states['selected'] = selection is not None and selection[0] == k + 1
		context = dict(field.context)
		if field.name:
			if field.name_source == 'text' and len(pairs) > 4 and len(field.name) > 40:
				context['select'] = f'{pairs[0][0]}..{pairs[-1][0]} ({len(pairs)} options)'[:60]
			else:
				context['select'] = field.name[:60]
		candidates.append(
			Candidate(
				key=f'{field.key}:{k + 1}',
				kind='option',
				role='option',
				name=text[:120],
				tag='option',
				index=field.index,
				states=states,
				value=selection[1][:120] if selection else None,
				option_text=text,
				match_text=match,
				context=context,
				form_key=field.form_key,
				dialog_key=field.dialog_key,
			)
		)
	return excluded


def _result_states(candidate: Candidate) -> dict[str, bool]:
	# Focus guides the next action, but moving it alone has no effect on the task result.
	return {key: value for key, value in candidate.states.items() if key != 'focused'}


def fingerprint(obs: Observation) -> str:
	candidates = {c.key: c for items in obs.candidates.values() for c in items}
	payload = [
		obs.url,
		obs.title,
		obs.scroll['y'],
		sorted(t['url'] for t in obs.tabs),
		rules.content_lines(obs.visible_text),
		[
			[c.key, c.role, c.name, c.value, sorted(_result_states(c).items())]
			for c in sorted(candidates.values(), key=lambda c: c.key)
		],
	]
	if obs.scroll_regions:
		payload.append([(r.key, r.scroll_top, r.scroll_height, r.client_height) for r in obs.scroll_regions])
	if obs.editor_format:
		payload.append(obs.editor_format)
	return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


_TITLE_BADGE_PREFIX_RE = re.compile(r'^\s*[(\[（【]\s*\d+\+?\s*[)\]）】]')
_LIVE_NUMBER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
	# Clocks / timestamps / media durations / stopwatches: 12:00:01, 00:01 / 05:00, 3:05 PM, 2026-12-25T12:00:01Z
	(re.compile(r'(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:\s*(?:am|pm)(?![A-Za-z])|Z(?![A-Za-z]))?', re.IGNORECASE), '#'),
	(re.compile(r'(?<!\d)\d{1,2}\s*时\s*\d{1,2}\s*分(?:\s*\d{1,2}\s*秒)?'), '#'),
	# Relative times / durations / countdowns (English)
	(
		re.compile(
			r'(?<!\d)\d+(?:\.\d+)?\s*(?:ms|msecs?|milliseconds?|s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?|d|days?)\s*(?:ago|left|remaining)(?![A-Za-z])',
			re.IGNORECASE,
		),
		'#',
	),
	(
		re.compile(
			r'(?<!\d)\d+(?:\.\d+)?\s*(?:ms|msecs?|milliseconds?|secs?|seconds?|mins?|minutes?)(?![A-Za-z])', re.IGNORECASE
		),
		'#',
	),
	# Bare lowercase seconds like "5s" or "59s" (1-3 digits; keeps uppercase "100S" and decades "1990s" exact)
	(re.compile(r'(?<!\d)\d{1,3}(?:\.\d+)?s(?![A-Za-z])'), '#'),
	# Relative times / durations / countdowns (Chinese)
	(re.compile(r'(?<!\d)\d+(?:\.\d+)?\s*(?:毫秒|秒钟?|分钟|小时|天)\s*(?:前|后|内|倒计时)'), '#'),
	(re.compile(r'(?<!\d)\d+(?:\.\d+)?\s*(?:毫秒|秒钟?)'), '#'),
	(re.compile(r'(剩余)\s*([:：\-]?)\s*\d+(?:\.\d+)?\s*(?:毫秒|秒钟?|分钟|小时|天)'), r'\1\2#'),
	# Live / ambient telemetry counters (English & Chinese)
	(
		re.compile(
			r'(?<![A-Za-z])(elapsed|countdown|timer|uptime|ticks?|heartbeat|counter|online|viewers?|visitors?|watching|users?\s+online)\s*([:：\-]?)\s*\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z])',
			re.IGNORECASE,
		),
		r'\1\2#',
	),
	(
		re.compile(
			r'(?<!\d)\d+(?:,\d{3})*\s*(online|views?|viewers?|visitors?|watching|users?\s+online|ticks?)(?![A-Za-z])',
			re.IGNORECASE,
		),
		r'# \1',
	),
	(
		re.compile(r'(倒计时|已用时?|耗时|计时|计数|在线(?:人数)?|实时|心跳|围观)\s*([:：\-]?)\s*\d+(?:,\d{3})*(?:\.\d+)?'),
		r'\1\2#',
	),
	(re.compile(r'(?<!\d)\d+(?:,\d{3})*\s*(人?在线|人?围观|次?心跳|条?评论)'), r'# \1'),
)


def _mask_live_numbers(text: str) -> str:
	"""Mask clocks, timers, relative durations, and ambient live counters while keeping pagination/item numbers intact."""
	masked = text
	for pattern, replacement in _LIVE_NUMBER_PATTERNS:
		masked = pattern.sub(replacement, masked)
	return masked


def _mask_live_title(title: str) -> str:
	"""Mask leading title notification badges like '(3) Inbox' in addition to live clocks/counters."""
	return _mask_live_numbers(_TITLE_BADGE_PREFIX_RE.sub('#', title))


def progress_lines(text: str) -> list[str]:
	return [re.sub(r'\d+', '#', line) for line in rules.content_lines(text)]


def subgoal_progress_lines(text: str) -> list[str]:
	return [_mask_live_numbers(line) for line in rules.content_lines(text)]


def _background_tab_signature(obs: Observation) -> list[str]:
	"""Track open background tabs by tab_id/count so background URL/title churn does not look like active-page progress."""
	if obs.tabs:
		return sorted(str(t.get('tab_id') or '') for t in obs.tabs)
	return sorted(str(c.tab_id or '') for items in obs.candidates.values() for c in items if c.kind == 'tab')


def normalize_editor_format(fmt: str) -> str:
	"""Mask ticking digits only inside quoted text payloads while preserving font sizes, lists, tables, and image counts."""
	return re.sub(r'"[^"]*"', lambda m: re.sub(r'\d+', '#', m.group(0)), fmt)


def meaningful_fingerprint(obs: Observation) -> str:
	"""Compare task progress without treating changing counters, DOM IDs, or background-tab URL churn as activity."""
	controls = sorted(
		json.dumps(
			[
				c.role,
				re.sub(r'\d+', '#', c.name),
				c.href,
				c.value,
				_result_states(c),
				[c.context.get(k) for k in ('row', 'table_row', 'table_column', 'group')],
			],
			sort_keys=True,
		)
		for items in obs.candidates.values()
		for c in items
		if c.kind != 'tab'
	)
	payload = [
		rules.document_key(obs.url),
		obs.title,
		obs.scroll['y'] // 10,
		_background_tab_signature(obs),
		progress_lines(obs.visible_text),
		controls,
	]
	if obs.editor_format:
		payload.append(normalize_editor_format(obs.editor_format))
	return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()[:16]


def evidence_key(obs: Observation) -> str:
	"""Identify observed evidence across equivalent DOM rebuilds and reloads."""
	controls = {
		json.dumps(
			[c.kind, c.role, c.name, c.href, c.value, _result_states(c), c.context, c.option_text],
			sort_keys=True,
		)
		for items in obs.candidates.values()
		for c in items
	}
	payload = [obs.url, obs.title, rules.content_lines(obs.visible_text), obs.links, sorted(controls)]
	return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def progress_state_key(obs: Observation) -> str:
	"""Digit-normalized loop-progress key: masks ticking counters/timers and background-tab URL churn while preserving active URL, values, states, and scroll."""
	controls = sorted(
		json.dumps(
			[
				c.kind,
				c.role,
				re.sub(r'\d+', '#', c.name),
				c.href,
				c.value,
				_result_states(c),
				[c.context.get(k) for k in ('row', 'table_row', 'table_column', 'group', 'current_color')],
				c.option_text,
			],
			sort_keys=True,
		)
		for items in obs.candidates.values()
		for c in items
		if c.kind != 'tab'
	)
	regions = [(r.key, r.scroll_top // 10) for r in obs.scroll_regions]
	payload: list[Any] = [
		obs.url,
		re.sub(r'\d+', '#', obs.title),
		obs.scroll.get('y', 0) // 10,
		regions,
		_background_tab_signature(obs),
		progress_lines(obs.visible_text),
		controls,
	]
	if obs.editor_format:
		payload.append(normalize_editor_format(obs.editor_format))
	return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def subgoal_progress_key(obs: Observation) -> str:
	"""Inter-subgoal progress key: preserves pagination/numeric content changes while masking live clocks/timers/counters and background-tab URL churn."""
	controls = sorted(
		json.dumps(
			[
				c.kind,
				c.role,
				_mask_live_numbers(c.name),
				c.href,
				c.value,
				_result_states(c),
				[c.context.get(k) for k in ('row', 'table_row', 'table_column', 'group', 'current_color')],
				c.option_text,
			],
			sort_keys=True,
		)
		for items in obs.candidates.values()
		for c in items
		if c.kind != 'tab'
	)
	regions = [(r.key, r.scroll_top // 10) for r in obs.scroll_regions]
	payload: list[Any] = [
		obs.url,
		_mask_live_title(obs.title),
		obs.scroll.get('y', 0) // 10,
		regions,
		_background_tab_signature(obs),
		subgoal_progress_lines(obs.visible_text),
		controls,
	]
	if obs.editor_format:
		payload.append(normalize_editor_format(obs.editor_format))
	return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def scroll_effect(before: Observation | None, after: Observation, target: Candidate | None) -> ScrollEffect:
	effect = ScrollEffect(target_key=target.key if target else None)
	if before is None:
		return effect
	if before.url and after.url:
		effect.url_changed = before.url != after.url
	first, last = before.scroll_observation, after.scroll_observation
	if first is None or last is None or (first.target_id, first.document) != (last.target_id, last.document):
		return effect

	effect.root_delta_y = last.root_y - first.root_y
	if first.center_id is not None and last.center_id is not None:
		same_center = first.center_id == last.center_id
	else:
		same_center = first.center_path is not None and first.center_path == last.center_path
	if same_center and first.center_y is not None and last.center_y is not None:
		effect.center_delta_y = last.center_y - first.center_y
	if target is None:
		return effect

	if target.key == 'page' or target.index == 0:
		# A gesture can enter a frame or shadow tree whose internal scroll position the top-level read cannot see.
		center_measured = effect.center_delta_y is not None or first.center_y is None and last.center_y is None
		effect.measurable = center_measured and not (first.center_embedded or last.center_embedded)
	elif target.key.startswith('region:'):
		start = next((r.scroll_top for r in before.scroll_regions if r.key == target.key), None)
		end = next((r.scroll_top for r in after.scroll_regions if r.key == target.key), None)
		if start is not None and end is not None:
			effect.target_delta_y = end - start
			effect.measurable = True
	elif target.index is not None and (start_indexed := first.indexed.get(target.index)) is not None:
		end_indexed = next((point for point in last.indexed.values() if point[:3] == start_indexed[:3]), None)
		if end_indexed is not None:
			effect.target_delta_y = end_indexed[3] - start_indexed[3]
			effect.measurable = True
	return effect


def _frame_content_clip(frame: EnhancedDOMTreeNode, width: int, height: int) -> dict[str, float] | None:
	left, top, right, bottom = 0.0, 0.0, float(width), float(height)
	content_origin = None
	owner: EnhancedDOMTreeNode | None = frame
	while owner is not None:
		origin, snapshot = _viewport_origin(owner), owner.snapshot_node
		if origin is None or snapshot is None or (client := snapshot.clientRects) is None:
			return None
		x, y = origin[0] + client.x, origin[1] + client.y
		if content_origin is None:
			content_origin = (x, y)
		left, top = max(left, x), max(top, y)
		right, bottom = min(right, x + client.width), min(bottom, y + client.height)
		owner = _owning_frame(owner)
	if left >= right or top >= bottom or content_origin is None:
		return None
	x, y = content_origin
	return {'left': left - x, 'top': top - y, 'right': right - x, 'bottom': bottom - y}


def _cross_origin_source(frame: EnhancedDOMTreeNode, page_url: str) -> bool:
	try:
		outer = urlsplit(page_url)
		child = urlsplit(urljoin(page_url, frame.attributes.get('src', '')))
		return (outer.scheme, outer.hostname, outer.port) != (child.scheme, child.hostname, child.port)
	except ValueError:
		return False


async def _text_with_iframe_editors(
	browser: BrowserSession, summary: BrowserStateSummary, rendered: dict[str, Any], page_url: str, width: int, height: int
) -> str:
	# The viewport script respects same-origin access. Read an already indexed, editable cross-origin root
	# in its owned CDP session, and apply the same text and geometry limits before adding it to observations.
	text = rendered['text']
	target = rendered.get('target_id')
	seen = set()
	for node in summary.dom_state.selector_map.values():
		if len(text) >= VISIBLE_TEXT_LIMIT:
			break
		if node.tag_name not in {'body', 'html'} or not _visible(node, width, height):
			continue
		if not (
			_states(node).get('editable')
			or 'contenteditable' in node.attributes
			and node.attributes['contenteditable'].lower() != 'false'
		):
			continue
		frame = _owning_frame(node)
		if frame is None or not (node.target_id != target or _cross_origin_source(frame, page_url)):
			continue
		key = frame.target_id, frame.backend_node_id
		if key in seen or (clip := _frame_content_clip(frame, width, height)) is None:
			continue
		seen.add(key)
		lines = await _read_node_value(
			browser, node, _CROSS_ORIGIN_EDITOR_TEXT, [{'value': clip}, {'value': VISIBLE_TEXT_LIMIT - len(text)}]
		)
		if lines and browser.agent_focus_target_id == target:
			text += '\n'.join(['', *('[iframe] ' + line for line in lines.splitlines())])
	return text[:VISIBLE_TEXT_LIMIT]


async def _read_can_go_back(browser_session: BrowserSession) -> bool:
	try:
		cdp = await browser_session.get_or_create_cdp_session()
		history = await cdp.cdp_client.send.Page.getNavigationHistory(session_id=cdp.session_id)
		current = history['currentIndex']
		return current > 0 and rules.http_url(history['entries'][current - 1]['url'])
	except Exception as exc:
		logger.debug('Could not read navigation history: %s', exc)
		return False


async def observe(
	browser_session: BrowserSession,
	summary: BrowserStateSummary,
	settings: JevSettings,
	step: int,
	*,
	preferred_rich_text: tuple[str, int] | None = None,
) -> Observation:
	go_back_task = asyncio.create_task(_read_can_go_back(browser_session))
	try:
		return await _observe_body(
			browser_session, summary, settings, step, go_back_task, preferred_rich_text=preferred_rich_text
		)
	finally:
		if not go_back_task.done():
			go_back_task.cancel()


def _bind_offscreen_scroll_owners(
	offscreen_clicks: list[Candidate],
	selector_map: dict[int, EnhancedDOMTreeNode],
	regions: list[ScrollRegion],
	candidates: dict[str, list[Candidate]],
	scroll: dict[str, int],
	target_id: str | None,
) -> list[ScrollBinding]:
	"""Bind offscreen vertical click targets to the nearest scrollable ancestor that can bring them into view."""
	scroll_up_keys = {c.key for c in candidates.get('SCROLL_UP', ())}
	scroll_down_keys = {c.key for c in candidates.get('SCROLL_DOWN', ())}
	all_scroll_keys = scroll_up_keys | scroll_down_keys
	if not offscreen_clicks or not any(k != 'page' for k in all_scroll_keys):
		return []

	# (target_id, backend_node_id) -> (scroll_key, can_up, can_down)
	containers: dict[tuple[str | None, int], tuple[str, bool, bool]] = {}
	for r in regions:
		can_up = (r.key in scroll_up_keys) and (r.scroll_top > 0)
		can_down = (r.key in scroll_down_keys) and (r.scroll_top + r.client_height < r.scroll_height)
		containers[(r.target_id, r.backend_node_id)] = (r.key, can_up, can_down)
	for cand in (*candidates.get('SCROLL_UP', ()), *candidates.get('SCROLL_DOWN', ())):
		if cand.index is None:
			continue
		snode = selector_map.get(cand.index)
		if snode is None or snode.tag_name.lower() == 'iframe':
			continue
		node_key = (snode.target_id, snode.backend_node_id)
		if node_key in containers:
			continue
		if snode.snapshot_node and snode.snapshot_node.scrollRects and snode.snapshot_node.clientRects:
			sr = snode.snapshot_node.scrollRects
			cr = snode.snapshot_node.clientRects
			can_up = (cand.key in scroll_up_keys) and (sr.y > 0)
			can_down = (cand.key in scroll_down_keys) and (sr.y + cr.height < sr.height - 1)
		else:
			can_up = cand.key in scroll_up_keys
			can_down = cand.key in scroll_down_keys
		containers[node_key] = (cand.key, can_up, can_down)

	page_can_up = ('page' in scroll_up_keys) and (
		(scroll.get('pixels_above', 0) > 0) or (scroll.get('center_pixels_above', 0) > 0)
	)
	page_can_down = ('page' in scroll_down_keys) and (
		(scroll.get('pixels_below', 0) > 0) or (scroll.get('center_pixels_below', 0) > 0)
	)

	bindings: list[ScrollBinding] = []
	for field in offscreen_clicks:
		off_dir = field.context.get('offscreen')
		needed_dir: Literal['up', 'down'] | None = 'up' if off_dir == 'above' else 'down' if off_dir == 'below' else None
		if needed_dir is None or field.index is None:
			continue
		node = selector_map.get(field.index)
		if node is None:
			continue
		crossed_frame = bool(target_id and node.target_id and node.target_id != target_id)
		owner_key: str | None = None
		if not crossed_frame:
			curr = node.parent
			hops = 0
			while curr is not None and hops < 128:
				hops += 1
				if curr.node_type == NodeType.DOCUMENT_NODE:
					if curr.parent is not None and curr.parent.tag_name in {'iframe', 'frame'}:
						crossed_frame = True
					break
				if curr.tag_name in {'iframe', 'frame'}:
					crossed_frame = True
					break
				if curr.target_id != node.target_id or (
					curr.frame_id is not None and node.frame_id is not None and curr.frame_id != node.frame_id
				):
					crossed_frame = True
					break
				entry = containers.get((curr.target_id, curr.backend_node_id))
				if entry is not None:
					s_key, can_up, can_down = entry
					if (needed_dir == 'down' and can_down) or (needed_dir == 'up' and can_up):
						owner_key = s_key
						break
					# Inner container is at its scroll boundary in needed_dir; continue walking up for scroll chaining.
				curr = curr.parent
		if owner_key is None and not crossed_frame:
			if needed_dir == 'down' and page_can_down:
				owner_key = 'page'
			elif needed_dir == 'up' and page_can_up:
				owner_key = 'page'
		if owner_key is not None:
			field.context['scroll_owner'] = owner_key
			bindings.append(ScrollBinding(target_key=field.key, scroll_key=owner_key, direction=needed_dir))
	return bindings


async def _observe_body(
	browser_session: BrowserSession,
	summary: BrowserStateSummary,
	settings: JevSettings,
	step: int,
	go_back_task: asyncio.Task[bool],
	*,
	preferred_rich_text: tuple[str, int] | None = None,
) -> Observation:
	pipeline = settings.effective_candidate_pipeline
	rendered = summary.jev_viewport
	if rendered is None:
		if summary.state_error:
			rendered = {'text': '', 'links': [], 'viewport': {}, 'title': ''}
		elif pipeline == 'pr5':
			rendered = await read_visible_text(browser_session, include_regions=False)
		else:
			rendered = await read_visible_text(browser_session)
	# A newly focused target can have an empty cached URL before TargetInfoChanged arrives.
	page_url = summary.url or rendered.get('url', '')
	info = summary.page_info
	viewport = rendered.get('viewport') or {}
	width = info.viewport_width if info else int(viewport.get('width', 0))
	height = info.viewport_height if info else int(viewport.get('height', 0))
	above = info.pixels_above if info else summary.pixels_above
	below = info.pixels_below if info else summary.pixels_below
	scroll = {
		'y': info.scroll_y if info else above,
		'viewport_height': height,
		'page_height': info.page_height if info else above + height + below,
		'pixels_above': above,
		'pixels_below': below,
	}
	candidates: dict[str, list[Candidate]] = {op: [] for op in ('CLICK', 'TYPE_TEXT', 'SELECT', 'SCROLL_UP', 'SCROLL_DOWN')}
	page = Candidate(key='page', kind='scroll', role='page', name='the whole page')
	center_above, center_below = rendered.get('centerScroll') or (0, 0)
	center_up = center_above >= _MIN_CENTER_SCROLL_PX
	center_down = center_below >= _MIN_CENTER_SCROLL_PX
	if center_up or center_down:
		scroll.update(
			center_pixels_above=round(center_above) if center_up else 0,
			center_pixels_below=round(center_below) if center_down else 0,
		)
	target_id = rendered.get('target_id')
	center_id = rendered.get('centerBackendNodeId')
	diagnostics = rendered.get('scrollDiagnostics') or {}
	root_overflow_y = diagnostics.get('rootOverflowY')
	center_embedded = bool(diagnostics.get('centerEmbedded', False))
	center_embedded_opaque = bool(diagnostics.get('centerEmbeddedOpaque', False))
	center_embedded_can_down = bool(diagnostics.get('centerEmbeddedCanScrollDown', center_embedded))
	center_embedded_can_up = bool(diagnostics.get('centerEmbeddedCanScrollUp', center_embedded))
	center_embedded_scrollable = bool(
		diagnostics.get('centerEmbeddedScrollable', center_embedded_can_down or center_embedded_can_up)
	)
	center_y = diagnostics.get('centerY')
	root_locked = root_overflow_y in ('hidden', 'clip') and rendered.get('centerScroll') is None and center_y is None
	suppress_page_down = root_locked and not center_embedded_opaque and not center_embedded_can_down
	suppress_page_up = root_locked and not center_embedded_opaque and not center_embedded_can_up
	suppress_page = suppress_page_down and suppress_page_up
	scroll_observation = None
	if target_id and (document := rendered.get('document')) is not None and (position := rendered.get('scroll')):
		scroll_observation = ScrollObservation(
			target_id=target_id,
			document=document,
			root_y=position[1],
			root_overflow_y=root_overflow_y,
			center_id=center_id if diagnostics.get('centerMatchesCandidate') else None,
			center_path=diagnostics.get('centerPath'),
			center_y=center_y,
			center_embedded=center_embedded,
			center_embedded_opaque=center_embedded_opaque,
			center_embedded_scrollable=center_embedded_scrollable,
			center_embedded_can_scroll_down=center_embedded_can_down,
			center_embedded_can_scroll_up=center_embedded_can_up,
			page_suppressed=(suppress_page_up and above > 0) or (suppress_page_down and below > 0),
		)
	if not suppress_page_up and (center_up or above > 0):
		candidates['SCROLL_UP'].append(page)
	if not suppress_page_down and (center_down or below > 0):
		candidates['SCROLL_DOWN'].append(page)
	regions: list[ScrollRegion] = []
	indexed_scrollables = {
		n.backend_node_id
		for n in summary.dom_state.selector_map.values()
		if n.target_id == target_id and n.is_actually_scrollable and _visible(n, width, height)
	}
	for region in rendered.get('regions', []) if pipeline != 'pr5' else []:
		backend_id = region.get('backendNodeId')
		if not backend_id or backend_id in indexed_scrollables or not target_id:
			continue
		key = f'region:{backend_id}'
		record = ScrollRegion(
			key=key,
			backend_node_id=backend_id,
			target_id=target_id,
			document=rendered['document'],
			scroll_top=region['scrollTop'],
			scroll_height=region['scrollHeight'],
			client_height=region['clientHeight'],
		)
		regions.append(record)
		candidate = Candidate(key=key, kind='scroll', role='region', name=region['name'], rect=region['rect'])
		if record.scroll_top > 0:
			candidates['SCROLL_UP'].append(candidate)
		if record.scroll_top + record.client_height < record.scroll_height:
			candidates['SCROLL_DOWN'].append(candidate)
	if suppress_page and not center_embedded and not indexed_scrollables and not regions:
		if above > 0:
			candidates['SCROLL_UP'].append(page)
		if below > 0:
			candidates['SCROLL_DOWN'].append(page)
	# Off preserves the PR5 candidate list when the page adds no region.
	keep_legacy_scrolls = pipeline == 'pr5' or (pipeline == 'pr5_with_regions' and not regions)
	unselectable = 0
	audit: list[CandidateOmission] = []
	detailed_audit: list[DiagnosticOmission] | None = [] if settings.record_candidate_diagnostics else None
	visible_text = await _text_with_iframe_editors(browser_session, summary, rendered, page_url, width, height)
	visible_labels = ' '.join(visible_text.split())
	for_targets = _hidden_for_targets(summary.dom_state.selector_map)
	offscreen_clicks: list[Candidate] = []
	for index, node in summary.dom_state.selector_map.items():
		operation = 'SELECT' if node.tag_name == 'select' else 'CLICK'
		if reason := _visibility_omission(node, width, height):
			if reason == 'outside_viewport' and operation == 'CLICK' and node.tag_name != 'option':
				field = _element(index, node, page_url, settings, width, height, for_targets)
				rect = diagnostic_rect(node)
				if field.name and not field.states.get('disabled') and rect:
					if direction := _offscreen_direction(rect, width, height):
						field.context['offscreen'] = direction
						offscreen_clicks.append(field)
			add_candidate_omission(
				audit,
				visible_labels,
				operation,
				str(index),
				_name(node, for_targets),
				reason,
				diagnostics=detailed_audit,
				node=node,
				viewport=(width, height),
			)
			continue
		field = _element(index, node, page_url, settings, width, height, for_targets)
		if field.states.get('disabled'):
			add_candidate_omission(
				audit, visible_labels, operation, field.key, field.name, 'disabled', diagnostics=detailed_audit, node=node
			)
		if not field.states.get('disabled') and field.tag not in {'select', 'option'}:
			candidates['CLICK'].append(field)
		if field.editable:
			candidates['TYPE_TEXT'].append(field)
		if field.tag == 'select' and not field.states.get('disabled'):
			unselectable += await _add_options(browser_session, node, field, candidates['SELECT'])
		center_represented = node.target_id == target_id and node.backend_node_id == center_id
		if node.is_actually_scrollable:
			# An iframe candidate scrolls its inner document. Its element's own scrollTop is unrelated.
			if scroll_observation and node.tag_name.lower() != 'iframe' and node.snapshot_node and node.snapshot_node.scrollRects:
				scroll_observation.indexed[index] = (
					node.target_id,
					node.frame_id,
					node.backend_node_id,
					node.snapshot_node.scrollRects.y,
				)
			if keep_legacy_scrolls or not center_represented:
				candidates['SCROLL_UP'].append(field)
				candidates['SCROLL_DOWN'].append(field)
	_audit_unindexed_controls(summary, audit, visible_labels, width, height, detailed_audit)
	before_wrappers = candidates['CLICK']
	clicks = candidates['CLICK'] = _drop_click_wrappers(
		before_wrappers, summary.dom_state.selector_map, viewport=(width, height), for_targets=for_targets
	)
	if len(clicks) < len(before_wrappers):
		kept = {candidate.key for candidate in clicks}
		for candidate in before_wrappers:
			if candidate.key not in kept:
				add_candidate_omission(
					audit,
					visible_labels,
					'CLICK',
					candidate.key,
					candidate.name,
					'wrapper_dropped',
					diagnostics=detailed_audit,
					node=summary.dom_state.selector_map.get(candidate.index) if candidate.index is not None else None,
				)
	_describe_repeated_controls(clicks, summary.dom_state.selector_map, viewport=(width, height))
	_describe_unlabeled_fields([*candidates['TYPE_TEXT'], *clicks], summary.dom_state.selector_map)
	_describe_unlabeled_icons(clicks, summary.dom_state.selector_map)
	_describe_toolbar_toggles(clicks, summary.dom_state.selector_map)
	_describe_color_swatches(clicks, summary.dom_state.selector_map)
	_describe_table_grid_cells(clicks, summary.dom_state.selector_map)
	scroll_bindings = _bind_offscreen_scroll_owners(
		offscreen_clicks, summary.dom_state.selector_map, regions, candidates, scroll, target_id
	)
	editor_format: str | None = None
	editor_format_node: tuple[str, int] | None = None
	if not summary.state_error:
		rt_candidates = [c for c in candidates['TYPE_TEXT'] if c.rich_text and c.index is not None]
		if rt_candidates:

			def _rt_rank(c: Candidate) -> tuple[bool, bool, int]:
				n = summary.dom_state.selector_map.get(c.index) if c.index is not None else None
				matches_preferred = bool(
					preferred_rich_text is not None and n is not None and (n.target_id, n.backend_node_id) == preferred_rich_text
				)
				return (
					bool(c.states.get('focused')),
					matches_preferred,
					(c.rect['w'] * c.rect['h']) if c.rect else 0,
				)

			primary_rt = max(rt_candidates, key=_rt_rank)
			rt_node = summary.dom_state.selector_map.get(primary_rt.index) if primary_rt.index is not None else None
			if rt_node is not None:
				editor_format = await read_rich_text_format(browser_session, rt_node)
				editor_format_node = (rt_node.target_id, rt_node.backend_node_id)
				if editor_format:
					primary_rt.context['editor_format'] = editor_format[:220]
	tabs: list[dict[str, str]] = []
	for tab in summary.tabs:
		if tab.target_id != browser_session.agent_focus_target_id:
			key = f'tab:{len(tabs) + 1}'
			tab_id = tab.target_id[-4:]
			tabs.append({'key': key, 'tab_id': tab_id, 'title': tab.title, 'url': tab.url})
			candidates['CLICK'].append(
				Candidate(
					key=key, kind='tab', role='tab', name=tab.title[:120] or tab.url[:120], href=tab.url[:200], tab_id=tab_id
				)
			)
	go_back = await go_back_task
	obs = Observation(
		step=step,
		url=page_url,
		title=re.sub(r'[\ud800-\udfff]', '�', summary.title or rendered['title']),
		# A viewport screenshot includes classic scrollbars. PageInfo describes the content area.
		viewport_width=viewport.get('width') or width,
		viewport_height=viewport.get('height') or height,
		scroll=scroll,
		visible_text=visible_text,
		links=rendered['links'],
		candidates=candidates,
		offscreen_clicks=offscreen_clicks,
		scroll_bindings=scroll_bindings,
		scroll_regions=regions,
		scroll_observation=scroll_observation,
		audit=audit,
		diagnostic_omissions=detailed_audit,
		tabs=tabs,
		can_go_back=go_back,
		is_pdf=summary.is_pdf_viewer,
		state_error=summary.state_error,
		unselectable_options=unselectable,
		editor_format=editor_format,
		editor_format_node=editor_format_node,
		fingerprint='',
	)
	obs.fingerprint = fingerprint(obs)
	return obs
