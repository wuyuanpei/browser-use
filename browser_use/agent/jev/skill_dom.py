"""DOM editing, structured readback, and CDP hover primitives for Jev skill execution."""

from __future__ import annotations

import json
import logging
import re
from contextlib import suppress
from math import isfinite
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
	from browser_use.browser.session import BrowserSession
	from browser_use.dom.views import EnhancedDOMTreeNode

__all__ = ['hover', 'read_structure', 'select_text']

logger = logging.getLogger(__name__)

MAX_HTML_CHARS = 4000
MAX_ANCHORS = 100
MAX_ANCHOR_TEXT_CHARS = 300
MAX_ANCHOR_HREF_CHARS = 2048
MAX_TABLES = 10
MAX_TABLE_ROWS = 50
MAX_TABLE_COLS = 30
MAX_CELL_TEXT_CHARS = 300
MAX_NODES_VISITED = 2500
MAX_SELECT_SCAN_CHARS = 200_000

_VALID_COLLAPSE = frozenset({'', 'start', 'end'})
_SENSITIVE_INPUT_TYPES = frozenset({'password', 'hidden', 'file'})
_SENSITIVE_AUTOCOMPLETE_EXACT = frozenset({'current-password', 'new-password', 'password', 'one-time-code'})
_SENSITIVE_AUTOCOMPLETE_PREFIXES = ('cc-',)
_SENSITIVE_FIELD_NAME_RE = re.compile(
	r'(?:password|passwd|passcode|cvv|cvc|api[_-]?key|secret[_-]?key|auth[_-]?token|access[_-]?token|one[_-]?time[_-]?code|密码|口令|安全码)',
	re.IGNORECASE,
)
_TEXT_SECURITY_RE = re.compile(r'-webkit-text-security\s*:\s*(?!none\b)[a-z-]+', re.IGNORECASE)
_HTML_SENSITIVE_VALUE_RE = re.compile(
	r'(<input\b[^>]*?\btype\s*=\s*["\']?(?:password|hidden|file)\b[^>]*?)\bvalue\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s>]+)',
	re.IGNORECASE,
)
_ZW_RE = re.compile(r'[\u200b-\u200d\ufeff]')

# Shared JS helper embedded inside fixed static functionDeclarations (never interpolated with user inputs).
_SENSITIVE_JS_HELPER = r"""
	const SENSITIVE_TYPES = new Set(['password', 'hidden', 'file']);
	const SENSITIVE_AUTO = new Set(['current-password', 'new-password', 'password', 'one-time-code']);
	const SENSITIVE_NAME_RE = /(?:password|passwd|passcode|cvv|cvc|api[_-]?key|secret[_-]?key|auth[_-]?token|access[_-]?token|one[_-]?time[_-]?code|密码|口令|安全码)/i;
	const isSensitiveEl = (el, winRef) => {
		if (!el || el.nodeType !== 1) return false;
		const tag = (el.tagName || '').toLowerCase();
		const typeAttr = (el.getAttribute('type') || (tag === 'input' ? el.type : '') || '').trim().toLowerCase();
		if (SENSITIVE_TYPES.has(typeAttr)) return true;
		const autoAttr = (el.getAttribute('autocomplete') || '').trim().toLowerCase();
		if (autoAttr) {
			for (const tok of autoAttr.split(/\s+/)) {
				if (SENSITIVE_AUTO.has(tok) || tok.startsWith('cc-')) return true;
			}
		}
		const inlineStyle = (el.getAttribute('style') || '').toLowerCase();
		if (inlineStyle.includes('-webkit-text-security') && !/-webkit-text-security\s*:\s*none\b/.test(inlineStyle)) {
			return true;
		}
		if (winRef && typeof winRef.getComputedStyle === 'function') {
			try {
				const ts = (winRef.getComputedStyle(el).webkitTextSecurity || '').toLowerCase();
				if (ts && ts !== 'none') return true;
			} catch {}
		}
		if (tag === 'input' || tag === 'textarea') {
			for (const attr of ['name', 'id', 'aria-label', 'placeholder']) {
				const v = el.getAttribute(attr) || '';
				if (v && SENSITIVE_NAME_RE.test(v)) return true;
			}
		}
		return false;
	};
"""

_SELECT_TEXT_JS = (
	r"""function(phrase, collapse, maxScanChars) {
	if (!this || !this.isConnected || this.nodeType !== 1) {
		return {ok: false, error: 'Target node is disconnected or not an element'};
	}
	if (typeof phrase !== 'string' || phrase.length === 0) {
		return {ok: false, error: 'phrase must be a non-empty string'};
	}
	if (collapse !== '' && collapse !== 'start' && collapse !== 'end') {
		return {ok: false, error: "collapse must be '', 'start', or 'end'"};
	}
	const root = this;
	const doc = root.ownerDocument || document;
	const win = doc.defaultView || window;
"""
	+ _SENSITIVE_JS_HELPER
	+ r"""
	for (let ancestor = root; ancestor && ancestor.nodeType === 1; ancestor = ancestor.parentElement) {
		if (isSensitiveEl(ancestor, win)) {
			return {ok: false, error: 'Refusing to select text in sensitive field'};
		}
	}
	const findOccurrences = (haystack, needle) => {
		const out = [];
		if (!needle || haystack.length < needle.length) return out;
		let pos = 0;
		while (pos <= haystack.length - needle.length) {
			const idx = haystack.indexOf(needle, pos);
			if (idx === -1) break;
			out.push(idx);
			pos = idx + 1;
			if (out.length > 50) break;
		}
		return out;
	};
	const tag = (root.tagName || '').toLowerCase();
	if (tag === 'input' || tag === 'textarea') {
		if (root.disabled) {
			return {ok: false, error: 'Target field is disabled'};
		}
		if (tag === 'input') {
			const nonText = new Set([
				'checkbox', 'radio', 'button', 'submit', 'reset', 'image',
				'range', 'color', 'date', 'datetime-local', 'month', 'time', 'week'
			]);
			const inputType = (root.getAttribute('type') || root.type || 'text').trim().toLowerCase();
			if (nonText.has(inputType)) {
				return {ok: false, error: 'Input type does not support text selection'};
			}
		}
		if (typeof root.value !== 'string' || typeof root.setSelectionRange !== 'function') {
			return {ok: false, error: 'Target control does not support setSelectionRange'};
		}
		const val = root.value;
		if (val.length > maxScanChars) {
			return {ok: false, error: 'Target value exceeds maximum selection scan limit'};
		}
		let matches = findOccurrences(val, phrase);
		let compareVal = val;
		if (matches.length === 0 && !phrase.includes('\u00a0') && val.includes('\u00a0')) {
			compareVal = val.replace(/\u00a0/g, ' ');
			matches = findOccurrences(compareVal, phrase);
		}
		if (matches.length === 0) {
			return {ok: false, error: 'Phrase not found in target', matches: 0};
		}
		if (matches.length > 1) {
			return {ok: false, error: 'Ambiguous phrase: multiple matches in target', matches: matches.length};
		}
		const matchStart = matches[0];
		const matchEnd = matchStart + phrase.length;
		const selStart = collapse === 'end' ? matchEnd : matchStart;
		const selEnd = collapse === 'start' ? matchStart : matchEnd;
		try {
			root.focus({preventScroll: true});
		} catch {
			try { root.focus(); } catch {}
		}
		try {
			root.setSelectionRange(selStart, selEnd, 'forward');
		} catch (err) {
			return {ok: false, error: 'Input type does not support setSelectionRange'};
		}
		const actualStart = root.selectionStart;
		const actualEnd = root.selectionEnd;
		const activeEl = (root.getRootNode && root.getRootNode().activeElement) || doc.activeElement;
		if (activeEl !== root || actualStart !== selStart || actualEnd !== selEnd) {
			return {ok: false, error: 'Selection verification failed on input control'};
		}
		const rawSlice = root.value.slice(actualStart, actualEnd);
		const checkSlice = !phrase.includes('\u00a0') ? rawSlice.replace(/\u00a0/g, ' ') : rawSlice;
		if (collapse === '') {
			if (checkSlice !== phrase) {
				return {ok: false, error: 'Selection verification failed: selected text mismatch'};
			}
		} else if (actualStart !== actualEnd || rawSlice !== '') {
			return {ok: false, error: 'Selection verification failed: caret not collapsed'};
		}
		return {
			ok: true,
			kind: tag,
			selected_text: collapse ? '' : rawSlice,
			matched_text: phrase,
			collapsed: Boolean(collapse),
			collapse: collapse,
			start: actualStart,
			end: actualEnd,
			cross_node: false
		};
	}

	const ceAttr = root.getAttribute('contenteditable');
	const isCE = root.isContentEditable === true ||
		(ceAttr !== null && /^(true|plaintext-only|)$/i.test(ceAttr.trim()));
	if (!isCE) {
		return {ok: false, error: 'Target node is not an editable input, textarea, or contenteditable element'};
	}

	const BLOCK_TAGS = new Set([
		'address', 'article', 'aside', 'blockquote', 'dd', 'details', 'dialog',
		'div', 'dl', 'dt', 'fieldset', 'figcaption', 'figure', 'footer', 'form',
		'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'header', 'hgroup', 'hr', 'li',
		'main', 'nav', 'ol', 'p', 'pre', 'section', 'table', 'tbody', 'td',
		'tfoot', 'th', 'thead', 'tr', 'ul'
	]);
	const SKIP_TAGS = new Set(['script', 'style', 'noscript', 'template']);
	const stripZw = !/[\u200b-\u200d\ufeff]/.test(phrase);
	const chars = [];
	const locs = [];
	let limitExceeded = false;

	const pushBreak = (locValue) => {
		if (chars.length > 0 && chars[chars.length - 1] !== '\n') {
			chars.push('\n');
			locs.push(locValue);
		}
	};

	const walk = (n) => {
		if (limitExceeded || !n) return;
		if (n.nodeType === 3) {
			const data = n.nodeValue || '';
			for (let i = 0; i < data.length; i++) {
				const ch = data[i];
				if (stripZw && (ch === '\u200b' || ch === '\u200c' || ch === '\u200d' || ch === '\ufeff')) {
					continue;
				}
				chars.push(ch);
				locs.push([n, i]);
				if (chars.length > maxScanChars) {
					limitExceeded = true;
					return;
				}
			}
			return;
		}
		if (n.nodeType !== 1) return;
		const elTag = (n.tagName || '').toLowerCase();
		if (SKIP_TAGS.has(elTag)) return;
		if (n !== root) {
			const editableAttr = n.getAttribute('contenteditable');
			if (editableAttr !== null && editableAttr.trim().toLowerCase() === 'false') {
				pushBreak(null);
				return;
			}
			if (n.hasAttribute('hidden') || n.getAttribute('aria-hidden') === 'true') return;
			if (isSensitiveEl(n, win)) {
				pushBreak(null);
				return;
			}
			try {
				const cs = win.getComputedStyle(n);
				if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') return;
			} catch {}
		}
		if (elTag === 'br') {
			const parent = n.parentNode;
			let idx = 0;
			if (parent) {
				const siblings = parent.childNodes;
				for (let k = 0; k < siblings.length; k++) {
					if (siblings[k] === n) { idx = k; break; }
				}
			}
			chars.push('\n');
			locs.push(parent ? {parent, index: idx} : null);
			return;
		}
		let isBlock = false;
		if (n !== root) {
			if (BLOCK_TAGS.has(elTag)) {
				isBlock = true;
			} else {
				try {
					const disp = win.getComputedStyle(n).display || '';
					isBlock = /^(block|flex|grid|table|list-item|table-row)/.test(disp);
				} catch {}
			}
		}
		if (isBlock) pushBreak(null);
		for (let c = n.firstChild; c; c = c.nextSibling) {
			walk(c);
			if (limitExceeded) return;
		}
		if (isBlock) pushBreak(null);
	};

	walk(root);
	if (limitExceeded) {
		return {ok: false, error: 'Target text exceeds maximum selection scan limit'};
	}

	const flatText = chars.join('');
	let usedNbspNorm = false;
	let matches = findOccurrences(flatText, phrase);
	if (matches.length === 0 && !phrase.includes('\u00a0') && flatText.includes('\u00a0')) {
		usedNbspNorm = true;
		matches = findOccurrences(flatText.replace(/\u00a0/g, ' '), phrase);
	}
	if (matches.length === 0) {
		return {ok: false, error: 'Phrase not found in target', matches: 0};
	}
	if (matches.length > 1) {
		return {ok: false, error: 'Ambiguous phrase: multiple matches in target', matches: matches.length};
	}

	const matchStart = matches[0];
	const matchEnd = matchStart + phrase.length;
	let startPos = null;
	for (let k = matchStart; k < matchEnd; k++) {
		const entry = locs[k];
		if (!entry) continue;
		startPos = Array.isArray(entry) ? [entry[0], entry[1]] : [entry.parent, entry.index];
		break;
	}
	let endPos = null;
	for (let k = matchEnd - 1; k >= matchStart; k--) {
		const entry = locs[k];
		if (!entry) continue;
		endPos = Array.isArray(entry) ? [entry[0], entry[1] + 1] : [entry.parent, entry.index + 1];
		break;
	}
	if (!startPos || !endPos) {
		return {ok: false, error: 'Phrase could not be mapped to valid DOM text endpoints'};
	}

	let host = root;
	while (host.parentElement) {
		const p = host.parentElement;
		const pCe = p.getAttribute('contenteditable');
		if (p.isContentEditable === true || (pCe !== null && /^(true|plaintext-only|)$/i.test(pCe.trim()))) {
			host = p;
		} else {
			break;
		}
	}
	try {
		host.focus({preventScroll: true});
	} catch {
		try { host.focus(); } catch {}
	}

	const sel = (typeof win.getSelection === 'function' ? win.getSelection() : null) || doc.getSelection();
	if (!sel) {
		return {ok: false, error: 'Document does not expose Selection API'};
	}
	const range = doc.createRange();
	range.setStart(startPos[0], startPos[1]);
	range.setEnd(endPos[0], endPos[1]);

	const normText = (s) => {
		let out = String(s || '');
		if (stripZw) out = out.replace(/[\u200b-\u200d\ufeff]/g, '');
		if (usedNbspNorm || !phrase.includes('\u00a0')) out = out.replace(/\u00a0/g, ' ');
		return out;
	};
	const normCompare = (a, b) => {
		if (!phrase.includes('\n')) return normText(a) === normText(b);
		return normText(a).replace(/\r\n/g, '\n').replace(/\n+/g, '\n') ===
			normText(b).replace(/\r\n/g, '\n').replace(/\n+/g, '\n');
	};

	const preCollapseRangeText = range.toString();
	if (!phrase.includes('\n') && !normCompare(preCollapseRangeText, phrase)) {
		return {ok: false, error: 'Selection verification failed: DOM range text mismatch'};
	}

	if (collapse === 'start') {
		range.collapse(true);
	} else if (collapse === 'end') {
		range.collapse(false);
	}

	sel.removeAllRanges();
	sel.addRange(range);

	const verifySel = (typeof win.getSelection === 'function' ? win.getSelection() : null) || doc.getSelection();
	if (!verifySel || verifySel.rangeCount !== 1) {
		return {ok: false, error: 'Selection verification failed: active range missing'};
	}
	const liveRange = verifySel.getRangeAt(0);
	if (!root.contains(liveRange.startContainer) || !root.contains(liveRange.endContainer)) {
		return {ok: false, error: 'Selection verification failed: range escaped target node'};
	}

	if (collapse === 'start') {
		if (!verifySel.isCollapsed || !liveRange.collapsed ||
			liveRange.startContainer !== startPos[0] || liveRange.startOffset !== startPos[1]) {
			return {ok: false, error: 'Selection verification failed: caret did not collapse to start'};
		}
	} else if (collapse === 'end') {
		if (!verifySel.isCollapsed || !liveRange.collapsed ||
			liveRange.endContainer !== endPos[0] || liveRange.endOffset !== endPos[1]) {
			return {ok: false, error: 'Selection verification failed: caret did not collapse to end'};
		}
	} else {
		const liveText = verifySel.toString();
		if (verifySel.isCollapsed || liveRange.collapsed || !normCompare(liveText, phrase)) {
			return {ok: false, error: 'Selection verification failed: live selection text mismatch'};
		}
	}

	const caretStart = collapse === 'end' ? matchEnd : matchStart;
	const caretEnd = collapse === 'start' ? matchStart : matchEnd;
	return {
		ok: true,
		kind: 'contenteditable',
		selected_text: collapse ? '' : verifySel.toString(),
		matched_text: phrase,
		collapsed: Boolean(collapse),
		collapse: collapse,
		start: caretStart,
		end: caretEnd,
		cross_node: startPos[0] !== endPos[0]
	};
}"""
)

_READ_STRUCTURE_JS = (
	r"""function(maxHtmlChars, maxAnchors, maxAnchorTextChars, maxAnchorHrefChars, maxTables, maxTableRows, maxTableCols, maxCellChars, maxNodes) {
	if (!this || !this.isConnected || this.nodeType !== 1) {
		return {ok: false, error: 'Target node is disconnected or not an element'};
	}
	const root = this;
	const doc = root.ownerDocument || document;
	const win = doc.defaultView || window;
"""
	+ _SENSITIVE_JS_HELPER
	+ r"""
	for (let ancestor = root; ancestor && ancestor.nodeType === 1; ancestor = ancestor.parentElement) {
		if (isSensitiveEl(ancestor, win)) {
			return {ok: false, error: 'Refusing to read sensitive or password field'};
		}
	}

	const VOID_TAGS = new Set([
		'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
		'link', 'meta', 'param', 'source', 'track', 'wbr'
	]);
	const SKIP_HTML_BODY_TAGS = new Set(['script', 'style', 'noscript']);
	const escHtml = (s) => String(s)
		.replace(/&/g, '&amp;')
		.replace(/</g, '&lt;')
		.replace(/>/g, '&gt;');
	const escAttr = (s) => escHtml(s).replace(/"/g, '&quot;');
	const isTransparent = (c) => !c || c === 'transparent' || /rgba\([^)]*,\s*0(?:\.0+)?\s*\)/.test(c);
	const cleanText = (s) => String(s || '').replace(/[\u200b-\u200d\ufeff]/g, '').replace(/\s+/g, ' ').trim();

	let redactedSensitive = false;
	let htmlParts = [];
	let htmlLen = 0;
	let htmlTruncated = false;
	let visitedNodes = 0;

	const appendHtml = (chunk) => {
		if (htmlTruncated || !chunk) return;
		const remaining = maxHtmlChars - htmlLen;
		if (chunk.length <= remaining) {
			htmlParts.push(chunk);
			htmlLen += chunk.length;
		} else {
			if (remaining > 0) {
				htmlParts.push(chunk.slice(0, remaining));
				htmlLen += remaining;
			}
			htmlTruncated = true;
		}
	};

	const serializeHtml = (n) => {
		if (htmlTruncated || !n) return;
		visitedNodes += 1;
		if (visitedNodes > maxNodes) {
			htmlTruncated = true;
			return;
		}
		if (n.nodeType === 3) {
			appendHtml(escHtml(n.nodeValue || ''));
			return;
		}
		if (n.nodeType !== 1) return;
		const tag = (n.tagName || '').toLowerCase();
		if (isSensitiveEl(n, win)) {
			redactedSensitive = true;
			const tAttr = (n.getAttribute('type') || '').trim().toLowerCase();
			const typePart = tAttr ? ` type="${escAttr(tAttr)}"` : '';
			if (VOID_TAGS.has(tag)) {
				appendHtml(`<${tag}${typePart} value="[REDACTED]" data-redacted="true">`);
			} else {
				appendHtml(`<${tag}${typePart} data-redacted="true">[REDACTED]</${tag}>`);
			}
			return;
		}
		let openTag = `<${tag}`;
		const attrs = n.attributes || [];
		for (let i = 0; i < attrs.length; i++) {
			const a = attrs[i];
			const aName = (a.name || '').toLowerCase();
			if (!aName || aName.startsWith('on')) continue;
			let aVal = a.value || '';
			if ((aName === 'src' || aName === 'href') && /^data:/i.test(aVal) && aVal.length > 96) {
				aVal = aVal.slice(0, 32) + '...[truncated]';
			} else if (aVal.length > 512 && aName !== 'href') {
				aVal = aVal.slice(0, 512) + '...';
			}
			openTag += ` ${a.name}="${escAttr(aVal)}"`;
		}
		openTag += '>';
		appendHtml(openTag);
		if (VOID_TAGS.has(tag) || htmlTruncated) return;
		if (!SKIP_HTML_BODY_TAGS.has(tag)) {
			for (let c = n.firstChild; c; c = c.nextSibling) {
				serializeHtml(c);
				if (htmlTruncated) return;
			}
		}
		appendHtml(`</${tag}>`);
	};

	serializeHtml(root);

	const isSrOnlyClip = (cs) => {
		if (!cs) return false;
		const clip = String(cs.clip || '').trim().toLowerCase();
		if (clip && /^rect\(\s*0(?:px)?[\s,]+0(?:px)?[\s,]+0(?:px)?[\s,]+0(?:px)?\s*\)$/.test(clip)) return true;
		const clipPath = String(cs.clipPath || cs['clip-path'] || '').trim().toLowerCase();
		if (/^inset\(\s*(?:50%|100%)\s*\)$/.test(clipPath)) return true;
		const ov = String(cs.overflow || cs.overflowX || '').trim().toLowerCase();
		if (ov === 'hidden' || ov === 'clip') {
			const w = parseFloat(cs.width);
			const h = parseFloat(cs.height);
			const pos = String(cs.position || '').trim().toLowerCase();
			if (!isNaN(w) && !isNaN(h) && w <= 1 && h <= 1 && (w === 0 || h === 0 || pos === 'absolute' || pos === 'fixed')) {
				return true;
			}
		}
		return false;
	};

	const isNodeHardHidden = (el) => {
		if (!el || el.nodeType !== 1) return false;
		const tag = (el.tagName || '').toLowerCase();
		if (SKIP_HTML_BODY_TAGS.has(tag) || tag === 'template') return true;
		if ((el.hasAttribute && el.hasAttribute('hidden')) || el.hidden === true) return true;
		const p = el.parentElement;
		if (p && (p.tagName || '').toLowerCase() === 'details' && !(p.hasAttribute && p.hasAttribute('open')) && tag !== 'summary') {
			return true;
		}
		let cs = null;
		try { cs = win.getComputedStyle(el); } catch {}
		if (cs) {
			const disp = String(cs.display || '').trim().toLowerCase();
			if (disp === 'none' || cs.contentVisibility === 'hidden') return true;
			const op = String(cs.opacity ?? '').trim();
			if (op !== '' && Number(op) === 0) return true;
			if (isSrOnlyClip(cs)) return true;
		}
		return false;
	};

	const isElementVisible = (el) => {
		if (!el || el.nodeType !== 1) return false;
		let resolvedVis = '';
		for (let cur = el; cur && cur.nodeType === 1; cur = cur.parentElement) {
			if (isNodeHardHidden(cur)) return false;
			if (!resolvedVis) {
				let cs = null;
				try { cs = win.getComputedStyle(cur); } catch {}
				const vis = cs ? String(cs.visibility || '').trim().toLowerCase() : '';
				if (vis && vis !== 'inherit') resolvedVis = vis;
			}
		}
		return resolvedVis !== 'hidden' && resolvedVis !== 'collapse';
	};

	const isTextNodeVisible = (tn) => {
		const p = tn && tn.parentElement;
		if (!p || !isElementVisible(p)) return false;
		for (let cur = p; cur && cur.nodeType === 1; cur = cur.parentElement) {
			let cs = null;
			try { cs = win.getComputedStyle(cur); } catch {}
			const fs = cs ? String(cs.fontSize || '').trim() : '';
			if (fs && fs !== 'inherit') {
				if (parseFloat(fs) === 0) return false;
				break;
			}
		}
		return true;
	};

	const extractVisibleText = (container, includeFormControls = false) => {
		if (!container) return '';
		for (let ancestor = container; ancestor && ancestor.nodeType === 1; ancestor = ancestor.parentElement) {
			if (isNodeHardHidden(ancestor)) return '';
		}
		const parts = [];
		const walkVis = (n) => {
			if (!n) return;
			if (n.nodeType === 3) {
				if (isTextNodeVisible(n)) parts.push(n.nodeValue || '');
				return;
			}
			if (n.nodeType !== 1) return;
			if (isSensitiveEl(n, win)) {
				redactedSensitive = true;
				if (includeFormControls) parts.push('[REDACTED]');
				return;
			}
			if (isNodeHardHidden(n)) return;
			const t = (n.tagName || '').toLowerCase();
			if (t === 'br') {
				if (isElementVisible(n)) parts.push(' ');
				return;
			}
			if (includeFormControls) {
				if (t === 'input' || t === 'textarea') {
					if (isElementVisible(n)) {
						const val = typeof n.value === 'string' ? n.value : (n.getAttribute('value') || '');
						if (val) parts.push(val);
					}
					return;
				}
				if (t === 'select') {
					if (isElementVisible(n)) {
						const opt = n.selectedOptions && n.selectedOptions[0];
						if (opt) parts.push(opt.text || opt.value || '');
					}
					return;
				}
			}
			for (let c = n.firstChild; c; c = c.nextSibling) walkVis(c);
		};
		walkVis(container);
		return cleanText(parts.join(''));
	};

	const extractAnchorAccessibleName = (a) => {
		const ariaLabel = cleanText(a.getAttribute('aria-label') || '');
		if (ariaLabel) return ariaLabel;
		const titleAttr = cleanText(a.getAttribute('title') || '');
		if (titleAttr) return titleAttr;
		const imgs = a.querySelectorAll ? a.querySelectorAll('img[alt]') : [];
		for (let i = 0; i < imgs.length; i++) {
			const img = imgs[i];
			if (img.getAttribute('aria-hidden') === 'true' || !isElementVisible(img)) continue;
			const alt = cleanText(img.getAttribute('alt') || '');
			if (alt) return alt;
		}
		return '';
	};

	const buildAnchorRecord = (a, textLimit) => {
		for (let ancestor = a; ancestor && ancestor !== root; ancestor = ancestor.parentElement) {
			if (isSensitiveEl(ancestor, win)) {
				redactedSensitive = true;
				return null;
			}
		}
		let text = extractVisibleText(a, false);
		if (!isElementVisible(a) && !text) {
			return null;
		}
		const rawHref = (a.getAttribute('href') || '').trim();
		let resolvedHref = '';
		try {
			resolvedHref = String(a.href || rawHref).trim();
		} catch {
			resolvedHref = rawHref;
		}
		let truncatedLocal = false;
		if (text.length > textLimit) {
			text = text.slice(0, textLimit);
			truncatedLocal = true;
		}
		let outHref = resolvedHref || rawHref;
		if (outHref.length > maxAnchorHrefChars) {
			outHref = outHref.slice(0, maxAnchorHrefChars);
			truncatedLocal = true;
		}
		let outRaw = rawHref;
		if (outRaw.length > maxAnchorHrefChars) {
			outRaw = outRaw.slice(0, maxAnchorHrefChars);
			truncatedLocal = true;
		}
		const item = {text, href: outHref, raw_href: outRaw};
		const accName = extractAnchorAccessibleName(a);
		if (accName && accName !== text) {
			item.accessible_name = accName.slice(0, textLimit);
		}
		const title = cleanText(a.getAttribute('title') || '');
		if (title && title !== text) {
			item.title = title.slice(0, textLimit);
		}
		return {item, truncatedLocal};
	};

	// 2. Bounded visible anchor + href extraction scoped strictly to root (including root itself).
	const anchors = [];
	let anchorsTruncated = false;
	const pushAnchor = (a) => {
		const built = buildAnchorRecord(a, maxAnchorTextChars);
		if (!built) return;
		if (anchors.length >= maxAnchors) {
			anchorsTruncated = true;
			return;
		}
		if (built.truncatedLocal) anchorsTruncated = true;
		anchors.push(built.item);
	};

	if (root.matches && root.matches('a[href]')) {
		pushAnchor(root);
	}
	const anchorWalker = doc.createTreeWalker(root, 1);
	let anchorScanCount = 0;
	while (anchorScanCount < maxNodes) {
		const el = anchorWalker.nextNode();
		if (!el) break;
		anchorScanCount += 1;
		if (el.matches && el.matches('a[href]')) {
			pushAnchor(el);
			if (anchorsTruncated) break;
		}
	}
	if (anchorScanCount >= maxNodes && anchorWalker.nextNode()) {
		anchorsTruncated = true;
	}

	// 3. Table cell-by-cell text, row/col coordinates/spans, and formatting scoped to root.
	const isTableRoot = (el) => Boolean(el && el.matches && el.matches('table, [role="table"], [role="grid"], [role="treegrid"]'));
	const tableCandidates = [];
	let tablesTruncated = false;

	if (isTableRoot(root)) {
		tableCandidates.push(root);
	}
	const tableWalker = doc.createTreeWalker(root, 1);
	let tableScanCount = 0;
	while (tableScanCount < maxNodes) {
		const el = tableWalker.nextNode();
		if (!el) break;
		tableScanCount += 1;
		if (isTableRoot(el)) {
			if (tableCandidates.length >= maxTables) {
				tablesTruncated = true;
				break;
			}
			tableCandidates.push(el);
		}
	}
	if (tableScanCount >= maxNodes && tableWalker.nextNode()) {
		tablesTruncated = true;
	}
	if (tableCandidates.length === 0 && root.matches && root.matches('thead, tbody, tfoot, tr, [role="rowgroup"], [role="row"]')) {
		tableCandidates.push(root);
	}

	const extractSafeCellText = (cell) => extractVisibleText(cell, true);

	const extractCellFormat = (cell, rowEl, baseStyle) => {
		const fmt = {};
		let cs = null;
		let rowCs = null;
		try { cs = win.getComputedStyle(cell); } catch {}
		try { if (rowEl) rowCs = win.getComputedStyle(rowEl); } catch {}
		if (cs) {
			const fw = parseInt(cs.fontWeight, 10);
			if ((!isNaN(fw) && fw >= 600) || cs.fontWeight === 'bold') fmt.bold = true;
			if (cs.fontStyle === 'italic' || cs.fontStyle === 'oblique') fmt.italic = true;
			const deco = (cs.textDecorationLine || cs.textDecoration || '').toLowerCase();
			if (deco.includes('underline')) fmt.underline = true;
			if (deco.includes('line-through')) fmt.strike = true;
			if (cs.color && cs.color !== baseStyle.color) fmt.color = cs.color;
			const cellBg = !isTransparent(cs.backgroundColor) ? cs.backgroundColor :
				(rowCs && !isTransparent(rowCs.backgroundColor) ? rowCs.backgroundColor : '');
			if (cellBg && cellBg !== baseStyle.bg) fmt.background_color = cellBg;
			const align = (cs.textAlign || cell.getAttribute('align') || '').toLowerCase();
			if (align === 'center' || align === 'right' || align === 'end' || align === 'justify') {
				fmt.align = align === 'end' ? 'right' : align;
			}
			if (cs.fontSize && cs.fontSize !== baseStyle.size) fmt.font_size = cs.fontSize;
			const ff = (cs.fontFamily || '').split(',')[0].replace(/['"]/g, '').trim();
			if (ff && ff !== baseStyle.font) fmt.font_family = ff;
		}

		// Inspect inline descendant formatting runs and links inside the cell.
		const cellLinks = [];
		const inlineRuns = [];
		const tw = doc.createTreeWalker(cell, 4);
		let count = 0;
		let nonEmptyNodes = 0;
		let allBold = true, allItalic = true, allUnderline = true, allStrike = true;
		while (count < 40) {
			const tn = tw.nextNode();
			if (!tn) break;
			count += 1;
			const txt = cleanText(tn.nodeValue || '');
			if (!txt || !isTextNodeVisible(tn)) continue;
			const el = tn.parentElement;
			if (!el || isSensitiveEl(el, win)) continue;
			let ecs = null;
			try { ecs = win.getComputedStyle(el); } catch {}
			nonEmptyNodes += 1;
			const efw = ecs ? parseInt(ecs.fontWeight, 10) : NaN;
			const b = !isNaN(efw)
				? efw >= 600
				: Boolean((ecs && ecs.fontWeight === 'bold') || ((!ecs || ecs.fontWeight !== 'normal') && el.closest('b, strong')));
			const it = (ecs && ecs.fontStyle) ? /^(italic|oblique)/i.test(ecs.fontStyle) : Boolean(el.closest('i, em'));
			const edeco = ecs ? (ecs.textDecorationLine || ecs.textDecoration || '').toLowerCase() : '';
			const u = Boolean(edeco.includes('underline') || el.closest('u'));
			const st = Boolean(edeco.includes('line-through') || el.closest('s, del, strike'));
			if (!b) allBold = false;
			if (!it) allItalic = false;
			if (!u) allUnderline = false;
			if (!st) allStrike = false;
			const c = ecs && ecs.color && ecs.color !== (cs ? cs.color : baseStyle.color) ? ecs.color : '';
			const bg = ecs && !isTransparent(ecs.backgroundColor) && ecs.backgroundColor !== (cs ? cs.backgroundColor : baseStyle.bg) ? ecs.backgroundColor : '';
			if ((b && !fmt.bold) || (it && !fmt.italic) || (u && !fmt.underline) || (st && !fmt.strike) || c || bg) {
				const run = {text: txt.slice(0, 80)};
				if (b) run.bold = true;
				if (it) run.italic = true;
				if (u) run.underline = true;
				if (st) run.strike = true;
				if (c) run.color = c;
				if (bg) run.background_color = bg;
				inlineRuns.push(run);
			}
		}
		if (nonEmptyNodes > 0) {
			if (allBold) fmt.bold = true;
			if (allItalic) fmt.italic = true;
			if (allUnderline) fmt.underline = true;
			if (allStrike) fmt.strike = true;
		}
		const cellSelector = 'td, th, [role="cell"], [role="gridcell"], [role="columnheader"], [role="rowheader"]';
		const cellAnchors = cell.querySelectorAll ? cell.querySelectorAll('a[href]') : [];
		for (let i = 0; i < cellAnchors.length; i++) {
			const ca = cellAnchors[i];
			if (ca.closest && ca.closest(cellSelector) !== cell) continue;
			const built = buildAnchorRecord(ca, 120);
			if (!built) continue;
			if (cellLinks.length >= 8) {
				tablesTruncated = true;
				break;
			}
			if (built.truncatedLocal) tablesTruncated = true;
			cellLinks.push(built.item);
		}
		if (cellLinks.length > 0) fmt.links = cellLinks;
		if (inlineRuns.length > 0 && nonEmptyNodes > 1) fmt.runs = inlineRuns.slice(0, 8);
		return fmt;
	};

	const belongsToTable = (el, tb) => {
		let cur = el.parentElement;
		while (cur && cur !== tb) {
			if (isTableRoot(cur)) return false;
			cur = cur.parentElement;
		}
		return cur === tb;
	};

	const tables = [];
	for (const tb of tableCandidates) {
		let tbCs = null;
		try { tbCs = win.getComputedStyle(tb); } catch {}
		const baseStyle = {
			color: tbCs ? (tbCs.color || '') : '',
			bg: tbCs && !isTransparent(tbCs.backgroundColor) ? tbCs.backgroundColor : '',
			size: tbCs ? (tbCs.fontSize || '') : '',
			font: tbCs ? ((tbCs.fontFamily || '').split(',')[0].replace(/['"]/g, '').trim()) : ''
		};

		const allRows = [];
		if ((tb.tagName || '').toLowerCase() === 'tr' || (tb.getAttribute('role') || '') === 'row') {
			allRows.push(tb);
		} else {
			const candidates = tb.querySelectorAll('tr, [role="row"]');
			for (let i = 0; i < candidates.length; i++) {
				if (belongsToTable(candidates[i], tb)) allRows.push(candidates[i]);
			}
		}

		const totalRowCount = allRows.length;
		let rowsTruncated = totalRowCount > maxTableRows;
		let colsTruncated = false;
		const rowLimit = Math.min(totalRowCount, maxTableRows);
		const occupied = [];
		const cells = [];
		const rowsMatrix = [];
		let maxColSeen = 0;

		const ensureRow = (r) => {
			while (occupied.length <= r) occupied.push([]);
		};

		for (let r = 0; r < rowLimit; r++) {
			ensureRow(r);
			const tr = allRows[r];
			const rowCells = [];
			const rawCells = tr.querySelectorAll('td, th, [role="cell"], [role="gridcell"], [role="columnheader"], [role="rowheader"]');
			for (let i = 0; i < rawCells.length; i++) {
				const cellEl = rawCells[i];
				if (cellEl.closest('tr, [role="row"]') === tr) rowCells.push(cellEl);
			}

			const rowTexts = [];
			let colCursor = 0;
			for (let ci = 0; ci < rowCells.length; ci++) {
				while (colCursor < maxTableCols && occupied[r][colCursor]) {
					colCursor += 1;
				}
				if (colCursor >= maxTableCols) {
					colsTruncated = true;
					break;
				}
				const cellEl = rowCells[ci];
				const rawRowspan = parseInt(cellEl.getAttribute('rowspan') || cellEl.getAttribute('aria-rowspan') || '1', 10);
				const rawColspan = parseInt(cellEl.getAttribute('colspan') || cellEl.getAttribute('aria-colspan') || '1', 10);
				const rowspan = !isNaN(rawRowspan) && rawRowspan > 1 ? rawRowspan : 1;
				const colspan = !isNaN(rawColspan) && rawColspan > 1 ? rawColspan : 1;
				if (r + rowspan > maxTableRows) rowsTruncated = true;
				if (colCursor + colspan > maxTableCols) colsTruncated = true;
				const markRows = Math.min(maxTableRows, r + rowspan);
				const markCols = Math.min(maxTableCols, colCursor + colspan);
				for (let rr = r; rr < markRows; rr++) {
					ensureRow(rr);
					for (let cc = colCursor; cc < markCols; cc++) {
						occupied[rr][cc] = true;
					}
				}
				if (colCursor + colspan > maxColSeen) {
					maxColSeen = colCursor + colspan;
				}

				const cTag = (cellEl.tagName || '').toLowerCase();
				const cRole = (cellEl.getAttribute('role') || '').toLowerCase();
				const isHeader = cTag === 'th' || cRole === 'columnheader' || cRole === 'rowheader';
				let text = extractSafeCellText(cellEl);
				let textTruncated = false;
				if (text.length > maxCellChars) {
					text = text.slice(0, maxCellChars);
					textTruncated = true;
					tablesTruncated = true;
				}
				const fmt = extractCellFormat(cellEl, tr, baseStyle);
				const cellRecord = {
					row: r,
					col: colCursor,
					rowspan,
					colspan,
					tag: cTag,
					header: isHeader,
					text,
					format: fmt
				};
				if (textTruncated) cellRecord.text_truncated = true;
				cells.push(cellRecord);
				rowTexts.push(text);
				colCursor += colspan;
			}
			rowsMatrix.push(rowTexts);
		}

		if (rowsTruncated || colsTruncated) tablesTruncated = true;
		const tableObj = {
			row_count: totalRowCount,
			col_count: maxColSeen,
			rows: rowsMatrix,
			cells,
			rows_truncated: rowsTruncated,
			cols_truncated: colsTruncated
		};
		const cap = tb.querySelector ? tb.querySelector(':scope > caption') : null;
		if (cap) {
			const capText = cleanText(cap.innerText || cap.textContent || '').slice(0, maxCellChars);
			if (capText) tableObj.caption = capText;
		}
		tables.push(tableObj);
	}

	const truncated = Boolean(htmlTruncated || anchorsTruncated || tablesTruncated);
	return {
		ok: true,
		tag: (root.tagName || '').toLowerCase(),
		html: htmlParts.join(''),
		html_truncated: htmlTruncated,
		anchors,
		anchors_truncated: anchorsTruncated,
		tables,
		tables_truncated: tablesTruncated,
		truncated,
		redacted_sensitive: redactedSensitive
	};
}"""
)

_HOVER_POINT_JS = r"""function(fallbackX, fallbackY) {
	if (!this || !this.isConnected || this.nodeType !== 1) {
		return {ok: false, error: 'Target node is disconnected or not an element'};
	}
	const target = this;
	const doc = target.ownerDocument || document;
	const win = doc.defaultView || window;
	try {
		const cs = win.getComputedStyle(target);
		if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') {
			return {ok: false, error: 'Target node is hidden'};
		}
	} catch {}

	const rect = target.getBoundingClientRect();
	if (!rect || !(rect.width > 0 && rect.height > 0)) {
		return {ok: false, error: 'Target node has zero client bounds'};
	}
	const vw = win.innerWidth || doc.documentElement.clientWidth || 0;
	const vh = win.innerHeight || doc.documentElement.clientHeight || 0;
	const left = vw > 0 ? Math.max(0, rect.left) : rect.left;
	const right = vw > 0 ? Math.min(vw, rect.right) : rect.right;
	const top = vh > 0 ? Math.max(0, rect.top) : rect.top;
	const bottom = vh > 0 ? Math.min(vh, rect.bottom) : rect.bottom;
	if (!(left < right && top < bottom)) {
		return {ok: false, error: 'Target node is outside frame viewport'};
	}

	const isRelated = (hit) => {
		if (!hit) return false;
		if (hit === target || target.contains(hit) || hit.contains(target)) return true;
		if (hit.closest && hit.closest('label')?.control === target) return true;
		if ((target.tagName || '').toLowerCase() === 'label' && target.control && (target.control === hit || target.control.contains(hit))) {
			return true;
		}
		let cur = hit;
		for (let depth = 0; depth < 12 && cur; depth++) {
			if (cur === target) return true;
			const rootNode = cur.getRootNode ? cur.getRootNode() : null;
			cur = cur.parentElement || (rootNode && rootNode.host) || null;
		}
		return false;
	};

	const candidates = [];
	const isTopWindow = win === win.top;
	if (isTopWindow && Number.isFinite(fallbackX) && Number.isFinite(fallbackY) &&
		fallbackX >= left && fallbackX <= right && fallbackY >= top && fallbackY <= bottom) {
		candidates.push([fallbackX, fallbackY]);
	}
	candidates.push([(left + right) / 2, (top + bottom) / 2]);
	for (const fx of [0.25, 0.75]) {
		for (const fy of [0.25, 0.75]) {
			candidates.push([left + (right - left) * fx, top + (bottom - top) * fy]);
		}
	}

	const rootNode = target.getRootNode ? target.getRootNode() : doc;
	const hitSource = typeof rootNode.elementFromPoint === 'function' ? rootNode : doc;
	let chosen = null;
	for (const [px, py] of candidates) {
		const hit = hitSource.elementFromPoint(px, py) || doc.elementFromPoint(px, py);
		if (isRelated(hit)) {
			chosen = [px, py];
			break;
		}
	}
	if (!chosen) {
		return {ok: false, error: 'Target node is occluded'};
	}

	if (isTopWindow) {
		return {ok: true, point: chosen};
	}

	let offX = 0;
	let offY = 0;
	let curWin = win;
	try {
		while (curWin && curWin !== curWin.top) {
			const fe = curWin.frameElement;
			if (!fe) return {ok: true, point: null};
			const feRect = fe.getBoundingClientRect();
			offX += feRect.left + (fe.clientLeft || 0);
			offY += feRect.top + (fe.clientTop || 0);
			curWin = curWin.parent;
		}
		return {ok: true, point: [offX + chosen[0], offY + chosen[1]]};
	} catch {
		return {ok: true, point: null};
	}
}"""


def _is_finite_number(value: Any) -> bool:
	return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(float(value))


def _has_valid_backend_id(node: EnhancedDOMTreeNode | None) -> bool:
	if node is None:
		return False
	backend_id = getattr(node, 'backend_node_id', None)
	return isinstance(backend_id, int) and not isinstance(backend_id, bool) and backend_id > 0


def _is_sensitive_node(node: EnhancedDOMTreeNode) -> bool:
	"""Detect password, hidden, file, payment, OTP, or text-masked DOM nodes before reading or selecting."""
	raw_attrs = getattr(node, 'attributes', None) or {}
	attrs = {str(k).lower(): str(v or '') for k, v in raw_attrs.items()}
	input_type = attrs.get('type', '').strip().lower()
	if input_type in _SENSITIVE_INPUT_TYPES:
		return True

	autocomplete = attrs.get('autocomplete', '').strip().lower()
	if autocomplete:
		for token in autocomplete.split():
			if token in _SENSITIVE_AUTOCOMPLETE_EXACT or token.startswith(_SENSITIVE_AUTOCOMPLETE_PREFIXES):
				return True

	if _TEXT_SECURITY_RE.search(attrs.get('style', '')):
		return True

	snap = getattr(node, 'snapshot_node', None)
	computed = getattr(snap, 'computed_styles', None) if snap is not None else None
	if isinstance(computed, dict):
		ts = str(computed.get('-webkit-text-security') or computed.get('webkitTextSecurity') or '').strip().lower()
		if ts and ts != 'none':
			return True

	tag = str(getattr(node, 'tag_name', '') or getattr(node, 'node_name', '') or '').lower()
	if tag in {'input', 'textarea'}:
		for attr_name in ('name', 'id', 'aria-label', 'placeholder'):
			if _SENSITIVE_FIELD_NAME_RE.search(attrs.get(attr_name, '')):
				return True

	return False


def _normalize_selection_text(text: str, phrase: str) -> str:
	out = text
	if not _ZW_RE.search(phrase):
		out = _ZW_RE.sub('', out)
	if '\u00a0' not in phrase:
		out = out.replace('\u00a0', ' ')
	if '\n' in phrase:
		out = re.sub(r'\n+', '\n', out.replace('\r\n', '\n'))
	return out


async def _call_on_node(
	browser: BrowserSession,
	node: EnhancedDOMTreeNode,
	function_declaration: str,
	arguments: list[Any] | None = None,
	*,
	cdp_session: Any | None = None,
) -> dict[str, Any]:
	"""Resolve `node.backend_node_id` in its owning CDP session and run a static `callFunctionOn`."""
	if browser is None or not _has_valid_backend_id(node):
		return {'ok': False, 'error': 'Invalid browser session or target node'}

	try:
		cdp = cdp_session if cdp_session is not None else await browser.cdp_client_for_node(node)
		send, session_id = cdp.cdp_client.send, cdp.session_id
		resolved = await send.DOM.resolveNode(params={'backendNodeId': node.backend_node_id}, session_id=session_id)
		object_id = (resolved or {}).get('object', {}).get('objectId')
		if not isinstance(object_id, str) or not object_id:
			return {'ok': False, 'error': 'Could not resolve target DOM node'}
		try:
			result = await send.Runtime.callFunctionOn(
				params={
					'objectId': object_id,
					'functionDeclaration': function_declaration,
					'arguments': [{'value': arg} for arg in (arguments or [])],
					'returnByValue': True,
				},
				session_id=session_id,
			)
			if not isinstance(result, dict):
				return {'ok': False, 'error': 'Invalid CDP response'}
			if 'exceptionDetails' in result:
				exc = result.get('exceptionDetails')
				detail = exc.get('text') if isinstance(exc, dict) else None
				return {'ok': False, 'error': str(detail or 'DOM function raised an exception')}
			value = (result.get('result') or {}).get('value')
			if isinstance(value, str):
				try:
					value = json.loads(value)
				except ValueError:
					return {'ok': False, 'error': 'Invalid JSON response from DOM function'}
			if not isinstance(value, dict):
				return {'ok': False, 'error': 'Empty or non-object response from DOM function'}
			return value
		finally:
			with suppress(Exception):
				await send.Runtime.releaseObject(params={'objectId': object_id}, session_id=session_id)
	except Exception as exc:
		logger.debug('CDP operation failed on backend_node_id=%s: %s', getattr(node, 'backend_node_id', None), exc)
		return {'ok': False, 'error': f'CDP node operation failed: {type(exc).__name__}'}


async def select_text(
	browser: BrowserSession,
	node: EnhancedDOMTreeNode,
	phrase: str,
	collapse: str = '',
) -> dict[str, Any]:
	"""Select a unique exact phrase inside an input, textarea, or contenteditable node and verify the result."""
	if browser is None or not _has_valid_backend_id(node):
		return {'ok': False, 'error': 'Invalid target node'}
	if not isinstance(phrase, str) or phrase == '':
		return {'ok': False, 'error': 'phrase must be a non-empty string'}
	if not isinstance(collapse, str) or collapse not in _VALID_COLLAPSE:
		return {'ok': False, 'error': "collapse must be '', 'start', or 'end'"}
	if _is_sensitive_node(node):
		return {'ok': False, 'error': 'Refusing to select text in sensitive field'}

	payload = await _call_on_node(browser, node, _SELECT_TEXT_JS, [phrase, collapse, MAX_SELECT_SCAN_CHARS])
	if payload.get('ok') is not True:
		out: dict[str, Any] = {'ok': False, 'error': str(payload.get('error') or 'Text selection failed')}
		matches = payload.get('matches')
		if isinstance(matches, int) and not isinstance(matches, bool):
			out['matches'] = matches
		return out

	kind = str(payload.get('kind') or '')
	selected = payload.get('selected_text')
	collapsed = payload.get('collapsed')
	start = payload.get('start')
	end = payload.get('end')
	if (
		kind not in {'input', 'textarea', 'contenteditable'}
		or not isinstance(selected, str)
		or not isinstance(collapsed, bool)
		or not isinstance(start, int)
		or isinstance(start, bool)
		or not isinstance(end, int)
		or isinstance(end, bool)
		or start < 0
		or end < start
	):
		return {'ok': False, 'error': 'Selection verification failed: malformed selection state'}

	if collapse == '':
		if collapsed or start >= end:
			return {'ok': False, 'error': 'Selection verification failed: range is collapsed'}
		if _normalize_selection_text(selected, phrase) != _normalize_selection_text(phrase, phrase):
			return {'ok': False, 'error': 'Selection verification failed: selected text mismatch'}
	else:
		if not collapsed or selected != '' or start != end:
			return {'ok': False, 'error': 'Selection verification failed: caret did not collapse'}

	response: dict[str, Any] = {
		'ok': True,
		'kind': kind,
		'selected_text': selected,
		'matched_text': phrase,
		'collapsed': collapsed,
		'collapse': collapse,
		'start': start,
		'end': end,
	}
	if 'cross_node' in payload:
		response['cross_node'] = bool(payload['cross_node'])
	return response


def _scrub_html_sensitive_values(html: str) -> tuple[str, bool]:
	redacted = False

	def _replace(match: re.Match[str]) -> str:
		nonlocal redacted
		redacted = True
		return f'{match.group(1)}value="[REDACTED]"'

	return _HTML_SENSITIVE_VALUE_RE.sub(_replace, html), redacted


async def read_structure(browser: BrowserSession, node: EnhancedDOMTreeNode) -> dict[str, Any]:
	"""Read bounded HTML, complete anchor-href pairs, and cell-level table structure/formatting for a single node."""
	if browser is None or not _has_valid_backend_id(node):
		return {'ok': False, 'error': 'Invalid target node'}
	if _is_sensitive_node(node):
		return {'ok': False, 'error': 'Refusing to read sensitive or password field'}

	payload = await _call_on_node(
		browser,
		node,
		_READ_STRUCTURE_JS,
		[
			MAX_HTML_CHARS,
			MAX_ANCHORS,
			MAX_ANCHOR_TEXT_CHARS,
			MAX_ANCHOR_HREF_CHARS,
			MAX_TABLES,
			MAX_TABLE_ROWS,
			MAX_TABLE_COLS,
			MAX_CELL_TEXT_CHARS,
			MAX_NODES_VISITED,
		],
	)
	if payload.get('ok') is not True:
		return {'ok': False, 'error': str(payload.get('error') or 'Failed to read node structure')}

	tag = str(payload.get('tag') or getattr(node, 'tag_name', '') or '').lower()
	raw_html = str(payload.get('html') or '')
	scrubbed_html, py_redacted = _scrub_html_sensitive_values(raw_html)
	html_truncated = bool(payload.get('html_truncated'))
	if len(scrubbed_html) > MAX_HTML_CHARS:
		scrubbed_html = scrubbed_html[:MAX_HTML_CHARS]
		html_truncated = True

	raw_anchors = payload.get('anchors')
	anchors_list = raw_anchors if isinstance(raw_anchors, list) else []
	anchors_truncated = bool(payload.get('anchors_truncated')) or len(anchors_list) > MAX_ANCHORS
	anchors: list[dict[str, Any]] = []
	for item in anchors_list[:MAX_ANCHORS]:
		if not isinstance(item, dict):
			continue
		text = str(item.get('text') or '')
		href = str(item.get('href') or '')
		raw_href = str(item.get('raw_href') if item.get('raw_href') is not None else href)
		if len(text) > MAX_ANCHOR_TEXT_CHARS:
			text = text[:MAX_ANCHOR_TEXT_CHARS]
			anchors_truncated = True
		if len(href) > MAX_ANCHOR_HREF_CHARS:
			href = href[:MAX_ANCHOR_HREF_CHARS]
			anchors_truncated = True
		if len(raw_href) > MAX_ANCHOR_HREF_CHARS:
			raw_href = raw_href[:MAX_ANCHOR_HREF_CHARS]
			anchors_truncated = True
		entry: dict[str, Any] = {'text': text, 'href': href, 'raw_href': raw_href}
		acc_name = item.get('accessible_name')
		if isinstance(acc_name, str) and acc_name and acc_name != text:
			entry['accessible_name'] = acc_name[:MAX_ANCHOR_TEXT_CHARS]
		title = item.get('title')
		if isinstance(title, str) and title and title != text:
			entry['title'] = title[:MAX_ANCHOR_TEXT_CHARS]
		anchors.append(entry)

	raw_tables = payload.get('tables')
	tables_list = raw_tables if isinstance(raw_tables, list) else []
	tables_truncated = bool(payload.get('tables_truncated')) or len(tables_list) > MAX_TABLES
	tables: list[dict[str, Any]] = []
	for tb in tables_list[:MAX_TABLES]:
		if not isinstance(tb, dict):
			continue
		tb_rows = tb.get('rows')
		tb_cells = tb.get('cells')
		raw_rows: list[Any] = tb_rows if isinstance(tb_rows, list) else []
		raw_cells: list[Any] = tb_cells if isinstance(tb_cells, list) else []
		rows_trunc = bool(tb.get('rows_truncated')) or len(raw_rows) > MAX_TABLE_ROWS
		cols_trunc = bool(tb.get('cols_truncated'))

		norm_rows: list[list[str]] = []
		for row in raw_rows[:MAX_TABLE_ROWS]:
			if not isinstance(row, list):
				continue
			if len(row) > MAX_TABLE_COLS:
				cols_trunc = True
			row_out: list[str] = []
			for val in row[:MAX_TABLE_COLS]:
				s = str(val or '')
				if len(s) > MAX_CELL_TEXT_CHARS:
					s = s[:MAX_CELL_TEXT_CHARS]
					tables_truncated = True
				row_out.append(s)
			norm_rows.append(row_out)

		norm_cells: list[dict[str, Any]] = []
		for cell in raw_cells:
			if not isinstance(cell, dict):
				continue
			r_idx = cell.get('row', 0)
			c_idx = cell.get('col', 0)
			if not isinstance(r_idx, int) or isinstance(r_idx, bool) or not isinstance(c_idx, int) or isinstance(c_idx, bool):
				continue
			if r_idx >= MAX_TABLE_ROWS:
				rows_trunc = True
				continue
			if c_idx >= MAX_TABLE_COLS:
				cols_trunc = True
				continue
			cell_text = str(cell.get('text') or '')
			text_trunc = bool(cell.get('text_truncated'))
			if len(cell_text) > MAX_CELL_TEXT_CHARS:
				cell_text = cell_text[:MAX_CELL_TEXT_CHARS]
				text_trunc = True
			if text_trunc:
				tables_truncated = True
			r_span = cell.get('rowspan', 1)
			c_span = cell.get('colspan', 1)
			raw_fmt = cell.get('format')
			cell_out: dict[str, Any] = {
				'row': r_idx,
				'col': c_idx,
				'rowspan': r_span if isinstance(r_span, int) and not isinstance(r_span, bool) and r_span >= 1 else 1,
				'colspan': c_span if isinstance(c_span, int) and not isinstance(c_span, bool) and c_span >= 1 else 1,
				'tag': str(cell.get('tag') or 'td').lower(),
				'header': bool(cell.get('header')),
				'text': cell_text,
				'format': dict(raw_fmt) if isinstance(raw_fmt, dict) else {},
			}
			if text_trunc:
				cell_out['text_truncated'] = True
			norm_cells.append(cell_out)

		if rows_trunc or cols_trunc:
			tables_truncated = True
		row_count = tb.get('row_count')
		col_count = tb.get('col_count')
		tb_out: dict[str, Any] = {
			'row_count': row_count if isinstance(row_count, int) and not isinstance(row_count, bool) else len(norm_rows),
			'col_count': col_count
			if isinstance(col_count, int) and not isinstance(col_count, bool)
			else max((len(r) for r in norm_rows), default=0),
			'rows': norm_rows,
			'cells': norm_cells,
			'rows_truncated': rows_trunc,
			'cols_truncated': cols_trunc,
		}
		caption = tb.get('caption')
		if isinstance(caption, str) and caption:
			tb_out['caption'] = caption[:MAX_CELL_TEXT_CHARS]
		tables.append(tb_out)

	truncated = bool(html_truncated or anchors_truncated or tables_truncated or payload.get('truncated'))
	return {
		'ok': True,
		'tag': tag,
		'html': scrubbed_html,
		'html_truncated': html_truncated,
		'anchors': anchors,
		'anchors_truncated': anchors_truncated,
		'tables': tables,
		'tables_truncated': tables_truncated,
		'truncated': truncated,
		'redacted_sensitive': bool(payload.get('redacted_sensitive') or py_redacted),
	}


async def hover(browser: BrowserSession, node: EnhancedDOMTreeNode) -> dict[str, Any]:
	"""Move the CDP virtual mouse over a verified visible point of `node` without touching physical OS cursor."""
	if browser is None or not _has_valid_backend_id(node):
		return {'ok': False, 'error': 'Invalid target node'}

	try:
		cdp_session = await browser.cdp_client_for_node(node)
		send, session_id = cdp_session.cdp_client.send, cdp_session.session_id
		backend_node_id = node.backend_node_id

		vw: float | None = None
		vh: float | None = None
		with suppress(Exception):
			metrics = await send.Page.getLayoutMetrics(session_id=session_id)
			if isinstance(metrics, dict):
				viewport = metrics.get('cssLayoutViewport') or metrics.get('layoutViewport')
				if isinstance(viewport, dict):
					cw, ch = viewport.get('clientWidth'), viewport.get('clientHeight')
					if _is_finite_number(cw) and _is_finite_number(ch) and float(cw) > 0 and float(ch) > 0:
						vw, vh = float(cw), float(ch)

		rect = await browser.get_element_coordinates(backend_node_id, cdp_session)
		in_viewport = bool(
			rect is not None
			and _is_finite_number(rect.x)
			and _is_finite_number(rect.y)
			and _is_finite_number(rect.width)
			and _is_finite_number(rect.height)
			and rect.width > 0
			and rect.height > 0
			and (
				vw is None
				or vh is None
				or (rect.x >= 0 and rect.y >= 0 and rect.x + rect.width <= vw and rect.y + rect.height <= vh)
			)
		)

		scrolled = False
		if not in_viewport:
			with suppress(Exception):
				await send.DOM.scrollIntoViewIfNeeded(params={'backendNodeId': backend_node_id}, session_id=session_id)
				scrolled = True
			rect = await browser.get_element_coordinates(backend_node_id, cdp_session)

		if (
			rect is None
			or not _is_finite_number(rect.x)
			or not _is_finite_number(rect.y)
			or not _is_finite_number(rect.width)
			or not _is_finite_number(rect.height)
			or rect.width <= 0
			or rect.height <= 0
		):
			return {'ok': False, 'error': 'Target node has no visible layout bounds'}

		rx, ry, rw, rh = float(rect.x), float(rect.y), float(rect.width), float(rect.height)
		if vw is not None and vh is not None:
			vis_left = max(0.0, rx)
			vis_top = max(0.0, ry)
			vis_right = min(vw, rx + rw)
			vis_bottom = min(vh, ry + rh)
			if vis_left >= vis_right or vis_top >= vis_bottom:
				return {'ok': False, 'error': 'Target node is outside viewport'}
			x = (vis_left + vis_right) / 2.0
			y = (vis_top + vis_bottom) / 2.0
		else:
			x = rx + rw / 2.0
			y = ry + rh / 2.0

		probe = await _call_on_node(browser, node, _HOVER_POINT_JS, [x, y], cdp_session=cdp_session)
		if probe.get('ok') is not True:
			return {'ok': False, 'error': str(probe.get('error') or 'Target node is not hoverable')}

		point = probe.get('point')
		if isinstance(point, list) and len(point) == 2 and _is_finite_number(point[0]) and _is_finite_number(point[1]):
			px, py = float(point[0]), float(point[1])
			if vw is not None and vh is not None:
				if not (0.0 <= px <= vw and 0.0 <= py <= vh):
					return {'ok': False, 'error': 'Resolved hover point is outside viewport'}
				px = max(0.0, min(vw - 0.5, px)) if vw >= 1.0 else px
				py = max(0.0, min(vh - 0.5, py)) if vh >= 1.0 else py
			x, y = px, py

		await send.Input.dispatchMouseEvent(
			params={'type': 'mouseMoved', 'x': x, 'y': y},
			session_id=session_id,
		)
		return {
			'ok': True,
			'x': round(x, 2),
			'y': round(y, 2),
			'scrolled': scrolled,
			'tag': str(getattr(node, 'tag_name', '') or '').lower(),
		}
	except Exception as exc:
		logger.debug('CDP hover failed on backend_node_id=%s: %s', getattr(node, 'backend_node_id', None), exc)
		return {'ok': False, 'error': f'CDP hover failed: {type(exc).__name__}'}
