"""Bounded diagnostic records for a System1 decision and its browser snapshot."""

from contextlib import suppress
from itertools import islice
from typing import Any

from browser_use.agent.jev import decision, state
from browser_use.agent.jev.views import DiagnosticOmission
from browser_use.browser.session import BrowserSession
from browser_use.dom.views import EnhancedDOMTreeNode
from browser_use.utils import redact_sensitive_string

_STYLE_NAMES = ('display', 'visibility', 'opacity', 'content-visibility')


def rank_omissions(omitted: list[DiagnosticOmission], goal_terms: set[str]) -> list[DiagnosticOmission]:
	return sorted(omitted, key=lambda row: -int(bool(decision._candidate_terms(row.label) & goal_terms)))[:300]


def candidate_snapshot(key: str, node: EnhancedDOMTreeNode, origin: str) -> dict[str, Any]:
	name, source = state.describe_name(node)
	ancestors = []
	parent = node.parent
	while parent is not None and len(ancestors) < 8:
		styles = (parent.snapshot_node.computed_styles or {}) if parent.snapshot_node else {}
		ancestors.append(
			{
				'tag': parent.tag_name,
				'id': parent.attributes.get('id', '')[:200],
				'class': parent.attributes.get('class', '')[:200],
				'styles': {name: styles.get(name) for name in _STYLE_NAMES},
			}
		)
		parent = parent.parent
	ax = node.ax_node
	attributes = {name: value[:200] for name, value in islice(node.attributes.items(), 30)}
	if node.attributes.get('type') == 'password' and 'value' in attributes:
		attributes['value'] = '[REDACTED]'
	return {
		'key': key,
		'origin': origin,
		'backend_node_id': node.backend_node_id,
		'tag': node.tag_name,
		'attributes': attributes,
		'text': (
			node.node_value or ''.join(child.node_value for child in node.children_and_shadow_roots if child.node_type == 3)
		)[:200],
		'name': name,
		'name_source': source,
		'ax': {
			'role': ax.role,
			'name': (ax.name or '')[:200],
			'properties': {prop.name: str(prop.value)[:200] for prop in (ax.properties or [])[:30]},
		}
		if ax
		else None,
		'has_js_click_listener': node.has_js_click_listener,
		'is_clickable': node.snapshot_node.is_clickable if node.snapshot_node else None,
		'rect': state.diagnostic_rect(node),
		'is_visible': node.is_visible,
		'ancestors': ancestors,
	}


async def inspect_candidate(browser: BrowserSession, key: str, node: EnhancedDOMTreeNode) -> dict[str, Any]:
	object_id = None
	try:
		cdp = await browser.cdp_client_for_node(node)
		resolved = await cdp.cdp_client.send.DOM.resolveNode(
			params={'backendNodeId': node.backend_node_id}, session_id=cdp.session_id
		)
		object_id = resolved['object'].get('objectId')
		if not object_id:
			return {'key': key, 'status': 'unavailable'}
		result = await cdp.cdp_client.send.Runtime.callFunctionOn(
			params={
				'objectId': object_id,
				'returnByValue': True,
				'functionDeclaration': """function() {
					if (!this.isConnected) return null;
					const box = this.getBoundingClientRect();
					const x = box.x + box.width / 2, y = box.y + box.height / 2;
					const root = this.getRootNode();
					const hit = root.elementFromPoint?.(x, y) || this.ownerDocument.elementFromPoint(x, y);
					return {
						visible: this.checkVisibility?.({checkOpacity: true, checkVisibilityCSS: true}) ?? null,
						x, y, hit: hit ? {tag: hit.localName, id: hit.id.slice(0, 200)} : null,
					};
				}""",
			},
			session_id=cdp.session_id,
		)
		fields = result['result'].get('value')
		return {'key': key, **fields} if isinstance(fields, dict) else {'key': key, 'status': 'unavailable'}
	except Exception as error:
		return {'key': key, 'status': 'unavailable', 'error_type': type(error).__name__}
	finally:
		if object_id:
			with suppress(Exception):
				await cdp.cdp_client.send.Runtime.releaseObject(params={'objectId': object_id}, session_id=cdp.session_id)


def redact_snapshot(value: Any, secrets: dict[str, str]) -> Any:
	if isinstance(value, dict):
		return {key: redact_snapshot(item, secrets) for key, item in value.items()}
	if isinstance(value, list):
		return [redact_snapshot(item, secrets) for item in value]
	if isinstance(value, str):
		return redact_sensitive_string(value, secrets)
	return value
