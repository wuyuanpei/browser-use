from browser_use.dom.views import EnhancedDOMTreeNode, NodeType


def _is_hidden_check_input(node: EnhancedDOMTreeNode) -> bool:
	if node.tag_name != 'input' or node.attributes.get('type', '').lower() not in {'checkbox', 'radio'}:
		return False
	rect = node.absolute_position
	if node.is_visible is False or rect is None or rect.width <= 0 or rect.height <= 0:
		return True
	styles = node.snapshot_node.computed_styles if node.snapshot_node else None
	if not styles:
		return False
	if styles.get('display') == 'none' or styles.get('visibility') in {'hidden', 'collapse'}:
		return True
	try:
		return float(styles.get('opacity') or '1') <= 0
	except (TypeError, ValueError):
		return False


def single_hidden_check_descendant(
	scope: EnhancedDOMTreeNode, *, include_shadow_roots: bool = False
) -> EnhancedDOMTreeNode | None:
	"""Find one hidden native checkbox or radio without competing controls within three levels."""
	found = None
	pending = [(scope, 0)]
	while pending:
		parent, depth = pending.pop()
		children = parent.children_and_shadow_roots if include_shadow_roots else parent.children
		for child in children:
			if child.tag_name in {'a', 'button', 'select', 'textarea'}:
				return None
			if child.tag_name == 'input':
				if found is not None or not _is_hidden_check_input(child):
					return None
				found = child
			elif depth + 1 < 3:
				pending.append((child, depth + 1))
	return found


class ClickableElementDetector:
	@staticmethod
	def is_interactive(node: EnhancedDOMTreeNode) -> bool:
		"""Check if this node is clickable/interactive using enhanced scoring."""

		def has_form_control_descendant(element: EnhancedDOMTreeNode, max_depth: int = 2) -> bool:
			"""Detect nested form controls within limited depth (handles label/span wrappers)."""
			if max_depth <= 0:
				return False

			for child in element.children_and_shadow_roots:
				if child.node_type != NodeType.ELEMENT_NODE:
					continue

				tag_name = child.tag_name
				if tag_name in {'input', 'select', 'textarea'}:
					return True

				if has_form_control_descendant(child, max_depth=max_depth - 1):
					return True

			return False

		# Skip non-element nodes
		if node.node_type != NodeType.ELEMENT_NODE:
			return False

		# # if ax ignored skip
		# if node.ax_node and node.ax_node.ignored:
		# 	return False

		# An editable document root is the input target for rich-text iframe editors.
		if node.tag_name in {'html', 'body'} and not (
			'contenteditable' in node.attributes
			and node.attributes['contenteditable'].lower() != 'false'
			or node.ax_node
			and any(
				prop.name == 'editable' and str(prop.value).lower() in {'true', 'richtext', 'plaintext'}
				for prop in node.ax_node.properties or []
			)
		):
			return False

		# Check for JavaScript click event listeners detected via CDP (without DOM mutation)
		# this handles vue.js @click, react onClick, angular (click), etc.
		if node.has_js_click_listener:
			return True

		# IFRAME elements should be interactive if they're large enough to potentially need scrolling
		# Small iframes (< 100px width or height) are unlikely to have scrollable content
		if node.tag_name and node.tag_name.upper() == 'IFRAME' or node.tag_name.upper() == 'FRAME':
			if node.snapshot_node and node.snapshot_node.bounds:
				width = node.snapshot_node.bounds.width
				height = node.snapshot_node.bounds.height
				# Only include iframes larger than 100x100px
				if width > 100 and height > 100:
					return True

		# RELAXED SIZE CHECK: Allow all elements including size 0 (they might be interactive overlays, etc.)
		# Note: Size 0 elements can still be interactive (e.g., invisible clickable overlays)
		# Visibility is determined separately by CSS styles, not just bounding box size

		# Specialized handling for labels used as component wrappers (e.g., Ant Design radio/checkbox)
		if node.tag_name == 'label':
			# Skip labels that proxy via "for" to avoid double-activating external inputs
			if node.attributes and node.attributes.get('for'):
				return False

			# Detect labels that wrap form controls up to two levels deep (label > span > input)
			if has_form_control_descendant(node, max_depth=2):
				return True
			# Fall through to pointer/role/attribute heuristics for other label cases

		# Span wrappers for UI components (detect clear interactive signals only)
		if node.tag_name == 'span':
			if has_form_control_descendant(node, max_depth=2):
				return True
			# Allow other heuristics (aria roles, event handlers, pointer) to decide

		# SEARCH ELEMENT DETECTION: Check for search-related classes and attributes
		if node.attributes:
			search_indicators = {
				'search',
				'magnify',
				'glass',
				'lookup',
				'find',
				'query',
				'search-icon',
				'search-btn',
				'search-button',
				'searchbox',
			}

			# Check class names for search indicators
			class_list = node.attributes.get('class', '').lower().split()
			if any(indicator in ' '.join(class_list) for indicator in search_indicators):
				return True

			# Check id for search indicators
			element_id = node.attributes.get('id', '').lower()
			if any(indicator in element_id for indicator in search_indicators):
				return True

			# Check data attributes for search functionality
			for attr_name, attr_value in node.attributes.items():
				if attr_name.startswith('data-') and any(indicator in attr_value.lower() for indicator in search_indicators):
					return True

		# Enhanced accessibility property checks - direct clear indicators only
		if node.ax_node and node.ax_node.properties:
			for prop in node.ax_node.properties:
				try:
					# aria disabled
					if prop.name == 'disabled' and prop.value:
						return False

					# aria hidden
					if prop.name == 'hidden' and prop.value:
						return False

					# Direct interactiveness indicators
					if prop.name in ['focusable', 'editable', 'settable'] and prop.value:
						return True

					# Interactive state properties (presence indicates interactive widget)
					if prop.name in ['checked', 'expanded', 'pressed', 'selected']:
						# These properties only exist on interactive elements
						return True

					# Form-related interactiveness
					if prop.name in ['required', 'autocomplete'] and prop.value:
						return True

					# Elements with keyboard shortcuts are interactive
					if prop.name == 'keyshortcuts' and prop.value:
						return True
				except (AttributeError, ValueError):
					# Skip properties we can't process
					continue

				# ENHANCED TAG CHECK: Include truly interactive elements
		# Note: 'label' removed - labels are handled by other attribute checks below - other wise labels with "for" attribute can destroy the real clickable element on apartments.com
		interactive_tags = {
			'button',
			'input',
			'select',
			'textarea',
			'a',
			'details',
			'summary',
			'option',
			'optgroup',
		}
		# Check with case-insensitive comparison
		if node.tag_name and node.tag_name.lower() in interactive_tags:
			return True

		# SVG elements need special handling - only interactive if they have explicit handlers
		# svg_tags = {'svg', 'path', 'circle', 'rect', 'polygon', 'ellipse', 'line', 'polyline', 'g'}
		# if node.tag_name in svg_tags:
		# 	# Only consider SVG elements interactive if they have:
		# 	# 1. Explicit event handlers
		# 	# 2. Interactive role attributes
		# 	# 3. Cursor pointer style
		# 	if node.attributes:
		# 		# Check for event handlers
		# 		if any(attr.startswith('on') for attr in node.attributes):
		# 			return True
		# 		# Check for interactive roles
		# 		if node.attributes.get('role') in {'button', 'link', 'menuitem'}:
		# 			return True
		# 		# Check for cursor pointer (indicating clickability)
		# 		if node.attributes.get('style') and 'cursor: pointer' in node.attributes.get('style', ''):
		# 			return True
		# 	# Otherwise, SVG elements are decorative
		# 	return False

		# Tertiary check: elements with interactive attributes
		if node.attributes:
			# Check for event handlers or interactive attributes
			interactive_attributes = {'onclick', 'onmousedown', 'onmouseup', 'onkeydown', 'onkeyup', 'tabindex'}
			if any(attr in node.attributes for attr in interactive_attributes):
				return True

			# Check for interactive ARIA roles
			if 'role' in node.attributes:
				interactive_roles = {
					'button',
					'link',
					'menuitem',
					'option',
					'radio',
					'checkbox',
					'tab',
					'textbox',
					'combobox',
					'slider',
					'spinbutton',
					'search',
					'searchbox',
					'row',
					'cell',
					'gridcell',
				}
				if node.attributes['role'] in interactive_roles:
					return True

		# Quaternary check: accessibility tree roles
		if node.ax_node and node.ax_node.role:
			interactive_ax_roles = {
				'button',
				'link',
				'menuitem',
				'option',
				'radio',
				'checkbox',
				'tab',
				'textbox',
				'combobox',
				'slider',
				'spinbutton',
				'listbox',
				'search',
				'searchbox',
				'row',
				'cell',
				'gridcell',
			}
			if node.ax_node.role in interactive_ax_roles:
				return True

		# ICON AND SMALL ELEMENT CHECK: Elements that might be icons
		if (
			node.snapshot_node
			and node.snapshot_node.bounds
			and 10 <= node.snapshot_node.bounds.width <= 50  # Icon-sized elements
			and 10 <= node.snapshot_node.bounds.height <= 50
		):
			# Check if this small element has interactive properties
			if node.attributes:
				# Small elements with these attributes are likely interactive icons
				icon_attributes = {'class', 'role', 'onclick', 'data-action', 'aria-label'}
				if any(attr in node.attributes for attr in icon_attributes):
					return True

		# Final fallback: cursor style indicates interactivity (for cases Chrome missed)
		if node.snapshot_node and node.snapshot_node.cursor_style and node.snapshot_node.cursor_style == 'pointer':
			return True

		return False
