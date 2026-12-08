"""The DOM the agent sees must show the value a form field currently holds.

Regression test for #5647: values set by JavaScript, autofill, or a framework
live in the element's `value` property, not in the `value` attribute, so the
agent used to see pre-filled fields as empty.
"""

from dataclasses import replace

import pytest
from pytest_httpserver import HTTPServer

from browser_use.browser.events import NavigateToUrlEvent
from browser_use.dom.serializer.serializer import DOMTreeSerializer
from browser_use.dom.views import EnhancedAXProperty

PAGE = """<!DOCTYPE html>
<html><head><title>Prefilled form</title></head>
<body>
	<label for="name">Name</label>
	<input id="name" type="text" placeholder="Your name">
	<label for="notes">Notes</label>
	<textarea id="notes"></textarea>
	<input id="secret" type="password">
	<input id="otp" type="text" autocomplete="one-time-code">
	<input id="card" type="text" autocomplete="cc-number">
	<input id="agree" type="checkbox" checked>
	<input id="news" type="checkbox">
	<script>
		document.getElementById('name').value = 'Ada Lovelace';
		document.getElementById('notes').value = 'call back tuesday';
		document.getElementById('secret').value = 'hunter2';
		document.getElementById('otp').value = '493021';
		document.getElementById('card').value = '4242424242424242';
		document.getElementById('agree').checked = false;
		document.getElementById('news').checked = true;
	</script>
</body></html>"""


@pytest.fixture(scope='module')
def http_server():
	server = HTTPServer(host='127.0.0.1', threaded=True)
	server.start()
	server.expect_request('/prefilled').respond_with_data(PAGE, content_type='text/html')
	yield server
	server.stop()


async def test_live_input_values_reach_the_agent(browser_session, http_server):
	event = browser_session.event_bus.dispatch(NavigateToUrlEvent(url=http_server.url_for('/prefilled')))
	await event
	await event.event_result(raise_if_any=True, raise_if_none=False)

	state = await browser_session.get_browser_state_summary()
	by_id = {node.attributes.get('id'): node for node in state.dom_state.selector_map.values() if node.attributes}

	assert by_id['name'].attributes.get('value') == 'Ada Lovelace'
	assert by_id['notes'].attributes.get('value') == 'call back tuesday'
	assert by_id['secret'].attributes.get('value') is None, 'password values must not be exposed'
	assert by_id['otp'].attributes.get('value') is None, 'one-time codes must not be exposed'
	assert by_id['card'].attributes.get('value') is None, 'card numbers must not be exposed'
	assert by_id['secret'].snapshot_node is not None and by_id['secret'].snapshot_node.input_value is None
	assert by_id['agree'].attributes.get('checked') is None, 'live unchecked state wins over the checked attribute'
	assert by_id['news'].attributes.get('checked') == 'true'

	llm_view = state.dom_state.llm_representation()
	assert 'Ada Lovelace' in llm_view
	assert 'call back tuesday' in llm_view
	assert 'hunter2' not in llm_view
	assert '493021' not in llm_view
	assert '4242424242424242' not in llm_view


async def test_live_select_values_reach_planner_without_ax(browser_session, http_server):
	hours = ''.join(f'<option value="{n}" {"selected" if n == 0 else ""}>{n}</option>' for n in range(24))
	minutes = ''.join(f'<option value="{n}">{n}</option>' for n in range(60))
	http_server.expect_request('/schedule').respond_with_data(
		f"""<select id="hour">{hours}</select><select id="minute">{minutes}</select>
		<div aria-hidden="true"><select id="noax">{hours}</select></div>
		<iframe srcdoc="<select id=inside><option>Early</option><option selected>Late</option></select>"></iframe>
		<script>hour.value = noax.value = '20'</script>""",
		content_type='text/html',
	)
	await browser_session.navigate_to(http_server.url_for('/schedule'))
	state = await browser_session.get_browser_state_summary(include_screenshot=False)
	lines = state.dom_state.llm_representation().splitlines()
	nodes = {node.attributes.get('id'): node for node in state.dom_state.selector_map.values() if node.tag_name == 'select'}

	for control, expected in [('hour', '20'), ('minute', '0'), ('inside', 'Late'), ('noax', '20')]:
		line = next(line for line in lines if f'id={control}' in line.split())
		assert line.count('current=') == 1 and f'current={expected},' in line

	hour_options = {option.attributes['value']: option for option in nodes['hour'].children if option.tag_name == 'option'}
	assert hour_options['20'].snapshot_node.option_selected is True
	assert hour_options['20'].attributes['selected'] == 'true'
	assert hour_options['0'].snapshot_node.option_selected is False
	assert 'selected' not in hour_options['0'].attributes
	minute_zero = next(option for option in nodes['minute'].children if option.attributes.get('value') == '0')
	assert minute_zero.snapshot_node.option_selected is True

	# Remove AX and the previously serialized components, then rebuild from the actual captured tree.
	for control, expected in [('hour', '20'), ('minute', '0')]:
		node = nodes[control]
		node.ax_node = None
		for option in node.children:
			option.ax_node = None
		node._compound_children.clear()
		rebuilt, _ = DOMTreeSerializer(node).serialize_accessible_elements()
		assert f'current={expected},' in rebuilt.llm_representation()


async def test_select_current_empty_grouped_and_multiple(browser_session, http_server):
	group = '<optgroup label="letters"><option selected>A</option><option selected>B</option></optgroup>'
	long_label = 'A label with whitespace that should be truncated'
	multiline_label = long_label.replace(' ', '   \n')
	http_server.expect_request('/selections').respond_with_data(
		f"""<select id="cleared"><option selected>Old</option></select>
		<select id="blank"><option value=""></option><option value="x">X</option></select>
		<select id="placeholder"><option value="">请选择</option></select>
		<select id="normalized"><option>{multiline_label}</option></select>
		<select id="two" multiple>{group}</select>
		<select id="four" multiple>{group}<option selected>C</option><option selected>D</option></select>
		<select id="five" multiple>{group}<option selected>C</option><option selected>D</option><option selected>E</option></select>
		<select id="mixed" multiple><option selected></option><option selected>X</option></select>
		<script>cleared.selectedIndex = -1</script>""",
		content_type='text/html; charset=utf-8',
	)
	await browser_session.navigate_to(http_server.url_for('/selections'))
	state = await browser_session.get_browser_state_summary(include_screenshot=False)
	lines = state.dom_state.llm_representation().splitlines()
	expected_by_id = {
		'cleared': None,
		'blank': None,
		'placeholder': '请选择',
		'normalized': long_label[:30] + '...',
		'two': 'A|B',
		'four': 'A|B|C|D',
		'five': 'A|B|C|D|... +1 more',
		'mixed': 'X',
	}
	for control, expected in expected_by_id.items():
		line = next(line for line in lines if f'id={control}' in line.split())
		if expected is None:
			assert 'current=' not in line
		else:
			assert f'current={expected},' in line
	cleared = next(node for node in state.dom_state.selector_map.values() if node.attributes.get('id') == 'cleared')
	option = next(child for child in cleared.children if child.tag_name == 'option')
	assert option.snapshot_node.option_selected is False and 'selected' not in option.attributes
	page = await browser_session.get_current_page()
	await page.evaluate("() => { document.getElementById('blank').value = 'x' }")
	state = await browser_session.get_browser_state_summary(include_screenshot=False)
	line = next(line for line in state.dom_state.llm_representation().splitlines() if 'id=blank' in line.split())
	assert 'current=X,' in line


async def test_select_fallback_precedence(browser_session, http_server):
	http_server.expect_request('/fallback').respond_with_data(
		'<select id="fallback"><option>A</option><option>B</option></select>', content_type='text/html'
	)
	await browser_session.navigate_to(http_server.url_for('/fallback'))
	state = await browser_session.get_browser_state_summary(include_screenshot=False)
	select = next(node for node in state.dom_state.selector_map.values() if node.attributes.get('id') == 'fallback')
	first, second = (node for node in select.children if node.tag_name == 'option')
	serializer = DOMTreeSerializer(select)
	first.snapshot_node = None
	first.ax_node = None
	first.attributes.pop('selected', None)
	second.attributes['selected'] = 'false'  # HTML boolean attributes are true by presence.
	second.ax_node = replace(select.ax_node, properties=[EnhancedAXProperty(name='selected', value=True)])
	assert second.snapshot_node.option_selected is False
	options = serializer._extract_select_options(select)
	assert options is not None and options['selected'] is None
	second.snapshot_node = None
	for signal, expected in [('false', None), ('true', 'B')]:
		second.ax_node.properties = [EnhancedAXProperty(name='selected', value=signal)]
		options = serializer._extract_select_options(select)
		assert options is not None and options['selected'] == expected
	second.ax_node = None
	first.attributes['selected'] = ''
	options = serializer._extract_select_options(select)
	assert options is not None and options['selected'] == 'B'
