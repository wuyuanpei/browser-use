"""Planner page views must retain ordering, evidence and the scope of the live bindings."""

import re
from dataclasses import replace

import pytest

from browser_use.agent.jev.snapshot import PageFrame, render_snapshot

BROWSER = (
	'Current tab: 1234\nAvailable tabs:\nTab 1234: https://example.org/ - Items\n'
	'<page_info>0.0 pages above, 2.0 pages below</page_info>\nInteractive elements:\n'
	+ '\n'.join(f'[{index}]<button aria-label=Item {index} />\n\tDetails' for index in range(60))
	+ '\n\t*[70]<input value=before />\n\t[71]<input value=before />\n\t2026-12-06 08:08'
)
PAGE = PageFrame(BROWSER, 'Visible only\nDetails\nDetails\n', ('target1234', 123.4, 'https://example.org/'))


def _replay(source: str, patch: str, label: str) -> str:
	"""Apply emitted hunks independently, checking deletions and context at their given positions."""
	lines = source.split('\n')
	result = []
	cursor = 0
	active = False
	for row in patch.split('\n'):
		if row.startswith('--- previous/'):
			active = row == f'--- previous/{label}'
		elif active and row.startswith('@@'):
			start = int(row.split()[1][1:].split(',')[0]) - 1
			result.extend(lines[cursor:start])
			cursor = start
		elif active and not row.startswith('+++ current/'):
			if row[0] in ' -':
				assert lines[cursor] == row[1:]
				cursor += 1
			if row[0] in ' +':
				result.append(row[1:])
	return '\n'.join(result + lines[cursor:])


def test_compact_rows_preserve_offscreen_and_viewport_evidence():
	result = render_snapshot(PAGE, None)
	assert result.mode == 'compact'
	assert len(result.text) < len(render_snapshot(PAGE, None, force_full=True).text)
	assert 'target1234' in result.text and '123.4' in result.text
	assert '\t*[70]input value=before' in result.text and PAGE.viewport in result.text
	rows = result.text.split('<browser_state>\n')[1].split('\n</browser_state>')[0]
	assert re.sub(r'^(\t*\*?\[\d+\])([a-zA-Z].*)$', r'\1<\2 />', rows, flags=re.MULTILINE) == BROWSER
	assert render_snapshot(replace(PAGE, browser_state=f'<browser_state>\n{BROWSER}\n</browser_state>'), None) == result
	trailing = render_snapshot(replace(PAGE, browser_state=f'<browser_state>\n{BROWSER}\n</browser_state>\n'), None)
	assert trailing == result
	assert trailing.text.count('<browser_state>') == 1 and trailing.text.count('</browser_state>') == 1


def test_ambiguous_page_text_is_not_rewritten():
	frame = replace(PAGE, browser_state=BROWSER + '\n[6]literal')
	result = render_snapshot(frame, None)
	assert result.mode == 'full' and frame.browser_state in result.text


def test_missing_document_identity_on_both_frames_does_not_prove_continuity():
	frame = replace(PAGE, document=('target1234', 0.0, 'https://example.org/'))
	assert render_snapshot(frame, None).mode == 'full'
	assert render_snapshot(replace(frame, viewport='Changed'), frame).mode == 'full'


def test_delta_replays_across_frames_including_repeated_text_and_viewport_only_changes():
	edited = replace(PAGE, browser_state=BROWSER.replace('[70]<input value=before', '[70]<input value=after'))
	changed = replace(edited, viewport='Visible only\nAdded\u2028value\nDetails')
	both = replace(changed, browser_state=edited.browser_state.replace('[4]<button', '[499]<button'), viewport='Added\n')
	for old, new in [(PAGE, edited), (edited, changed), (changed, both)]:
		result = render_snapshot(new, old)
		assert result.mode == 'delta'
		assert _replay(old.browser_state, result.text, 'browser_state') == new.browser_state
		assert _replay(old.viewport, result.text, 'viewport') == new.viewport
		assert render_snapshot(new, old, allow_delta=False).mode == 'compact'
		full = render_snapshot(new, old, force_full=True)
		assert full.mode == 'full' and new.browser_state in full.text and new.viewport in full.text


@pytest.mark.parametrize(
	'current',
	[
		PAGE,
		replace(PAGE, unsafe=True, viewport='Changed'),
		replace(PAGE, document=None, viewport='Changed'),
		replace(PAGE, document=('other1234', 123.4, 'https://example.org/'), viewport='Changed'),
		replace(PAGE, document=('target1234', 127.8, 'https://example.org/'), viewport='Changed'),
		replace(PAGE, document=('target1234', 123.4, 'https://example.org/#next'), viewport='Changed'),
		replace(PAGE, browser_state=BROWSER + '\nTab 3210: https://example.org/other - Other'),
		replace(PAGE, browser_state=BROWSER + '\n<browser_state_error>missing</browser_state_error>'),
		replace(
			PAGE, browser_state=BROWSER.replace('Interactive elements:', 'Interactive elements (truncated to 6000 characters):')
		),
		replace(PAGE, viewport=''),
		replace(PAGE, viewport='Partial\n[truncated]'),
		replace(PAGE, browser_state=BROWSER.replace('button', 'input')),
	],
)
def test_uncertain_or_unhelpful_patch_sends_complete_state(current: PageFrame):
	result = render_snapshot(current, PAGE)
	assert result.mode == 'full'
	assert current.browser_state in result.text and current.viewport in result.text
	assert render_snapshot(PAGE, current).mode == 'full'


def test_page_info_scroll_produces_lossless_delta_and_component_hints_rows_compact():
	scrolled = replace(
		PAGE,
		browser_state=BROWSER.replace('0.0 pages above, 2.0 pages below', '1.0 pages above, 1.0 pages below'),
		viewport='Scrolled viewport\nDetails\n',
	)
	result = render_snapshot(scrolled, PAGE)
	assert result.mode == 'delta' and result.reason == 'local_change'
	assert _replay(PAGE.browser_state, result.text, 'browser_state') == scrolled.browser_state
	assert _replay(PAGE.viewport, result.text, 'viewport') == scrolled.viewport

	# Component-view indexed rows close with ">" rather than " />" and still compact on Turn 1.
	component_browser = BROWSER.replace(' />', '>')
	comp_frame = replace(PAGE, browser_state=component_browser)
	comp_result = render_snapshot(comp_frame, None)
	assert comp_result.mode == 'compact' and comp_result.reason == 'indexed_rows'
	assert '\t*[70]input value=before' in comp_result.text


def test_render_snapshot_supports_explicit_anchor_step_instruction():
	edited = replace(PAGE, browser_state=BROWSER.replace('[70]<input value=before', '[70]<input value=after'))
	result = render_snapshot(edited, PAGE, anchor_step=26)
	assert result.mode == 'delta' and result.reason == 'local_change'
	assert 'Apply unified diff to observation step 26 expanded BU lines.' in result.text
	assert _replay(PAGE.browser_state, result.text, 'browser_state') == edited.browser_state
	assert _replay(PAGE.viewport, result.text, 'viewport') == edited.viewport
