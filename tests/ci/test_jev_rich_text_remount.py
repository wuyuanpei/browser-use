"""Behavioral tests for _insert_rich_text handling framework DOM remounts."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from browser_use.browser.views import BrowserError
from browser_use.browser.watchdogs.default_action_watchdog import DefaultActionWatchdog


def _make_watchdog() -> DefaultActionWatchdog:
	return DefaultActionWatchdog.model_construct()


def _make_cdp(call_side_effects: list[dict]):
	send = SimpleNamespace(
		Runtime=SimpleNamespace(callFunctionOn=AsyncMock(side_effect=call_side_effects)),
		Input=SimpleNamespace(
			insertText=AsyncMock(return_value={}),
			dispatchKeyEvent=AsyncMock(return_value={}),
		),
	)
	return SimpleNamespace(cdp_client=SimpleNamespace(send=send), session_id='sess-1')


@pytest.mark.asyncio
async def test_insert_rich_text_accepts_verified_single_line_remount():
	watchdog = _make_watchdog()
	cdp = _make_cdp(
		[
			{'result': {'value': {'text': ['', ''], 'focused': True}}},
			{'result': {'value': {'remounted': True, 'replacementText': ['人物要立住', '人物要立住'], 'focused': True}}},
		]
	)
	ok = await watchdog._insert_rich_text('obj-cell-1', cdp, '人物要立住')
	assert ok is True
	cdp.cdp_client.send.Input.insertText.assert_awaited_once_with(params={'text': '人物要立住'}, session_id='sess-1')


@pytest.mark.asyncio
async def test_insert_rich_text_rebinds_object_id_across_multiline_remount():
	watchdog = _make_watchdog()
	cdp = _make_cdp(
		[
			{'result': {'value': {'text': ['', ''], 'focused': True}}},
			{'result': {'value': {'remounted': True, 'replacementText': ['Line 1', 'Line 1'], 'focused': True}}},
			{'result': {'objectId': 'obj-cell-remounted'}},
			{'result': {'value': {'text': ['Line 1', 'Line 1'], 'focused': True}}},
			{'result': {'value': {'text': ['Line 1\n', 'Line 1\n'], 'focused': True}}},
			{'result': {'value': {'text': ['Line 1\nLine 2', 'Line 1\nLine 2'], 'focused': True}}},
		]
	)
	ok = await watchdog._insert_rich_text('obj-cell-1', cdp, 'Line 1\nLine 2')
	assert ok is True
	assert cdp.cdp_client.send.Input.insertText.await_count == 2
	last_call = cdp.cdp_client.send.Runtime.callFunctionOn.await_args_list[-1]
	assert last_call.kwargs['params']['objectId'] == 'obj-cell-remounted'


@pytest.mark.asyncio
async def test_insert_rich_text_rejects_disconnect_when_text_missing_from_replacement():
	watchdog = _make_watchdog()
	cdp = _make_cdp(
		[
			{'result': {'value': {'text': ['', ''], 'focused': True}}},
			{'result': {'value': {'remounted': True, 'replacementText': ['unrelated', 'unrelated'], 'focused': True}}},
		]
	)
	with pytest.raises(BrowserError, match='The editable target changed during input'):
		await watchdog._insert_rich_text('obj-cell-1', cdp, '人物要立住')


@pytest.mark.asyncio
async def test_insert_rich_text_rejects_disconnect_without_editable_replacement():
	watchdog = _make_watchdog()
	cdp = _make_cdp(
		[
			{'result': {'value': {'text': ['', ''], 'focused': True}}},
			{'result': {'value': {}}},
		]
	)
	with pytest.raises(BrowserError, match='The editable target changed during input'):
		await watchdog._insert_rich_text('obj-cell-1', cdp, '人物要立住')
