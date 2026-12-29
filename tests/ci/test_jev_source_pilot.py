"""Regression checks for malformed page text archiving, capture links, and DOM listener IDs."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from browser_use.agent.jev.views import JevSettings
from tests.ci.jev_support import jev_browser as _browser  # noqa: F401
from tests.ci.jev_support import jev_httpserver as _threaded_server  # noqa: F401
from tests.ci.jev_support import serve_page


async def test_malformed_page_text_can_be_archived_and_fingerprinted(jev_browser, httpserver):
	from browser_use.agent.jev import state
	from browser_use.benchmark.observation import READ_STATE
	from tests.ci.jev_support import browser_eval

	url = serve_page(
		httpserver,
		'/unicode',
		'<p id="text"></p><button>Inspect</button>'
		'<script>document.title=document.querySelector("button").textContent='
		'document.getElementById("text").textContent="A 😀 "+String.fromCharCode(0xd83d)+" B"</script>',
	)
	await jev_browser.navigate_to(url)
	page = await browser_eval(jev_browser, READ_STATE)
	assert 'A 😀 \ufffd B' in page['text'] and 'A 😀 \ufffd B' in page['content']
	json.dumps(page, ensure_ascii=False).encode('utf-8')
	summary = await state.capture_aligned_state(jev_browser, include_recent_events=False, include_screenshot=False)
	obs = await state.observe(jev_browser, summary, JevSettings(context_mode='aligned', jev_api_key='local-test'), 1)
	assert 'A 😀 \ufffd B' in obs.visible_text and obs.fingerprint and state.evidence_key(obs)


def test_answer_links_keep_full_urls_and_reject_ambiguity(tmp_path):
	from browser_use.agent.jev.helpers import AnswerReply
	from browser_use.agent.jev.research import CaptureStore

	url = 'https://example.org/'
	links = [{'text': f'Item {i}', 'url': f'{url}{i}'} for i in range(1, 18)]
	links.extend([{'text': 'Item 1', 'url': url + 'other'}, {'text': 'Other', 'url': url + 'hidden'}])
	links[16]['url'] += '?query=' + 'x' * 250
	store = CaptureStore(tmp_path, 'test')
	text = '\n'.join(link['text'] for link in links[:17]) + '\nItem 2\nOther things'
	record = store.add(None, 1, {'title': '', 'url': url, 'text': text, 'links': links})
	refs = record.answer_links()
	assert set(refs) == {f'p1.{i}' for i in range(3, 18)}
	assert AnswerReply(text='[[p1.17]]').with_links(refs) == f'Item 17 ({links[16]["url"]})'
	with pytest.raises(ValueError):
		AnswerReply(text='[[p2.17]]').with_links(refs)


async def test_listener_ids_deep_and_legacy_paths_are_equivalent():
	from browser_use.dom.service import DomService

	service = Mock(spec=DomService, logger=Mock())
	for deep in (True, False):
		if deep:
			result = {
				'result': {
					'objectId': 'array',
					'deepSerializedValue': {
						'value': [
							{'type': 'node', 'value': {'backendNodeId': 7}},
							{'type': 'node', 'value': {'backendNodeId': 11}},
						]
					},
				}
			}
			replies = [result]
		else:
			replies = [ValueError('Invalid parameters: serializationOptions'), {'result': {'objectId': 'array'}}]
		runtime = SimpleNamespace(
			evaluate=AsyncMock(side_effect=replies),
			getProperties=AsyncMock(
				return_value={'result': [{'name': '0', 'value': {'objectId': 'a'}}, {'name': '1', 'value': {'objectId': 'b'}}]}
			),
			releaseObject=AsyncMock(),
		)
		describe = AsyncMock(side_effect=[{'node': {'backendNodeId': i}} for i in (7, 11)])
		send = SimpleNamespace(Runtime=runtime, DOM=SimpleNamespace(describeNode=describe))
		session = SimpleNamespace(session_id='session', cdp_client=SimpleNamespace(send=send))
		ids, _ = await DomService._detect_js_click_listeners(service, session)
		assert ids == {7, 11}
		assert describe.await_count == (0 if deep else 2)
		runtime.releaseObject.assert_awaited_once()
