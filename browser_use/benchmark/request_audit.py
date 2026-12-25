"""Inspect serialized chat requests without archiving another copy of their contents."""

import hashlib
import json
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
	from browser_use.llm.deepseek.chat import ChatDeepSeek


def _fingerprint(data: bytes, previous: bytes | None) -> dict[str, Any]:
	"""The shared prefix is a UTF-8 byte count, never a claim about cached tokens."""
	prefix = None
	if previous is not None:
		low, high = 0, min(len(data), len(previous))
		while low < high:
			mid = (low + high + 1) // 2
			if data[:mid] == previous[:mid]:
				low = mid
			else:
				high = mid - 1
		prefix = low
	return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'prefix_bytes': prefix}


def _describe(body: bytes, previous: tuple[int, bytes] | None) -> dict[str, Any]:
	"""Hash the exact HTTP body and compare fields in compact JSON preserving key order."""
	payload = json.loads(body)
	old = json.loads(previous[1]) if previous else {}
	info = {
		'previous_call_id': previous[0] if previous else None,
		'body': _fingerprint(body, previous[1] if previous else None),
		'message_count': len(payload['messages']),
	}
	for field in ('messages', 'tools', 'tool_choice', 'response_format'):
		if field in payload:
			current = json.dumps(payload[field], ensure_ascii=False, separators=(',', ':')).encode()
			before = json.dumps(old[field], ensure_ascii=False, separators=(',', ':')).encode() if field in old else None
			info[field] = _fingerprint(current, before)
	return info


def attach_request_audit(llm: 'ChatDeepSeek', active: ContextVar[dict[str, Any] | None]) -> None:
	"""Observe this run's SDK sends, including retries, without replacing its HTTP transport."""
	previous: dict[str, tuple[int, bytes]] = {}
	make_client = llm._client

	async def observe(request):
		record = active.get()
		if record is None:
			return
		try:
			role = record['kind']
			body = request.content
			record.setdefault('wire_requests', []).append(_describe(body, previous.get(role)))
			previous[role] = record['id'], body
		except Exception as error:
			# A diagnostic must neither block execution nor record exception text containing page data.
			record['wire_error'] = type(error).__name__

	def instrumented_client():
		client = make_client()
		# OpenAI creates a new HTTPX client per invocation, including in concurrent helper calls.
		hooks = getattr(getattr(client, '_client', None), 'event_hooks', {}).get('request')
		if isinstance(hooks, list):
			if observe not in hooks:
				hooks.append(observe)
		elif (record := active.get()) is not None:
			record['wire_error'] = 'request_hook_unavailable'
		return client

	object.__setattr__(llm, '_client', instrumented_client)
