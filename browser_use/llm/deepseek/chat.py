from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, TypeVar, get_args, get_origin, overload

import httpx
from openai import (
	APIConnectionError,
	APIError,
	APIStatusError,
	APITimeoutError,
	AsyncOpenAI,
	RateLimitError,
	Timeout,
)
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ValidationError

from browser_use.llm.base import BaseChatModel
from browser_use.llm.deepseek.serializer import DeepSeekMessageSerializer
from browser_use.llm.exceptions import ModelOutputFormatError, ModelProviderError, ModelRateLimitError
from browser_use.llm.messages import BaseMessage
from browser_use.llm.schema import SchemaOptimizer
from browser_use.llm.views import ChatInvokeCompletion, ChatInvokeUsage

logger = logging.getLogger(__name__)

_NEXT_JSON_KEY_RE = re.compile(r',\s*"[A-Za-z_][A-Za-z0-9_]*"\s*:')
_TRAILING_CLOSERS_RE = re.compile(r'^[\s\]\}]+$')

T = TypeVar('T', bound=BaseModel)


@dataclass
class ChatDeepSeek(BaseChatModel):
	"""DeepSeek /chat/completions wrapper (OpenAI-compatible)."""

	model: str = 'deepseek-v4-flash'

	# Generation parameters
	max_tokens: int | None = None
	temperature: float | None = None
	top_p: float | None = None
	seed: int | None = None

	# Connection parameters
	api_key: str | None = None
	base_url: str | httpx.URL | None = 'https://api.deepseek.com/v1'
	timeout: float | httpx.Timeout | None = None
	client_params: dict[str, Any] | None = None

	thinking: bool = False

	@property
	def provider(self) -> str:
		return 'deepseek'

	def _client(self) -> AsyncOpenAI:
		api_key = self.api_key or os.getenv('DEEPSEEK_API_KEY')
		if not api_key:
			raise ModelProviderError(
				message='Missing DeepSeek API key. Set DEEPSEEK_API_KEY or pass api_key.',
				status_code=401,
				model=self.name,
			)

		return AsyncOpenAI(
			api_key=api_key,
			base_url=str(self.base_url) if self.base_url is not None else None,
			timeout=Timeout(**self.timeout.as_dict()) if isinstance(self.timeout, httpx.Timeout) else self.timeout,
			**(self.client_params or {}),
		)

	@property
	def name(self) -> str:
		return self.model

	def _get_usage(self, response: ChatCompletion) -> ChatInvokeUsage | None:
		usage = response.usage
		if usage is None:
			return None
		cached = getattr(usage, 'prompt_cache_hit_tokens', None)
		if cached is None:
			cached = (usage.model_extra or {}).get('prompt_cache_hit_tokens')
		if cached is None and usage.prompt_tokens_details is not None:
			cached = usage.prompt_tokens_details.cached_tokens
		return ChatInvokeUsage(
			prompt_tokens=usage.prompt_tokens,
			prompt_cached_tokens=cached,
			prompt_cache_creation_tokens=None,
			prompt_image_tokens=None,
			completion_tokens=usage.completion_tokens,
			total_tokens=usage.total_tokens,
		)

	def _supports_thinking(self) -> bool:
		model = self.model.lower()
		return model == 'deepseek-flash' or 'deepseek-v4' in model

	def _request_kwargs(self) -> dict[str, Any]:
		common: dict[str, Any] = {}

		if self.temperature is not None:
			common['temperature'] = self.temperature
		if self.max_tokens is not None:
			common['max_tokens'] = self.max_tokens
		if self.top_p is not None:
			common['top_p'] = self.top_p
		if self.seed is not None:
			common['seed'] = self.seed

		if self._supports_thinking():
			common['extra_body'] = {
				'thinking': {'type': 'enabled' if self.thinking else 'disabled'},
			}
		return common

	@staticmethod
	def _unwrap_model_class(annotation: Any) -> type[BaseModel] | None:
		if isinstance(annotation, type) and issubclass(annotation, BaseModel):
			return annotation
		for arg in get_args(annotation):
			if isinstance(arg, type) and issubclass(arg, BaseModel):
				return arg
		return None

	@classmethod
	def _collect_model_classes(cls, annotation: Any) -> list[type[BaseModel]]:
		if isinstance(annotation, type) and issubclass(annotation, BaseModel):
			if 'root' in annotation.model_fields and len(annotation.model_fields) == 1:
				return cls._collect_model_classes(annotation.model_fields['root'].annotation)
			return [annotation]
		models: list[type[BaseModel]] = []
		for arg in get_args(annotation):
			models.extend(cls._collect_model_classes(arg))
		return models

	@classmethod
	def _extract_action_param_models(cls, output_format: type[BaseModel]) -> dict[str, type[BaseModel]]:
		action_field = output_format.model_fields.get('action')
		if action_field is None:
			return {}
		ann = action_field.annotation
		elem = get_args(ann)[0] if get_origin(ann) in (list, tuple) and get_args(ann) else ann
		action_models = cls._collect_model_classes(elem)
		out: dict[str, type[BaseModel]] = {}
		for model_cls in action_models:
			for name, field_info in model_cls.model_fields.items():
				param_cls = cls._unwrap_model_class(field_info.annotation)
				if param_cls is not None:
					out[name] = param_cls
		return out

	@staticmethod
	def _repair_json_dict(raw_args: str) -> dict[str, Any] | None:
		"""Recover dict payloads with stray trailing brackets, empty `: ,` nulls, or unquoted string values."""
		text = raw_args.strip()
		if not text.startswith('{'):
			return None
		decoder = json.JSONDecoder()
		# Layer 1: valid JSON object followed only by stray closing brackets/whitespace (e.g. `...]}`).
		try:
			parsed, end = decoder.raw_decode(text, 0)
			if isinstance(parsed, dict) and (end == len(text) or _TRAILING_CLOSERS_RE.match(text[end:])):
				return parsed
		except json.JSONDecodeError:
			pass

		# Layer 2: missing null (`"start_url": ,`) or unquoted string value (`"review_note": some text, "k": null`).
		candidate = text
		for _ in range(6):
			try:
				parsed, end = decoder.raw_decode(candidate, 0)
				if isinstance(parsed, dict) and (end == len(candidate) or _TRAILING_CLOSERS_RE.match(candidate[end:])):
					return parsed
				return None
			except json.JSONDecodeError as err:
				pos = err.pos
				if err.msg != 'Expecting value' or pos <= 0 or pos >= len(candidate):
					return None
				# Must immediately follow a JSON object key colon `":`
				before = candidate[:pos].rstrip()
				if not before.endswith(':'):
					return None
				head = candidate[pos:]
				# Case 2a: omitted null before `,` or `}` (e.g. `"start_url": ,`)
				if head[0] in ',}':
					candidate = candidate[:pos] + 'null' + candidate[pos:]
					continue
				# Case 2b: unquoted string literal value
				if head[0] in '{["-0123456789' or head.startswith(('true', 'false', 'null')):
					return None
				next_key = _NEXT_JSON_KEY_RE.search(candidate, pos)
				if next_key is not None:
					val_end = next_key.start()
				else:
					close_brace = candidate.rfind('}')
					if close_brace <= pos:
						return None
					val_end = close_brace
				raw_val = candidate[pos:val_end].strip()
				if not raw_val:
					return None
				candidate = candidate[:pos] + json.dumps(raw_val, ensure_ascii=False) + candidate[val_end:]
		return None

	@classmethod
	def _normalize_flat_action_dict(cls, parsed: dict[str, Any], output_format: type[T]) -> T | None:
		"""Wrap a flattened single-action dict into `{"action": [{action_name: payload}]}` when unambiguous."""
		if not parsed or 'action' in parsed or 'action' not in output_format.model_fields:
			return None
		action_map = cls._extract_action_param_models(output_format)
		if not action_map:
			return None
		meta_fields = set(output_format.model_fields.keys()) - {'action'}

		# Case 1: unwrapped single action key like `{"delegate_subgoal": {...}}`
		non_meta = {k: v for k, v in parsed.items() if k not in meta_fields}
		if len(non_meta) == 1:
			only_key, only_val = next(iter(non_meta.items()))
			if only_key in action_map and isinstance(only_val, dict):
				top_meta = {k: v for k, v in parsed.items() if k in meta_fields}
				try:
					return output_format.model_validate({**top_meta, 'action': [{only_key: only_val}]})
				except ValidationError:
					pass

		# Case 2: flattened inner action fields like `{"objective": ..., "completion": ...}`
		matches: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
		for action_name, param_cls in action_map.items():
			param_fields = set(param_cls.model_fields.keys())
			required_fields = {k for k, f in param_cls.model_fields.items() if f.is_required()}
			top_meta = {k: v for k, v in parsed.items() if k in meta_fields and k not in param_fields}
			payload = {k: v for k, v in parsed.items() if k not in top_meta}
			payload_keys = set(payload.keys())
			if not payload_keys or not (payload_keys <= param_fields):
				continue
			missing_required = required_fields - payload_keys
			if not missing_required:
				matches.append((action_name, top_meta, payload))
			elif (
				action_name == 'delegate_subgoal'
				and missing_required == {'reason'}
				and isinstance(payload.get('objective'), str)
				and payload['objective'].strip()
				and isinstance(payload.get('completion'), str)
				and payload['completion'].strip()
			):
				fallback_reason = str(payload.get('review_note') or payload['objective']).strip()[:120]
				matches.append((action_name, top_meta, {**payload, 'reason': fallback_reason}))

		if len(matches) != 1:
			return None
		action_name, top_meta, payload = matches[0]
		try:
			return output_format.model_validate({**top_meta, 'action': [{action_name: payload}]})
		except ValidationError:
			return None

	@classmethod
	def _salvage_tool_arguments(cls, raw_args: Any, output_format: type[T]) -> T | None:
		parsed: dict[str, Any] | None = None
		if isinstance(raw_args, dict):
			parsed = raw_args
		elif isinstance(raw_args, str):
			try:
				loaded = json.loads(raw_args)
				if isinstance(loaded, dict):
					parsed = loaded
			except json.JSONDecodeError:
				parsed = cls._repair_json_dict(raw_args)
		if not isinstance(parsed, dict):
			return None
		try:
			return output_format.model_validate(parsed)
		except ValidationError:
			return cls._normalize_flat_action_dict(parsed, output_format)

	@classmethod
	def _salvage_json_output(cls, content: str, output_format: type[T]) -> T | None:
		decoder = json.JSONDecoder()
		pos = 0
		while (start := content.find('{', pos)) != -1:
			try:
				parsed, end = decoder.raw_decode(content, start)
			except json.JSONDecodeError:
				pos = start + 1
				continue
			if isinstance(parsed, dict):
				try:
					return output_format.model_validate(parsed)
				except ValidationError:
					normalized = cls._normalize_flat_action_dict(parsed, output_format)
					if normalized is not None:
						return normalized
			pos = max(start + 1, end)
		return None

	@overload
	async def ainvoke(
		self,
		messages: list[BaseMessage],
		output_format: None = None,
		tools: list[dict[str, Any]] | None = None,
		stop: list[str] | None = None,
		**kwargs: Any,
	) -> ChatInvokeCompletion[str]: ...

	@overload
	async def ainvoke(
		self,
		messages: list[BaseMessage],
		output_format: type[T],
		tools: list[dict[str, Any]] | None = None,
		stop: list[str] | None = None,
		**kwargs: Any,
	) -> ChatInvokeCompletion[T]: ...

	async def ainvoke(
		self,
		messages: list[BaseMessage],
		output_format: type[T] | None = None,
		tools: list[dict[str, Any]] | None = None,
		stop: list[str] | None = None,
		**kwargs: Any,
	) -> ChatInvokeCompletion[T] | ChatInvokeCompletion[str]:
		"""
		DeepSeek ainvoke supports:
		1. Regular text/multi-turn conversation
		2. Function Calling
		3. JSON Output (response_format)
		4. Conversation prefix continuation (beta, prefix, stop)
		"""
		client = self._client()
		ds_messages = DeepSeekMessageSerializer.serialize_messages(messages)
		common = self._request_kwargs()

		# Beta conversation prefix continuation (see official documentation)
		if self.base_url and str(self.base_url).endswith('/beta'):
			# The last assistant message must have prefix
			if ds_messages and isinstance(ds_messages[-1], dict) and ds_messages[-1].get('role') == 'assistant':
				ds_messages[-1]['prefix'] = True
			if stop:
				common['stop'] = stop

		# ① Regular multi-turn conversation/text output
		if output_format is None and not tools:
			try:
				resp = await client.chat.completions.create(  # type: ignore
					model=self.model,
					messages=ds_messages,  # type: ignore
					**common,
				)
				return ChatInvokeCompletion(
					completion=resp.choices[0].message.content or '',
					usage=self._get_usage(resp),
					stop_reason=getattr(resp.choices[0], 'finish_reason', None),
				)
			except RateLimitError as e:
				raise ModelRateLimitError(str(e), model=self.name) from e
			except (APIError, APIConnectionError, APITimeoutError, APIStatusError) as e:
				raise ModelProviderError(str(e), status_code=getattr(e, 'status_code', None) or 502, model=self.name) from e
			except Exception as e:
				raise ModelProviderError(str(e), model=self.name) from e

		# ② Function Calling path (with tools or output_format)
		json_mode = not tools and output_format is not None and kwargs.get('response_format') == {'type': 'json_object'}
		if not json_mode and (tools or (output_format is not None and hasattr(output_format, 'model_json_schema'))):
			try:
				call_tools = tools
				tool_choice = None
				if output_format is not None and hasattr(output_format, 'model_json_schema'):
					tool_name = output_format.__name__
					schema = SchemaOptimizer.create_optimized_json_schema(output_format)
					schema.pop('title', None)
					call_tools = [
						{
							'type': 'function',
							'function': {
								'name': tool_name,
								'description': f'Return a JSON object of type {tool_name}',
								'parameters': schema,
							},
						}
					]
					tool_choice = {'type': 'function', 'function': {'name': tool_name}}
				resp = await client.chat.completions.create(  # type: ignore
					model=self.model,
					messages=ds_messages,  # type: ignore
					tools=call_tools,  # type: ignore
					tool_choice=tool_choice,  # type: ignore
					**common,
				)
				msg = resp.choices[0].message
				if not msg.tool_calls:
					content = msg.content if isinstance(msg.content, str) else ''
					if output_format is not None:
						if content.strip():
							salvaged = self._salvage_json_output(content, output_format)
							if salvaged is not None:
								return ChatInvokeCompletion(
									completion=salvaged,
									usage=self._get_usage(resp),
									stop_reason=getattr(resp.choices[0], 'finish_reason', None),
								)
						raise ModelOutputFormatError(
							'Expected tool_calls in response but got text content'
							if content.strip()
							else 'Expected tool_calls in response but got none',
							model=self.name,
							raw_text=content,
							finish_reason=getattr(resp.choices[0], 'finish_reason', None),
							usage=self._get_usage(resp),
						)
					raise ValueError('Expected tool_calls in response but got none')
				raw_args = msg.tool_calls[0].function.arguments
				try:
					parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
					completion = output_format.model_validate(parsed) if output_format is not None else parsed
				except (json.JSONDecodeError, ValidationError) as e:
					if output_format is None:
						raise
					salvaged = self._salvage_tool_arguments(raw_args, output_format)
					if salvaged is not None:
						logger.warning(
							'Salvaged malformed DeepSeek tool_calls arguments for %s (%s)',
							output_format.__name__,
							type(e).__name__,
						)
						completion = salvaged
					else:
						raise ModelOutputFormatError(
							str(e),
							model=self.name,
							raw_text=raw_args,
							finish_reason=getattr(resp.choices[0], 'finish_reason', None),
							usage=self._get_usage(resp),
						) from e
				return ChatInvokeCompletion(
					completion=completion,
					usage=self._get_usage(resp),
					stop_reason=getattr(resp.choices[0], 'finish_reason', None),
				)
			except ModelOutputFormatError:
				raise
			except RateLimitError as e:
				raise ModelRateLimitError(str(e), model=self.name) from e
			except (APIError, APIConnectionError, APITimeoutError, APIStatusError) as e:
				raise ModelProviderError(str(e), status_code=getattr(e, 'status_code', None) or 502, model=self.name) from e
			except Exception as e:
				raise ModelProviderError(str(e), model=self.name) from e

		# ③ Explicit JSON Output path (official response_format)
		if json_mode and output_format is not None:
			try:
				resp = await client.chat.completions.create(  # type: ignore
					model=self.model,
					messages=ds_messages,  # type: ignore
					response_format={'type': 'json_object'},
					**common,
				)
				content = resp.choices[0].message.content
				if not content:
					raise ModelProviderError('Empty JSON content in DeepSeek response', model=self.name)
				parsed = output_format.model_validate_json(content)
				return ChatInvokeCompletion(
					completion=parsed,
					usage=self._get_usage(resp),
					stop_reason=getattr(resp.choices[0], 'finish_reason', None),
				)
			except RateLimitError as e:
				raise ModelRateLimitError(str(e), model=self.name) from e
			except (APIError, APIConnectionError, APITimeoutError, APIStatusError) as e:
				raise ModelProviderError(str(e), status_code=getattr(e, 'status_code', None) or 502, model=self.name) from e
			except Exception as e:
				raise ModelProviderError(str(e), model=self.name) from e

		raise ModelProviderError('No valid ainvoke execution path for DeepSeek LLM', model=self.name)
