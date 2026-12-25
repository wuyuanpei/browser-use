"""Model helpers for field values, risky actions, capture summaries, and final answers."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from datetime import date, timedelta
from typing import Any, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from browser_use.agent.jev import decision, prompts
from browser_use.agent.jev.rules import http_url
from browser_use.agent.jev.views import (
	ANSWER_LIMIT,
	PAGE_TEXT_LIMIT,
	RISK_PAGE_TEXT_LIMIT,
	SUMMARY_LIMIT,
	TEXT_VALUE_LIMIT,
	ActionRecord,
	Candidate,
	JevSettings,
	Observation,
	SubgoalRun,
)
from browser_use.llm.base import BaseChatModel
from browser_use.llm.exceptions import ModelOutputFormatError
from browser_use.llm.messages import SystemMessage, UserMessage


class TextReply(BaseModel):
	model_config = ConfigDict(extra='forbid')
	text: str | None = Field(default=None, max_length=TEXT_VALUE_LIMIT)


class SummaryReply(BaseModel):
	model_config = ConfigDict(extra='forbid')
	summary: str = Field(min_length=1)


class AnswerReply(BaseModel):
	model_config = ConfigDict(extra='forbid')
	text: str = Field(min_length=1, max_length=ANSWER_LIMIT)

	def with_links(self, links: dict[str, dict[str, str]]) -> str:
		"""Expand only references known to this answer, and enforce the limit after substitution."""

		def resolve(match: re.Match[str]) -> str:
			link = links.get(match[1])
			if not link:
				raise ValueError('Unknown capture link')
			return f'{link["text"]} ({link["url"]})'

		return AnswerReply(text=re.sub(r'\[\[(p\d+\.\d+)\]\]', resolve, self.text)).text


class RiskAuthorization(BaseModel):
	model_config = ConfigDict(extra='forbid')
	authorized: bool
	reason: str


class ClickTargetReply(BaseModel):
	model_config = ConfigDict(extra='forbid')
	key: str | None
	reason: str = Field(min_length=1, max_length=500)


M = TypeVar('M', bound=BaseModel)


def field_info(field: Candidate) -> dict:
	info = field.model_dump(include={'key', 'role', 'name', 'value', 'placeholder', 'context'})
	if field.rich_text:
		info['rich_text'] = True
		if decision.is_auxiliary_rich_text_candidate(field):
			info['auxiliary_editor'] = True
	return info


def action_info(record: ActionRecord) -> dict:
	status = {'executed_ok': 'ok', 'executed_failed': f'error: {(record.error or "")[:120]}'}.get(record.status, record.status)
	return {
		'run': record.run_id,
		'operation': record.operation,
		'target': record.target_label,
		'text': record.text,
		'result': status,
		'page_changed': record.page_changed,
	}


class ModelHelpers:
	def __init__(self, settings: JevSettings, planner: BaseChatModel, invoke: Callable[..., Awaitable[Any]], timeout: float):
		self.settings = settings
		self.invoke = invoke
		self.timeout = timeout
		self.planner = planner
		default = settings.helper_llm or planner
		self.models = {
			'text': settings.text_llm or default,
			'summary': settings.summary_llm or default,
			'answer': settings.answer_llm or default,
			'risk': planner,
		}

	async def _call(
		self,
		role: str,
		prompt: str,
		payload: dict,
		schema: type[M],
		attempt: int = 1,
		*,
		step: int | None = None,
		reject_truncated: bool = False,
	) -> M:
		messages = [SystemMessage(content=prompt), UserMessage(content=json.dumps(payload, ensure_ascii=False, allow_nan=False))]
		kwargs: dict[str, Any] = {'output_format': schema, 'attempt': attempt}
		if step is not None:
			kwargs['step'] = step
		response = await self.invoke(role, self.models[role], messages, **kwargs)
		if reject_truncated and getattr(response, 'stop_reason', None) in ('length', 'max_tokens'):
			raise ValueError(f'{role} response truncated at max_tokens')
		if isinstance(response.completion, str):
			return schema.model_validate_json(response.completion)
		return schema.model_validate(response.completion)

	async def text(
		self, goal: str, run: SubgoalRun, obs: Observation, field: Candidate, actions: list[ActionRecord]
	) -> str | None:
		subgoal = run.params.model_dump(include={'objective', 'completion', 'inputs', 'text_mode'})
		effective_mode = decision.resolve_text_mode(run.params.text_mode, field)
		subgoal['text_mode'] = effective_mode
		prompt = self.settings.text_prompt or prompts.TEXT_PROMPT
		if run.skill_context:
			subgoal['skill_context'] = run.skill_context
			if field.rich_text:
				prompt += (
					'\nThis field accepts literal text. Never generate HTML or Markdown to create formatting. '
					'For a hyperlink in the body return only the visible label and requested spacing, never its address. '
					'The link dialog handles the destination. If only a formatting action remains, return null for text.'
				)
		payload = {
			'original_goal': goal,
			'subgoal': subgoal,
			'field': field_info(field),
			'page': {
				'url': obs.url,
				'title': obs.title,
				'text': obs.visible_text[:PAGE_TEXT_LIMIT],
				'fields': [field_info(c) for c in obs.candidates.get('TYPE_TEXT', [])],
			},
			'recent_actions': [action_info(a) for a in actions[-6:]],
		}
		response = await asyncio.wait_for(self._call('text', prompt, payload, TextReply), self.timeout)
		if response.text is None:
			return None
		stripped = response.text.strip()
		if stripped:
			if effective_mode == 'append':
				if field.rich_text or field.tag == 'textarea':
					return response.text.rstrip('\r\n')
				return response.text.replace('\r', '').replace('\n', '')
			return stripped
		if run.params.text_mode == 'replace' and (field.value or '').strip():
			return ''
		return None

	async def summary(
		self,
		page: dict,
		*,
		original_goal: str = '',
		task_date: date | None = None,
		step: int | None = None,
	) -> str:
		payload: dict[str, Any] = {'page': page}
		if original_goal:
			payload['original_goal'] = original_goal
		if task_date is not None:
			weekdays = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')
			payload['task_date'] = {
				'today': f'{task_date.isoformat()} ({weekdays[task_date.weekday()]})',
				'offsets': {f'+{offset}d': (task_date + timedelta(days=offset)).isoformat() for offset in (1, 2, 3)},
			}
		response = await asyncio.wait_for(
			self._call('summary', self.settings.summary_prompt or prompts.SUMMARY_PROMPT, payload, SummaryReply, step=step),
			self.timeout,
		)
		if not response.summary.strip():
			raise ValueError('Empty page summary')
		return response.summary[:SUMMARY_LIMIT]

	async def authorize(
		self, goal: str, run: SubgoalRun, obs: Observation, proposed: dict, actions: list[ActionRecord]
	) -> RiskAuthorization:
		payload = {
			'original_goal': goal,
			'subgoal': run.params.model_dump(include={'objective', 'completion'}),
			'proposed': proposed,
			'page': {'url': obs.url, 'title': obs.title, 'text': obs.visible_text[:RISK_PAGE_TEXT_LIMIT]},
			'recent_actions': [action_info(a) for a in actions[-8:]],
		}
		if proposed['effect'] in {'send', 'publish', 'share'}:
			payload['visible_fields'] = [field_info(c) for c in obs.candidates.get('TYPE_TEXT', [])[:12]]
		return await asyncio.wait_for(self._call('risk', prompts.RISK_PROMPT, payload, RiskAuthorization), self.timeout)

	async def review_click_target(
		self, goal: str, run: SubgoalRun, obs: Observation, choices: dict[str, Any]
	) -> ClickTargetReply:
		payload = {
			'goal': goal,
			'stage': run.params.model_dump(include={'objective', 'completion'}),
			'page': {'url': obs.url, 'text': obs.visible_text[:RISK_PAGE_TEXT_LIMIT]},
			'choices': choices,
		}
		messages = [
			SystemMessage(content=prompts.CLICK_TARGET_REVIEW_PROMPT),
			UserMessage(content=json.dumps(payload, ensure_ascii=False)),
		]
		response = await asyncio.wait_for(
			self.invoke('planner', self.planner, messages, output_format=ClickTargetReply), self.timeout
		)
		if isinstance(response.completion, str):
			return ClickTargetReply.model_validate_json(response.completion)
		return ClickTargetReply.model_validate(response.completion)

	async def answer(self, payload: dict, *, links: dict[str, dict[str, str]] | None = None, single_attempt: bool = False) -> str:
		async with asyncio.timeout(self.settings.answer_timeout):
			prompt = self.settings.answer_prompt or prompts.ANSWER_PROMPT
			if links:
				prompt += (
					'\nOnly when item links are requested, use [[key]] in place of the item name and URL, '
					'using the exact key from link_refs. Each key expands to the observed label and URL. '
					'Keys are not ranks. A link does not establish its destination content or date.'
				)
			for attempt in (1,) if single_attempt else (1, 2):
				try:
					response = await self._call('answer', prompt, payload, AnswerReply, attempt, reject_truncated=True)
					if not response.text.strip():
						raise ValueError('Empty final answer')
					return response.with_links(links) if links and not single_attempt else response.text
				except (ValidationError, ValueError, ModelOutputFormatError):
					if single_attempt or attempt == 2:
						raise
					prompt += '\n\n' + prompts.OUTPUT_FORMAT_RETRY
		raise RuntimeError('Final answer was not produced')


# Match only the internal syntax (including old numeric/observation tokens
# and clearly unterminated references). Ordinary brackets remain user text.
_FINISH_REF = re.compile(
	r'\[\[(?P<key>[po][0-9]+(?:\.[\w.:-]*)?|current(?:\.[\w.:-]*)?|[0-9]+(?=\]\]))(?:(?P<end>\]\])|(?![\w.:-]))',
	re.ASCII,
)


def has_finish_refs(text: str) -> bool:
	return bool(_FINISH_REF.search(text))


def scrub_finish_refs(text: str) -> str:
	return _FINISH_REF.sub('', text)


def checked_finish_answer(
	finish: dict,
	pages: dict[str, str],
	links: dict[str, dict[str, str]],
	current: str | None,
) -> tuple[str | None, str]:
	"""Keep natural text and resolve only the program's own capture placeholders."""
	text = finish.get('answer') or ''
	if not text.strip():
		return None, 'no_answer'
	if len(text) > ANSWER_LIMIT:
		return None, 'invalid_answer'
	if not _FINISH_REF.search(text):
		return text, 'direct'
	supplied = set(finish.get('refs') or ())
	allowed = supplied or set(pages)
	if current and 'current' in allowed:
		allowed = allowed | {current}

	def expand(match: re.Match[str]) -> str:
		key = match['key']
		source = current if key == 'current' else key.partition('.')[0]
		if not match['end'] or source not in allowed or source not in pages:
			raise ValueError('Unresolved capture reference')
		link = links.get(key) if '.' in key else None
		url = link['url'] if link else pages[source] if key in {source, 'current'} else ''
		if not http_url(url) or urlsplit(url).username is not None or any(ch.isspace() for ch in url):
			raise ValueError('Invalid capture URL')
		return f'{link["text"]} ({url})' if link else url

	try:
		answer = _FINISH_REF.sub(expand, text)
	except ValueError:
		return None, 'unresolved_reference'
	if _FINISH_REF.search(answer):
		return None, 'unresolved_reference'
	return (answer, 'direct') if len(answer) <= ANSWER_LIMIT else (None, 'invalid_answer')
