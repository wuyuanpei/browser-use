"""Run bounded System1 subgoals inside Browser Use's native Agent step loop."""

import asyncio
import base64
import inspect
import json
import logging
import os
import re
from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
from time import monotonic, time
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from browser_use.agent.jev import (
	components,
	decision,
	diagnostics,
	identity,
	pruning,
	rich_text,
	rules,
	scroll_regions,
	skill_runtime,
	state,
)
from browser_use.agent.jev.backends import (
	REQUEST_SCOPED_IMAGE_REJECTIONS,
	JevBackend,
	System1Error,
	image_rejection_status,
	make_backend,
)
from browser_use.agent.jev.checks import CheckGate
from browser_use.agent.jev.context import EffectBasis, PlannerContext, observed_effect
from browser_use.agent.jev.evidence_ledger import EvidenceLedger, EvidenceTrigger
from browser_use.agent.jev.finish_evidence import FinishEvidence, answer_url_counts, required_answer_gap
from browser_use.agent.jev.helpers import ModelHelpers, checked_finish_answer, has_finish_refs, scrub_finish_refs
from browser_use.agent.jev.planner_options import PlannerOptions, delegation
from browser_use.agent.jev.prompts import COLLECTION_EVIDENCE_PROMPT, handback_header, render_handback
from browser_use.agent.jev.research import Capture, CaptureStore
from browser_use.agent.jev.snapshot import PageFrame, compact_isolated_outline, planner_outline
from browser_use.agent.jev.trace import JevTrace
from browser_use.agent.jev.usage import Role, UsageLedger
from browser_use.agent.jev.views import (
	CONSECUTIVE_WAIT_LIMIT,
	JEV_INPUT_USD_PER_MTOK,
	LOOP_CYCLE_REPEATS,
	LOOP_MAX_PERIOD,
	LOOP_REPEAT_CLICK,
	LOOP_REPEAT_TYPE,
	MAX_REQUEST_CHARS,
	NEW_TEXT_MAX_CHARS,
	NEW_TEXT_MAX_LINES,
	NO_ACTION_HANDBACK_LIMIT,
	NO_EFFECT_LIMIT,
	NO_PROGRESS_FINISH_LIMIT,
	PAGE_TEXT_LIMIT,
	REPEAT_LIMIT,
	REPEAT_WINDOW,
	SUBGOAL_FIELD_LIMITS,
	VISIBLE_TEXT_LIMIT,
	ActionRecord,
	AnswerFinishParams,
	Candidate,
	CandidateOmission,
	CollectPageParams,
	DelegateSubgoalParams,
	DelegateSubgoalParamsSmart,
	DiagnosticOmission,
	EditRichTextParams,
	FinalBrowserObservation,
	FinishParams,
	Handback,
	HandbackReason,
	JevSettings,
	Observation,
	Operation,
	ScrollEffect,
	ScrollRegionParams,
	SourceAnswerFinishParams,
	SourceDelegateParams,
	SourceDelegateParamsSmart,
	SourceFinishParams,
	SubgoalRun,
	System1Reply,
)
from browser_use.agent.jev.vision import PreparedImage, prepare_screenshot
from browser_use.agent.views import ActionResult, AgentOutput
from browser_use.browser.session import BrowserSession
from browser_use.browser.views import BrowserStateSummary
from browser_use.dom.views import EnhancedDOMTreeNode
from browser_use.llm.base import BaseChatModel
from browser_use.llm.messages import BaseMessage, UserMessage
from browser_use.utils import collect_sensitive_data_values, get_browser_use_version, redact_sensitive_string

if TYPE_CHECKING:
	from browser_use.agent.service import Agent

logger = logging.getLogger(__name__)
_SOURCE = Literal['system1', 'llm']
Stop = tuple[HandbackReason, str]
_NO_PROGRESS_STOPS = frozenset(
	{'step_done', 'unable', 'unable_probability', 'low_confidence', 'no_effect', 'wait_limit', 'repeated_action'}
)

_LOOP_HANDBACKS = frozenset({'loop_revisit', 'loop_repeat', 'repeated_action', 'no_effect'})
_VISION_REQUEST_CHAR_BUDGET = 55_000
_INCREMENT_CONTROL = re.compile(
	r'^(?:[+−<>‹›«»-]|加|减)$|下一页|上一页|下个月|上个月|下一月|上一月|下一年|上一年|换一批|展开|更多|撤销|重做|\b(?:next|prev(?:ious)?|more|undo|redo)\b',
	re.I,
)
_PAGE_NUMBER_CONTROL = re.compile(r'^(?:\d{1,4}|[pP]\d{1,4}|[←→])$|(?:go\s+to\s+)?\bpage\s*\d{1,4}\b|第\s*\d{1,4}\s*页', re.I)


def _norm_click_name(label: str) -> str:
	return ''.join(ch for ch in label.casefold() if ch.isalnum() and not ch.isdigit())


def _live_name_changed(expected: str, live: str, *, role: str = '') -> bool:
	if role and rules.risky_effect(role, expected) != rules.risky_effect(role, live):
		return True
	exp_norm, live_norm = _norm_click_name(expected), _norm_click_name(live)
	if not exp_norm or not live_norm:
		return False
	if exp_norm == live_norm:
		return False
	# Allow observation-side 120-char truncation when the live label extends the exact observed prefix.
	if len(expected.strip()) >= 115 and live_norm.startswith(exp_norm):
		return False
	if min(len(exp_norm), len(live_norm)) < 2:
		return False
	return True


def _can_check_scroll_content(effect: ScrollEffect, before: Observation, after: Observation, *, down: bool = True) -> bool:
	if effect.page_changed is not None:
		return False
	deltas = (effect.root_delta_y, effect.center_delta_y, effect.target_delta_y)
	if not all(delta is None or abs(delta) < 5 for delta in deltas):
		return False
	# Cross-origin/opaque frames and shadow roots hide inner scroll content from top-level text reads.
	if any(view.scroll_observation and view.scroll_observation.center_embedded_opaque for view in (before, after)):
		return False
	# With no measured outer container, skip visible-text fallback only while the embedded frame
	# still has scrollable headroom in the requested direction (or could scroll before the step).
	if effect.center_delta_y is None and any(
		view.scroll_observation
		and (
			view.scroll_observation.center_embedded_can_scroll_down
			if down
			else view.scroll_observation.center_embedded_can_scroll_up
		)
		for view in (before, after)
	):
		return False
	return True


def _rich_text_url_key(url: str) -> str:
	parts = urlsplit(url)
	return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, parts.fragment))


@dataclass
class RouteResult:
	model_output: AgentOutput | None = None
	context_messages: list[UserMessage] = field(default_factory=list)


@dataclass(frozen=True)
class _FinishSaveBasis:
	target: str | None
	url: str
	document_epoch: float | None
	last_page_action: int | None
	captures: frozenset[bytes]

	def matches(self, other: '_FinishSaveBasis') -> bool:
		return (
			self.target == other.target
			and self.url == other.url
			and (self.document_epoch is None or other.document_epoch is None or self.document_epoch == other.document_epoch)
			and self.last_page_action == other.last_page_action
			and self.captures == other.captures
		)


@dataclass(frozen=True)
class _TypedField:
	document: tuple[str, float, str]
	node: EnhancedDOMTreeNode


@dataclass(frozen=True)
class _TrackedDate:
	field: _TypedField
	action: ActionRecord
	label: str
	initial: str
	value: str


@dataclass(frozen=True)
class _ReviewedClick:
	document: tuple[str, float, str]
	node: EnhancedDOMTreeNode
	location: tuple[float, float, int]
	planner_target_key: str | None = None


@dataclass
class _System1Request:
	state: dict[str, Any]
	questions: dict[str, dict[str, Any]]
	model: str | None
	image: PreparedImage | None
	stats: dict[str, Any]
	wire_questions: dict[str, dict[str, Any]] | None = None


def _is_review_delegation(previous: SubgoalRun | None, rejected: bool) -> bool:
	return previous is not None and (rejected or (previous.handback is not None and previous.handback.reason != 'step_done'))


def _is_repeated_empty(runs: list[SubgoalRun], identity: str, vision: bool = False) -> bool:
	recent = runs[-NO_ACTION_HANDBACK_LIMIT:]
	return len(recent) == NO_ACTION_HANDBACK_LIMIT and all(
		(r.identity, r.vision_at_start) == (identity, vision) and not r.executed_actions for r in recent
	)


def _newly_appeared_click_keys(previous: Observation | None, obs: Observation, run: SubgoalRun) -> set[str]:
	"""Return newly surfaced click keys after a non-scroll same-document interaction (e.g. popover/dropdown)."""
	if previous is None or previous.state_error or obs.state_error:
		return set()
	if rules.document_key(previous.url) != rules.document_key(obs.url):
		return set()
	last_executed = run.executed_actions[-1] if run.executed_actions else None
	if last_executed is not None and last_executed.operation in {'SCROLL_UP', 'SCROLL_DOWN'}:
		return set()
	prev_scroll, curr_scroll = previous.scroll_observation, obs.scroll_observation
	if prev_scroll is not None and curr_scroll is not None:
		if abs(curr_scroll.root_y - prev_scroll.root_y) >= 5:
			return set()
		if (
			prev_scroll.center_y is not None
			and curr_scroll.center_y is not None
			and prev_scroll.center_id == curr_scroll.center_id
			and abs(curr_scroll.center_y - prev_scroll.center_y) >= 5
		):
			return set()
	elif abs(obs.scroll.get('y', 0) - previous.scroll.get('y', 0)) >= 5:
		return set()
	prev_keys = {c.key for c in previous.candidates.get('CLICK', []) if c.kind != 'tab'}
	curr_keys = {c.key for c in obs.candidates.get('CLICK', []) if c.kind != 'tab'}
	added = curr_keys - prev_keys
	removed = prev_keys - curr_keys
	if not (1 <= len(added) <= 20) or len(removed) > 10:
		return set()
	return added


def _cycle_period(
	states: list[str | None],
	intents: Sequence[tuple[str, str | None, str | None]] | None = None,
	*,
	min_period: int = 1,
	require_distinct_intents: bool = False,
) -> int | None:
	for period in range(min_period, LOOP_MAX_PERIOD + 1):
		action_count = period * (LOOP_CYCLE_REPEATS - 1)
		tail = states[-action_count - 1 :]
		if len(tail) != action_count + 1 or None in tail or tail[:-period] != tail[period:]:
			continue
		if intents is not None:
			steps = intents[-action_count:]
			if len(steps) != action_count or steps[:-period] != steps[period:]:
				continue
			if require_distinct_intents and len(set(steps[:period])) < 2:
				continue
			operations = {op for op, _, _ in steps}
			# Saving and waiting can make progress without changing the visible page. Scrolling
			# forward through equivalent viewports also needs a reversal before it proves a cycle.
			if operations & {'COLLECT', 'WAIT'} or operations in ({'SCROLL_UP'}, {'SCROLL_DOWN'}):
				continue
		return period
	return None


def _state_chain(actions: list[ActionRecord], *, progress: bool = False) -> list[str | None]:
	before_attr, after_attr = ('progress_before', 'progress_after') if progress else ('state_before', 'state_after')
	states = [getattr(actions[0], before_attr)]
	for action in actions:
		if states[-1] != getattr(action, before_attr):
			states[-1] = None
		states.append(getattr(action, after_attr))
	return states


def _scroll_oscillation(actions: list[ActionRecord]) -> bool:
	if len(actions) < 4:
		return False
	tail = actions[-4:]
	ops = [action.operation for action in tail]
	if ops not in (
		['SCROLL_DOWN', 'SCROLL_UP', 'SCROLL_DOWN', 'SCROLL_UP'],
		['SCROLL_UP', 'SCROLL_DOWN', 'SCROLL_UP', 'SCROLL_DOWN'],
	):
		return False
	targets = {action.target_key for action in tail}
	if len(targets) != 1:
		return False
	base_url = tail[0].url_before
	if not all(action.url_before == base_url and (action.url_after is None or action.url_after == base_url) for action in tail):
		return False
	return True


def _action_cycle(actions: list[ActionRecord]) -> int | None:
	if not actions:
		return None
	intents = [(action.operation, action.target_signature, action.text) for action in actions]
	period = _cycle_period(_state_chain(actions, progress=False), intents, min_period=1)
	if period is None:
		# For genuine multi-step cycles (period >= 2 with >= 2 distinct intents), ignore ticking counters/timers
		# while preserving exact values/URLs. Degenerate single-button repeats stay on raw evidence_key so
		# pagination / increment buttons (Next, Next, Next, Next) are never falsely flagged.
		period = _cycle_period(_state_chain(actions, progress=True), intents, min_period=2, require_distinct_intents=True)
	if period is None:
		return 2 if _scroll_oscillation(actions) else None
	pattern = actions[-period * (LOOP_CYCLE_REPEATS - 1) :]
	if {action.operation for action in pattern} == {'SCROLL_UP', 'SCROLL_DOWN'}:
		return period
	native_steps = [(action.target_key, action.fingerprint_before) for action in pattern]
	# Keep the existing repeat guard when both laps reuse the same live page and target IDs.
	return None if native_steps[:-period] == native_steps[period:] else period


def _intent_target(target: Candidate | None) -> str | None:
	if target is None:
		return None
	base = f'{target.role}|{target.name}' if target.name else f'key:{target.key}'
	ctx = '|'.join(f'{k}={v}' for k in ('row', 'table_row', 'table_column', 'item_position') if (v := target.context.get(k)))
	return f'{base}|{ctx}' if ctx else base


def _repeated_intent(
	actions: list[ActionRecord],
	operation: Operation,
	target: str | None,
	text: str | None,
	*,
	target_name: str | None = None,
) -> list[ActionRecord]:
	if operation not in ('CLICK', 'SELECT', 'PRESS_ENTER', 'TYPE_TEXT'):
		return []
	window = actions if operation == 'TYPE_TEXT' else actions[-REPEAT_WINDOW:]
	matches = [
		action for action in window if (action.operation, action.target_signature, action.text) == (operation, target, text)
	]
	if operation == 'TYPE_TEXT':
		return matches if len(matches) >= LOOP_REPEAT_TYPE - 1 else []
	if len(matches) < LOOP_REPEAT_CLICK - 1:
		return []

	match_numbers = {action.n for action in matches}

	def _count_revisits(before_attr: str, after_attr: str) -> int:
		seen: set[str | None] = set()
		revisits = 0
		for action in actions:
			before = getattr(action, before_attr)
			after = getattr(action, after_attr)
			if before is not None:
				seen.add(before)
			if action.n in match_numbers and after is not None and after in seen:
				revisits += 1
			if after is not None:
				seen.add(after)
		return revisits

	if _count_revisits('state_before', 'state_after') >= 2:
		return matches
	if not (target_name and _INCREMENT_CONTROL.search(target_name)) and _count_revisits('progress_before', 'progress_after') >= 2:
		return matches
	if (
		operation == 'CLICK'
		and not (target_name and (_INCREMENT_CONTROL.search(target_name) or _PAGE_NUMBER_CONTROL.search(target_name)))
		and len(actions) >= LOOP_REPEAT_CLICK - 1
	):
		tail = actions[-(LOOP_REPEAT_CLICK - 1) :]
		base_url = tail[0].url_before
		if all(
			(a.operation, a.target_signature, a.text) == (operation, target, text)
			and a.url_before == base_url
			and (a.url_after is None or a.url_after == base_url)
			and not a.capture_saved
			and not (a.target_key or '').startswith('tab:')
			for a in tail
		):
			return tail
	return []


def _same_goal(left: DelegateSubgoalParams, right: DelegateSubgoalParams) -> bool:
	left_completion = ' '.join(left.completion.casefold().split())
	right_completion = ' '.join(right.completion.casefold().split())
	if left_completion == right_completion:
		return True
	left_objective = ' '.join(left.objective.casefold().split())
	right_objective = ' '.join(right.objective.casefold().split())
	return SequenceMatcher(None, left_objective, right_objective).ratio() >= 0.8


def _repeats_route(params: DelegateSubgoalParams, previous: SubgoalRun) -> bool:
	return (params.start_url is None or params.start_url == previous.start_url) and (
		params.start_tab is None or params.start_tab == previous.params.start_tab
	)


def _track_progress(run: SubgoalRun, visible_text: str) -> None:
	lines = rules.content_lines(visible_text)
	if run.start_lines is None:
		run.start_lines = lines
		return
	start = set(run.start_lines)
	for line in lines:
		if line in start or len(line) < 4 or not any(char.isalpha() for char in line):
			continue
		line = line[:160]
		if line not in run.new_text:
			run.new_text.append(line)
	while len(run.new_text) > NEW_TEXT_MAX_LINES or sum(map(len, run.new_text)) > NEW_TEXT_MAX_CHARS:
		run.new_text.pop(0)


class JevExecutor:
	def __init__(self, agent: 'Agent', settings: JevSettings):
		self.agent = agent
		self.settings = settings
		isolated = settings.mode == 'isolated' and settings.system1 == 'jev'
		self.input_views = components.InputViews.configured(isolated)
		# Keep the original prompt for legacy Planner views. A supplied or restored
		# system message may not include the relocated rules either.
		self.planner_options = PlannerOptions.configured(
			self.input_views.planner
			and agent.settings.override_system_message is None
			and not agent.state.message_manager_state.history.get_messages()
		)
		self.component_facts: dict[int, dict[str, str]] = {}
		self.covered_fields: dict[int, str] = {}
		self.planner_context = self._make_planner_context() if settings.context_mode == 'aligned' else None
		self.save_current = bool(
			self.planner_context is not None
			and self.planner_context.experiment == 'Source'
			and agent.settings.override_system_message is None
		)
		raw_w4 = os.environ.get('JEV_WAVE4_COLLECTION')
		w4_enabled = True if raw_w4 is None else raw_w4.strip().lower() not in ('0', 'false', 'off', '')
		self.wave4_collection = bool(
			self.planner_context is not None and agent.settings.override_system_message is None and w4_enabled
		)
		self.evidence_ledger = EvidenceLedger()
		self.finish_recovery = (
			self.save_current
			and settings.mode == 'isolated'
			and not agent.sensitive_data
			and os.environ.get('JEV_FINISH_RECOVERY') == '1'
		)
		self._effect_basis: EffectBasis | None = None
		self._effects: dict[int, dict[str, Any]] = {}
		self._budget_started = monotonic()
		self._task_date: date = datetime.now().astimezone().date()
		self.trace = JevTrace(Path(settings.trace_path or agent.agent_directory / 'jev_trace.jsonl'), agent.id)
		self.gate = CheckGate(settings.checks, self.trace)
		self.runs: list[SubgoalRun] = []
		self._first_run = 0
		self.task_actions: list[ActionRecord] = []
		self._planner_actions: list[dict[str, Any]] = []
		self.last_observation: Observation | None = None
		self._routed_target: tuple[int, str | None] | None = None
		self._routed_observation: BrowserStateSummary | None = None
		self.final_browser_observation: FinalBrowserObservation | None = None
		self.observations: list[Observation] = []
		self._seen_evidence: set[str] = set()
		self._confidence_rechecked: set[str] = set()
		self._evidence_key: str | None = None
		self._progress_state_key: str | None = None
		self._subgoal_progress_key: str | None = None
		self._last_candidate_audit: list[CandidateOmission] = []
		self._last_candidate_limit_omitted: int = 0
		self._last_rich_text_format: str | None = None
		self._last_rich_text_field: _TypedField | None = None
		self._diagnostic_omissions: list[DiagnosticOmission] = []
		self._candidate_probe: asyncio.Task[None] | None = None
		self._summary_tasks: list[asyncio.Task[None]] = []
		self.pending_record: ActionRecord | None = None
		self._record_target: Candidate | None = None
		self._typed_field: _TypedField | None = None
		self._selected_field: _TypedField | None = None
		self._date_inputs: dict[tuple[str | None, int], _TrackedDate] = {}
		self._reviewed_click: _ReviewedClick | None = None
		self._handback_message: str | None = None
		self._source: _SOURCE = 'llm'
		self._planner_attempt = 0
		self._first_capture = 0
		self._first_action = 0
		self._task_start_step = 0
		self._failed_finish_basis: _FinishSaveBasis | None = None
		self._progress_urls: set[str] = set()
		self._seen_progress_states: set[str] = set()
		self._seen_subgoal_progress_states: set[str] = set()
		self._last_handback_state: tuple[str, str | None, str | None] | None = None
		self._stalled_pages: dict[str, tuple[int, str]] = {}
		self._no_progress_runs = 0
		self._stagnation_stop_loss = False
		self._dead_click: tuple[str, str, tuple[str, str, int]] | None = None
		self._dead_click_ttl = 0
		self._planner_page_action = False
		self._last_delegate_navigated = False
		self._reusable_delegate_state: BrowserStateSummary | None = None
		self._vision_disabled: dict[str, Any] | None = None
		self._vision_succeeded_once: bool = False
		self.current_vision_trigger: str | None = None
		self._closed = False
		self.finish_only = False
		self.defer_final_answer = False
		self.finalized_step: int | None = None
		self._finalize_lock = asyncio.Lock()
		self.usage = UsageLedger(agent.token_cost_service, self.trace)
		self.helpers = ModelHelpers(settings, agent.llm, self.invoke_llm, agent.settings.llm_timeout or 60)
		layout = (
			self.planner_context is not None
			and settings.mode == 'isolated'
			and not agent.sensitive_data
			and agent.settings.override_system_message is None
		)
		raw_skills = os.getenv('JEV_SKILLS')
		skills_enabled = True if raw_skills is None else raw_skills.strip().lower() not in ('0', 'false', 'off', '')
		if raw_skills is not None and skills_enabled and not layout:
			raise ValueError('JEV_SKILLS requires aligned isolated mode without sensitive_data or a system override.')
		self.skills = skill_runtime.SkillRuntime(self) if (layout and skills_enabled) else None
		raw_finish_answer = os.getenv('JEV_FINISH_ANSWER')
		finish_answer_enabled = (
			True if raw_finish_answer is None else raw_finish_answer.strip().lower() not in ('0', 'false', 'off', '')
		)
		self._finish_answer = (
			layout and not settings.answer_prompt and self.helpers.models['answer'] is agent.llm and finish_answer_enabled
		)
		self._finish_evidence = FinishEvidence() if self._finish_answer else None
		self._finish_gap_reviewed = False
		self._truncated_finish_step: int | None = None
		self._finish_task_start = 0
		for model in self.helpers.models.values():
			agent.token_cost_service.register_llm(model)
		if settings.system1_llm is not None:
			agent.token_cost_service.register_llm(settings.system1_llm)
		self.backend = self._make_backend()
		self.captures = CaptureStore(Path(settings.capture_dir or agent.agent_directory / 'jev_captures'), agent.id)
		self.trace.write(
			'run_config',
			component_views=vars(self.input_views),
			planner_options=vars(self.planner_options),
			save_current=self.save_current,
			wave4_collection=self.wave4_collection,
			planner_context_experiment=self.planner_context.experiment if self.planner_context else None,
			planner_max_tokens=settings.planner_max_tokens,
			aligned_max_uncompacted_observations=(
				self.planner_context.max_uncompacted_observations
				if self.planner_context is not None
				else settings.aligned_max_uncompacted_observations
			),
			aligned_max_prefix_chars=(
				self.planner_context.max_prefix_chars if self.planner_context is not None else settings.aligned_max_prefix_chars
			),
			aligned_compaction_min_growth_chars=(
				self.planner_context.compaction_min_growth_chars
				if self.planner_context is not None
				else settings.aligned_compaction_min_growth_chars
			),
			aligned_keep_recent_observations=(
				self.planner_context.keep_recent_observations
				if self.planner_context is not None
				else settings.aligned_keep_recent_observations
			),
			finish_answer=self._finish_answer,
			finish_recovery=self.finish_recovery,
			candidate_pipeline=settings.effective_candidate_pipeline,
			candidate_pipeline_requested=settings.candidate_pipeline,
			mode=settings.mode,
			context_mode=settings.context_mode,
			system1=settings.system1,
			jev_model=settings.jev_model,
			jev_base_url=settings.jev_base_url,
			checks={
				k: settings.checks.mode(k)
				for k in ('risky_action', 'submit', 'completion', 'confidence', 'scope', 'snapshot_alignment')
			},
			models={k: v.model for k, v in self.helpers.models.items()},
			system1_llm=settings.system1_llm.model if settings.system1_llm else None,
			bu_version=get_browser_use_version(),
			**settings.model_dump(
				include={
					'min_operation_probability',
					'min_read_operation_probability',
					'min_target_probability',
					'unable_probability_handback',
					'default_max_actions',
					'max_candidates',
					'pruning_budget_ms',
					'answer_timeout',
					'time_budget_seconds',
					'wrap_up_seconds',
					'answer_reserve_seconds',
					'jev_timeout',
					'screenshot_policy',
					'vision_max_side',
					'vision_jpeg_quality',
				}
			),
		)

	@property
	def step(self) -> int:
		return self.agent.state.n_steps

	@property
	def active_run(self) -> SubgoalRun | None:
		return self.runs[-1] if self.runs and self.runs[-1].status == 'active' else None

	def step_source(self) -> _SOURCE:
		return self._source

	def has_reviewed_click(self) -> bool:
		return self._reviewed_click is not None

	def planner_reviewed_click_key(self) -> str | None:
		return self._reviewed_click.planner_target_key if self._reviewed_click else None

	def _make_backend(self):
		return make_backend(
			self.settings, self.settings.jev_api_key or os.getenv('TYPESAFE_API_KEY'), self.agent.llm, invoke=self._invoke_system1
		)

	def _task_scoped_captures(self) -> bool:
		return self.planner_context is not None or self.save_current

	def _capture_start(self) -> int:
		return self._first_capture if self._task_scoped_captures() else 0

	def _task_scoped_actions(self) -> list[ActionRecord]:
		return self.task_actions[self._first_action :] if self._task_scoped_captures() else self.task_actions

	def _compose_session_actions(self) -> list[ActionRecord]:
		"""Task-scoped actions interleaved with Planner start_tab returns for pre-send compose session checks."""
		actions = self._task_scoped_actions()
		runs: list[SubgoalRun] = list(getattr(self, 'runs', ()))
		first_run = getattr(self, '_first_run', 0) if self._task_scoped_captures() else 0
		scoped_runs = runs[first_run:]
		if not any(r.params.start_tab and r.start_url for r in scoped_runs):
			return actions
		merged: list[ActionRecord] = []
		last_url = ''
		for r in scoped_runs:
			if (
				r.params.start_tab
				and r.start_url
				and last_url
				and identity.compose_route_key(last_url) != identity.compose_route_key(r.start_url)
			):
				merged.append(
					ActionRecord(
						n=0,
						step=r.started_step,
						run_id=r.id,
						operation='CLICK',
						target_key=f'tab:{r.params.start_tab}',
						target_label=f'[tab:{r.params.start_tab}] browser tab',
						bu_action={'switch': {'tab_id': r.params.start_tab}},
						fingerprint_before='',
						url_before=last_url,
						url_after=r.start_url,
						status='executed_ok',
					)
				)
				last_url = r.start_url
			for act in r.actions:
				merged.append(act)
				if act.status == 'executed_ok' and (act.url_after or act.url_before):
					last_url = act.url_after or act.url_before
		return merged

	def _task_observation_start(self) -> int:
		return self._task_start_step if self._task_scoped_captures() else 0

	@staticmethod
	def _env_int(name: str) -> int | None:
		raw = os.getenv(name, '').strip()
		if not raw:
			return None
		try:
			return int(raw)
		except ValueError as err:
			raise ValueError(f'{name} must be an integer, got {raw!r}') from err

	def _make_planner_context(self) -> PlannerContext:
		fields_set = self.settings.model_fields_set
		max_obs = self.settings.aligned_max_uncompacted_observations
		if 'aligned_max_uncompacted_observations' not in fields_set and max_obs is None:
			max_obs = self._env_int('JEV_ALIGNED_MAX_UNCOMPACTED_OBSERVATIONS')
		max_chars = self.settings.aligned_max_prefix_chars
		if 'aligned_max_prefix_chars' not in fields_set and max_chars is None:
			max_chars = self._env_int('JEV_ALIGNED_MAX_PREFIX_CHARS')
		min_growth = self.settings.aligned_compaction_min_growth_chars
		if 'aligned_compaction_min_growth_chars' not in fields_set:
			env_growth = self._env_int('JEV_ALIGNED_COMPACTION_MIN_GROWTH_CHARS')
			if env_growth is not None:
				min_growth = env_growth
		keep_recent = self.settings.aligned_keep_recent_observations
		if 'aligned_keep_recent_observations' not in fields_set:
			env_keep = self._env_int('JEV_ALIGNED_KEEP_RECENT_OBSERVATIONS')
			if env_keep is not None:
				keep_recent = env_keep
		return PlannerContext(
			max_uncompacted_observations=max_obs,
			max_prefix_chars=max_chars,
			compaction_min_growth_chars=min_growth,
			keep_recent_observations=keep_recent,
		)

	def on_new_task(self):
		"""Start a new delegation history, reopening the backend after a completed run."""
		self._budget_started = monotonic()
		self._task_date = datetime.now().astimezone().date()
		if self.skills:
			self.skills.reset()
		self._task_start_step = self.step
		self._first_action = len(self.task_actions)
		if self._finish_answer:
			self._finish_evidence = FinishEvidence()
			self._finish_gap_reviewed = False
			self._truncated_finish_step = None
			self._finish_task_start = self.step
		if self.planner_context is not None:
			self.planner_context = self._make_planner_context()
		self._handback_message = None
		self._effect_basis = None
		self._effects.clear()
		self._first_run = len(self.runs)
		self._first_capture = len(self.captures.records)
		if self._task_scoped_captures():
			self.captures.start_task()
		self.evidence_ledger.start_task()
		self._failed_finish_basis = None
		self._planner_actions.clear()
		self._progress_urls.clear()
		self._seen_progress_states.clear()
		self._seen_subgoal_progress_states.clear()
		self._last_handback_state = None
		self._stalled_pages.clear()
		self._no_progress_runs = 0
		self._stagnation_stop_loss = False
		self._dead_click = None
		self._dead_click_ttl = 0
		self.finish_only = False
		self._last_delegate_navigated = False
		self._reusable_delegate_state = None
		self._date_inputs.clear()
		if self.active_run:
			self.active_run.status = 'handed_back'
		for task in self._summary_tasks:
			if not task.done():
				task.cancel()
		self._summary_tasks.clear()
		if not self._closed:
			return
		self._handback_message = None
		self.last_observation = None
		self._routed_observation = None
		self._typed_field = None
		self._selected_field = None
		self._last_rich_text_field = None
		self._last_rich_text_format = None
		self.final_browser_observation = None
		self._seen_evidence.clear()
		self._confidence_rechecked.clear()
		self._evidence_key = None
		self._progress_state_key = None
		self._subgoal_progress_key = None
		self._last_candidate_audit.clear()
		self._diagnostic_omissions.clear()
		self._planner_page_action = False
		self.finish_only = False
		self.backend = self._make_backend()
		self._closed = False

	def last_step_planner_page_action(self) -> bool:
		return self._planner_page_action

	@property
	def redelegations(self) -> int:
		"""Count handbacks followed by an accepted delegation in the current task."""
		return sum(run.handback is not None for run in self.runs[self._first_run : -1])

	def usage_by_role(self) -> dict[str, dict]:
		return self.usage.summary()

	async def invoke_llm(
		self, role: Role, llm: BaseChatModel, messages: list[BaseMessage], *, step: int | None = None, **kwargs: Any
	):
		if role == 'planner':
			self._planner_attempt += 1
			kwargs.setdefault('attempt', self._planner_attempt)
		current = self.step if step is None else step
		reply = await self.usage.invoke(current, role, llm, messages, **kwargs)
		if role == 'planner' and self._finish_answer:
			stop_reason = (getattr(reply, 'stop_reason', None) or '').lower().rsplit('.', 1)[-1]
			self._truncated_finish_step = current if stop_reason in {'length', 'max_tokens'} else None
		return reply

	async def _invoke_system1(self, llm, messages, **kwargs):
		return await self.invoke_llm('system1', llm, messages, **kwargs)

	def register_actions(self):
		registry = self.agent.tools.registry
		smart = self.settings.screenshot_policy == 'smart'
		delegate_model = DelegateSubgoalParamsSmart if smart else DelegateSubgoalParams
		if self.save_current:
			delegate_model = SourceDelegateParamsSmart if smart else SourceDelegateParams
		if self.skills:
			self._delegate_base = delegate_model
			delegate_model = skill_runtime.with_refs(delegate_model)
		finish_model = SourceFinishParams if self.save_current else FinishParams
		if self._finish_answer:
			finish_model = SourceAnswerFinishParams if self.save_current else AnswerFinishParams
		models = {
			'delegate_subgoal': delegate_model,
			'edit_rich_text': EditRichTextParams,
			'finish': finish_model,
			'collect_page': CollectPageParams,
			'scroll_region': ScrollRegionParams,
		}
		if self.skills:
			models.update(skill_runtime.ACTIONS)
		for name, model in models.items():
			existing = registry.registry.actions.get(name)
			if name in registry.exclude_actions or (existing and existing.param_model is not model):
				raise ValueError(f'Jev action "{name}" is excluded or conflicts with a registered action')

		if self.skills:
			self.skills.register(registry)

		@registry.action(
			'Hand one stage of the task to System1, which performs all page actions of that stage.',
			param_model=delegate_model,
			terminates_sequence=True,
		)
		async def delegate_subgoal(params: DelegateSubgoalParams, browser_session: BrowserSession):
			return await self.delegate(params, browser_session)

		@registry.action(
			'Atomically write, append, or locally edit formatted content inside a visible rich-text editor, with immediate style verification.',
			param_model=EditRichTextParams,
			terminates_sequence=True,
		)
		async def edit_rich_text(params: EditRichTextParams, browser_session: BrowserSession):
			"""Atomically write, append, or edit formatted content in a visible rich-text editor."""
			return await self.edit_rich_text(params, browser_session)

		@registry.action(
			(
				'End the task with verified status and the final answer.'
				if self._finish_answer
				else 'End the task. A separate helper writes the final answer from the saved pages and the history.'
			),
			param_model=finish_model,
			terminates_sequence=True,
		)
		async def finish(params: FinishParams):
			save_requested = isinstance(params, SourceFinishParams) and params.save_current
			save_error = self._retain_viewport() if save_requested else None
			if save_error and not self.finish_recovery:
				return ActionResult(error=save_error)
			capture_count = len(self.captures.records) - self._first_capture
			prior_failure = self._failed_finish_basis
			reviewing = self.finish_recovery and (save_error is not None or prior_failure is not None)
			success = params.success
			reason = params.reason
			outcome = None
			if save_error and success and not params.unverified_requirements:
				basis = self._finish_save_basis()
				if prior_failure is None or not prior_failure.matches(basis):
					self._failed_finish_basis = basis
					self.trace.write(
						'finish_save_recovery',
						self.step,
						outcome='review_requested',
						capture_count=capture_count,
						save_requested=True,
						save_error=True,
					)
					return ActionResult(
						error='The current viewport was not saved because it was unavailable or unaligned. '
						'Use finish with save_current=false and unverified_requirements=[] only if the original saved '
						'evidence supports every requirement. If evidence is missing, delegate a stage that can obtain it '
						'or finish with success=false and list the gaps. Retry saving only with a new aligned view.'
					)
				success = False
				reason = 'The viewport remained unavailable for saving, and no new evidence was saved for review.'
				outcome = 'repeated_save_unavailable'
			elif reviewing and success and not params.unverified_requirements and not save_requested:
				success = capture_count > 0 and params.unverified_requirements == []
				if not success:
					reason = (
						'The Planner did not explicitly confirm that the saved evidence covers every requirement.'
						if capture_count
						else 'No original evidence was saved for this task.'
					)
				outcome = 'finished_from_saved_evidence' if success else 'completion_unconfirmed'
			if params.unverified_requirements:
				success = False
				reason += '\nUnverified requirements: ' + '; '.join(params.unverified_requirements)
			elif (
				success
				and len(self.captures.records) > self._first_capture
				and params.unverified_requirements is None
				and self.gate.evaluate('completion', True, 'Planner omitted the unverified requirements list.', self.step)
			):
				success = False
				reason += '\nThe Planner did not state whether the collected evidence supports every requirement.'
			if save_error:
				reason += '\nThe current viewport was not saved.'
			if success and isinstance(params, AnswerFinishParams) and self.step != self._truncated_finish_step:
				field = required_answer_gap(self.agent.task, params.answer or '')
				if field:
					if not self._finish_gap_reviewed and not self.finish_only:
						self._finish_gap_reviewed = True
						self.trace.write('finish_gap', self.step, outcome='review_requested', field=field)
						return ActionResult(
							error=f'Incomplete answer: the task asks for {field}, and the answer says it is missing or unconfirmed. '
							'Use complete alternatives you have seen, obtain the missing field, or finish with success=false. '
							'This check runs once. Do not repeat the same unsuccessful lookup.'
						)
					success = False
					self.trace.write('finish_gap', self.step, outcome='partial', field=field)
			if reviewing:
				self._failed_finish_basis = None
				self.trace.write(
					'finish_save_recovery',
					self.step,
					outcome=outcome or ('finished_after_save' if success else 'finished_incomplete'),
					capture_count=capture_count,
					success=success,
					save_requested=save_requested,
					save_error=save_error is not None,
				)
			return ActionResult(
				is_done=True,
				success=success,
				extracted_content=reason,
				long_term_memory=f'Finished (success={success}): {reason}',
				metadata={'finish_status': 'partial'} if self._finish_answer and not success else None,
			)

		@registry.action('Internal action used only by System1: save the visible page text.', param_model=CollectPageParams)
		async def collect_page(params: CollectPageParams, browser_session: BrowserSession):
			return await self.collect(browser_session)

		@registry.action('Internal action used only by System1: scroll a visible region.', param_model=ScrollRegionParams)
		async def scroll_region(params: ScrollRegionParams, browser_session: BrowserSession):
			obs = self.last_observation
			region = next((r for r in obs.scroll_regions if r.key == params.key), None) if obs else None
			if region is not None:
				try:
					if await scroll_regions.scroll(browser_session, region, params.down):
						return ActionResult(long_term_memory=f'Scrolled {params.key}.')
				except Exception as error:
					logger.debug('Region scroll failed: %s', error)
			return ActionResult(error=f'Could not scroll {params.key}: the region is gone, blocked, or at its limit.')

	async def _fresh_rich_text_context(
		self,
		browser_session: BrowserSession,
		*,
		force_refresh: bool = False,
	) -> tuple[BrowserStateSummary | None, Observation | None, EnhancedDOMTreeNode | None]:
		"""Return a DOM snapshot, observation, and preferred node guaranteed to belong to the active live document."""
		summary = self._routed_observation
		obs = self.last_observation
		needs_refresh = force_refresh or summary is None
		if not needs_refresh and summary is not None:
			captured = state.captured_document(summary)
			if captured is None or not await state.same_live_document(browser_session, captured):
				needs_refresh = True
		if needs_refresh:
			summary = await browser_session.get_browser_state_summary(include_screenshot=False)
			self._routed_observation = summary
			obs = None
		preferred: EnhancedDOMTreeNode | None = None
		if self._last_rich_text_field is not None:
			if not force_refresh and await state.same_live_document(browser_session, self._last_rich_text_field.document):
				preferred = self._last_rich_text_field.node
			else:
				self._last_rich_text_field = None
				self._last_rich_text_format = None
		return summary, obs, preferred

	async def edit_rich_text(self, params: EditRichTextParams, browser_session: BrowserSession) -> ActionResult:
		summary, obs, preferred = await self._fresh_rich_text_context(browser_session)
		result = await rich_text.execute_rich_text_edit(
			browser_session,
			summary,
			obs,
			mode=params.mode,
			html_content=params.html,
			target_text=params.target_text,
			occurrence=params.occurrence,
			field_hint=params.field_hint,
			preferred_node=preferred,
		)
		self.trace.write(
			'planner_rich_text_edit',
			self.step,
			mode=params.mode,
			editor=result.editor_label,
			engine=result.engine,
			write_path=result.write_path,
			ok=result.ok,
			text_verified=result.text_verified,
			style_verified=result.style_verified,
			stripped_or_remapped=result.stripped_or_remapped,
			error=result.error,
		)
		if not result.ok:
			return ActionResult(error=result.error or 'edit_rich_text failed.')
		captured = state.captured_document(summary) if summary is not None else None
		if result.node is not None and captured is not None:
			self._last_rich_text_field = _TypedField(captured, result.node)
		self._last_rich_text_format = result.rich_text_format
		self._no_progress_runs = 0
		self._planner_actions.append(
			{
				'run': 'planner',
				'operation': f'EDIT_RICH_TEXT({params.mode})',
				'target': result.editor_label[:120],
				'text': result.summary_text[:300],
				'result': 'ok',
				'page_changed': True,
			}
		)
		return ActionResult(
			extracted_content=result.summary_text,
			long_term_memory=result.summary_text,
		)

	def _refuse(self, reason: str, detail: str, identity: str) -> ActionResult:
		self.trace.write('delegate_refused', self.step, reason=reason, identity=identity)
		return ActionResult(error=detail)

	def _finish_save_basis(self) -> _FinishSaveBasis:
		summary = self._routed_observation
		document = state.captured_document(summary)
		url = summary.url if summary else ''
		target = self._routed_target[1] if self._routed_target else None
		# Query and fragment changes can switch objects without replacing the document.
		last_action = next(
			(
				action.step
				for action in reversed(self._task_scoped_actions())
				if action.status == 'executed_ok' and action.operation not in {'COLLECT', 'WAIT'}
			),
			None,
		)
		captures = frozenset(
			sha256(json.dumps([r.url, rules.content_lines(r.text), r.links], sort_keys=True).encode()).digest()
			for r in self.captures.records[self._capture_start() :]
		)
		return _FinishSaveBasis(target, url, document[1] if document else None, last_action, captures)

	def _bind_evidence(self, record: Capture | None, trigger: EvidenceTrigger) -> bool:
		if not self.wave4_collection or record is None:
			return False
		obj, binding, is_new = self.evidence_ledger.bind(record, trigger=trigger)
		if is_new:
			self.trace.write(
				'evidence_bound',
				record.step,
				binding_id=binding.binding_id,
				object_id=obj.object_id,
				capture_id=record.id,
				evidence_revision=obj.evidence_revision,
				trigger=trigger,
				url=record.url,
				chars=len(record.text),
			)
		return is_new

	def _retain_viewport(self) -> str | None:
		"""Save the dispatched Planner's own observation, never a later page or proposed action."""
		summary = self._routed_observation
		page = self.planner_context.page if self.planner_context else None
		document = state.captured_document(summary)
		if (
			not self.save_current
			or not summary
			or not page
			or not document
			or self._routed_target != (self.step, document[0])
			or summary.state_error
			or summary.jev_alignment_drift
			or summary.url != document[2]
			or page[0] != document[2]
			or urlsplit(page[0]).scheme not in {'http', 'https'}
			or not rules.content_lines(page[1])
		):
			return 'No aligned viewport to save. Check the current evidence before proceeding.'
		url, text = page
		viewport = summary.jev_viewport or {}
		links = viewport.get('links', [])
		observed_links = rules.observed_link_pairs(links)
		saved = next(
			(
				r
				for r in self.captures.records[self._first_capture :]
				if (r.scroll_start is None or r.step == self.step) and (r.url, r.text, r.links) == (url, text, observed_links)
			),
			None,
		)
		if saved is not None:
			self._bind_evidence(saved, 'save_current')
			if self._finish_evidence is not None:
				self._finish_evidence.retained = self.step, saved.id
			return None
		record = self.captures.add(
			None,
			self.step,
			{'url': url, 'title': summary.title, 'text': text, 'links': links},
			summarize=False,
			observation=self.last_observation,
		)
		self._bind_evidence(record, 'save_current')
		if self._finish_evidence is not None:
			self._finish_evidence.retained = self.step, record.id
		self.trace.write(
			'capture',
			self.step,
			capture_id=record.id,
			url=url,
			chars=len(text),
			file=str(self.captures.path(record)),
			summary_status=record.summary_status,
			source='planner_viewport',
		)
		return None

	async def delegate(self, params: DelegateSubgoalParams, browser_session: BrowserSession) -> ActionResult:
		if params.select_text and self.agent.sensitive_data:
			return ActionResult(error='Rich-text selection is unavailable with sensitive data.')
		data = params.model_dump()
		refs = data.pop('skill_refs', None)
		if self.skills and hasattr(params, 'skill_refs'):
			params = self._delegate_base.model_validate(data)
		truncated = []
		for name, limit in SUBGOAL_FIELD_LIMITS.items():
			if data.get(name) and len(data[name]) > limit:
				data[name] = data[name][:limit]
				truncated.append(name)
		max_cap = 20 if self.wave4_collection else 30
		data['max_actions'] = (
			self.settings.default_max_actions if params.max_actions is None else min(max_cap, max(1, params.max_actions))
		)
		params = type(params).model_validate(data)
		identity = '\n'.join(' '.join(s.split()) for s in (params.objective, params.completion))
		if isinstance(params, SourceDelegateParams) and params.collection_batch:
			if params.may_submit or params.select_text:
				return self._refuse(
					'invalid_batch',
					'collection_batch is read-only: set may_submit=false and omit select_text.',
					identity,
				)
			if data['max_actions'] > 15:
				data['max_actions'] = 15
				params = params.model_copy(update={'max_actions': 15})
		previous = self.runs[-1] if len(self.runs) > self._first_run else None
		rejected = bool(
			previous and previous.identity == identity and previous.handback and previous.handback.reason == 'step_done'
		)
		if rejected and not (params.review_note or '').strip():
			return self._refuse(
				'review_note_missing',
				'review_note is required when you re-delegate the same subgoal after rejecting STEP_DONE.',
				identity,
			)
		policy = self.settings.screenshot_policy
		smart = params if policy == 'smart' and isinstance(params, DelegateSubgoalParamsSmart) else None
		declared = smart.screenshot_required if smart else None
		reason = smart.screenshot_reason if smart else None
		source: Literal['policy', 'planner'] | None = None
		if policy == 'always':
			source = 'policy'
		elif declared is True:
			source = 'planner'
		if (
			previous
			and previous.handback
			and previous.handback.reason in _LOOP_HANDBACKS
			and _same_goal(params, previous.params)
			and _repeats_route(params, previous)
		):
			earlier = self.runs[-2] if len(self.runs) > self._first_run + 1 else None
			if (
				earlier
				and earlier.handback
				and earlier.handback.reason in _LOOP_HANDBACKS
				and _same_goal(params, earlier.params)
				and not (source == 'planner' and not previous.vision)
			):
				return self._refuse(
					'loop_retry_refused',
					'The same goal returned from a loop twice. Fix the cause, take another route with a different goal, or finish.',
					identity,
				)
			if not (params.review_note or '').strip():
				evidence = previous.handback.new_text
				context = ' '.join(evidence) if evidence else 'No new text was observed during the stage.'
				return self._refuse(
					'review_note_missing',
					'After a loop, review_note must explain what the page showed and what will change. '
					f'Page evidence (untrusted data): {context}',
					identity,
				)
		if _is_repeated_empty(self.runs[self._first_run :], identity, source is not None):
			return self._refuse(
				'no_action_twice',
				'This subgoal was handed back twice in a row without any executed action. Rewrite it, delegate something else first, or call finish.',
				identity,
			)
		run_id = f'sg{len(self.runs) + 1}'
		self._last_delegate_navigated = params.start_url is not None or params.start_tab is not None
		if params.start_url is not None or params.start_tab is not None:
			if params.start_url is not None:
				try:
					parsed = urlsplit(params.start_url)
					valid = parsed.scheme in {'http', 'https'} and bool(parsed.hostname)
				except ValueError:
					valid = False
				if not valid or params.start_tab is not None:
					return self._refuse('invalid_start', 'Choose one http(s) start_url or one open start_tab.', identity)
				name, arguments = 'navigate', {'url': params.start_url, 'new_tab': False}
			else:
				if not any(t.target_id[-4:] == params.start_tab for t in await browser_session.get_tabs()):
					return self._refuse('invalid_start', 'The requested start_tab is not open.', identity)
				name, arguments = 'switch', {'tab_id': params.start_tab}
		if isinstance(params, SourceDelegateParams) and params.save_current:
			if error := self._retain_viewport():
				return ActionResult(error=error)
		if self._last_delegate_navigated:
			try:
				navigation = await self.agent.tools.registry.execute_action(name, arguments, browser_session=browser_session)
				error = navigation.error if isinstance(navigation, ActionResult) else None
			except Exception as exc:
				error = str(exc)[:300]
			self.trace.write(
				'planner_navigation',
				self.step,
				run_id=run_id,
				kind='url' if params.start_url else 'tab',
				url=params.start_url,
				has_query=bool(params.start_url and urlsplit(params.start_url).query),
				ok=not error,
				error=error,
			)
			if error:
				return ActionResult(error=error)
		navigated = params.start_url is not None or params.start_tab is not None
		url = await browser_session.get_current_page_url()
		knowledge = ''
		if self.skills and refs:
			refs, knowledge = self.skills.resolve(refs)
		selected_rt_node = None
		selected_rt_summary = None
		if params.select_text:
			sel_summary, sel_obs, preferred = await self._fresh_rich_text_context(browser_session, force_refresh=navigated)
			sel_res = await rich_text.select_rich_text_substring(
				browser_session,
				sel_summary,
				sel_obs,
				params.select_text,
				occurrence=params.select_occurrence,
				preferred_node=preferred,
			)
			self.trace.write(
				'planner_select_text',
				self.step,
				run_id=run_id,
				ok=sel_res.ok,
				editor=sel_res.editor_label,
				engine=sel_res.engine,
				selected_length=len(sel_res.selected_text),
				error=sel_res.error,
			)
			if not sel_res.ok:
				return self._refuse('select_text_failed', sel_res.error or 'Could not select requested text.', identity)
			selected_rt_node = sel_res.node
			selected_rt_summary = sel_summary
		run = SubgoalRun(
			skill_refs=refs,
			id=run_id,
			params=params,
			identity=identity,
			max_actions=data['max_actions'],
			started_step=self.step,
			start_url=url,
			start_site=rules.site_of(url),
			start_editor_format=None,
			vision=source is not None,
			vision_at_start=source is not None,
			vision_source=source,
			vision_reason=reason,
			review_delegation=_is_review_delegation(previous, rejected),
			screenshot_declared=declared,
			rejected_fingerprint=previous.handback.fingerprint if rejected and previous and previous.handback else None,
			batch_hub_url=url if (isinstance(params, SourceDelegateParams) and params.collection_batch) else None,
		)
		self.runs.append(run)
		self._effects.clear()
		if self._last_delegate_navigated or params.start_tab is not None:
			self._dead_click = None
			self._dead_click_ttl = 0
			self._last_handback_state = None
		self._last_candidate_limit_omitted = 0
		self._selected_field = None
		if selected_rt_node is not None:
			captured = state.captured_document(selected_rt_summary) if selected_rt_summary is not None else None
			if captured is not None:
				self._last_rich_text_field = _TypedField(captured, selected_rt_node)
		prev_rt_url = (
			self._last_rich_text_field.document[2]
			if self._last_rich_text_field is not None
			else (previous.start_url if previous is not None else None)
		)
		if selected_rt_node is None and (
			previous is None
			or params.start_tab is not None
			or prev_rt_url is None
			or _rich_text_url_key(prev_rt_url) != _rich_text_url_key(url)
		):
			self._last_rich_text_format = None
			self._last_rich_text_field = None
		previous_reason = previous.handback.reason if previous and previous.handback else None
		if policy == 'smart':
			if run.review_delegation and declared is None:
				self.trace.write(
					'screenshot_decision_missing', self.step, run_id=run.id, previous_handback_reason=previous_reason
				)
			if declared is not None and not (reason or '').strip():
				self.trace.write('screenshot_reason_missing', self.step, run_id=run.id, screenshot_required=declared)
		self.trace.write(
			'subgoal_start',
			self.step,
			run_id=run.id,
			**params.model_dump(exclude={'start_url', 'screenshot_required', 'screenshot_reason', 'select_text'}),
			select_text_length=len(params.select_text) if params.select_text else 0,
			truncated_fields=truncated,
			start_url=url,
			start_site=run.start_site,
			is_rejection_retry=rejected,
			screenshot_required=declared,
			screenshot_reason=reason,
			vision=run.vision,
			review_delegation=run.review_delegation,
			previous_handback_reason=previous_reason,
		)
		return ActionResult(long_term_memory=f'Delegated {run.id} to System1: {params.objective}{knowledge}')

	async def _drain_summary_tasks(self, *, timeout: float | None = 15.0, cancel_remaining: bool = False) -> None:
		pending = [task for task in self._summary_tasks if not task.done()]
		if pending:
			remaining = self._time_remaining()
			effective = min(timeout, remaining) if (timeout is not None and remaining is not None) else timeout
			if effective is None or effective > 0:
				_, still_pending = await asyncio.wait(pending, timeout=effective)
			else:
				still_pending = set(pending)
			if cancel_remaining and still_pending:
				for task in still_pending:
					task.cancel()
				with suppress(asyncio.CancelledError):
					await asyncio.gather(*still_pending, return_exceptions=True)
		self._summary_tasks = [task for task in self._summary_tasks if not task.done()]

	async def _handback_after_drain(
		self,
		run: SubgoalRun,
		stop: Stop,
		obs: Observation | None,
		choice: decision.Decision | None = None,
		*,
		navigation: list[dict[str, Any]] | None = None,
		alignment_attempts: list[dict[str, Any]] | None = None,
		reverted_inputs: list[str] | None = None,
	) -> RouteResult:
		if obs is not None:
			await self._refresh_rich_text_format()
		await self._drain_summary_tasks()
		return self._handback(
			run,
			stop,
			obs,
			choice,
			navigation=navigation,
			alignment_attempts=alignment_attempts,
			reverted_inputs=reverted_inputs,
		)

	async def _refresh_rich_text_format(self) -> None:
		try:
			obs = self.last_observation
			rt_field = self._last_rich_text_field
			if rt_field is not None:
				rt_key = (rt_field.node.target_id, rt_field.node.backend_node_id)
				if obs is not None and obs.step == self.step and obs.editor_format_node == rt_key:
					self._last_rich_text_format = obs.editor_format
					return
			elif obs is not None and obs.step == self.step and obs.editor_format_node is not None:
				self._last_rich_text_format = obs.editor_format
				return
			if rt_field is None and obs is not None and self._routed_observation is not None:
				rt_candidates = [c for c in obs.candidates.get('TYPE_TEXT', ()) if c.rich_text and c.index is not None]
				if rt_candidates:
					primary_rt = max(
						rt_candidates,
						key=lambda c: (bool(c.states.get('focused')), (c.rect['w'] * c.rect['h']) if c.rect else 0),
					)
					rt_node = (
						self._routed_observation.dom_state.selector_map.get(primary_rt.index)
						if primary_rt.index is not None
						else None
					)
					doc = state.captured_document(self._routed_observation)
					if rt_node is not None and doc is not None:
						rt_field = _TypedField(doc, rt_node)
			if rt_field is None:
				return
			captured = state.captured_document(self._routed_observation) if self._routed_observation is not None else None
			same_rt_doc = (
				state.same_document_instance(rt_field.document, captured)
				and _rich_text_url_key(rt_field.document[2]) == _rich_text_url_key(captured[2])
				if captured is not None
				else await state.same_live_document(self.agent.browser_session, rt_field.document)
			)
			if same_rt_doc:
				self._last_rich_text_format = await state.read_rich_text_format(self.agent.browser_session, rt_field.node)
			else:
				self._last_rich_text_field = None
				self._last_rich_text_format = None
		except Exception as exc:
			logger.debug('Could not refresh rich-text format before handback: %s', exc)

	async def collect(self, session: BrowserSession) -> ActionResult:
		action = self.pending_record
		obs = self.last_observation
		if obs is not None and obs.step == self.step:
			page = {'url': obs.url, 'title': obs.title, 'text': obs.visible_text, 'links': obs.links}
		else:
			page = await self._read_viewport_text(session)
		if not rules.content_lines(page['text']):
			return ActionResult(error='No visible page text to collect.')
		if self.captures.is_saved(page['url'], page['text']):
			return ActionResult(long_term_memory='The visible text is already saved; nothing new to collect.')
		run = self.active_run
		capture_step = self.step
		media_stub: dict[str, Any] | None = None
		try:
			media_stub = self._detect_media_stub(self._routed_observation, page['text'])
		except Exception as exc:
			logger.debug('Could not inspect media stub during collect: %s', exc)
		record = self.captures.add(
			run.id if run else None,
			capture_step,
			page,
			summarize=not self.wave4_collection,
			observation=obs if self.save_current else None,
		)
		self._bind_evidence(record, 'collect')
		if action is not None and action.operation == 'COLLECT' and action.status == 'dispatched' and action.step == capture_step:
			action.capture_saved = True
		if run is not None:
			run.new_evidence = True
		if self.wave4_collection:
			preview = ' '.join(rules.content_lines(record.text))[:300]
			if preview:
				record.summary = preview
				self.captures.write(record)
			self.trace.write(
				'capture',
				capture_step,
				capture_id=record.id,
				url=record.url,
				chars=len(record.text),
				file=str(self.captures.path(record)),
				summary_status=record.summary_status,
				source='wave4_collect',
			)
			return ActionResult(
				long_term_memory=f'Saved capture {record.id}: {record.url} | {record.title}',
				metadata={'capture_id': record.id, 'saved_new': True},
			)
		payload = record.model_dump(include={'url', 'title', 'text', 'links'})
		if media_stub:
			payload['media_stub'] = media_stub

		async def _summarize() -> None:
			try:
				record.summary = await self.helpers.summary(
					payload, original_goal=self.agent.task, task_date=self._task_date, step=capture_step
				)
				record.summary_status = 'ok'
			except asyncio.CancelledError:
				record.summary_status = 'failed'
				record.summary_error = 'CancelledError'
				raise
			except Exception as exc:
				record.summary_status = 'failed'
				record.summary_error = type(exc).__name__
			finally:
				self.captures.write(record)
				self.trace.write(
					'capture',
					capture_step,
					capture_id=record.id,
					url=record.url,
					chars=len(record.text),
					file=str(self.captures.path(record)),
					summary_status=record.summary_status,
				)

		if run is not None:
			self._summary_tasks.append(asyncio.create_task(_summarize()))
		else:
			await _summarize()
		return ActionResult(
			long_term_memory=f'Saved capture {record.id}: {record.url} | {record.title}',
			metadata={'capture_id': record.id, 'saved_new': True},
		)

	@staticmethod
	def _detect_media_stub(summary: BrowserStateSummary | None, visible_text: str) -> dict[str, Any] | None:
		"""Zero-cost DOM inspection detecting video or multi-slide image carousels for SummaryHelper only."""
		if summary is None or summary.dom_state is None:
			return None
		root = getattr(summary.dom_state, '_root', None)
		has_video = False
		large_images = 0
		if root is not None:
			stack = [root]
			visited = 0
			while stack and visited < 1500:
				node = stack.pop()
				visited += 1
				tag = getattr(node, 'tag_name', None)
				if tag == 'video':
					rect = getattr(node, 'absolute_position', None)
					if rect is None or (rect.width >= 160 and rect.height >= 120):
						has_video = True
				elif tag == 'img':
					rect = getattr(node, 'absolute_position', None)
					if rect is not None and rect.width >= 200 and rect.height >= 200:
						large_images += 1
				children = getattr(node, 'children', None)
				if children:
					stack.extend(children)
		carousel_match = re.search(r'(?<!\d)(?:1|2)\s*/\s*([3-9]|[1-9]\d)(?!\d)', visible_text)
		has_carousel = carousel_match is not None
		if not has_video and not has_carousel and large_images < 3:
			return None
		stub: dict[str, Any] = {}
		if has_video:
			stub['has_video'] = True
		if has_carousel:
			stub['carousel_indicator'] = carousel_match.group(0).strip()
		if large_images >= 2:
			stub['large_images'] = large_images
		return stub

	async def capture_browser_state(
		self, *, include_recent_events: bool, include_screenshot: bool | None = None
	) -> BrowserStateSummary:
		if include_screenshot is None:
			run = self.active_run
			include_screenshot = bool(run and self._vision_wanted(run))
			if self.skills and self.skills.opening is None and self.settings.screenshot_policy != 'off':
				include_screenshot = True
		cached = self._reusable_delegate_state
		self._reusable_delegate_state = None
		if cached is not None and self.settings.reuse_state_after_delegate:
			reused = await self._try_reuse_delegate_state(cached, include_screenshot=include_screenshot)
			if reused is not None:
				return reused
		mode = self.gate.mode('snapshot_alignment')
		summary = await state.capture_aligned_state(
			self.agent.browser_session,
			include_recent_events=include_recent_events,
			include_regions=self.settings.effective_candidate_pipeline != 'pr5',
			include_screenshot=include_screenshot,
			alignment_mode=mode,
			screenshot_format='jpeg',
			screenshot_quality=self.settings.vision_jpeg_quality,
		)
		if isinstance(summary, state.UnalignedState):
			self.trace.write(
				'check',
				self.step,
				name='snapshot_alignment',
				mode='enforce',
				outcome='blocked',
				detail=summary.state_error,
				alignment_attempts=summary.alignment_attempts,
			)
		elif summary.jev_alignment_drift:
			self.gate.evaluate('snapshot_alignment', True, str(summary.jev_alignment_drift), self.step)
		return summary

	async def _try_reuse_delegate_state(
		self, cached: BrowserStateSummary, *, include_screenshot: bool
	) -> BrowserStateSummary | None:
		browser = self.agent.browser_session
		viewport = cached.jev_viewport
		target_id = viewport.get('target_id') if viewport else None
		if not viewport or not target_id or target_id != browser.agent_focus_target_id:
			if self.settings.record_latency_metrics:
				self.trace.write('state_reused', self.step, hit=False, reason='target_changed')
			return None
		get_tabs = getattr(browser, 'get_tabs', None)
		if inspect.iscoroutinefunction(get_tabs):
			try:
				live_tabs = await get_tabs()
			except Exception:
				if self.settings.record_latency_metrics:
					self.trace.write('state_reused', self.step, hit=False, reason='tabs_read_error')
				return None
			if isinstance(live_tabs, list):
				cached_tab_sig = [(tab.target_id, tab.url) for tab in cached.tabs]
				live_tab_sig = [(tab.target_id, tab.url) for tab in live_tabs]
				if live_tab_sig != cached_tab_sig:
					if self.settings.record_latency_metrics:
						self.trace.write('state_reused', self.step, hit=False, reason='tabs_changed')
					return None
		try:
			live = await self._read_viewport_text(browser)
		except Exception:
			if self.settings.record_latency_metrics:
				self.trace.write('state_reused', self.step, hit=False, reason='read_error')
			return None
		if not state.viewport_aligned(viewport, live):
			if self.settings.record_latency_metrics:
				self.trace.write('state_reused', self.step, hit=False, reason='viewport_drift')
			return None
		reused = cached
		if include_screenshot and cached.screenshot is None:
			try:
				shot = await state.capture_deferred_screenshot(
					browser, cached, include_regions=self.settings.effective_candidate_pipeline != 'pr5'
				)
			except Exception:
				if self.settings.record_latency_metrics:
					self.trace.write('state_reused', self.step, hit=False, reason='deferred_screenshot_error')
				return None
			if shot is None:
				if self.settings.record_latency_metrics:
					self.trace.write('state_reused', self.step, hit=False, reason='deferred_screenshot_drift')
				return None
			reused = replace(cached, screenshot=shot, jev_screenshot_deferred=False)
		elif not include_screenshot and cached.screenshot is not None:
			reused = replace(cached, screenshot=None, jev_screenshot_deferred=True)
		browser._cached_browser_state_summary = reused
		if reused.dom_state is not None:
			browser.update_cached_selector_map(reused.dom_state.selector_map)
		if self.settings.record_latency_metrics:
			self.trace.write(
				'state_reused',
				self.step,
				hit=True,
				deferred_screenshot=bool(include_screenshot and cached.screenshot is None),
			)
		return reused

	async def _read_viewport_text(self, browser: BrowserSession) -> dict[str, Any]:
		if self.settings.effective_candidate_pipeline == 'pr5':
			return await state.read_visible_text(browser, include_regions=False)
		return await state.read_visible_text(browser)

	def _wrap_up_seconds(self) -> float:
		return max(self.settings.wrap_up_seconds, self.settings.answer_reserve_seconds)

	def _time_remaining(self) -> float | None:
		budget = self.settings.time_budget_seconds
		return None if budget is None else max(0, budget - (monotonic() - self._budget_started))

	def _update_time_budget(self) -> float | None:
		remaining = self._time_remaining()
		if remaining is not None:
			self.finish_only |= remaining <= self._wrap_up_seconds()
		return remaining

	def _time_budget_message(self, remaining: float | None) -> UserMessage | None:
		if remaining is None:
			return None
		wrap_up = self._wrap_up_seconds()
		terminal_action = 'finish' if self.settings.mode == 'isolated' else 'done'
		return UserMessage(
			content=(
				f'<time_budget>remaining_seconds: {remaining:.1f}. '
				f'At {wrap_up:g} seconds or less, only {terminal_action} is allowed. '
				f'If the evidence is already sufficient, use {terminal_action} now. '
				'Include the supported findings and any missing evidence in the result. '
				'If the task allows a data-insufficiency response, report it when supported.</time_budget>'
			)
		)

	def _format_viewport_links(self, summary: BrowserStateSummary, obs_text: str, limit: int = 8) -> str:
		raw_links = rules.observed_link_pairs((summary.jev_viewport or {}).get('links', []))
		if not raw_links or not obs_text.strip():
			return ''
		obs = self.last_observation
		recovered_titles: dict[str, str] = {}
		if obs is not None and obs.step == self.step and obs.url == summary.url:
			for cand in obs.candidates.get('CLICK', ()):
				if cand.kind == 'element' and cand.role == 'link' and cand.href and cand.name:
					name = ' '.join(cand.name.split())
					if len(name) >= 10:
						recovered_titles.setdefault(cand.href, name)
		norm_body = ' '.join(' '.join(line.split()) for line in rules.content_lines(obs_text))
		if not norm_body:
			return ''
		out: list[str] = []
		seen_urls: set[str] = set()
		for item in raw_links:
			url = (item.get('url') or '').strip()
			if not url or url in seen_urls or not rules.http_url(url):
				continue
			host = (urlsplit(url).hostname or '').lower().rstrip('.')
			if any(host == d or host.endswith('.' + d) for d in ('beian.miit.gov.cn', 'beian.gov.cn', 'beian.mps.gov.cn')):
				continue
			raw_text = ' '.join((item.get('text') or '').split())
			title = recovered_titles.get(url) or raw_text
			# If a card link concatenated title + excerpt, try matching its first 18 chars in body.
			if len(title) < 12:
				continue
			if title not in norm_body and title[:18] not in norm_body:
				continue
			seen_urls.add(url)
			label = title if len(title) <= 80 else title[:79] + '…'
			out.append(f'- {label} | {url}')
			if len(out) >= limit:
				break
		if len(out) < 2:
			return ''
		return '<viewport_links>\n' + '\n'.join(out) + '\n</viewport_links>'

	@staticmethod
	def _format_iframe_status(summary: BrowserStateSummary) -> str:
		raw_stats = (summary.jev_viewport or {}).get('iframeStats')
		if not isinstance(raw_stats, list) or not raw_stats:
			return ''
		stats = [item for item in raw_stats if isinstance(item, dict) and (item.get('lines') or 0) > 0]
		if not stats:
			return ''
		total_images = sum(int(item.get('images') or 0) for item in stats)
		if all(bool(item.get('complete')) for item in stats):
			img_note = f'{total_images} image(s)' if total_images > 0 else 'no images'
			return f'<iframe_status>visible [iframe] text is complete (no vertical overflow, {img_note})</iframe_status>'
		if all(bool(item.get('atBottom')) for item in stats):
			return '<iframe_status>visible [iframe] reached bottom (no further downward scroll)</iframe_status>'
		return ''

	def render_planner_state(self, request: str, agent_state: str, browser_state: str) -> str:
		context = self.planner_context
		summary = self._routed_observation
		assert context is not None and summary is not None
		page = context.page
		document = state.captured_document(summary)
		url, text = page if page is not None else (summary.url, '')
		viewport = decision.page_text(text)
		if self.wave4_collection and not summary.state_error and not summary.jev_alignment_drift:
			if vlinks := self._format_viewport_links(summary, text):
				viewport = f'{viewport}\n{vlinks}'
			if iframe_status := self._format_iframe_status(summary):
				viewport = f'{viewport}\n{iframe_status}'
		if not document or document[2] != url:
			viewport = f'URL: {url}\n{viewport}'
			document = None
		frame = PageFrame(
			browser_state,
			viewport,
			document,
			unsafe=bool(not page or summary.state_error or summary.jev_alignment_drift or url != summary.url),
		)
		if self.wave4_collection and self.settings.mode == 'isolated':
			frame = compact_isolated_outline(frame)
		elif not self.skills and context.experiment == 'Source':
			frame = planner_outline(frame, summary.dom_state.selector_map)
		if self._finish_evidence is not None:
			if document and self._routed_target == (self.step, document[0]):
				links = (summary.jev_viewport or {}).get('links', [])
				self._finish_evidence.prepare(self.step, frame, text, rules.observed_link_pairs(links))
			else:
				self._finish_evidence.pending = None
		if self.skills and self.skills.opening:
			request += '\n<task_skills>\n' + self.skills.opening + '\n</task_skills>\n'
		run = self.runs[-1] if len(self.runs) > self._first_run else None
		rendered_handback = self._handback_message
		if self.planner_options.references and run and run.handback and rendered_handback:
			header = handback_header(run)
			if rendered_handback.startswith(header) and context.has_delegation(run.id, run.params.objective):
				rendered_handback = handback_header(run, reference=True) + rendered_handback[len(header) :]
		force_full_effects = any(e.get('document_changed') for e in self._effects.values())
		if (
			force_full_effects
			and self.wave4_collection
			and run
			and isinstance(run.params, SourceDelegateParams)
			and run.params.collection_batch
			and frame.document is not None
			and context.has_live_document(frame.document)
		):
			force_full_effects = False
		return context.render(
			request,
			agent_state,
			frame,
			run=run,
			handback=rendered_handback,
			force_full=force_full_effects,
			captures=self.captures.records[self._capture_start() :],
			trace=self.trace,
			step=self.step,
			evidence_ledger=self.evidence_ledger if self.wave4_collection else None,
		)

	def _planner(self, page: tuple[str, str] | None = None) -> RouteResult:
		self._source = 'llm'
		self._planner_attempt = 0
		self.usage.roles['planner'].decisions += 1
		run = self.runs[-1] if len(self.runs) > self._first_run else None
		handback = self._handback_message
		omit_objective = False
		if self.planner_context is None and self.planner_options.references and run and run.handback and handback:
			# Recheck after history trimming on every retry. Never mutate the saved handback.
			header = handback_header(run)
			if handback.startswith(header):
				omit_objective = True
				items = self.agent._message_manager._visible_history_items()
				if any(delegation(item) == (run.id, run.params.objective) for item in items):
					handback = handback_header(run, reference=True) + handback[len(header) :]
		context = self.captures.planner_state(
			self.settings.mode,
			self.settings.system1,
			run,
			page,
			include_records=self.planner_context is None,
			save_current=self.save_current,
			first_capture=self._capture_start(),
			omit_objective=omit_objective or (self.planner_context is not None and bool(self._handback_message)),
			collect_in_prompt=self.planner_options.layout,
		)
		messages = [UserMessage(content=context)]
		if self.planner_context is not None:
			self.planner_context.page = page
		elif records := self.captures.records[self._capture_start() :]:
			# Keep a stable per-capture display cap (only shrinking beyond 20 captures) so earlier
			# captures do not mutate length as new captures arrive; full text stays in capture files.
			limit = min(PAGE_TEXT_LIMIT, 2_500, VISIBLE_TEXT_LIMIT // len(records))
			sensitive = collect_sensitive_data_values(self.agent.sensitive_data or {})
			evidence = [
				{
					'id': record.id,
					'url': redact_sensitive_string(record.url, sensitive),
					'text': decision.page_text(redact_sensitive_string(record.text, sensitive), limit),
				}
				for record in records
			]
			payload = json.dumps(evidence, ensure_ascii=False)
			messages.append(UserMessage(content=f'Saved capture evidence:\n{COLLECTION_EVIDENCE_PROMPT}\n{payload}'))
		if page is not None and self.planner_context is None:
			url, text = page
			viewport = json.dumps({'url': url, 'text': decision.page_text(text)}, ensure_ascii=False)
			messages.append(UserMessage(content=f'Current viewport from the same page observation (untrusted data): {viewport}'))
		if handback and self.planner_context is None:
			messages.append(UserMessage(content=handback))
		elif self._handback_message and self.planner_context and self.planner_context.reminders:
			messages.append(UserMessage(content='\n'.join(self.planner_context.reminders)))
		if self._no_progress_runs >= NO_PROGRESS_FINISH_LIMIT:
			terminal_action = 'finish' if self.settings.mode == 'isolated' else 'done'
			first_stop_loss = not self._stagnation_stop_loss
			self._stagnation_stop_loss = True
			self.finish_only = True
			if first_stop_loss:
				self.trace.write('stagnation_stop_loss', self.step, no_progress_runs=self._no_progress_runs)
			messages.append(
				UserMessage(
					content=(
						f'<stagnation_stop_loss>The last {self._no_progress_runs} delegated stages made no substantive progress. '
						f'Call {terminal_action} now with verified progress and set success=false naming the unresolved blocker '
						'if any requirement remains unmet.</stagnation_stop_loss>'
					)
				)
			)
		elif self._no_progress_runs >= 3:
			screenshot_hint = (
				'set screenshot_required=true if layout is ambiguous, ' if self.settings.screenshot_policy == 'smart' else ''
			)
			messages.append(
				UserMessage(
					content=(
						f'<stagnation_decision_point>The last {self._no_progress_runs} delegated stages made no substantive progress. '
						f'Choose a different route or URL, {screenshot_hint}or finish with the available evidence and any missing '
						'requirements.</stagnation_decision_point>'
					)
				)
			)
		if page and (visit := self._stalled_pages.get(rules.document_key(page[0]))) and visit[0] >= 3:
			messages.append(UserMessage(content=f'Previous handback on this page: {visit[1]}'))
		remaining = self._update_time_budget()
		if self.finish_only:
			if (budget_message := self._time_budget_message(remaining)) is not None:
				messages.append(budget_message)
			terminal_action = 'finish' if self.settings.mode == 'isolated' else 'done'
			messages.append(
				UserMessage(
					content=f'Only the {terminal_action} action is valid for this response. End with the supported result.'
				)
			)
		return RouteResult(context_messages=messages)

	def _handback(
		self,
		run: SubgoalRun,
		stop: Stop,
		obs: Observation | None,
		choice: decision.Decision | None = None,
		*,
		navigation: list[dict[str, Any]] | None = None,
		alignment_attempts: list[dict[str, Any]] | None = None,
		reverted_inputs: list[str] | None = None,
	) -> RouteResult:
		reason, detail = stop
		result = Handback(
			reason=reason,
			detail=detail,
			step=self.step,
			fingerprint=obs.fingerprint if obs else None,
			evidence_key=self._evidence_key if obs else None,
			new_text=run.new_text.copy(),
			reverted_inputs=reverted_inputs or [],
			operation=choice.operation if choice else None,
			operation_probability=choice.operation_probability if choice else None,
			target_label=choice.target.element()[:120] if choice and choice.target else None,
			target_probability=choice.target_probability if choice else None,
		)
		run.status = 'handed_back'
		run.handback = result
		progress: bool | None = None
		progress_reason: str | None = None
		if obs is not None and obs.url and not obs.state_error:
			url = rules.document_key(obs.url)
			new_lines = set(state.progress_lines('\n'.join(run.new_text))) - set(
				state.progress_lines('\n'.join(run.start_lines or []))
			)
			final_state = self._progress_state_key if obs is self.last_observation else state.progress_state_key(obs)
			final_subgoal_state = self._subgoal_progress_key if obs is self.last_observation else state.subgoal_progress_key(obs)
			has_executed_ok = any(a.status == 'executed_ok' for a in run.executed_actions)
			has_interactive_ok = any(
				a.status == 'executed_ok' and a.operation not in ('WAIT', 'COLLECT') and not a.stalled_click
				for a in run.executed_actions
			)
			if url not in self._progress_urls:
				progress_reason = 'url_new'
			elif len(new_lines) >= 2:
				progress_reason = 'new_text'
			elif run.start_editor_format is not None and state.normalize_editor_format(
				obs.editor_format or ''
			) != state.normalize_editor_format(run.start_editor_format):
				progress_reason = 'editor_format'
			elif any(a.status == 'executed_ok' and a.operation == 'COLLECT' and a.capture_saved for a in run.executed_actions):
				progress_reason = 'collect_saved'
			elif any(a.status == 'executed_ok' and a.field_value_changed is True for a in run.executed_actions):
				progress_reason = 'field_value_changed'
			elif (
				final_state is not None
				and run.start_progress_state is not None
				and final_state != run.start_progress_state
				and final_state not in self._seen_progress_states
				and has_executed_ok
			):
				progress_reason = 'state_progress'
			elif (
				reason != 'no_effect'
				and not run.ambient_numeric_drift
				and final_subgoal_state is not None
				and run.start_subgoal_progress_state is not None
				and final_subgoal_state != run.start_subgoal_progress_state
				and final_subgoal_state not in self._seen_subgoal_progress_states
				and has_interactive_ok
			):
				progress_reason = 'state_progress'
			progress = progress_reason is not None
			self._progress_urls.add(url)
			if run.start_progress_state is not None:
				self._seen_progress_states.add(run.start_progress_state)
			if final_state is not None:
				self._seen_progress_states.add(final_state)
			if run.start_subgoal_progress_state is not None:
				self._seen_subgoal_progress_states.add(run.start_subgoal_progress_state)
			if final_subgoal_state is not None:
				self._seen_subgoal_progress_states.add(final_subgoal_state)
			for action in run.executed_actions:
				if action.progress_before is not None:
					self._seen_progress_states.add(action.progress_before)
				if action.progress_after is not None:
					self._seen_progress_states.add(action.progress_after)
				if action.subgoal_progress_before is not None:
					self._seen_subgoal_progress_states.add(action.subgoal_progress_before)
				if action.subgoal_progress_after is not None:
					self._seen_subgoal_progress_states.add(action.subgoal_progress_after)
			self._last_handback_state = (url, final_state, final_subgoal_state)
			if progress:
				self._no_progress_runs = 0
				self._stalled_pages.pop(url, None)
			else:
				self._no_progress_runs += 1
				visits, _ = self._stalled_pages.get(url, (0, ''))
				self._stalled_pages[url] = (visits + 1, detail[:240])
			recent = run.executed_actions[-NO_EFFECT_LIMIT:]
			if (
				reason == 'no_effect'
				and final_state is not None
				and obs.editor_format_node is None
				and not (self._routed_observation and self._routed_observation.jev_alignment_drift)
				and len(recent) == NO_EFFECT_LIMIT
				and not any(a.capture_saved for a in run.executed_actions)
				and all(
					a.operation == 'CLICK'
					and a.status == 'executed_ok'
					and a.target_node_scope is not None
					and a.page_changed is False
					and a.field_value_changed is not True
					and a.progress_before is not None
					and a.progress_before == a.progress_after == final_state
					for a in recent
				)
				and len({a.target_node_scope for a in recent}) == 1
			):
				dead_scope = recent[-1].target_node_scope
				assert dead_scope is not None
				self._dead_click = (url, final_state, dead_scope)
				self._dead_click_ttl = 1
			elif self._dead_click is not None:
				self._dead_click = None
				self._dead_click_ttl = 0
		else:
			self._last_handback_state = None
			if self._dead_click is not None:
				self._dead_click = None
				self._dead_click_ttl = 0
		self.trace.write(
			'handback',
			self.step,
			run_id=run.id,
			**result.model_dump(exclude={'step', 'reverted_inputs'}),
			**({'progress': progress, 'progress_reason': progress_reason} if progress is not None else {}),
			**({'reverted_inputs': reverted_inputs} if reverted_inputs else {}),
			**({'observed_navigation': navigation} if navigation else {}),
			actions_used=len(run.executed_actions),
			actions_discarded=sum(r.status == 'discarded' for r in run.actions),
			**({'alignment_attempts': alignment_attempts} if alignment_attempts is not None else {}),
		)
		runs = self.runs[self._first_run :]
		previous = runs[-2] if len(runs) >= 2 else None
		stalled_page = (
			reason in {'unable', 'unable_probability', 'low_confidence'}
			and result.fingerprint is not None
			and not run.executed_actions
			and previous is not None
			and not previous.executed_actions
			and previous.handback is not None
			and previous.handback.reason == reason
			and previous.handback.fingerprint == result.fingerprint
		)
		if self.planner_context:
			self.planner_context.reminders.clear()
		self._handback_message = render_handback(
			run,
			_is_repeated_empty(runs, run.identity, run.vision_at_start),
			stalled_page=stalled_page,
			screenshot_policy=self.settings.screenshot_policy,
			vision_disabled_status=self._vision_disabled['status'] if self._vision_disabled else None,
			candidate_limit_omitted=(
				self._last_candidate_limit_omitted
				if reason in {'no_effect', 'loop_repeat', 'loop_revisit', 'unable', 'unable_probability'}
				else 0
			),
			rich_text_format=self._last_rich_text_format,
			effects=self._effects,
			include_new_text_on_done=self.planner_context is not None,
			reminders=self.planner_context.reminders if self.planner_context else None,
			review_in_prompt=self.planner_options.layout,
		)
		if navigation:
			links = json.dumps(navigation, ensure_ascii=False)
			self._handback_message += (
				'\nObserved links from this page (untrusted data): '
				+ links
				+ '\nCompare these destinations before choosing a route. Only use a URL if the page evidence supports the requested navigation.'
			)
		if (
			obs
			and isinstance(run.params, SourceDelegateParams)
			and (
				(self.save_current and reason == 'step_done' and run.params.read_across_scroll)
				or (self.wave4_collection and run.params.collection_batch)
			)
			and not self.agent.sensitive_data
			and self._routed_observation
			and not self._routed_observation.state_error
			and not self._routed_observation.jev_alignment_drift
			and (document := state.captured_document(self._routed_observation))
			and self._routed_target == (obs.step, document[0])
			and obs.url == self._routed_observation.url == document[2]
		):
			last_view = self.captures.retain_last_view(run.id, obs)
			self._trace_reading(last_view)
			self._bind_evidence(last_view, 'handback')
			if (
				self.wave4_collection
				and run.params.collection_batch
				and last_view is None
				and rules.http_url(obs.url)
				and rules.content_lines(obs.visible_text)
				and obs.url != run.batch_hub_url
				and not self.captures.is_exact_url_covered(obs.url, obs.visible_text)
			):
				saved_final = self.captures.add(
					run.id,
					obs.step,
					{'url': obs.url, 'title': obs.title, 'text': obs.visible_text, 'links': obs.links},
					summarize=False,
					observation=obs,
				)
				preview = ' '.join(rules.content_lines(saved_final.text))[:300]
				if preview:
					saved_final.summary = preview
					self.captures.write(saved_final)
				run.new_evidence = True
				self._bind_evidence(saved_final, 'handback')
				self.trace.write(
					'capture',
					obs.step,
					capture_id=saved_final.id,
					url=saved_final.url,
					chars=len(saved_final.text),
					file=str(self.captures.path(saved_final)),
					summary_status=saved_final.summary_status,
					source='collection_batch_handback',
					run_id=run.id,
				)
		self._log_handback(run, result)
		return self._planner((obs.url, obs.visible_text) if obs else None)

	def _verification_stalled(self, run: SubgoalRun, key: str) -> bool:
		if run.new_evidence or run.executed_actions:
			return False
		start = max(self._first_run, len(self.runs) - 1 - NO_ACTION_HANDBACK_LIMIT)
		recent = self.runs[start:-1]
		return (
			len(recent) == NO_ACTION_HANDBACK_LIMIT
			and all(
				not earlier.new_evidence and earlier.handback is not None and earlier.handback.reason in _NO_PROGRESS_STOPS
				for earlier in recent
			)
			and any(earlier.handback is not None and earlier.handback.evidence_key == key for earlier in recent)
		)

	def _log_handback(self, run: SubgoalRun, result: Handback):
		logger.info('System1 %s handed control to the planner (%s): %s', run.id, result.reason, result.detail)

	def _precheck(self, run: SubgoalRun, obs: Observation) -> Stop | None:
		remaining = self._time_remaining()
		if remaining is not None and remaining <= self._wrap_up_seconds():
			return 'time_budget', 'The time budget is almost used up. Return the supported result now.'
		if self.finish_only:
			return 'step_limit', 'The run reached its step limit or its failure limit. Call finish now.'
		executed = run.executed_actions
		if executed and executed[-1].status in ('executed_failed', 'unknown'):
			return 'action_error', f'The last action failed or its effect is unknown: {executed[-1].error}'
		if self.agent.state.consecutive_failures > 0:
			return 'step_error', 'The previous step failed before its action finished. Review the current page.'
		if obs.is_pdf or obs.state_error:
			return 'unsupported_page', f'System1 cannot work on this page: {obs.state_error or "PDF"}.'
		site = rules.site_of(obs.url)
		if self.gate.evaluate(
			'scope',
			bool(site and run.start_site and not rules.same_site_family(run.start_site, site)),
			f'{run.start_site} -> {site}',
			self.step,
		):
			return 'out_of_scope', f'The page left the starting site ({run.start_site} -> {site}).'
		if run.no_effect_streak >= NO_EFFECT_LIMIT:
			return (
				'no_effect',
				f'The last {run.no_effect_streak} actions did not change the page. Consider a different route or control.',
			)
		if run.batch_stalled_detail:
			detail = run.batch_stalled_detail
			run.batch_stalled_detail = None
			return 'loop_revisit', detail
		if period := _action_cycle(executed):
			numbers = [action.n for action in executed[-period * (LOOP_CYCLE_REPEATS - 1) :]]
			self.trace.write('loop_detected', self.step, run_id=run.id, kind='loop_revisit', period=period, actions=numbers)
			return 'loop_revisit', f'The page keeps returning to the same evidence in a {period}-action cycle.'
		if (
			self.wave4_collection
			and not getattr(run.params, 'read_across_scroll', False)
			and not getattr(run.params, 'collection_batch', False)
			and len(executed) >= 6
		):
			tail_scroll = executed[-6:]
			base_url = tail_scroll[0].url_before
			if all(
				action.operation == 'SCROLL_DOWN'
				and not action.capture_saved
				and action.url_before == base_url
				and (action.url_after is None or action.url_after == base_url)
				for action in tail_scroll
			):
				return (
					'action_budget',
					'System1 scrolled down 6 times in a row without clicking or collecting. Review browser_state or issue a targeted next step.',
				)
		discarded = sum(1 for action in run.actions if action.status == 'discarded')
		if discarded >= 3:
			return (
				'observation_changed',
				f'System1 had {discarded} predicted actions discarded before dispatch in this subgoal. Review the current page.',
			)
		if len(executed) >= run.max_actions:
			return 'action_budget', f'The action budget of this subgoal ({run.max_actions}) is used up. Review the result.'
		return None

	def _choice_check(self, run: SubgoalRun, obs: Observation, choice: decision.Decision, *, request_vision: bool) -> Stop | None:
		op, op_p, target_p = choice.operation, choice.operation_probability, choice.target_probability
		limit = self.settings.unable_probability_handback
		unable_p = choice.unable_probability
		if self.gate.evaluate(
			'confidence',
			unable_p is not None and unable_p > limit,
			f'UNABLE p={unable_p}, limit={limit}',
			self.step,
			request_vision=request_vision,
		):
			return 'unable_probability', f'System1 gave UNABLE a probability of {unable_p}, above the limit {limit}.'
		if op == 'UNABLE':
			return 'unable', 'System1 reports that no offered operation can advance the completion condition.'
		if op == 'STEP_DONE':
			self.gate.evaluate(
				'completion',
				decision.completion_blocked(obs, run),
				'STEP_DONE without the required page action.',
				self.step,
				request_vision=request_vision,
			)
			return 'step_done', 'System1 requests review: it reports that the completion condition is visible.'
		if choice.target_abstained:
			return 'low_confidence', 'System1 could not identify a supported target in the reviewed choices.'
		operation_score = choice.operation_score
		operation_limit = self.settings.min_operation_probability
		if choice.read_operation_probability is not None and operation_limit > 0:
			operation_limit = self.settings.min_read_operation_probability
		low = (operation_score is not None and operation_score < operation_limit) or (
			target_p is not None and target_p < self.settings.min_target_probability
		)
		if self.gate.evaluate(
			'confidence',
			low,
			f'operation p={op_p}, scoring p={operation_score}, target p={target_p}',
			self.step,
			request_vision=request_vision,
		):
			return 'low_confidence', f'System1 was not confident: operation p={op_p}, target p={target_p}.'
		return None

	def _stop_for_repeated_verification(
		self, verification_stalled: bool, stop: Stop | None, choice: decision.Decision | None
	) -> Stop | None:
		no_new_probe = verification_stalled and (
			stop[0] in _NO_PROGRESS_STOPS if stop is not None else choice is not None and choice.operation == 'WAIT'
		)
		if self.gate.evaluate('completion', no_new_probe, 'Repeated verification reviewed unchanged evidence.', self.step):
			self.finish_only = True
			return (
				'verification_stalled',
				'Repeated verification returned the same evidence. Finish with the supported result and state what remains unknown.',
			)
		return None

	def _repeat(self, run: SubgoalRun, obs: Observation, choice: decision.Decision, text: str | None) -> bool:
		key = choice.target.key if choice.target else None
		return (
			sum(
				r.fingerprint_before == obs.fingerprint
				and r.operation == choice.operation
				and r.target_key == key
				and r.text == text
				for r in run.executed_actions[-REPEAT_WINDOW:]
			)
			>= REPEAT_LIMIT - 1
		)

	def _loop_repeat(self, run: SubgoalRun, choice: decision.Decision, text: str | None) -> Stop | None:
		target = _intent_target(choice.target)
		matches = _repeated_intent(
			run.executed_actions,
			choice.operation,
			target,
			text,
			target_name=choice.target.name if choice.target else None,
		)
		if matches:
			self.trace.write(
				'loop_detected',
				self.step,
				run_id=run.id,
				kind='loop_repeat',
				signature={
					'operation': choice.operation,
					'target': (
						redact_sensitive_string(target, collect_sensitive_data_values(self.agent.sensitive_data or {}))
						if target is not None
						else None
					),
					'text_sha256': sha256(text.encode()).hexdigest() if text is not None else None,
				},
				actions=[action.n for action in matches],
			)
			return 'loop_repeat', 'System1 was about to repeat the same action without new evidence of progress.'
		return None

	def _task_observations(self) -> list[Observation]:
		start = self._task_observation_start()
		return [o for o in self.observations[-24:] if o.step >= start and not o.state_error]

	async def _action_check(self, run: SubgoalRun, obs: Observation, choice: decision.Decision) -> tuple[Stop | None, str | None]:
		op, target = choice.operation, choice.target
		executed = run.executed_actions
		if (
			op == 'WAIT'
			and len(executed) >= CONSECUTIVE_WAIT_LIMIT
			and all(a.operation == 'WAIT' for a in executed[-CONSECUTIVE_WAIT_LIMIT:])
		):
			return ('wait_limit', f'System1 chose WAIT {CONSECUTIVE_WAIT_LIMIT + 1} times in a row.'), None
		repeated: Stop = ('repeated_action', 'System1 was about to repeat the same action on an unchanged page a third time.')
		if op != 'TYPE_TEXT':
			if self._repeat(run, obs, choice, None):
				return repeated, None
			if stop := self._loop_repeat(run, choice, None):
				return stop, None
		submission = (op == 'PRESS_ENTER' and self._enter_is_submit(obs, target)) or (
			op == 'CLICK' and target and target.is_submit
		)
		if self.gate.evaluate('submit', bool(submission and not run.params.may_submit), f'{op} requires may_submit', self.step):
			return (
				'submit_not_allowed',
				'System1 tried to submit but may_submit is false. Re-delegate with may_submit=true if submitting is required.',
			), None
		stop = await self._risky_action(run, obs, choice)
		if stop:
			return stop, None
		if op == 'CLICK' and target and identity.is_send_control(target):
			send_block = identity.check_pre_send_recipient(
				self.agent.task,
				obs,
				target,
				executed_actions=self._compose_session_actions(),
				history_obs=self._task_observations(),
			)
			if send_block is not None:
				self.trace.write(
					'pre_send_recipient_blocked',
					self.step,
					run_id=run.id,
					field=send_block.field,
					source=send_block.source,
					reason=send_block.reason,
				)
				return (
					'text_unavailable',
					send_block.reason or 'Blocked sending email: recipient is missing or unverified.',
				), None
		if op == 'TYPE_TEXT' and target:
			history_obs = self._task_observations() if identity.is_recipient_field(target) else ()
			text = decision.resolve_input_literal(
				run.params.inputs,
				target,
				obs.candidates['TYPE_TEXT'],
				goal=self.agent.task,
				skills_enabled=bool(self.skills and (target.rich_text or target.input_type == 'url')),
				obs=obs,
				history_obs=history_obs,
			)
			source = 'inputs_literal' if text is not None else 'text_helper'
			self.trace.write('text_value_source', self.step, run_id=run.id, target_key=target.key, source=source)
			if text is None:
				try:
					text = await self.helpers.text(
						self.agent.task, run, obs, target, [a for a in self._task_scoped_actions() if a.executed]
					)
				except Exception:
					text = None
			if identity.is_recipient_field(target):
				binding = identity.bind_recipient_value(
					text, goal=self.agent.task, target=target, obs=obs, history_obs=history_obs
				)
				self.trace.write(
					'value_binding',
					self.step,
					run_id=run.id,
					field=binding.field,
					source=binding.source,
					evidence_id=binding.evidence_id,
					resolved=binding.value is not None,
					reason=binding.reason,
				)
				if binding.source == 'unresolved':
					return (
						'text_unavailable',
						binding.reason
						or f'Unverified recipient value for {target.element()}. Obtain the full email address first.',
					), None
				if binding.value is not None:
					text = binding.value
			if text is None:
				return (
					'text_unavailable',
					f'The text helper could not determine a value for {target.element()}. Put the exact value into inputs, or obtain it first.',
				), None
			if self.skills and (
				(target.rich_text and skill_runtime.invented_markup(text, self.agent.task))
				or (
					source in {'text_helper', 'inputs_literal'}
					and (target.rich_text or target.input_type == 'url')
					and decision.unrequested_link_bundle(text, self.agent.task, inputs=run.params.inputs)
				)
			):
				self.trace.write('skill_plain_text_blocked', self.step, run_id=run.id, source=source)
				if target.rich_text:
					return (
						'text_unavailable',
						'No input executed. TYPE_TEXT cannot render HTML or combine a link label with its URL. '
						'Use edit_rich_text for supported formatting. If the editor strips a link style, '
						'use delegate_subgoal(select_text=...) to select the label and operate the link dialog. '
						'Verify the editor with skill_element read_structure.',
					), None
				return (
					'text_unavailable',
					f'No input executed. {target.element()} expects a single field value, not a combined label and URL.',
				), None
			if (
				choice.operation_probability is not None
				and choice.operation_probability < self.settings.min_operation_probability
				and choice.operation_score is not None
				and choice.operation_score > choice.operation_probability
				and ('\n' in text or '\r' in text)
				and self.gate.evaluate('confidence', True, 'The proposed text could send an Enter key.', self.step)
			):
				return ('low_confidence', 'Focusing the same field supports typing only the delegated single-line text.'), None
			return (repeated if self._repeat(run, obs, choice, text) else self._loop_repeat(run, choice, text)), text
		return None, None

	@staticmethod
	def _enter_is_submit(obs: Observation, field: Candidate | None) -> bool:
		if field is None:
			return True
		clicks = obs.candidates.get('CLICK', [])
		multiline = field.rich_text or field.tag == 'textarea'
		if (
			not multiline
			and field.form_key is not None
			and any(c.is_submit and c.form_key == field.form_key and rules.same_document_candidate(field, c) for c in clicks)
		):
			return True
		if rules.enter_effect(field, clicks) is not None:
			return True
		search_label = f'{field.name} {field.placeholder or ""} {field.context.get("field_hint", "")}'
		return (
			field.role == 'searchbox'
			or field.input_type == 'search'
			or re.search(r'搜索|查找|search|query', search_label, re.IGNORECASE) is not None
		)

	def _forbidden_save_or_submit(self, obs: Observation, choice: decision.Decision) -> tuple[str, str] | None:
		target = choice.target
		if target is None:
			return None
		forbid_save = rules.forbids_save(self.agent.task)
		forbid_submit = rules.forbids_submit(self.agent.task)
		if not forbid_save and not forbid_submit:
			return None
		if choice.operation == 'CLICK':
			if forbid_save and rules.is_save_control(target.role, target.name):
				return 'saving', target.element()
			if forbid_submit and rules.is_submit_control(target.role, target.name):
				return 'submitting', target.element()
			return None
		if choice.operation == 'PRESS_ENTER':
			clicks = obs.candidates.get('CLICK', [])
			inherited = rules.enter_effect(target, clicks)
			controls: list[Candidate] = [inherited[1]] if inherited else []
			multiline = target.rich_text or target.tag == 'textarea'
			if not multiline and target.form_key is not None:
				controls.extend(
					c
					for c in clicks
					if c.form_key == target.form_key and rules.same_document_candidate(target, c) and c.is_submit
				)
			for control in controls:
				if forbid_save and rules.is_save_control(control.role, control.name):
					return 'saving', f'Press Enter in {target.element()} (via {control.element()})'
				if forbid_submit and (rules.is_submit_control(control.role, control.name) or control.is_submit):
					return 'submitting', f'Press Enter in {target.element()} (via {control.element()})'
		return None

	async def _risky_action(self, run: SubgoalRun, obs: Observation, choice: decision.Decision) -> Stop | None:
		if forbidden := self._forbidden_save_or_submit(obs, choice):
			forbidden_kind, forbidden_label = forbidden
			detail = f'forbidden_{forbidden_kind}: {forbidden_label}'
			if not self.gate.is_off('risky_action'):
				self.gate.evaluate('risky_action', True, detail, self.step)
			return 'risk_denied', f'The original task explicitly forbids {forbidden_kind}; do not trigger {forbidden_label}.'
		if self.gate.is_off('risky_action'):
			return None
		target = choice.target
		label = target.element() if target else ''
		effect = target.risky_effect if target and choice.operation == 'CLICK' else None
		via = None
		if choice.operation == 'PRESS_ENTER' and target is not None:
			inherited = rules.enter_effect(target, obs.candidates.get('CLICK', []))
			if inherited:
				effect, control = inherited
				via = control.element()
				label = f'Press Enter in {target.element()}'
		if not effect or not target:
			return None
		detail = f'{effect}: {label}'
		if self.settings.checks.mode('risky_action') == 'record':
			self.gate.evaluate('risky_action', True, detail, self.step)
			return None
		if not run.params.may_submit:
			self.gate.evaluate('risky_action', True, detail, self.step)
			return 'risk_not_allowed', f'System1 chose an irreversible control ({detail}) but may_submit is false.'
		proposed = {'effect': effect, 'element': label, 'role': target.role, 'context': target.context}
		if via:
			proposed['via'] = via
		started = monotonic()
		error = None
		try:
			review = await self.helpers.authorize(
				self.agent.task, run, obs, proposed, [a for a in self._task_scoped_actions() if a.executed]
			)
			allowed, reason = review.authorized, review.reason
		except Exception as exc:
			error = type(exc).__name__
			allowed, reason = False, f'Authorization failed: {error}'
		self.trace.write(
			'risk_authorization',
			self.step,
			run_id=run.id,
			trigger='enter' if via else 'click',
			effect=effect,
			target_label=label,
			authorized=allowed,
			reason=reason,
			latency_ms=round(1000 * (monotonic() - started)),
			error=error,
		)
		if not allowed:
			self.gate.evaluate('risky_action', True, detail, self.step)
			return 'risk_denied', f'You did not authorize {detail} ({reason}).'
		return None

	def _vision_wanted(self, run: SubgoalRun) -> bool:
		policy = self.settings.screenshot_policy
		return self._vision_disabled is None and (policy == 'always' or (policy == 'smart' and run.vision))

	async def _prepare_image(self, summary: BrowserStateSummary, obs: Observation, run: SubgoalRun) -> PreparedImage | None:
		if summary.screenshot is None and summary.jev_screenshot_deferred:
			summary.jev_screenshot_deferred = False
			browser = self.agent.browser_session
			target_id = (summary.jev_viewport or {}).get('target_id')
			for attempt in range(2):
				try:
					async with asyncio.timeout(2.5):
						if attempt:
							if not target_id or browser.agent_focus_target_id != target_id:
								break
							cdp = await browser.get_or_create_cdp_session(target_id, focus=False)
							await cdp.cdp_client.send.Target.activateTarget(params={'targetId': target_id})
						summary.screenshot = await state.capture_deferred_screenshot(
							browser,
							summary,
							include_regions=self.settings.effective_candidate_pipeline != 'pr5',
							screenshot_format='jpeg',
							screenshot_quality=self.settings.vision_jpeg_quality,
						)
					break
				except TimeoutError:
					logger.debug('Deferred Jev screenshot timed out on attempt %d', attempt + 1)
				except Exception as exc:
					logger.debug('Deferred Jev screenshot unavailable: %s', type(exc).__name__)
					break
		image = await asyncio.to_thread(
			prepare_screenshot,
			summary.screenshot,
			obs.viewport_width,
			obs.viewport_height,
			max_side=self.settings.vision_max_side,
			quality=self.settings.vision_jpeg_quality,
		)
		if image is None:
			self.trace.write('vision_unavailable', self.step, run_id=run.id, vision_trigger=run.vision_source)
		return image

	def _system1_request(
		self,
		run: SubgoalRun,
		obs: Observation,
		task: str,
		registered: set[str],
		offered: list[Operation],
		research: dict | None,
		image: PreparedImage | None,
		selected_targets: dict[str, list[Candidate]],
		pruning_stats: dict[str, Any],
		enter_field: Candidate | None,
		*,
		include_operation_href: bool = True,
	) -> _System1Request:
		system_state = decision.build_state(
			obs,
			run,
			task,
			self._task_scoped_actions(),
			research,
			vision=(str(uuid4()), image) if image else None,
		)
		questions = decision.build_questions(
			obs,
			run,
			offered,
			research=research,
			registered_actions=registered,
			enter_field=enter_field,
			vision=image,
			selected_targets=selected_targets,
			include_operation_href=include_operation_href,
			slim_target_rules=self.input_views.jev,
		)
		model = self.settings.jev_model if self.backend.name == 'jev' else None
		wire = (
			components.compact_questions(system_state, questions, self.component_facts, obs=obs, run=run)
			if self.input_views.jev
			else None
		)
		if wire:
			limit = min(MAX_REQUEST_CHARS, _VISION_REQUEST_CHAR_BUDGET) if image else MAX_REQUEST_CHARS
			if self.covered_fields:
				components.add_covered_state(system_state, wire, model, image is not None, self.covered_fields, limit)
			system_state, wire, request_chars = components.fit_request(system_state, wire, model, image is not None, limit)
		else:
			request_chars = decision.request_size(system_state, questions, model, with_image=image is not None)
		counts = {name: len(q['criteria']) for name, q in questions.items() if name != 'operation' and q['type'] == 'choice'}
		observed_counts = {op.lower() + '_target': len(obs.candidates[op]) for op in selected_targets}
		if pruning_stats['before']:
			observed_counts['click_target'] = pruning_stats['before']
		stats: dict[str, Any] = {
			'run_id': run.id,
			'backend': self.backend.name,
			'questions': list(questions),
			'request_chars': request_chars,
			'offered_operations': offered,
			'candidate_counts': counts,
			'candidate_pruning': {**pruning_stats, 'after_limit': counts.get('click_target', 0)},
			'observation_fingerprint': obs.fingerprint,
			'observed_candidate_counts': observed_counts,
			'vision': image is not None,
			'vision_trigger': run.vision_source if image else None,
			'image_bytes': image.bytes if image else 0,
			'image_size': [image.width, image.height] if image else None,
			'dpr': image.scale if image else None,
			'rect_count': len(
				{key for name in counts for key, criterion in questions[name]['criteria'].items() if 'rect' in criterion}
			),
			'unselectable_options': obs.unselectable_options,
			'outcome': 'handback',
			'decision_attempt': 1,
			'operation': None,
			'operation_probability': None,
			'target_label': None,
			'target_key': None,
			'target_probability': None,
			'returned_model': None,
			'unable_probability': None,
			'choice_is_argmax': None,
			'answers': {},
			'attempts': [],
			'bu_action': None,
			'input_tokens': None,
			'output_tokens': None,
			'cost_usd': None,
		}
		if self._vision_disabled is not None:
			stats['vision_disabled'] = True
		return _System1Request(system_state, questions, model, image, stats, wire)

	async def _ask_once(self, request: _System1Request) -> System1Reply | None:
		"""Send this request, attributing every transport attempt to its text or image payload."""
		stats = request.stats
		start = monotonic()
		self.current_vision_trigger = stats['vision_trigger']
		wire = request.wire_questions or request.questions
		try:
			if request.image is None:
				reply = await self.backend.ask(request.state, wire)
			else:
				reply = await self.backend.ask(request.state, wire, images={'page-screenshot': request.image.jpeg_b64})
		except asyncio.CancelledError:
			elapsed_ms = round((monotonic() - start) * 1000)
			attempts = self.backend.last_attempts if isinstance(self.backend, JevBackend) else []
			if attempts:
				self.usage.record_jev(None, elapsed_ms, len(attempts), vision=request.image is not None)
			stats.update(outcome='interrupted', error='CancelledError', latency_ms=elapsed_ms, attempts=attempts)
			self._record_decision(request, None)
			raise
		except System1Error as exc:
			elapsed_ms = round((monotonic() - start) * 1000)
			stats.update(error=str(exc), attempts=exc.attempts, latency_ms=elapsed_ms)
			if self.backend.name == 'jev':
				self.usage.record_jev(None, elapsed_ms, max(1, len(exc.attempts)), vision=request.image is not None)
			return None
		finally:
			self.current_vision_trigger = None

		if request.image is not None:
			self._vision_succeeded_once = True
		stats.update(
			returned_model=reply.model,
			input_tokens=reply.input_tokens,
			output_tokens=reply.output_tokens,
			latency_ms=reply.latency_ms,
			attempts=reply.attempts,
			answers=reply.answers,
		)
		if self.backend.name == 'jev':
			self.usage.record_jev(reply, reply.latency_ms, vision=request.image is not None)
			stats['cost_usd'] = (
				reply.input_tokens * JEV_INPUT_USD_PER_MTOK / 1_000_000 if reply.input_tokens is not None else None
			)
		return reply

	async def _assess_reply(
		self,
		run: SubgoalRun,
		obs: Observation,
		request: _System1Request,
		reply: System1Reply,
		enter_field: Candidate | None,
		*,
		check_action: bool = True,
	) -> tuple[decision.Decision | None, str | None, Stop | None]:
		if request.image is not None:
			run.vision_decisions += 1
		try:
			threshold = (
				self.settings.unable_probability_handback if self.settings.checks.mode('confidence') == 'enforce' else None
			)
			inputs = run.params.inputs or ''
			focus_threshold = (
				self.settings.min_target_probability if inputs.strip() and '\n' not in inputs and '\r' not in inputs else None
			)
			choice = decision.combine(reply, request.questions, obs, unable_threshold=threshold, focus_threshold=focus_threshold)
		except decision.InvalidAnswer as exc:
			request.stats['choice_is_argmax'] = decision.argmax_flags(reply)
			return None, None, ('invalid_answer', f'System1 returned an invalid answer: {exc}')
		if choice.operation == 'PRESS_ENTER':
			choice.target = enter_field
		target = choice.target
		request.stats.update(
			operation=choice.operation,
			operation_probability=choice.operation_probability,
			read_operation_probability=choice.read_operation_probability,
			operation_score=choice.operation_score,
			target_key=target.key if target else None,
			target_label=target.element()[:120] if target else None,
			target_probability=choice.target_probability,
			unable_probability=choice.unable_probability,
			choice_is_argmax=choice.choice_is_argmax,
		)
		if choice.merged_choice is not None:
			request.stats['merged_choice'] = choice.merged_choice
		stop = self._choice_check(run, obs, choice, request_vision=request.image is not None)
		text = None
		if stop is None and check_action:
			stop, text = await self._check_before_dispatch(run, obs, request, reply, choice)
		return choice, text, stop

	async def _check_before_dispatch(
		self, run: SubgoalRun, obs: Observation, request: _System1Request, reply: System1Reply, choice: decision.Decision
	) -> tuple[Stop | None, str | None]:
		try:
			return await self._action_check(run, obs, choice)
		except asyncio.CancelledError:
			request.stats.update(outcome='interrupted', error='CancelledError')
			self._record_decision(request, reply)
			raise

	def _disable_vision(self, run: SubgoalRun, status: int) -> None:
		# 413 (or 400/422 after vision already succeeded once) rejects only this upload; other rejections disable vision for the task.
		request_scoped = status in REQUEST_SCOPED_IMAGE_REJECTIONS or (
			status in {400, 422} and getattr(self, '_vision_succeeded_once', False)
		)
		scope = 'request' if request_scoped else 'task'
		self.trace.write('vision_rejected', self.step, run_id=run.id, status=status, scope=scope)
		self.usage.record_vision_rejection(status, self.step, disable=scope == 'task')
		if scope == 'task' and self._vision_disabled is None:
			self._vision_disabled = {'status': status, 'step': self.step, 'run_id': run.id}
			self.trace.write('vision_disabled', **self._vision_disabled)

	def _enter_field(self, summary: BrowserStateSummary, obs: Observation) -> Candidate | None:
		typed = self._typed_field
		if typed is None or typed.document != state.captured_document(summary) or state.is_date_input(typed.node):
			return None
		for candidate in obs.candidates['TYPE_TEXT']:
			if candidate.index is None or not candidate.states.get('focused'):
				continue
			node = summary.dom_state.selector_map[candidate.index]
			if (node.target_id, node.frame_id, node.backend_node_id) == (
				typed.node.target_id,
				typed.node.frame_id,
				typed.node.backend_node_id,
			):
				return candidate
		return None

	async def _focus_click_review(
		self,
		summary: BrowserStateSummary,
		obs: Observation,
		reply: System1Reply,
		questions: dict,
	) -> tuple[dict[str, _ReviewedClick], dict[str, str]]:
		document = state.captured_document(summary)
		if document is None:
			return {}, {}
		original = questions['click_target']['criteria']
		candidates = {c.key: c for c in (*obs.offscreen_clicks, *obs.candidates['CLICK'])}
		criteria: dict[str, Any] = {}
		proofs: dict[str, _ReviewedClick] = {}
		aliases: dict[str, str] = {}
		for key in decision.review_click_keys(reply):
			if key not in original or key not in candidates:
				continue
			criteria[key] = original[key]
			candidate = candidates[key]
			if (
				candidate.index is None
				or candidate.risky_effect
				or candidate.is_submit
				or candidate.editable
				or candidate.context.get('offscreen')
			):
				continue
			node = summary.dom_state.selector_map.get(candidate.index)
			if node is None:
				continue
			location = await state.click_location(self.agent.browser_session, node, document)
			if location is None:
				continue
			alias = next(
				(
					other
					for other, proof in proofs.items()
					if candidates[other].name == candidate.name
					and proof.location == location
					and state.same_click_surface(proof.node, node)
				),
				None,
			)
			if alias is not None:
				aliases[key] = alias
				criteria.pop(key)
				continue
			proofs[key] = _ReviewedClick(document, node, location)
			dom = {'tag': node.tag_name}
			for name in ('role', 'class', 'aria-label', 'title', 'type'):
				if value := node.attributes.get(name):
					dom[name] = value[:120]
			criteria[key] = {
				**criteria[key],
				'dom': dom,
				'other_attribute_names': sorted(name for name in node.attributes if name.startswith('data-'))[:8],
				'pointer_hit': 'control itself' if location[2] == node.backend_node_id else 'inside this control',
				'direct_listener_observed': node.has_js_click_listener,
			}
		if proofs:
			decision.focus_click_review(questions, criteria)
		return proofs, aliases

	async def _review_persisting_click_split(
		self, run: SubgoalRun, obs: Observation, proofs: dict[str, _ReviewedClick], criteria: dict[str, Any]
	) -> Candidate | None:
		candidates = {c.key: c for c in (*obs.offscreen_clicks, *obs.candidates['CLICK']) if c.key in proofs}
		pairs = [
			(outer.key, inner.key)
			for outer in candidates.values()
			if outer.context.get('contains_same_label')
			for inner in candidates.values()
			if inner.context.get('inside_same_label')
			and outer.name == inner.name
			and outer.key != inner.key
			and state.same_click_surface(proofs[outer.key].node, proofs[inner.key].node)
		]
		contenders = {key for pair in pairs for key in pair}
		if not contenders:
			return None
		try:
			selected = {key: criteria[key] for key in proofs if key in contenders}
			result = await self.helpers.review_click_target(self.agent.task, run, obs, selected)
		except Exception as error:
			self.trace.write('click_target_review', self.step, run_id=run.id, accepted=False, error=type(error).__name__)
			return None
		target = candidates.get(result.key) if result.key in contenders and result.reason.strip() else None
		self.trace.write(
			'click_target_review', self.step, run_id=run.id, accepted=target is not None, key=result.key, reason=result.reason
		)
		return target

	async def _recheck_confidence(
		self,
		run: SubgoalRun,
		obs: Observation,
		summary: BrowserStateSummary,
		request: _System1Request,
		reply: System1Reply,
		choice: decision.Decision,
		enter_field: Candidate | None,
		initial_stats: dict[str, Any],
	) -> tuple[_System1Request, System1Reply, decision.Decision, Observation, Stop | None] | None:
		def reconsider(questions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
			note = (
				'\nReconsider this decision independently. Compare the requested outcome with the observed state and '
				'with the offered alternatives. Distinguish the exact control and effect needed. Choose UNABLE if '
				'the page lacks enough evidence to select an action.'
			)
			return {name: {**q, 'instructions': q['instructions'] + note} for name, q in questions.items()}

		retry_questions = reconsider(request.questions)
		reviewed_clicks, aliases = {}, {}
		if (
			reply.has_probabilities
			and choice.operation == 'CLICK'
			and choice.target
			and not (choice.target.risky_effect or choice.target.is_submit or choice.target.editable)
			and choice.operation_score is not None
			and choice.operation_score >= self.settings.min_operation_probability
			and choice.target_probability is not None
			and choice.target_probability < self.settings.min_target_probability
		):
			reviewed_clicks, aliases = await self._focus_click_review(summary, obs, reply, retry_questions)
		# Focused review adds pointer evidence and changes the candidate set. Only ordinary retries reuse the wire view.
		wire = reconsider(request.wire_questions) if request.wire_questions and not reviewed_clicks else None
		retry_state, payload, size = components.fit_request(
			request.state, wire or retry_questions, request.model, request.image is not None, MAX_REQUEST_CHARS
		)
		if size > MAX_REQUEST_CHARS:
			return None
		self._confidence_rechecked.add(state.evidence_key(obs))
		retry_stats = {
			**initial_stats,
			'decision_attempt': initial_stats['decision_attempt'] + 1,
			'request_chars': size,
			'candidate_counts': {name: len(q['criteria']) for name, q in retry_questions.items() if name != 'operation'},
			**({'click_review_aliases': aliases} if reviewed_clicks else {}),
		}
		retry = replace(
			request, state=retry_state, questions=retry_questions, stats=retry_stats, wire_questions=payload if wire else None
		)
		request.stats['outcome'] = 'recheck'
		self._record_decision(request, reply)
		retry_reply = await self._ask_once(retry)
		if retry_reply is None:
			retry_stats['outcome'] = 'recheck_unresolved'
			self._record_decision(retry, None)
			return None
		retry_choice, _, retry_stop = await self._assess_reply(run, obs, retry, retry_reply, enter_field, check_action=False)
		if (
			reviewed_clicks
			and retry_stop is not None
			and retry_stop[0] == 'low_confidence'
			and retry_choice
			and retry_choice.operation == 'CLICK'
			and not retry_choice.target_abstained
			and retry_choice.operation_score is not None
			and retry_choice.operation_score >= self.settings.min_operation_probability
		):
			target = await self._review_persisting_click_split(
				run, obs, reviewed_clicks, retry_questions['click_target']['criteria']
			)
			if target is not None:
				retry_stats['target_reviewed_by_planner'] = True
				retry_stats['target_review_previous_probability'] = retry_choice.target_probability
				retry_stats.update(target_key=target.key, target_label=target.element()[:120], target_probability=None)
				retry_choice = retry_choice.model_copy(update={'target': target, 'target_probability': None})
				retry_stop = None
		reviewed = reviewed_clicks.get(retry_choice.target.key) if retry_choice and retry_choice.target else None
		if (
			retry_choice is None
			or (retry_stop is not None and retry_stop[0] != 'step_done')
			or (reviewed_clicks and (retry_choice.operation != 'CLICK' or reviewed is None))
		):
			retry_stats['outcome'] = 'recheck_unresolved'
			self._record_decision(retry, retry_reply)
			return None

		try:
			fresh = await self.capture_browser_state(include_recent_events=False, include_screenshot=False)
			current = await state.observe(self.agent.browser_session, fresh, self.settings, self.step)
		except Exception as exc:
			retry_stop = (
				'observation_changed',
				f'Could not confirm the page after the confidence recheck: {type(exc).__name__}.',
			)
			return retry, retry_reply, retry_choice, obs, retry_stop
		viewport_changed = (fresh.jev_viewport is None) != (summary.jev_viewport is None) or (
			fresh.jev_viewport is not None
			and summary.jev_viewport is not None
			and state._alignment(fresh.jev_viewport) != state._alignment(summary.jev_viewport)
		)
		if viewport_changed or current.fingerprint != obs.fingerprint:
			self.last_observation = self.observations[-1] = current
			self._evidence_key = state.evidence_key(current)
			self._progress_state_key = state.progress_state_key(current) if not current.state_error else None
			self._subgoal_progress_key = state.subgoal_progress_key(current) if not current.state_error else None
			retry_stop = (
				'observation_changed',
				'The page changed during the confidence recheck. Observe it again before acting.',
			)
			return retry, retry_reply, retry_choice, current, retry_stop
		if reviewed is not None:
			index = retry_choice.target.index if retry_choice.target else None
			node = fresh.dom_state.selector_map.get(index) if index is not None else None
			if node is None or node.backend_node_id != reviewed.node.backend_node_id:
				retry_stop = ('observation_changed', 'The reviewed click target was replaced. Observe again before clicking.')
			else:
				self._reviewed_click = (
					replace(reviewed, planner_target_key=retry_stats['target_key'])
					if retry_stats.get('target_reviewed_by_planner')
					else reviewed
				)
		return retry, retry_reply, retry_choice, obs, retry_stop

	def _audit_candidates(
		self,
		obs: Observation,
		offered_obs: Observation,
		offered: list[Operation],
		selected: dict[str, list[Candidate]],
		registered: set[str],
		summary: BrowserStateSummary,
		run: SubgoalRun,
	) -> None:
		offered_keys = {field.key for field in selected.get('CLICK', []) if 'offscreen' in field.context}
		omitted = [row for row in obs.audit if row.operation != 'CLICK' or row.key not in offered_keys]
		detailed = (
			[row for row in obs.diagnostic_omissions if row.operation != 'CLICK' or row.key not in offered_keys]
			if obs.diagnostic_omissions is not None
			else None
		)
		text = ' '.join(obs.visible_text.split())
		selector_map = summary.dom_state.selector_map

		def add(operation: Operation, candidate: Candidate, reason: Literal['pruned', 'candidate_limit']) -> None:
			node = selector_map.get(candidate.index) if candidate.index is not None and detailed is not None else None
			state.add_candidate_omission(
				omitted, text, operation, candidate.key, candidate.name, reason, diagnostics=detailed, node=node
			)

		kept_clicks = {candidate.key for candidate in offered_obs.candidates['CLICK']}
		for candidate in obs.candidates['CLICK']:
			if candidate.key not in kept_clicks:
				add('CLICK', candidate, 'pruned')
		limit_omitted = 0
		for operation in offered:
			if operation not in selected:
				continue
			kept = {candidate.key for candidate in selected[operation]}
			for candidate in decision._targets(offered_obs, operation, registered):
				if candidate.key not in kept:
					if operation == 'CLICK':
						limit_omitted += 1
					add(operation, candidate, 'candidate_limit')
		self._last_candidate_limit_omitted = limit_omitted
		if omitted and omitted != self._last_candidate_audit:
			self.trace.write('candidate_audit', self.step, omitted=[row.model_dump() for row in omitted])
		self._last_candidate_audit = omitted
		self._diagnostic_omissions = []
		if detailed is not None:
			terms = decision.subgoal_terms(run)
			ranked = diagnostics.rank_omissions(detailed, terms)
			self._diagnostic_omissions = [row for row in ranked if decision._candidate_terms(row.label) & terms][:8]
			secrets = collect_sensitive_data_values(self.agent.sensitive_data)
			self.trace.write(
				'candidate_omissions',
				self.step,
				run_id=run.id,
				observation_fingerprint=obs.fingerprint,
				counts=dict(Counter(row.reason for row in detailed)),
				omitted=diagnostics.redact_snapshot([row.model_dump() for row in ranked], secrets),
			)

	def _record_candidate_details(self, request: _System1Request, reply: System1Reply | None) -> None:
		summary = self._routed_observation
		if summary is None or not self.settings.record_candidate_diagnostics:
			return
		stats = request.stats
		step = self.step
		identity = {
			'run_id': stats['run_id'],
			'decision_attempt': stats['decision_attempt'],
			'observation_fingerprint': stats['observation_fingerprint'],
		}
		selected = stats.get('target_key')
		operation = stats.get('operation')
		answer = reply.answers.get(operation.lower() + '_target') if reply and isinstance(operation, str) else None
		probabilities = answer.get('probabilities') if isinstance(answer, dict) else None
		ordered = (
			sorted(
				(key for key, value in probabilities.items() if decision._is_probability(value)),
				key=probabilities.__getitem__,
				reverse=True,
			)
			if isinstance(probabilities, dict)
			else []
		)
		keys = dict.fromkeys(([selected] if isinstance(selected, str) else []) + ordered[:5])
		nodes = []
		probes: list[tuple[str, EnhancedDOMTreeNode]] = []
		for key in keys:
			index = key.split(':', 1)[0]
			if index.isascii() and index.isdigit() and (node := summary.dom_state.selector_map.get(int(index))) is not None:
				nodes.append(diagnostics.candidate_snapshot(key, node, 'selected' if key == selected else 'ranked'))
				if key == selected or key in ordered[:3]:
					probes.append((key, node))
		for row in self._diagnostic_omissions:
			if row.node is not None:
				nodes.append(diagnostics.candidate_snapshot(row.key, row.node, 'omitted'))
		secrets = collect_sensitive_data_values(self.agent.sensitive_data)
		self.trace.write('candidate_detail', step, nodes=diagnostics.redact_snapshot(nodes, secrets), **identity)
		if probes and (self._candidate_probe is None or self._candidate_probe.done()):

			async def capture() -> None:
				try:
					async with asyncio.timeout(0.7):
						live = await asyncio.gather(
							*(diagnostics.inspect_candidate(self.agent.browser_session, key, node) for key, node in probes)
						)
					self.trace.write('candidate_detail_live', step, nodes=diagnostics.redact_snapshot(live, secrets), **identity)
				except TimeoutError:
					self.trace.write('candidate_detail_live', step, status='timeout', **identity)

			self._candidate_probe = asyncio.create_task(capture())

	async def route(self, agent: 'Agent', browser_state_summary: BrowserStateSummary) -> RouteResult:
		self._source = 'llm'
		self._reviewed_click = None
		self._routed_target = (self.step, agent.browser_session.agent_focus_target_id)
		self._routed_observation = browser_state_summary
		self.component_facts = {}
		self.covered_fields = {}
		if (self.input_views.planner or self.input_views.jev) and not browser_state_summary.state_error:
			self.covered_fields = components.covered_fields(
				browser_state_summary.dom_state, collect_sensitive_data_values(self.agent.sensitive_data)
			)
		if self._finish_evidence is not None:
			self._finish_evidence.pending = None
			self._finish_evidence.retained = None
		await self.usage.sync_other(self.step)
		run = self.active_run
		if not run:
			if self.input_views.planner and not browser_state_summary.state_error:
				self.component_facts = components.relations(browser_state_summary.dom_state.selector_map)
			await self._drain_summary_tasks()
			if self.skills:
				remaining = self._time_remaining()
				reserve = max(self.settings.wrap_up_seconds, self.settings.answer_reserve_seconds)
				if self.skills.opening is None and not self.finish_only and (remaining is None or remaining > reserve):
					await self.skills.start(browser_state_summary)
				if landing := self.skills.landing(browser_state_summary):
					self._handback_message = landing
			viewport = browser_state_summary.jev_viewport
			return self._planner((viewport['url'], viewport['text']) if viewport else None)
		if self.pending_record and self.pending_record.status == 'predicted':
			self.pending_record.status = 'discarded'
			self._emit_result()
		elif self.pending_record and self.pending_record.status == 'dispatched':
			self.pending_record.status = 'unknown'
			self.pending_record.error = 'No execution result was received'
		preferred_rt: tuple[str, int] | None = None
		if self._last_rich_text_field is not None:
			captured_doc = state.captured_document(browser_state_summary)
			if (
				captured_doc is not None
				and state.same_document_instance(self._last_rich_text_field.document, captured_doc)
				and _rich_text_url_key(self._last_rich_text_field.document[2]) == _rich_text_url_key(captured_doc[2])
			):
				preferred_rt = (
					self._last_rich_text_field.node.target_id,
					self._last_rich_text_field.node.backend_node_id,
				)
			elif captured_doc is not None:
				self._last_rich_text_field = None
				self._last_rich_text_format = None
		try:
			if preferred_rt is not None:
				obs = await state.observe(
					agent.browser_session, browser_state_summary, self.settings, self.step, preferred_rich_text=preferred_rt
				)
			else:
				obs = await state.observe(agent.browser_session, browser_state_summary, self.settings, self.step)
		except Exception as exc:
			self._emit_result()
			return await self._handback_after_drain(
				run, ('unsupported_page', f'Could not observe the current page: {type(exc).__name__}'), None
			)
		if (self.input_views.planner or self.input_views.jev) and not obs.state_error:
			self.component_facts = components.relations(
				browser_state_summary.dom_state.selector_map,
				controls=(*obs.candidates.get('CLICK', []), *obs.candidates.get('TYPE_TEXT', [])),
			)
		previous = self.last_observation
		self.last_observation = obs
		self.observations = [*self.observations[-11:], obs]
		key = self._evidence_key = state.evidence_key(obs)
		self._progress_state_key = state.progress_state_key(obs) if not obs.state_error else None
		self._subgoal_progress_key = state.subgoal_progress_key(obs) if not obs.state_error else None
		if browser_state_summary.jev_alignment_drift and browser_state_summary.jev_alignment_drift.get('unmasked_numeric_drift'):
			run.ambient_numeric_drift = True
		if not obs.state_error:
			sensitive = collect_sensitive_data_values(self.agent.sensitive_data or {})
			context = self.planner_context
			before = set(run.new_text) if context else None
			_track_progress(run, redact_sensitive_string(obs.visible_text, sensitive))
			if context and before is not None:
				context.latest_new_text = (self.step, set(run.new_text) - before)
			if run.start_editor_format is None and not run.executed_actions:
				run.start_editor_format = obs.editor_format or ''
			if run.start_progress_state is None and not run.executed_actions:
				run.start_progress_state = self._progress_state_key
			if run.start_subgoal_progress_state is None and not run.executed_actions:
				run.start_subgoal_progress_state = self._subgoal_progress_key
				if self._last_handback_state is not None and obs.url:
					prev_url, prev_progress, prev_subgoal = self._last_handback_state
					if (
						rules.document_key(obs.url) == prev_url
						and self._progress_state_key == prev_progress
						and self._subgoal_progress_key != prev_subgoal
					):
						run.ambient_numeric_drift = True
					self._last_handback_state = None
		if not obs.state_error and key not in self._seen_evidence:
			self._seen_evidence.add(key)
			run.new_evidence = True
		await self._complete_record(run, obs, browser_state_summary, previous)
		reverted_inputs = await self._check_reverted_dates(browser_state_summary)
		if reverted_inputs:
			run.applied = any(action.applied for action in run.executed_actions)
			detail = 'The page reverted the entered date in: ' + ', '.join(reverted_inputs)
			return await self._handback_after_drain(run, ('action_error', detail), obs, reverted_inputs=reverted_inputs)
		if (scroll := obs.scroll_observation) and scroll.page_suppressed:
			self.trace.write(
				'scroll_page_suppressed',
				self.step,
				run_id=run.id,
				reason='root_locked_without_center_scroll',
				overflow_y=scroll.root_overflow_y,
				root_y=scroll.root_y,
			)
		stop = self._precheck(run, obs)
		if stop:
			if stop[0] == 'unsupported_page' and browser_state_summary.screenshot is None and self._vision_wanted(run):
				self.trace.write('vision_unavailable', self.step, run_id=run.id, vision_trigger=run.vision_source)
			attempts = (
				browser_state_summary.alignment_attempts
				if stop[0] == 'unsupported_page' and isinstance(browser_state_summary, state.UnalignedState)
				else None
			)
			return await self._handback_after_drain(run, stop, obs, alignment_attempts=attempts)
		verification_stalled = self._verification_stalled(run, key)

		if self.skills:
			run.skill_context = self.skills.stage(run, obs)
		registered = set(agent.tools.registry.registry.actions)
		research = self.captures.research_state(
			obs,
			run.id,
			first_capture=self._first_capture if self._task_scoped_captures() else None,
			collected_objects=self.evidence_ledger.summary_for_system1() if self.wave4_collection else None,
		)
		enter_field = self._enter_field(browser_state_summary, obs)
		clicks, pruning_stats = await pruning.prune_click_targets(
			agent.browser_session,
			browser_state_summary,
			obs,
			self.settings.max_candidates,
			enabled=self.settings.effective_candidate_pipeline == 'extended',
			budget_ms=self.settings.pruning_budget_ms,
			goal_terms=decision.subgoal_terms(run),
		)
		# Pruning narrows offered choices. Scope and action-risk checks still need the whole observed form.
		clicks = clicks + decision.matching_offscreen_clicks(obs, run)
		if self._dead_click is not None:
			dead_doc, dead_prog, dead_scope = self._dead_click
			if (
				self._dead_click_ttl > 0
				and obs.url
				and not obs.state_error
				and obs.editor_format_node is None
				and rules.document_key(obs.url) == dead_doc
				and self._progress_state_key == dead_prog
			):
				self._dead_click_ttl -= 1
				filtered = [
					c
					for c in clicks
					if c.index is None
					or (node := browser_state_summary.dom_state.selector_map.get(c.index)) is None
					or (str(node.target_id), str(node.frame_id), node.backend_node_id) != dead_scope
				]
				if 0 < len(filtered) < len(clicks):
					self.trace.write(
						'dead_control_suppressed',
						self.step,
						run_id=run.id,
						backend_node_id=dead_scope[2],
						clicks_before=len(clicks),
						clicks_after=len(filtered),
					)
					clicks = filtered
			else:
				self._dead_click_ttl = 0
			if self._dead_click_ttl <= 0:
				self._dead_click = None
		candidate_obs = obs.model_copy(update={'candidates': {**obs.candidates, 'CLICK': clicks}})
		offered = decision.offered_operations(
			candidate_obs,
			run,
			registered,
			self.settings.checks,
			collect_available=bool(research and research['collect_available']),
			enter_field=enter_field,
		)
		image = None
		if self._vision_wanted(run):
			image = await self._prepare_image(browser_state_summary, obs, run)
		newly_appeared = _newly_appeared_click_keys(previous, obs, run)
		size_error: Stop = ('state_too_large', 'The page is too large for one System1 request.')
		maximum = self.settings.max_candidates
		include_operation_href = True
		while True:
			vision_active = image is not None
			selected_targets = decision.select_targets(
				candidate_obs, run, offered, registered, maximum, newly_appeared_keys=newly_appeared, vision=vision_active
			)
			request = self._system1_request(
				run,
				obs,
				agent.task,
				registered,
				offered,
				research,
				image,
				selected_targets,
				pruning_stats,
				enter_field,
				include_operation_href=include_operation_href,
			)
			limit = min(MAX_REQUEST_CHARS, _VISION_REQUEST_CHAR_BUDGET) if vision_active else MAX_REQUEST_CHARS
			if request.stats['request_chars'] <= limit:
				break
			if include_operation_href and any(
				c.kind != 'tab' and c.href for op in ('CLICK', 'TYPE_TEXT', 'SELECT') for c in selected_targets.get(op, ())
			):
				include_operation_href = False
				request = self._system1_request(
					run,
					obs,
					agent.task,
					registered,
					offered,
					research,
					image,
					selected_targets,
					pruning_stats,
					enter_field,
					include_operation_href=False,
				)
				if request.stats['request_chars'] <= limit:
					break
			actual_max = min(
				maximum,
				max(
					(len(decision._targets(candidate_obs, op, registered)) for op in offered if op in decision.TARGET_OPERATIONS),
					default=0,
				),
			)
			best: tuple[dict[str, list[Candidate]], _System1Request] | None = None
			if actual_max > 1:
				lo, hi = 1, actual_max - 1
				while lo <= hi:
					mid = (lo + hi) // 2
					cand_targets = decision.select_targets(
						candidate_obs, run, offered, registered, mid, newly_appeared_keys=newly_appeared, vision=vision_active
					)
					cand_request = self._system1_request(
						run,
						obs,
						agent.task,
						registered,
						offered,
						research,
						image,
						cand_targets,
						pruning_stats,
						enter_field,
						include_operation_href=include_operation_href,
					)
					if cand_request.stats['request_chars'] <= limit:
						best = (cand_targets, cand_request)
						lo = mid + 1
					else:
						hi = mid - 1
			if best is not None:
				selected_targets, request = best
				break
			if image is not None:
				self.trace.write('vision_unavailable', self.step, run_id=run.id, detail='image request too large')
				image = None
				include_operation_href = True
				maximum = self.settings.max_candidates
				continue
			return await self._handback_after_drain(run, size_error, obs)

		self._audit_candidates(obs, candidate_obs, offered, selected_targets, registered, browser_state_summary, run)
		if self.skills:
			self.trace.write(
				'skill_stage',
				self.step,
				run_id=run.id,
				sections=list(run.skill_context),
				chars=sum(map(len, run.skill_context.values())),
			)
		self.usage.roles['system1'].decisions += 1
		run.decisions += 1
		initial_stats = request.stats.copy()
		reply = await self._ask_once(request)
		rejected = image_rejection_status(request.stats['attempts']) if reply is None and image is not None else None
		if rejected is not None:
			self._disable_vision(run, rejected)
			request.stats['outcome'] = 'vision_rejected'
			self._record_decision(request, None)
			request = self._system1_request(
				run,
				obs,
				agent.task,
				registered,
				offered,
				research,
				None,
				selected_targets,
				pruning_stats,
				enter_field,
				include_operation_href=include_operation_href,
			)
			request.stats['fallback_from'] = 'vision_rejected'
			request.stats['decision_attempt'] += 1
			if request.stats['request_chars'] > MAX_REQUEST_CHARS:
				return await self._handback_after_drain(run, size_error, obs)
			initial_stats = request.stats.copy()
			reply = await self._ask_once(request)

		stats = request.stats
		if reply is None:
			detail = f'The System1 request failed: {stats["error"]}'
			if rejected is not None:
				detail += (
					f' Jev rejected the image as too large (HTTP {rejected}), and the text-only retry also failed.'
					if rejected in REQUEST_SCOPED_IMAGE_REJECTIONS
					else f' Screenshots were disabled after Jev rejected an image (HTTP {rejected}).'
				)
			self._record_decision(request, None)
			return await self._handback_after_drain(run, ('system1_error', detail), obs)
		choice, text, stop = await self._assess_reply(run, obs, request, reply, enter_field)
		if (
			stop is not None
			and stop[0] == 'low_confidence'
			and choice is not None
			and request.image is None
			and key not in self._confidence_rechecked
			and browser_state_summary.jev_viewport is not None
		):
			reviewed = await self._recheck_confidence(
				run, obs, browser_state_summary, request, reply, choice, enter_field, initial_stats
			)
			if reviewed is not None:
				request, reply, choice, obs, stop = reviewed
				stats = request.stats
				if stop is None:
					stop, text = await self._check_before_dispatch(run, obs, request, reply, choice)

		stop = self._stop_for_repeated_verification(verification_stalled, stop, choice) or stop
		if stop:
			self._reviewed_click = None
			if request.stats['outcome'] != 'recheck':
				self._record_decision(request, reply)
			navigation = (
				decision.navigation_options(reply, request.questions, obs)
				if stop[0] in {'low_confidence', 'verification_stalled'}
				and choice
				and choice.operation == 'CLICK'
				and reply.has_probabilities
				else None
			)
			return await self._handback_after_drain(run, stop, obs, choice, navigation=navigation)
		assert choice is not None
		target = choice.target
		append = decision.resolve_text_mode(run.params.text_mode, target) == 'append'
		if (
			not append
			and choice.operation == 'TYPE_TEXT'
			and target is not None
			and target.rich_text
			and run.params.text_mode == 'replace'
			and any(
				prev.operation == 'TYPE_TEXT'
				and prev.target_key == target.key
				and prev.verified is True
				and prev.bu_action.get('input', {}).get('clear') is True
				and prev.text != text
				for prev in run.executed_actions
			)
		):
			append = True
		bu_action = decision.to_bu_action(choice.operation, target, text, append=append)
		action = agent.ActionModel.model_validate(bu_action)
		output = agent.AgentOutput(
			thinking=None,
			evaluation_previous_goal=None,
			next_goal=run.params.objective,
			memory=decision.memory_line(
				run.id, choice.operation, target, text, choice.operation_probability, choice.target_probability
			),
			action=[action],
		)
		target_node = (
			browser_state_summary.dom_state.selector_map.get(target.index)
			if target and target.kind == 'element' and target.index is not None
			else None
		)
		record = ActionRecord(
			n=len(run.actions) + 1,
			step=self.step,
			run_id=run.id,
			operation=choice.operation,
			bu_action=bu_action,
			target_key=target.key if target else None,
			target_backend_node_id=target_node.backend_node_id if target_node is not None else None,
			target_node_scope=(
				(str(target_node.target_id), str(target_node.frame_id), target_node.backend_node_id)
				if target_node is not None
				else None
			),
			target_label=target.element()[:120] if target else None,
			text=text,
			fingerprint_before=obs.fingerprint,
			url_before=obs.url,
			state_before=self._evidence_key,
			progress_before=self._progress_state_key,
			subgoal_progress_before=self._subgoal_progress_key,
			target_signature=_intent_target(target),
		)
		run.actions.append(record)
		self.task_actions.append(record)
		self.pending_record = record
		self._record_target = target
		self._effect_basis = EffectBasis.capture(obs, browser_state_summary, target)
		self._source = 'system1'
		stats.update(outcome='execute', bu_action=bu_action)
		self._record_decision(request, reply)
		logger.info('System1 %s selected %s', run.id, output.memory)
		return RouteResult(model_output=output)

	def _record_decision(self, request: _System1Request, reply: System1Reply | None) -> None:
		stats = request.stats
		self.trace.write('system1_decision', self.step, **stats)
		self._record_candidate_details(request, reply)
		directory = self.agent.settings.save_conversation_path
		if not directory:
			return
		suffix = f'_{stats["outcome"]}' if stats['outcome'] in ('vision_rejected', 'recheck', 'recheck_unresolved') else ''
		path = Path(directory) / f'system1_{self.agent.id}_{self.step}{suffix}.json'
		path.parent.mkdir(parents=True, exist_ok=True)
		record = {
			'request': decision.request_body(
				request.state, request.wire_questions or request.questions, request.model, with_image=request.image is not None
			),
			'reply': reply.model_dump() if reply else None,
			'decision': {k: v for k, v in stats.items() if k != 'answers'},
		}
		if request.image is not None:
			jpeg = path.with_suffix('.jpg')
			jpeg.write_bytes(base64.b64decode(request.image.jpeg_b64, validate=True))
			record['request_images'] = {'page-screenshot': jpeg.name}
		path.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, default=str), encoding='utf-8')

	def last_step_was_discarded(self) -> bool:
		if self._source != 'system1' or self.active_run is None or not self.active_run.actions:
			return False
		last = self.active_run.actions[-1]
		return last.step == self.step and last.status == 'discarded'

	async def on_dispatch(self, agent: 'Agent') -> ActionResult | None:
		record = self.pending_record
		if self._source == 'system1' and record and record.step == self.step and record.status == 'predicted':
			if reviewed := self._reviewed_click:
				self._reviewed_click = None
				live = await state.click_location(agent.browser_session, reviewed.node, reviewed.document)
				if live != reviewed.location:
					record.status = 'discarded'
					record.error = 'The reviewed click target changed before dispatch. Observe the page again.'
					self._emit_result()
					return ActionResult(error=record.error)
			target = self._record_target
			if record.operation == 'CLICK' and target and target.kind == 'element' and target.index is not None:
				summary = self._routed_observation
				node = summary.dom_state.selector_map.get(target.index) if summary else None
				if node is not None:
					live = await state.live_click_name(
						agent.browser_session,
						node,
						prefer_title=(target.name_source == 'title'),
						name_source=target.name_source,
					)
					if live is not None:
						expected_name = target.name
						live_name = live
						if target.name_source == 'iframe_host':
							expected_name = '' if expected_name == 'iframe body' else expected_name.removesuffix(' (iframe body)')
							live_name = '' if live_name == 'iframe body' else live_name
							if not expected_name and not live_name:
								changed = False
							elif not expected_name:
								changed = len(_norm_click_name(live_name)) >= 2
							elif not live_name:
								changed = len(_norm_click_name(expected_name)) >= 2
							else:
								changed = _live_name_changed(expected_name, live_name, role=target.role)
						else:
							authoritative = target.name_source in {'aria-label', 'title', 'alt', 'value'} or (
								target.name_source == 'text' and not target.editable
							)
							if live_name == '':
								changed = authoritative and len(_norm_click_name(expected_name)) >= 2
							else:
								changed = _live_name_changed(expected_name, live_name, role=target.role)
						if changed:
							secrets = collect_sensitive_data_values(self.agent.sensitive_data or {})
							drift: dict[str, Any] = {
								'run_id': record.run_id,
								'target_key': target.key,
								'role': target.role,
								'name_source': target.name_source,
								'expected_len': len(expected_name),
								'live_len': len(live_name),
							}
							if not secrets:
								drift['expected'] = expected_name[:120]
								drift['live'] = live_name[:120]
							self.trace.write('click_name_drift', self.step, **drift)
							record.status = 'discarded'
							record.error = 'The click target text changed before dispatch. Observe the page again.'
							self._emit_result()
							return ActionResult(error=record.error)
			if record.operation == 'PRESS_ENTER':
				typed = self._typed_field
				if typed is None or not await state.still_focused(agent.browser_session, typed.node, typed.document):
					self._typed_field = None
					record.status = 'discarded'
					record.error = 'The typed field no longer has verified focus. Observe the page again before pressing Enter.'
					self._emit_result()
					return ActionResult(error=record.error)
			self._typed_field = None
			record.status = 'dispatched'
		return None

	def on_dispatch_error(self, agent: 'Agent', error: BaseException):
		self._selected_field = None
		record = self.pending_record
		if self._source != 'system1' or not record or record.step != self.step:
			return
		if record.status == 'dispatched':
			# This notification runs after the tools.act boundary; even cancellation may follow a committed action.
			record.status = 'unknown'
			record.error = f'{type(error).__name__}: action was interrupted after dispatch'
		elif record.status == 'predicted':
			record.status = 'discarded'
			self._emit_result()

	async def on_executed(self, agent: 'Agent', results: list[ActionResult]):
		self._planner_page_action = False
		self._reusable_delegate_state = None
		if self._source == 'llm':
			output = agent.state.last_model_output
			if self.planner_context is not None:
				self.planner_context.commit(output, results)
			if self._finish_evidence is not None:
				self._finish_evidence.commit()
			executed_names: list[str] = []
			for i, result in enumerate(results):
				name = ''
				if output and i < len(output.action):
					name = next(iter(output.action[i].model_dump(exclude_unset=True)), '')
				if name:
					executed_names.append(name)
				if not result.error:
					self._handback_message = None
					if name and name not in {'delegate_subgoal', 'finish', 'done', *decision.SYSTEM1_INTERNAL_ACTIONS}:
						self._planner_page_action = True
						self._typed_field = None
						self._selected_field = None
						self._last_handback_state = None
						self._effect_basis = None
						self._effects.clear()
			if (
				self.settings.reuse_state_after_delegate
				and executed_names == ['delegate_subgoal']
				and len(results) == 1
				and not results[0].error
				and not self._last_delegate_navigated
				and self.active_run is not None
				and self._routed_observation is not None
				and not self._routed_observation.state_error
				and self._routed_observation.jev_viewport is not None
			):
				self._reusable_delegate_state = self._routed_observation
			self._last_delegate_navigated = False
			return
		record = self.pending_record
		if not record or record.step != self.step or record.status != 'dispatched':
			return
		if not results:
			record.status = 'unknown'
			record.error = 'The dispatched action returned no result'
			return
		result = results[-1]
		error = result.error
		name, args = next(iter(record.bu_action.items()))
		index = args.get('index')
		if (
			not error
			and name in ('click', 'input', 'select_dropdown')
			and (result.extracted_content or '').startswith(f'Element index {index} not available')
		):
			error = result.extracted_content
		if (
			not error
			and name == 'select_dropdown'
			and result.long_term_memory != f"Selected dropdown option '{args['text']}' at index {index}"
		):
			error = result.extracted_content or 'Dropdown selection failed'
		record.status = 'executed_failed' if error else 'executed_ok'
		record.error = error
		if (
			not error
			and record.operation == 'COLLECT'
			and isinstance(result.metadata, dict)
			and result.metadata.get('saved_new') is True
		):
			record.capture_saved = True
			# Saving a capture, like a delegation without navigation, does not operate the page.
			summary = self._routed_observation
			if (
				self.save_current
				and self.settings.reuse_state_after_delegate
				and summary
				and not summary.state_error
				and not summary.jev_alignment_drift
				and state.captured_document(summary)
			):
				self._reusable_delegate_state = replace(summary, screenshot=None)
		if error and record.operation == 'TYPE_TEXT':
			record.verified = False
		if not error and record.operation == 'TYPE_TEXT' and isinstance(index, int):
			document = state.captured_document(self._routed_observation)
			summary = self._routed_observation
			node = summary.dom_state.selector_map.get(index) if summary else None
			self._typed_field = _TypedField(document, node) if document is not None and node is not None else None
			if self._typed_field is not None and state.is_date_input(self._typed_field.node):
				await self._commit_typed_date(self._typed_field, record)
		if not error and record.operation == 'SELECT' and isinstance(index, int):
			document = state.captured_document(self._routed_observation)
			summary = self._routed_observation
			node = summary.dom_state.selector_map.get(index) if summary else None
			self._selected_field = _TypedField(document, node) if document is not None and node is not None else None
		if (
			not error
			and record.operation == 'CLICK'
			and self._record_target is not None
			and self._record_target.rich_text
			and isinstance(index, int)
		):
			document = state.captured_document(self._routed_observation)
			summary = self._routed_observation
			node = summary.dom_state.selector_map.get(index) if summary else None
			if document is not None and node is not None:
				self._last_rich_text_field = _TypedField(document, node)

	async def _commit_typed_date(self, field: _TypedField, record: ActionRecord) -> None:
		browser = self.agent.browser_session
		if not await state.commit_date_input(browser, field.node, field.document):
			record.status = 'executed_failed'
			record.verified = False
			record.error = 'The focused date input could not be committed.'
			return
		value = await state.typed_target_value(browser, field.node)
		target = self._record_target
		expected = (record.text or '').strip()
		if (
			not state.is_date_range_input(field.node)
			and expected
			and value is not None
			and value.strip() in {'', ((target.value if target is not None else None) or '').strip()}
			and value.strip() != expected
		):
			record.status = 'executed_failed'
			record.verified = False
			record.error = (
				'The date input reverted after commit/blur; check the required date format or select a day from the calendar.'
			)
			return
		if value is not None and target is not None:
			key = (field.node.frame_id, field.node.backend_node_id)
			self._date_inputs[key] = _TrackedDate(field, record, target.name, target.value or '', value)

	async def _check_reverted_dates(self, summary: BrowserStateSummary) -> list[str]:
		document = state.captured_document(summary)
		if document is None:
			return []
		reverted = []
		for key, tracked in list(self._date_inputs.items()):
			if tracked.field.document[:2] != document[:2]:
				del self._date_inputs[key]
				continue
			current = await state.typed_target_value(self.agent.browser_session, tracked.field.node)
			if current is not None and current != tracked.value and current in {'', tracked.initial}:
				tracked.action.verified = False
				tracked.action.applied = False
				tracked.action.field_value_changed = False
				label = f'[{tracked.label}]'
				reverted.append(label)
				self.trace.write(
					'date_input_reverted',
					self.step,
					run_id=tracked.action.run_id,
					action_n=tracked.action.n,
					verified=False,
					label=label,
				)
				del self._date_inputs[key]
		return reverted

	def _trace_reading(self, saved: Capture | None) -> None:
		if saved:
			self.trace.write(
				'capture',
				saved.step,
				capture_id=saved.id,
				url=saved.url,
				chars=len(saved.text),
				file=str(self.captures.path(saved)),
				summary_status=saved.summary_status,
				source='scroll_viewport',
				run_id=saved.run_id,
				scroll_start=saved.scroll_start,
			)

	async def _complete_record(
		self, run: SubgoalRun, obs: Observation, summary: BrowserStateSummary, previous: Observation | None
	):
		record = self.pending_record
		if not record:
			return
		target = self._record_target
		readback = None
		record.url_after = obs.url
		record.state_after = self._evidence_key if not obs.state_error else None
		record.progress_after = self._progress_state_key if not obs.state_error else None
		record.subgoal_progress_after = self._subgoal_progress_key if not obs.state_error else None
		if record.operation in ('SCROLL_UP', 'SCROLL_DOWN'):
			effect = state.scroll_effect(previous, obs, target)
			record.scroll_effect = effect
			record.page_changed = effect.page_changed
		else:
			record.page_changed = obs.fingerprint != record.fingerprint_before
		scroll_bound = False
		if (
			isinstance(run.params, SourceDelegateParams)
			and ((self.save_current and run.params.read_across_scroll) or (self.wave4_collection and run.params.collection_batch))
			and not self.agent.sensitive_data
			and record.status == 'executed_ok'
			and previous
			and previous.step == record.step
			and not previous.state_error
			and not obs.state_error
			and not summary.state_error
			and not summary.jev_alignment_drift
			and self._effect_basis
			and self._effect_basis.document
			and self._effect_basis.document == state.captured_document(summary)
			and self._routed_target == (obs.step, self._effect_basis.document[0])
			and previous.url == obs.url == summary.url == self._effect_basis.document[2]
			and rules.http_url(previous.url)
		):
			scroll = record.scroll_effect
			is_read_across = run.params.read_across_scroll
			skip_hub_scroll = bool(
				self.wave4_collection
				and run.params.collection_batch
				and not is_read_across
				and run.batch_hub_url
				and previous.url == run.batch_hub_url
				and self.evidence_ledger.revision_for(previous.url)[1] > 0
			)
			if (
				not skip_hub_scroll
				and scroll
				and scroll.measurable
				and scroll.page_changed
				and not scroll.url_changed
				and scroll.target_key
			):
				saved = self.captures.retain_scroll(run.id, scroll.target_key, previous, obs)
				self._trace_reading(saved)
				scroll_bound = self._bind_evidence(saved, 'scroll')
			elif record.operation == 'COLLECT':
				self.captures.continue_reading(run.id, previous, obs)
		if (
			self.wave4_collection
			and isinstance(run.params, SourceDelegateParams)
			and run.params.collection_batch
			and not self.agent.sensitive_data
			and previous
			and previous.step == record.step
			and not previous.state_error
		):
			obj_key_before, rev_before = self.evidence_ledger.revision_for(previous.url)
			pre_leave_bound = False
			doc_after = state.captured_document(summary)
			left_page = bool(
				record.status == 'executed_ok'
				and record.operation in ('CLICK', 'GO_BACK', 'SWITCH_TAB')
				and (
					obs.url != previous.url
					or record.operation == 'SWITCH_TAB'
					or (
						self._effect_basis
						and self._effect_basis.document
						and doc_after
						and self._effect_basis.document != doc_after
					)
				)
			)
			if (
				left_page
				and rules.http_url(previous.url)
				and rules.content_lines(previous.visible_text)
				and previous.url != run.batch_hub_url
				and not self.captures.is_exact_url_covered(previous.url, previous.visible_text)
			):
				saved_prev = self.captures.add(
					run.id,
					previous.step,
					{'url': previous.url, 'title': previous.title, 'text': previous.visible_text, 'links': previous.links},
					summarize=False,
					observation=previous,
				)
				preview = ' '.join(rules.content_lines(saved_prev.text))[:300]
				if preview:
					saved_prev.summary = preview
					self.captures.write(saved_prev)
				run.new_evidence = True
				pre_leave_bound = self._bind_evidence(saved_prev, 'pre_leave')
				self.trace.write(
					'capture',
					previous.step,
					capture_id=saved_prev.id,
					url=saved_prev.url,
					chars=len(saved_prev.text),
					file=str(self.captures.path(saved_prev)),
					summary_status=saved_prev.summary_status,
					source='collection_batch_pre_leave',
					run_id=run.id,
				)
			_, rev_after = self.evidence_ledger.revision_for(previous.url)
			if (
				not record.page_changed
				and obs.url == previous.url
				and not pre_leave_bound
				and not scroll_bound
				and not record.capture_saved
			):
				req_sig = ' '.join(run.params.objective.split())[:80]
				route = f'{record.operation}:{record.target_key or record.url_after or ""}'
				visit_key = (obj_key_before, req_sig, rev_before, route)
				count = run.batch_route_visits.get(visit_key, 0) + 1
				run.batch_route_visits[visit_key] = count
				if count >= 2 and rev_after == rev_before:
					run.batch_stalled_detail = (
						f'Collection batch revisited {obj_key_before} via {route} without new evidence (rev={rev_before}).'
					)
		if record.operation == 'SELECT' and target and target.index is not None and record.status == 'executed_ok':
			selected_field = self._selected_field
			self._selected_field = None
			node = None
			same_select_doc = False
			if selected_field is not None:
				captured = state.captured_document(summary)
				same_select_doc = (
					state.same_document_instance(selected_field.document, captured)
					if captured is not None
					else await state.same_live_document(self.agent.browser_session, selected_field.document)
				)
				if same_select_doc:
					node = selected_field.node
			elif rules.document_key(obs.url) == rules.document_key(record.url_before):
				node = summary.dom_state.selector_map.get(target.index)
				same_select_doc = node is not None
			if node is not None and same_select_doc:
				# state.selected_option(..., live=True) already waits on the JS timer queue (100ms) for rollbacks.
				current = await state.selected_option(self.agent.browser_session, node, live=True, include_value=True)
				if current is not None:
					n = int(target.key.rsplit(':', 1)[1])
					readback = current[1]
					record.verified = current[0] == n and current[1] == target.option_text
					record.field_value_changed = record.verified and not target.states.get('selected', False)
					if not record.verified:
						record.status = 'executed_failed'
						record.error = f'The page did not keep option {n} "{target.option_text}"; current: {current[:2]}.'
		if record.operation == 'TYPE_TEXT' and record.status == 'executed_ok' and self.settings.verify_typed_text:
			field = self._typed_field
			actual = None
			if field:
				captured = state.captured_document(summary)
				same_doc = (
					state.same_document_instance(field.document, captured)
					if captured is not None
					else await state.same_live_document(self.agent.browser_session, field.document)
				)
				if same_doc:
					actual = await state.typed_target_value(self.agent.browser_session, field.node)
					if target is not None and target.input_type != 'password':
						readback = actual
					if target is not None and target.rich_text:
						self._last_rich_text_field = field

			def normalized_value(value: str) -> str:
				return ' '.join(re.sub(r'[\u200b-\u200d\ufeff]', '', value).split())

			input_args = next(iter(record.bu_action.values()))
			expected = normalized_value(input_args['text'])
			current = normalized_value(actual) if actual is not None else None
			replace = input_args['clear']
			navigated = bool(
				obs.url and not obs.state_error and rules.document_key(obs.url) != rules.document_key(record.url_before)
			)
			if not navigated and (current is not None or not obs.state_error):
				if replace or not expected:
					record.verified = current == expected
				else:
					record.verified = current is not None and expected in current
				if current is not None and target is not None:
					prev_norm = normalized_value(target.value or '')
					if len(prev_norm) >= 118 and current.startswith(prev_norm):
						record.field_value_changed = obs.fingerprint != record.fingerprint_before
					else:
						record.field_value_changed = current != prev_norm
			if record.verified is False:
				record.status = 'executed_failed'
				record.error = (
					'The target did not keep the requested replacement value.'
					if replace and current is not None
					else 'typed text not found in the target'
				)
				self._typed_field = None
		changes = (
			record.operation in ('TYPE_TEXT', 'SELECT', 'PRESS_ENTER')
			or (record.operation == 'COLLECT' and record.capture_saved)
			or (record.operation == 'CLICK' and target and target.kind == 'element' and not target.editable)
		)
		record.applied = record.status == 'executed_ok' and bool(changes)
		run.applied = run.applied or record.applied
		if record.executed and record.operation not in ('WAIT', 'COLLECT'):
			unchanged = record.page_changed is False
			if (
				previous is not None
				and not obs.state_error
				and not previous.state_error
				and (
					_can_check_scroll_content(record.scroll_effect, previous, obs, down=record.operation == 'SCROLL_DOWN')
					if record.scroll_effect is not None
					else not (target and _INCREMENT_CONTROL.search(target.name))
				)
			):
				page_number_changed = bool(
					target
					and _PAGE_NUMBER_CONTROL.search(target.name.strip())
					and record.subgoal_progress_before is not None
					and record.subgoal_progress_after is not None
					and record.subgoal_progress_before != record.subgoal_progress_after
				)
				unchanged = not page_number_changed and (
					state.meaningful_fingerprint(previous) == state.meaningful_fingerprint(obs)
				)
				if unchanged and record.status == 'executed_ok':
					await asyncio.sleep(0.25)
					fresh = await self._read_viewport_text(self.agent.browser_session)
					if fresh.get('url'):
						obs_text = (summary.jev_viewport or {}).get('text', obs.visible_text)
						fresh_text = fresh.get('text', '')
						unchanged = fresh['url'] == obs.url and state.progress_lines(fresh_text) == state.progress_lines(obs_text)
						if unchanged and state.subgoal_progress_lines(fresh_text) != state.subgoal_progress_lines(obs_text):
							run.ambient_numeric_drift = True
					elif record.scroll_effect is not None:
						unchanged = False
				if unchanged and record.scroll_effect is not None:
					record.page_changed = False
			record.stalled_click = bool(
				record.operation == 'CLICK'
				and record.status == 'executed_ok'
				and unchanged
				and previous is not None
				and not (target is None or _INCREMENT_CONTROL.search(target.name))
				and record.url_after == record.url_before
				and abs(obs.scroll['y'] - previous.scroll['y']) < 5
			)
			run.no_effect_streak = run.no_effect_streak + 1 if unchanged else 0
		if record.executed:
			self._effects[record.n] = observed_effect(record, self._effect_basis, obs, summary, readback)
		if record.executed and (
			record.page_changed is True
			or (
				record.progress_before is not None
				and record.progress_after is not None
				and record.progress_before != record.progress_after
			)
			or record.operation in ('WAIT', 'SCROLL_UP', 'SCROLL_DOWN', 'TYPE_TEXT', 'SELECT')
		):
			self._dead_click = None
			self._dead_click_ttl = 0
		self._emit_result()

	def _emit_result(self):
		record = self.pending_record
		if record:
			fields = record.model_dump(
				include={
					'run_id',
					'n',
					'operation',
					'target_label',
					'status',
					'error',
					'page_changed',
					'url_after',
					'verified',
					'applied',
				}
			)
			if record.executed and record.operation in ('SCROLL_UP', 'SCROLL_DOWN'):
				fields['scroll_effect'] = (record.scroll_effect or ScrollEffect(target_key=record.target_key)).model_dump()
			if record.executed:
				fields['observed_effect'] = self._effects.get(record.n, {})
			self._effect_basis = None
			self.trace.write('action_result', self.step, record_step=record.step, **fields)
		self.pending_record = None
		self._record_target = None

	def _answer_time_left(self) -> float | None:
		remaining = self._time_remaining()
		# The benchmark still needs time to publish the result after the answer is returned.
		return None if remaining is None else max(0, remaining - 1)

	def _build_final_browser_observation(
		self,
		agent: 'Agent',
		step_number: int,
		expected_url: str,
	) -> tuple[str | None, FinalBrowserObservation | None]:
		observation = self._routed_observation
		if (
			observation is None
			or self._routed_target is None
			or self._routed_target[0] != step_number
			or not observation.url
			or (expected_url and observation.url != expected_url)
			or observation.state_error
		):
			return None, None
		# The planner's browser observation can contain rendered DOM outside the last viewport.
		# Preserve the observation that supported its decision, with the same size bound and redaction.
		dom_text = observation.dom_state.llm_representation(include_attributes=agent.settings.include_attributes)
		dom_text = dom_text[: agent.settings.max_clickable_elements_length]
		if agent.sensitive_data:
			dom_text = redact_sensitive_string(dom_text, collect_sensitive_data_values(agent.sensitive_data))
		if not dom_text:
			return None, None
		viewport = observation.jev_viewport or {}
		target_id = viewport.get('target_id')
		document = viewport.get('document')
		final_obs = None
		if (
			target_id
			and self._routed_target[1] == target_id
			and viewport.get('url') == observation.url
			and (type(document) is int or type(document) is float)
		):
			final_obs = FinalBrowserObservation(
				url=observation.url,
				step=step_number,
				target_id=target_id,
				source_document=document,
				dom_text=dom_text,
				alignment_drift=dict(observation.jev_alignment_drift) if observation.jev_alignment_drift else None,
				captured_at=time(),
			)
		return dom_text, final_obs

	def _trace_finish_urls(self, step: int, answer: str, records: Sequence[Capture]) -> None:
		observed = {record.url for record in records}
		observed.update(link['url'] for record in records for link in record.links)
		obs_start = self._task_observation_start()
		for obs in self.observations:
			if not obs.state_error and obs.step >= obs_start:
				observed.add(obs.url)
				observed.update(link['url'] for link in obs.links)
		summary = self._routed_observation
		if (
			summary
			and self._routed_target
			and self._routed_target[0] == step
			and not summary.state_error
			and not summary.jev_alignment_drift
		):
			observed.add(summary.url)
			observed.update(link['url'] for link in (summary.jev_viewport or {}).get('links', []))
		self.trace.write('finish_answer_urls', step, **answer_url_counts(answer, observed))

	async def finalize_if_done(self, agent: 'Agent'):
		async with self._finalize_lock:
			await self._finalize_current(agent)

	async def _finalize_current(self, agent: 'Agent'):
		if not agent.history.history:
			return
		item = agent.history.history[-1]
		if not item.metadata or item.metadata.step_number == self.finalized_step or not item.result or not item.model_output:
			return
		result = item.result[-1]
		if not result.is_done or len(item.result) > len(item.model_output.action):
			return
		last = item.model_output.action[len(item.result) - 1].model_dump(exclude_unset=True)
		if 'finish' in last:
			trigger = 'finish'
		elif (
			'done' in last
			and self.settings.mode == 'collaborative'
			and self.captures.records
			and agent.output_model_schema is None
		):
			trigger = 'done_rewrite'
		elif 'done' in last:
			# Preserve rendered DOM provenance for downstream evaluators even when answer helper is skipped.
			_, final_obs = self._build_final_browser_observation(agent, item.metadata.step_number, item.state.url)
			if final_obs is not None:
				self.final_browser_observation = final_obs
			self.finalized_step = item.metadata.step_number
			return
		else:
			return
		evidence = self._finish_evidence if trigger == 'finish' else None
		if evidence is not None:
			finish = last['finish']
			step = item.metadata.step_number
			records = self.captures.records[self._capture_start() :]
			pages = {r.id: r.url for r in records}
			links = {}
			current = None
			if has_finish_refs(finish.get('answer') or ''):
				current = evidence.saved_current(records, step, save_requested=bool(finish.get('save_current')))
				if self.save_current:
					links = {key: link for r in records for key, link in r.answer_links().items()}
			if step == self._truncated_finish_step:
				direct, draft_route = None, 'truncated'
			else:
				direct, draft_route = checked_finish_answer(finish, pages, links, current)
			self.trace.write('finish_answer', step, route=draft_route, partial=result.success is False)
			if direct is not None or (not result.success and not records):
				_, final_obs = self._build_final_browser_observation(agent, step, item.state.url)
				if final_obs is not None:
					self.final_browser_observation = final_obs
				if direct is not None:
					result.extracted_content = direct
					self._trace_finish_urls(step, direct, records)
				elif result.extracted_content:
					result.extracted_content = scrub_finish_refs(result.extracted_content)
				if agent.state.last_result and agent.state.last_result[-1].is_done:
					agent.state.last_result[-1].extracted_content = result.extracted_content
				self.finalized_step = step
				self.trace.write(
					'final_answer',
					step,
					trigger=trigger,
					ok=True,
					chars=len(result.extracted_content or ''),
					error=None,
					last_page_url=item.state.url,
				)
				return
		await self._drain_summary_tasks(timeout=self._answer_time_left())
		last_page = {'url': item.state.url, 'title': item.state.title, 'text': ''}
		try:
			async with asyncio.timeout(self._answer_time_left()):
				page = await self._read_viewport_text(agent.browser_session)
			focus = agent.browser_session.agent_focus_target_id
			target_matches = not self._routed_target or self._routed_target == (item.metadata.step_number, focus)
			if not last_page['url'] and focus and self._routed_target == (item.metadata.step_number, focus):
				# A newly focused tab can have an empty cached target URL while its live document is ready.
				last_page.update(url=page['url'], title=page['title'])
			if target_matches and page['url'] == last_page['url']:
				last_page['text'] = decision.page_text(page['text'], PAGE_TEXT_LIMIT)
		except Exception:
			logger.debug('Unable to read the final page', exc_info=True)
		reason = result.extracted_content or result.long_term_memory or ''
		dom_text, final_obs = self._build_final_browser_observation(agent, item.metadata.step_number, last_page['url'])
		if final_obs is not None:
			self.final_browser_observation = final_obs
		recent = []
		seen_urls = set()
		remaining = 12_000
		obs_start = self._task_observation_start()
		for obs in reversed(self.observations):
			if obs.step < obs_start:
				break
			if obs.state_error or not obs.visible_text or (url := rules.document_key(obs.url)) in seen_urls:
				continue
			text = obs.visible_text[: min(3_000, remaining)]
			recent.append({'url': obs.url, 'title': obs.title, 'text': text})
			seen_urls.add(url)
			remaining -= len(text)
			if not remaining:
				break
		answer_records = self.captures.records[self._capture_start() :]
		action_history = [decision.action_state(a, include_run=True) for a in self._task_scoped_actions() if a.executed]
		if self._planner_actions:
			action_history.extend(self._planner_actions)
		payload = {
			'original_goal': agent.task,
			'collected_pages': [r.model_dump(include={'id', 'url', 'title', 'text', 'summary'}) for r in answer_records],
			'action_history': action_history,
			'observation_history': list(reversed(recent)),
			'last_page': last_page,
			'completion_review': {'success': result.success, 'reason': reason},
		}
		answer_links: dict[str, dict[str, str]] = {}
		if self.save_current:
			for saved_page, capture in zip(payload['collected_pages'], answer_records, strict=True):
				if capture.scroll_start is not None:
					saved_page.update(run_id=capture.run_id, scroll_start=capture.scroll_start, step=capture.step)
				if self.settings.answer_prompt:
					continue
				links = capture.answer_links()
				if links:
					saved_page['link_refs'] = {ref: link['text'] for ref, link in links.items()}
					answer_links.update(links)
		if dom_text and self._routed_observation is not None:
			final_payload: dict[str, Any] = {
				'url': self._routed_observation.url,
				'title': self._routed_observation.title,
				'step': item.metadata.step_number,
				'dom_text': dom_text,
			}
			if self._routed_observation.jev_alignment_drift:
				final_payload['alignment_drift'] = dict(self._routed_observation.jev_alignment_drift)
			payload['final_browser_observation'] = final_payload
		error = None
		answer_budget = asyncio.timeout(self._answer_time_left())
		try:
			async with answer_budget:
				if evidence is not None:
					answer = await self.helpers.answer(payload, links=answer_links, single_attempt=True)
					if current is None and has_finish_refs(answer):
						current = evidence.saved_current(records, step, save_requested=bool(finish.get('save_current')))
					direct, route = checked_finish_answer({'answer': answer}, pages, answer_links, current)
					if direct is None:
						raise ValueError(route)
					result.extracted_content = direct
					self._trace_finish_urls(step, direct, records)
					if field := required_answer_gap(agent.task, direct):
						result.success = False
						result.metadata = dict(result.metadata or {}, finish_status='partial')
						self.trace.write('finish_gap', step, outcome='partial_answer', field=field)
				elif answer_links:
					result.extracted_content = await self.helpers.answer(payload, links=answer_links)
				else:
					result.extracted_content = await self.helpers.answer(payload)
		except Exception as exc:
			if evidence is not None:
				error = 'time_budget' if answer_budget.expired() else type(exc).__name__
				result.success = False
				result.metadata = dict(result.metadata or {}, finish_status='partial')
				result.extracted_content = f'{scrub_finish_refs(reason)}\nFinal answer could not be generated.'
			elif answer_budget.expired():
				error = 'time_budget'
				result.extracted_content = reason
			else:
				error = type(exc).__name__
				if result.success and reason.strip():
					result.extracted_content = reason
				else:
					result.success = False
					result.extracted_content = f'Final answer could not be generated ({error}). Planner reason: {reason}'
		if agent.state.last_result and agent.state.last_result[-1].is_done:
			agent.state.last_result[-1].extracted_content = result.extracted_content
			agent.state.last_result[-1].success = result.success
			if evidence is not None:
				agent.state.last_result[-1].metadata = result.metadata
		self.finalized_step = item.metadata.step_number
		self.trace.write(
			'final_answer',
			item.metadata.step_number,
			trigger=trigger,
			ok=error is None,
			chars=len(result.extracted_content),
			error=error,
			last_page_url=last_page['url'],
		)

	async def aclose(self):
		if self._closed:
			return
		self._closed = True
		try:
			await self._drain_summary_tasks(timeout=10.0, cancel_remaining=True)
			if self._candidate_probe is not None:
				with suppress(asyncio.CancelledError, OSError):
					await self._candidate_probe
			await self.backend.aclose()
		finally:
			if self.pending_record:
				if self.pending_record.status == 'predicted':
					self.pending_record.status = 'discarded'
				elif self.pending_record.status == 'dispatched':
					self.pending_record.status = 'unknown'
				self._emit_result()
			await self.usage.sync_other(self.step)
			roles = self.usage_by_role()
			costs = [r['cost_usd'] for r in roles.values()]
			self.trace.write(
				'usage_summary', self.step, roles=roles, total_cost_usd=sum(costs) if all(c is not None for c in costs) else None
			)
