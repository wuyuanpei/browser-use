"""Public Jev configuration and shared decision, observation, and execution records."""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SkipValidation, field_validator, model_validator
from pydantic_core import PydanticCustomError

from browser_use.dom.views import EnhancedDOMTreeNode
from browser_use.llm.base import BaseChatModel

logger = logging.getLogger(__name__)

PAGE_TEXT_LIMIT = 6_000
VISIBLE_TEXT_LIMIT = 50_000
MAX_REQUEST_CHARS = 120_000
ELEMENT_TEXT_LIMIT = 300
SEGMENT_ACTIONS_LIMIT = 30
TASK_ACTIONS_LIMIT = 10
REPEAT_WINDOW = 8
REPEAT_LIMIT = 3
LOOP_CYCLE_REPEATS = 3
LOOP_MAX_PERIOD = 3
LOOP_REPEAT_CLICK = 4
LOOP_REPEAT_TYPE = 3
NEW_TEXT_MAX_LINES = 8
NEW_TEXT_MAX_CHARS = 600
NO_EFFECT_LIMIT = 2
NO_PROGRESS_FINISH_LIMIT = 6
NO_ACTION_HANDBACK_LIMIT = 2
SCROLL_PAGES = 0.8
WAIT_SECONDS = 2
CONSECUTIVE_WAIT_LIMIT = 2
JEV_RETRY_DELAYS = (0.5, 1.0)
JEV_INPUT_USD_PER_MTOK = 0.042
MAX_CHOICE_OPTIONS = 255
TEXT_VALUE_LIMIT = 2_000
SUMMARY_LIMIT = 400
ANSWER_LIMIT = 12_000
LINKS_LIMIT_CHARS = 6_000
RISK_PAGE_TEXT_LIMIT = 1_500
SUBGOAL_FIELD_LIMITS = {
	'objective': 500,
	'completion': 500,
	'reason': 1_000,
	'inputs': 1_000,
	'review_note': 300,
	'screenshot_reason': 300,
}
DEFAULT_SCREENSHOT_REASON = 'Planner requested the image without a specific reason.'


class JevModel(BaseModel):
	model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True, hide_input_in_errors=True)


CheckMode = Literal['enforce', 'record', 'off']
CheckName = Literal['risky_action', 'submit', 'completion', 'confidence', 'scope', 'snapshot_alignment']


class JevChecks(JevModel):
	default: CheckMode = 'record'
	risky_action: CheckMode | None = None
	submit: CheckMode | None = None
	completion: CheckMode | None = None
	confidence: CheckMode | None = None
	scope: CheckMode | None = None
	snapshot_alignment: CheckMode | None = None

	def mode(self, name: CheckName) -> CheckMode:
		value = getattr(self, name)
		return self.default if value is None else value


def _parse_checks(value: Any) -> Any:
	return {'default': value} if isinstance(value, str) else value


def ignore_legacy_vision_escalation(data: Any) -> Any:
	if isinstance(data, Mapping) and 'vision_escalation' in data:
		logger.warning('Ignoring removed vision_escalation setting.')
		data = dict(data)
		data.pop('vision_escalation')
	return data


CandidatePipeline = Literal['pr5', 'extended']
EffectiveCandidatePipeline = Literal['pr5', 'extended', 'pr5_with_regions']


def resolve_candidate_pipeline(requested: CandidatePipeline | None, screenshot_policy: str) -> EffectiveCandidatePipeline:
	if requested is not None:
		return requested
	return 'pr5_with_regions' if screenshot_policy == 'off' else 'extended'


class JevSettings(JevModel):
	context_mode: Literal['legacy', 'aligned'] = 'legacy'
	mode: Literal['isolated', 'collaborative', 'off'] = 'isolated'
	system1: Literal['jev', 'llm'] = 'jev'
	# Jev backend
	jev_base_url: str = 'https://api.typesafe.ai'
	jev_model: str = 'jev-latest'
	jev_api_key: str | None = Field(default=None, repr=False, exclude=True)
	jev_timeout: float = Field(default=10, gt=0, le=120)
	record_candidate_diagnostics: bool = True
	screenshot_policy: Literal['off', 'always', 'smart'] = 'off'
	candidate_pipeline: CandidatePipeline | None = None
	pruning_budget_ms: float = Field(default=300, ge=0, allow_inf_nan=False)
	vision_max_side: int = Field(default=1600, ge=320, le=4096)
	vision_jpeg_quality: int = Field(default=72, ge=30, le=95)
	# LLM backend
	system1_llm: BaseChatModel | None = None
	system1_llm_two_stage: bool = False
	# helper LLMs; each role falls back to helper_llm, then to Agent.llm
	helper_llm: BaseChatModel | None = None
	text_llm: BaseChatModel | None = None
	text_prompt: str | None = None
	summary_llm: BaseChatModel | None = None
	summary_prompt: str | None = None
	answer_llm: BaseChatModel | None = None
	answer_prompt: str | None = None
	answer_timeout: float = Field(default=120, gt=0)
	time_budget_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
	wrap_up_seconds: float = Field(default=60, ge=0, allow_inf_nan=False)
	answer_reserve_seconds: float = Field(default=25, ge=0, allow_inf_nan=False)
	# thresholds and limits
	min_read_operation_probability: float = Field(default=0.6, ge=0, le=1)
	min_operation_probability: float = Field(default=0.8, ge=0, le=1)
	min_target_probability: float = Field(default=0.8, ge=0, le=1)
	unable_probability_handback: float = Field(default=0.25, ge=0, le=1)
	default_max_actions: int = Field(default=15, ge=1, le=30)
	max_candidates: int = Field(default=200, ge=1, le=255)
	trace_path: str | Path | None = None
	capture_dir: str | Path | None = None
	# programmatic checks
	verify_typed_text: bool = True
	checks: Annotated[JevChecks, BeforeValidator(_parse_checks)] = Field(default_factory=JevChecks)
	risky_action_labels: list[str] | None = None
	# latency & token optimization switches (safe lossless Phase 1 switches default-on;
	# lossy viewport/DOM trims stay default-off)
	reuse_state_after_delegate: bool = True
	prune_planner_dom_attributes: bool = True
	dedup_planner_viewport: bool = False
	compact_planner_output: bool = True
	planner_max_tokens: int | None = Field(default=2048, gt=0, le=32768)
	trim_answer_dom: bool = False
	compact_answer_dom: bool = False
	record_latency_metrics: bool = True
	# aligned context bounded epoch compaction (default off)
	aligned_max_uncompacted_observations: int | None = Field(
		default=None,
		ge=1,
		description='Collapse older aligned observations once uncompacted full/compact count hits this limit; use >= aligned_keep_recent_observations + 2 for multi-turn epochs.',
	)
	aligned_max_prefix_chars: int | None = Field(default=None, ge=1)
	aligned_compaction_min_growth_chars: int = Field(default=40_000, ge=0)
	aligned_keep_recent_observations: int = Field(default=2, ge=1)

	@classmethod
	def latency_optimized_updates(cls) -> dict[str, Any]:
		"""Return recommended Phase 1 flag overrides for Jev latency & token optimization."""
		return {
			'reuse_state_after_delegate': True,
			'prune_planner_dom_attributes': True,
			# Keep Current viewport by default in Phase 1: live validation showed viewport text
			# carries lines absent from serialized DOM (mail headers, rich-text body, feed cards).
			'dedup_planner_viewport': False,
			'compact_planner_output': True,
			'planner_max_tokens': 2048,
			# Keep final_browser_observation in answer LLM payload when answer runs so below-the-fold
			# rendered DOM facts remain verifiable alongside viewport-only captures/last_page.
			'trim_answer_dom': False,
			'compact_answer_dom': False,
			'record_latency_metrics': True,
		}

	@classmethod
	def latency_off_updates(cls) -> dict[str, Any]:
		"""Return explicit flag overrides disabling all Phase 1 latency/token switches (for A/B)."""
		return {
			'reuse_state_after_delegate': False,
			'prune_planner_dom_attributes': False,
			'dedup_planner_viewport': False,
			'compact_planner_output': False,
			'planner_max_tokens': None,
			'trim_answer_dom': False,
			'compact_answer_dom': False,
			'record_latency_metrics': False,
		}

	@property
	def effective_candidate_pipeline(self) -> EffectiveCandidatePipeline:
		return resolve_candidate_pipeline(self.candidate_pipeline, self.screenshot_policy)

	@model_validator(mode='before')
	@classmethod
	def _disabled_settings(cls, data: Any) -> Any:
		data = ignore_legacy_vision_escalation(data)
		if isinstance(data, dict) and data.get('mode') == 'off':
			if data.get('context_mode', 'legacy') != 'legacy':
				raise ValueError('Aligned context requires isolated mode')
			return {'mode': 'off'}
		return data

	@field_validator('jev_base_url')
	@classmethod
	def _http_endpoint(cls, value: str) -> str:
		url = urlsplit(value)
		if url.scheme not in ('http', 'https') or not url.hostname or url.query or url.fragment or url.username is not None:
			raise ValueError('jev_base_url must be an HTTP(S) base URL without credentials, query, or fragment')
		return value.rstrip('/')

	@model_validator(mode='after')
	def _configured_backend(self) -> Self:
		if self.context_mode == 'aligned' and self.mode != 'isolated':
			raise ValueError('Aligned context requires isolated mode')
		if self.screenshot_policy != 'off' and self.system1 != 'jev':
			raise ValueError('Screenshot policy requires the Jev backend')
		if self.system1 == 'llm' and self.system1_llm is None:
			raise ValueError('system1_llm is required for the LLM backend')
		if self.system1_llm_two_stage and self.system1 != 'llm':
			raise ValueError('system1_llm_two_stage requires the LLM backend')
		return self


TextMode = Literal['replace', 'append', 'auto']


class DelegateSubgoalParams(JevModel):
	objective: str = Field(
		description='What System1 should achieve in this stage only. State the result, not clicks, element indices, selectors or coordinates.'
	)
	completion: str = Field(description='A condition directly visible on the page when this stage is done.')
	reason: str = Field(
		description='Why this subgoal now. After a handback, first state your verification of the previous stage: what was achieved, the evidence, and what is missing. Use the language of the task.',
	)
	inputs: str | None = Field(
		default=None,
		description='Values System1 must enter, e.g. "From=Zurich; To=London". Omit if nothing needs typing. '
		'For multiple fields, write visible field labels as "Label=value" pairs.',
	)
	text_mode: TextMode = Field(
		default='auto',
		description='How to type. Auto appends in rich-text editors and replaces ordinary field values. Use append to preserve content explicitly, or replace to overwrite it.',
	)
	may_submit: bool = Field(
		default=False,
		description='Allow submits (search, filter, next, pressing Enter) and irreversible or account-changing clicks (send, pay, delete) in this stage. Irreversible clicks are still confirmed with you one by one.',
	)
	requires_action: bool = Field(
		default=False,
		description='True if this stage must actually change the page (type, select, or click a control) before System1 may request completion. False for observation or navigation stages and when the page already shows the required state.',
	)
	max_actions: int | None = Field(default=None, description='Action budget for this stage, 1-30. Default 15.')
	start_url: str | None = Field(
		default=None, description='Open this http(s) URL in the current tab before System1 starts. May include query parameters.'
	)
	start_tab: str | None = Field(
		default=None,
		description='Switch to this open tab (4-character tab id) before System1 starts. Do not combine with start_url.',
	)
	review_note: str | None = Field(
		default=None,
		description='Required when you re-delegate the same objective and completion after rejecting STEP_DONE: what is still missing and why the stage is not done.',
	)
	select_text: str | None = Field(
		default=None,
		max_length=4000,
		description='Optional exact substring inside the visible rich-text editor to select before System1 starts, for toolbar/bubble-menu/link-modal formatting of existing or stripped styles.',
	)
	select_occurrence: int | None = Field(
		default=None,
		description='Optional 1-based occurrence of select_text (or -1 for last) when the substring appears more than once.',
	)

	@field_validator('select_occurrence')
	@classmethod
	def _validate_select_occurrence(cls, value: int | None) -> int | None:
		if value is not None and (value == 0 or value < -1):
			raise ValueError('select_occurrence must be >= 1 or -1 (0 is invalid).')
		return value

	@model_validator(mode='before')
	@classmethod
	def _recover_missing_reason(cls, data: Any) -> Any:
		# The Planner contract still asks for a reason. A missing reason need not invalidate the objective.
		if isinstance(data, dict) and (
			data.get('reason') is None or isinstance(data['reason'], str) and not data['reason'].strip()
		):
			fallback = data.get('screenshot_reason') or data.get('objective')
			if isinstance(fallback, str):
				return {**data, 'reason': fallback[:200]}
		return data


class DelegateSubgoalParamsSmart(DelegateSubgoalParams):
	screenshot_required: bool | None = Field(
		default=None,
		description=(
			'Whether System1 sees the current viewport image in this stage. REQUIRED (true or false) when you delegate after '
			'a handback other than an accepted STEP_DONE, including a re-delegation after you rejected STEP_DONE. '
			'True when System1 chose wrong or ambiguous targets, missed visible targets or evidence, or could not interpret '
			'the layout (rows/cards/icons/overlays/visual-only state). False when text is enough. '
			'May be omitted for the first stage and after an accepted STEP_DONE; omitted means text-only. '
			'Images never add targets or permit coordinates.'
		),
	)
	screenshot_reason: str | None = Field(
		default=None,
		description=(
			'Required whenever you set screenshot_required: the specific visual difficulty System1 should resolve with the '
			'image, or why text is enough.'
		),
	)


RichTextEditMode = Literal['replace', 'append', 'replace_text', 'delete_text', 'insert_before', 'insert_after']


class EditRichTextParams(JevModel):
	mode: RichTextEditMode = Field(
		description=(
			'Atomic rich-text edit mode. Use replace to compose/overwrite the whole editor body, append to add at the end '
			'(preserving existing content/quotes), replace_text to rewrite or reformat a substring in place, delete_text to '
			'remove a substring cleanly, or insert_before / insert_after to insert next to target_text.'
		)
	)
	html: str | None = Field(
		default=None,
		max_length=100_000,
		description=(
			'Safe HTML or plain text to write (omit only for delete_text). Prefer single-quoted attributes inside JSON '
			"(e.g. style='color:#ff9900;font-size:15pt'). Allowed tags: b/strong, i/em, u, s, span, font, p, div, br, "
			'h1-h6, ul/ol/li, blockquote, code/pre, a[href], table/tr/th/td. Chinese font sizes: 初号=42pt/56px, '
			'小初=36pt/48px, 一号=26pt/35px, 二号=22pt/29px, 小二=18pt/24px, 三号=16pt/21px, 小三=15pt/20px, '
			'四号=14pt/19px, 小四=12pt/16px, 五号=10.5pt/14px.'
		),
	)
	target_text: str | None = Field(
		default=None,
		max_length=2_000,
		description='Exact existing substring to locate for replace_text, delete_text, insert_before, or insert_after.',
	)
	occurrence: int | None = Field(
		default=None,
		description='1-based occurrence of target_text (or -1 for last) when target_text appears multiple times.',
	)
	field_hint: str | None = Field(
		default=None,
		max_length=200,
		description='Optional label hint (e.g. "正文") only when multiple rich-text editors are visible.',
	)
	reason: str = Field(
		description='Why this rich-text edit now and what requirements it satisfies. Use the language of the task.',
	)

	@field_validator('occurrence')
	@classmethod
	def _validate_occurrence(cls, value: int | None) -> int | None:
		if value is not None and (value == 0 or value < -1):
			raise ValueError('occurrence must be >= 1 or -1 (0 is invalid).')
		return value

	@model_validator(mode='before')
	@classmethod
	def _recover_missing_reason(cls, data: Any) -> Any:
		if isinstance(data, dict) and (
			data.get('reason') is None or isinstance(data['reason'], str) and not data['reason'].strip()
		):
			fallback = f'edit_rich_text({data.get("mode", "edit")})'
			return {**data, 'reason': fallback}
		return data


class FinishParams(JevModel):
	success: bool = Field(description='True only if every requirement of the task is supported by evidence.')
	reason: str = Field(description='Concrete observations supporting this decision. Use the language of the task.')
	unverified_requirements: list[str] | None = Field(
		default=None,
		description='For a collected task, list unmet or unverified user requirements. Use [] when every requirement is supported.',
	)


class TextSpan(JevModel):
	text: str = Field(min_length=1, max_length=2000, pattern=r'^[^\r\n]+$')
	bold: bool = False
	italic: bool = False
	color: str | None = Field(default=None, pattern=r'^#[0-9a-fA-F]{6}$')
	font_size_pt: float | None = Field(default=None, gt=0, le=200, strict=True)
	font_family: str | None = Field(default=None, pattern=r'^[\p{L}\p{N}][\p{L}\p{N} _-]{0,63}$')


class TextBlock(JevModel):
	kind: Literal['paragraph', 'bullet', 'number'] = 'paragraph'
	spans: list[TextSpan] = Field(min_length=1, max_length=32)


class FormattedDelegateParams(DelegateSubgoalParams):
	formatted_body: list[TextBlock] | None = Field(
		default=None,
		min_length=1,
		max_length=40,
		description='New rich-text body for one empty editor. Use a paragraph or one block per list item. '
		'Each span has literal text and optional bold, italic, color (#RRGGBB), font_size_pt (points) '
		'and font_family (one font name). Omit for ordinary fields.',
	)


class FormattedDelegateParamsSmart(FormattedDelegateParams, DelegateSubgoalParamsSmart):
	pass


class SourceBlock(JevModel):
	kind: Literal['paragraph', 'bullet', 'number'] = 'paragraph'
	quote: str | None = Field(
		default=None,
		min_length=1,
		max_length=2000,
		pattern=r'^[^\r\n]+$',
		description='Entire verbatim passage from the user task without surrounding quotation marks. Checked against the task.',
	)
	text: str = Field(
		default='',
		max_length=2000,
		pattern=r'^[^\r\n]*$',
		description='Newly composed text only. Appended literally after quote if both are present.',
	)
	marks: list[TextSpan] = Field(
		default_factory=list,
		max_length=15,
		description='Style only unique, non-overlapping substrings of this block. Combine all styles for the same substring.',
	)


class RichSourceDelegateParams(DelegateSubgoalParams):
	inputs: str | None = Field(
		default=None,
		description='Omit when using source_body. Delegate ordinary fields separately using visible Label=value pairs.',
	)
	source_body: list[SourceBlock] | None = Field(
		default=None,
		min_length=1,
		max_length=40,
		description='Complete body of one empty rich editor. Use quote for prescribed text, text for additions. Omit inputs.',
	)


class RichSourceDelegateParamsSmart(RichSourceDelegateParams, DelegateSubgoalParamsSmart):
	pass


class ResolvedBodyParams(FormattedDelegateParamsSmart):
	"""Internal reference for validating the rendered body independently of its styles."""

	source_text: str


class PasteBodyParams(JevModel):
	index: int
	text: str
	clear: Literal[False] = False


class SourceDelegateParams(DelegateSubgoalParams):
	save_current: bool = Field(default=False, description='Save the current viewport as evidence before the next stage.')
	read_across_scroll: bool = Field(
		default=False,
		description='Keep earlier views while scrolling to read one source. State the object, remaining items and conditions in completion.',
	)


class SourceDelegateParamsSmart(SourceDelegateParams, DelegateSubgoalParamsSmart):
	pass


class SourceProgressDelegateParams(SourceDelegateParams):
	remaining_requirements: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
		default_factory=list,
		description='Still-unverified requirements from the original task for this stage. Total text may not exceed 360 characters.',
	)
	evidence_ids: list[Annotated[str, Field(pattern=r'^p[1-9][0-9]*$', max_length=16)]] = Field(
		default_factory=list,
		max_length=4,
		description='IDs of saved captures in this task. A reference does not establish that a requirement is met.',
	)

	@field_validator('remaining_requirements', 'evidence_ids', mode='before')
	@classmethod
	def _empty_progress_for_null(cls, value: Any) -> Any:
		return [] if value is None else value

	@field_validator('remaining_requirements')
	@classmethod
	def _remaining_requirements_total_length(cls, requirements: list[str]) -> list[str]:
		max_length = 360
		actual_length = sum(map(len, requirements))
		if actual_length > max_length:
			raise PydanticCustomError(
				'requirements_total_length',
				'Total requirement text has {actual_length} characters. The maximum is {max_length}.',
				{'actual_length': actual_length, 'max_length': max_length},
			)
		return requirements


class SourceProgressDelegateParamsSmart(SourceProgressDelegateParams, SourceDelegateParamsSmart):
	pass


class SourceFinishParams(FinishParams):
	save_current: bool = Field(default=False, description='Save the current viewport as evidence for the answer.')


class AnswerFinishParams(FinishParams):
	answer: str | None = Field(default=None, description='Final user-facing response, omit if original evidence needs review.')
	refs: list[str] | None = Field(
		default=None, description='Optional capture IDs for placeholders, e.g. p1 or current for a saved current view.'
	)


class SourceAnswerFinishParams(SourceFinishParams, AnswerFinishParams):
	pass


class ScrollRegionParams(JevModel):
	key: str
	down: bool


class ScrollRegion(JevModel):
	key: str
	backend_node_id: int
	target_id: str
	document: float
	scroll_top: int
	scroll_height: int
	client_height: int


class ScrollBinding(JevModel):
	target_key: str
	scroll_key: str
	direction: Literal['up', 'down']


class ValueBinding(JevModel):
	field: str
	value: str | None = None
	source: Literal['user', 'observed', 'native_control', 'unresolved']
	evidence_id: str | None = None
	reason: str | None = None


class ScrollObservation(JevModel):
	target_id: str
	document: float
	root_y: float
	root_overflow_y: str | None = None
	center_id: int | None = None
	center_path: str | None = None
	center_y: float | None = None
	center_embedded: bool = False
	center_embedded_opaque: bool = False
	center_embedded_scrollable: bool = False
	center_embedded_can_scroll_down: bool = False
	center_embedded_can_scroll_up: bool = False
	page_suppressed: bool = False
	# Selector index -> (target, frame, backend node, scrollTop).
	indexed: dict[int, tuple[str, str | None, int, float]] = Field(default_factory=dict)


class ScrollEffect(JevModel):
	target_key: str | None
	root_delta_y: float | None = None
	center_delta_y: float | None = None
	target_delta_y: float | None = None
	url_changed: bool | None = None
	measurable: bool = False

	@property
	def page_changed(self) -> bool | None:
		if self.url_changed or any(
			delta is not None and abs(delta) >= 5 for delta in (self.root_delta_y, self.center_delta_y, self.target_delta_y)
		):
			return True
		return False if self.measurable else None


class CollectPageParams(BaseModel):
	model_config = ConfigDict(extra='ignore')


HandbackReason = Literal[
	'step_done',
	'unable',
	'unable_probability',
	'low_confidence',
	'no_effect',
	'repeated_action',
	'loop_revisit',
	'loop_repeat',
	'wait_limit',
	'action_error',
	'step_error',
	'system1_error',
	'invalid_answer',
	'text_unavailable',
	'out_of_scope',
	'action_budget',
	'too_many_candidates',
	'state_too_large',
	'submit_not_allowed',
	'risk_not_allowed',
	'risk_denied',
	'unsupported_page',
	'step_limit',
	'time_budget',
	'verification_stalled',
	'observation_changed',
]

Operation = Literal[
	'CLICK', 'TYPE_TEXT', 'SELECT', 'SCROLL_UP', 'SCROLL_DOWN', 'WAIT', 'GO_BACK', 'PRESS_ENTER', 'COLLECT', 'STEP_DONE', 'UNABLE'
]
ActionStatus = Literal['predicted', 'dispatched', 'executed_ok', 'executed_failed', 'discarded', 'unknown']
EXECUTED_STATUSES = frozenset({'executed_ok', 'executed_failed', 'unknown'})  # D27


class ActionRecord(JevModel):
	n: int  # 1-based position within the run, counting every record including discarded ones
	step: int  # BU step number (agent.state.n_steps) of the step that produced it
	run_id: str
	operation: Operation
	target_key: str | None = None
	target_backend_node_id: int | None = Field(default=None, exclude=True)
	target_node_scope: tuple[str, str, int] | None = Field(default=None, exclude=True)
	target_label: str | None = None  # the candidate's "element" string, at most 120 characters
	text: str | None = None  # TYPE_TEXT value
	bu_action: dict[str, dict[str, Any]]  # e.g. {'click': {'index': 1530}}
	fingerprint_before: str
	url_before: str
	state_before: str | None = None
	state_after: str | None = None
	progress_before: str | None = Field(default=None, exclude=True)
	progress_after: str | None = Field(default=None, exclude=True)
	subgoal_progress_before: str | None = Field(default=None, exclude=True)
	subgoal_progress_after: str | None = Field(default=None, exclude=True)
	target_signature: str | None = None
	status: ActionStatus = 'predicted'
	error: str | None = None
	verified: bool | None = None  # Selection or input readback, including requested styles for formatted paste.
	page_changed: bool | None = None
	field_value_changed: bool | None = Field(default=None, exclude=True)
	stalled_click: bool = Field(default=False, exclude=True)
	capture_saved: bool = Field(default=False, exclude=True)
	scroll_effect: ScrollEffect | None = None
	url_after: str | None = None
	applied: bool = False  # counts as an actual change (D15), set when status becomes executed_ok

	@property
	def executed(self) -> bool:
		return self.status in EXECUTED_STATUSES


class Handback(JevModel):
	reason: HandbackReason  # 5.9
	detail: str
	step: int
	operation: Operation | None = None
	operation_probability: float | None = None
	target_label: str | None = None
	target_probability: float | None = None
	fingerprint: str | None = None  # observation at handback time, if one was made
	evidence_key: str | None = None
	new_text: list[str] = Field(default_factory=list)
	reverted_inputs: list[str] = Field(default_factory=list)


class SubgoalRun(JevModel):
	skill_refs: list[str] | None = Field(default=None, exclude=True)
	skill_context: dict[str, str] = Field(default_factory=dict, exclude=True)
	id: str  # 'sg1', 'sg2', ...
	params: DelegateSubgoalParams  # after truncation; max_actions resolved
	identity: str  # normalized objective + '\n' + normalized completion (D18)
	max_actions: int
	started_step: int
	start_url: str  # page URL after start_url / start_tab was applied
	start_site: str | None  # registrable_domain(start_url), None for non-http pages
	actions: list[ActionRecord] = Field(default_factory=list)
	start_lines: list[str] | None = Field(default=None, exclude=True)
	start_editor_format: str | None = Field(default=None, exclude=True)
	start_progress_state: str | None = Field(default=None, exclude=True)
	start_subgoal_progress_state: str | None = Field(default=None, exclude=True)
	ambient_numeric_drift: bool = Field(default=False, exclude=True)
	new_text: list[str] = Field(default_factory=list)
	applied: bool = False  # any applied action in this run
	no_effect_streak: int = 0
	new_evidence: bool = False
	decisions: int = 0
	vision_decisions: int = 0
	vision: bool = False
	vision_at_start: bool = Field(default_factory=lambda data: data['vision'])
	vision_source: Literal['policy', 'planner'] | None = None
	vision_reason: str | None = None
	review_delegation: bool = False
	screenshot_declared: bool | None = None
	rejected_fingerprint: str | None = None  # set when this run re-delegates a rejected STEP_DONE
	status: Literal['active', 'handed_back'] = 'active'
	handback: Handback | None = None

	@property
	def executed_actions(self) -> list[ActionRecord]:
		return [a for a in self.actions if a.executed]


class Candidate(JevModel):
	key: str  # '1530' | '1412:2' (select option) | 'tab:1' | 'page'
	kind: Literal['element', 'option', 'scroll', 'tab']
	index: int | None = None  # selector_map key; for options, the <select> index
	role: str
	name: str
	tag: str | None = None
	input_type: str | None = None
	value: str | None = None
	states: dict[str, bool] = Field(default_factory=dict)
	placeholder: str | None = None
	aria_label: str | None = Field(default=None, exclude=True)
	href: str | None = None
	context: dict[str, str] = Field(default_factory=dict)
	editable: bool = False
	rich_text: bool = False
	is_submit: bool = False
	risky_effect: str | None = None  # appendix D, filled from T14 on
	tab_id: str | None = None  # 4-character BU tab id, for kind='tab'
	option_text: str | None = None  # for kind='option'
	match_text: str | None = None  # for kind='option': the select_dropdown text that hits this option first (D30)
	form_key: str | None = None  # backend node id of the nearest form ancestor, as str (D31)
	dialog_key: str | None = None  # backend node id of the nearest dialog ancestor, as str (D31)
	document_key: tuple[str, int] | None = Field(default=None, exclude=True)
	name_source: str | None = Field(default=None, exclude=True)
	nearby_text_inferred: bool = Field(default=False, exclude=True)
	rect: dict[str, int] | None = None  # clipped CSS viewport coordinates
	click_path: tuple[int, ...] = Field(default=(), exclude=True)

	def element(self, *, include_href: bool = True) -> str:
		if self.key == 'page' and self.kind == 'scroll':
			return '[page] the whole page'
		if self.kind == 'tab':
			label = f'[{self.key}] browser tab {json.dumps(self.name, ensure_ascii=False)} {self.href or ""}'
		else:
			label = f'[{self.key}] {self.role} {json.dumps(self.name, ensure_ascii=False)}'
			if not self.name:
				if color := self.context.get('color'):
					label += f' color={json.dumps(color, ensure_ascii=False)}'
				elif hint := self.context.get('icon_hint'):
					label += f' hint={json.dumps(hint, ensure_ascii=False)}'
			if self.tag == 'input' and self.input_type:
				label += f' type={self.input_type}'
			if self.placeholder:
				label += f' placeholder={json.dumps(self.placeholder, ensure_ascii=False)}'
			if include_href and self.href:
				label += f' href={self.href}'
		return label.rstrip()[:ELEMENT_TEXT_LIMIT]

	def criterion(self, include_rect: bool = False) -> dict[str, Any]:
		data: dict[str, Any] = {'element': self.element(), 'role': self.role}
		if self.value is not None:
			data['current_value'] = self.value
		if self.states:
			data['states'] = self.states
		if self.context:
			data['context'] = self.context
		if include_rect and self.rect is not None:
			data['rect'] = self.rect
		return data


OmissionReason = Literal['not_visible', 'no_rect', 'outside_viewport', 'disabled', 'wrapper_dropped', 'pruned', 'candidate_limit']


class CandidateOmission(JevModel):
	operation: Operation
	key: str
	label: str
	reason: OmissionReason


class DiagnosticOmission(CandidateOmission):
	rect: dict[str, float] | None = None
	direction: Literal['above', 'below', 'left', 'right'] | None = None
	node: SkipValidation[EnhancedDOMTreeNode | None] = Field(default=None, exclude=True)


class Observation(JevModel):
	step: int  # agent.state.n_steps when observed
	url: str
	title: str
	scroll: dict[str, int]  # y, viewport_height, page_height, pixels_above, pixels_below
	scroll_regions: list[ScrollRegion] = Field(default_factory=list)
	scroll_observation: ScrollObservation | None = Field(default=None, exclude=True)
	audit: list[CandidateOmission] = Field(default_factory=list, exclude=True)
	diagnostic_omissions: list[DiagnosticOmission] | None = Field(default=None, exclude=True)
	viewport_width: int = 0
	viewport_height: int = 0
	visible_text: str  # full visible text, appendix F, at most 50,000 characters
	links: list[dict[str, str]]  # visible http(s) links: {'text', 'url'}
	candidates: dict[str, list[Candidate]]  # keyed by CLICK, TYPE_TEXT, SELECT, SCROLL_UP, SCROLL_DOWN
	offscreen_clicks: list[Candidate] = Field(default_factory=list, exclude=True)
	scroll_bindings: list[ScrollBinding] = Field(default_factory=list, exclude=True)
	tabs: list[dict[str, str]]  # other open tabs: {'key', 'tab_id', 'title', 'url'}
	can_go_back: bool
	is_pdf: bool
	state_error: str | None
	unselectable_options: int = 0  # options left out because no unique select_dropdown text exists (D30)
	editor_format: str | None = Field(default=None, exclude=True)
	editor_format_node: tuple[str, int] | None = Field(default=None, exclude=True)
	fingerprint: str  # 5.9


class FinalBrowserObservation(JevModel):
	url: str
	step: int
	target_id: str
	source_document: float
	dom_text: str
	alignment_drift: dict[str, Any] | None = None
	captured_at: float | None = None


class System1Reply(JevModel):
	# Only the operation and the chosen operation's target influence execution.
	answers: dict[str, Any]
	model: str | None = None
	input_tokens: int | None = None
	output_tokens: int | None = None
	latency_ms: int
	attempts: list[dict[str, Any]]  # [{'attempt': 1, 'status': 429 | None, 'error_type': str | None, 'latency_ms': int}]
	has_probabilities: bool  # True for Jev, False for the LLM backend
	image_count: int = 0
	image_bytes: int = 0
