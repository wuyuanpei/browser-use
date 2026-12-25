"""Jev skill catalog, chapter selection, search and URL templates."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

MAX_SKILL_PICKS = 3
STRONG_SCORE = 4
MAX_AUTO_LOADED = 2
OPENING_SKILL_CHARS = 7000
SKILL_RUN_TOOL = 'skill_run'
SKILLS_OUTPUT_FIELD = ', "skills": [{"name": "<skill name>", "sections": [<part numbers>]}]'

SKILL_STATUSES: tuple[str, ...] = ('draft', 'candidate', 'verified', 'deprecated')
SKILL_KINDS: tuple[str, ...] = ('site', 'flow')

_SKILL_NAME_PATTERN = re.compile(r'^[a-z0-9]+(-[a-z0-9]+)*\Z')
_MACRO_NAME_PATTERN = re.compile(r'^[a-z0-9-]+\.[a-z0-9_]+\Z')
_SKILL_NAME_MAX = 64
_SKILL_DESCRIPTION_MAX = 1024
_SKILL_COMPATIBILITY_MAX = 500

_MACRO_BLOCK_CAPTURE = re.compile(r'```macro\n([\s\S]*?)\n```')
_MACRO_PLACEHOLDER = re.compile(r'\{([a-z_][a-z0-9_]*)\}')
_OPTIONAL_SEGMENT = re.compile(r'\[([^\]]*)\]')
_LATIN_WORD = re.compile(r'[a-z0-9]+')
_CJK_RUN = re.compile(r'[\u4e00-\u9fff]+')
_URL_HOST = re.compile(r'^[a-z][a-z0-9+.-]*://([^/?#:]+)', re.IGNORECASE)
_ENCODE_URI_SAFE = "-_.!~*'()"

BUILTIN_SKILL_DIR = Path(__file__).resolve().parent / 'builtin_skills'


@dataclass(slots=True)
class SkillMacroParam:
	name: str = ''
	description: str = ''
	required: bool = True
	values: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SkillMacro:
	name: str = ''
	description: str = ''
	url: str = ''
	params: list[SkillMacroParam] = field(default_factory=list)
	expect_url: str = ''
	expect_text: str = ''


@dataclass(slots=True)
class SkillMacroExpansion:
	url: str = ''
	error: str = ''


@dataclass(slots=True)
class SkillSection:
	index: int = 1
	title: str = ''
	text: str = ''
	macros: list[SkillMacro] = field(default_factory=list)


@dataclass(slots=True)
class SkillDefinition:
	name: str = ''
	description: str = ''
	kind: str = 'flow'
	version: int = 1
	status: str = 'verified'
	license: str = ''
	compatibility: str = ''
	allowed_tools: list[str] = field(default_factory=list)
	metadata: dict[str, str] = field(default_factory=dict)
	source: str = 'builtin'
	sites: list[str] = field(default_factory=list)
	keywords: list[str] = field(default_factory=list)
	tools: list[str] = field(default_factory=list)
	extra_tools: list[str] = field(default_factory=list)
	body: str = ''
	preamble: str = ''
	sections: list[SkillSection] = field(default_factory=list)
	macro_errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SkillAddResult:
	accepted: bool = False
	name: str = ''
	detail: str = ''


@dataclass(slots=True)
class SkillCatalogEntry:
	name: str = ''
	kind: str = ''
	description: str = ''
	sites: list[str] = field(default_factory=list)
	sections: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SkillMatch:
	skill: SkillDefinition
	score: float = 0.0
	site_matched: bool = False


@dataclass(slots=True)
class SkillPick:
	name: str = ''
	sections: list[int] = field(default_factory=list)


def _read_string(record: Mapping[str, object], key: str) -> str:
	value = record.get(key)
	return value.strip() if isinstance(value, str) else ''


def _stringify_value(value: object) -> str:
	if isinstance(value, bool):
		return 'true' if value else 'false'
	return str(value)


def _encode_uri_component(value: str) -> str:
	return quote(value, safe=_ENCODE_URI_SAFE)


def _parse_macro(raw_json: str, errors: list[str]) -> SkillMacro | None:
	try:
		parsed = json.loads(raw_json)
	except json.JSONDecodeError as exc:
		errors.append(f'macro block is not valid JSON: {exc}')
		return None
	if not isinstance(parsed, dict):
		errors.append('macro block is not valid JSON: expected an object')
		return None
	macro = SkillMacro(
		name=_read_string(parsed, 'name'),
		description=_read_string(parsed, 'description'),
		url=_read_string(parsed, 'url'),
	)
	raw_params = parsed.get('params')
	if isinstance(raw_params, list):
		for item in raw_params:
			record: Mapping[str, object] = item if isinstance(item, Mapping) else {}
			raw_values = record.get('values')
			values = [_stringify_value(v) for v in raw_values] if isinstance(raw_values, list) else []
			macro.params.append(
				SkillMacroParam(
					name=_read_string(record, 'name'),
					description=_read_string(record, 'description'),
					required=record.get('required') is not False,
					values=values,
				)
			)
	raw_expect = parsed.get('expect')
	if isinstance(raw_expect, Mapping):
		macro.expect_url = _read_string(raw_expect, 'url')
		macro.expect_text = _read_string(raw_expect, 'text')
	return macro


def _split_sections(skill: SkillDefinition) -> None:
	lines = skill.body.split('\n')
	preamble: list[str] = []
	current: SkillSection | None = None
	sections: list[SkillSection] = []
	in_fence = False
	for line in lines:
		if line.startswith('```'):
			in_fence = not in_fence
		if not in_fence and line.startswith('## '):
			current = SkillSection(
				index=len(sections) + 1,
				title=line[3:].strip(),
				text=line,
			)
			sections.append(current)
			continue
		if current is None:
			preamble.append(line)
		else:
			current.text += f'\n{line}'
	if not sections:
		sections.append(SkillSection(index=1, title='', text=skill.body))
		skill.preamble = ''
	else:
		skill.preamble = '\n'.join(preamble).strip()
	for section in sections:
		section.text = section.text.strip()
		for match in _MACRO_BLOCK_CAPTURE.finditer(section.text):
			macro = _parse_macro(match.group(1), skill.macro_errors)
			if macro is not None:
				section.macros.append(macro)
	if '```macro' in skill.preamble:
		skill.macro_errors.append('a macro must sit inside a ## section, not in the part before the first one')
	skill.sections = sections


def macros_of(skill: SkillDefinition) -> list[SkillMacro]:
	return [macro for section in skill.sections for macro in section.macros]


def _macro_problems(skill: SkillDefinition) -> list[str]:
	problems = list(skill.macro_errors)
	names: set[str] = set()
	for macro in macros_of(skill):
		label = f'macro "{macro.name}"'
		if not macro.name.startswith(f'{skill.name}.') or _MACRO_NAME_PATTERN.fullmatch(macro.name) is None:
			problems.append(f'{label}: name must be "{skill.name}.<lowercase_id>"')
		if macro.name in names:
			problems.append(f'{label}: defined twice')
		names.add(macro.name)
		if not macro.url.startswith('https://'):
			problems.append(f'{label}: url must start with https://')
		if not macro.description:
			problems.append(f'{label}: description is empty')
		declared = [param.name for param in macro.params]
		used = _MACRO_PLACEHOLDER.findall(macro.url)
		for name in used:
			if name not in declared:
				problems.append(f'{label}: {{{name}}} is not a declared param')
		for name in declared:
			if name not in used:
				problems.append(f'{label}: param "{name}" is not used in the url')
		optional = ''.join(_OPTIONAL_SEGMENT.findall(macro.url))
		for param in macro.params:
			if param.required and f'{{{param.name}}}' in optional:
				problems.append(f'{label}: required param "{param.name}" sits in an optional [...] part')
	return problems


def expand_macro(macro: SkillMacro, args: Mapping[str, object]) -> SkillMacroExpansion:
	result = SkillMacroExpansion()
	values: dict[str, str] = {}
	declared = [param.name for param in macro.params]
	unknown = [key for key in args if key not in declared]
	if unknown:
		result.error = f'unknown args {", ".join(unknown)}; {macro.name} takes {", ".join(declared)}'
		return result
	for param in macro.params:
		raw = args.get(param.name)
		value = '' if raw is None else _stringify_value(raw).strip()
		if not value:
			if param.required:
				result.error = f'"{param.name}" is required ({param.description})'
				return result
			continue
		if param.values and value not in param.values:
			result.error = f'"{param.name}" must be one of {" / ".join(param.values)}, not "{value}"'
			return result
		values[param.name] = value

	def _replace_optional(match: re.Match[str]) -> str:
		inner = match.group(1)
		names = _MACRO_PLACEHOLDER.findall(inner)
		return inner if all(name in values for name in names) else ''

	url = _OPTIONAL_SEGMENT.sub(_replace_optional, macro.url)
	url = _MACRO_PLACEHOLDER.sub(
		lambda match: _encode_uri_component(values[match.group(1)]) if match.group(1) in values else f'{{{match.group(1)}}}',
		url,
	)
	if _MACRO_PLACEHOLDER.search(url) is not None:
		result.error = f'the address still has an unfilled part: {url}'
		return result
	result.url = url
	return result


def _strip_quotes(value: str) -> str:
	trimmed = value.strip()
	if len(trimmed) >= 2 and (
		(trimmed.startswith('"') and trimmed.endswith('"')) or (trimmed.startswith("'") and trimmed.endswith("'"))
	):
		return trimmed[1:-1]
	return trimmed


def _parse_inline_array(raw: str) -> list[str]:
	trimmed = raw.strip()
	if not trimmed.startswith('[') or not trimmed.endswith(']'):
		return [_strip_quotes(trimmed)] if trimmed else []
	inner = trimmed[1:-1]
	items: list[str] = []
	current = ''
	quote_char = ''
	for ch in inner:
		if quote_char:
			if ch == quote_char:
				quote_char = ''
			else:
				current += ch
			continue
		if ch in ('"', "'"):
			quote_char = ch
			continue
		if ch == ',':
			if current.strip():
				items.append(current.strip())
			current = ''
			continue
		current += ch
	if current.strip():
		items.append(current.strip())
	return items


def _parse_list(raw: str) -> list[str]:
	trimmed = raw.strip()
	if trimmed.startswith('['):
		return _parse_inline_array(trimmed)
	return [item.strip() for item in _strip_quotes(trimmed).split(',') if item.strip()]


def _strip_comment(value: str) -> str:
	quote_char = ''
	for i, ch in enumerate(value):
		if quote_char:
			if ch == quote_char:
				quote_char = ''
		elif ch in ('"', "'"):
			quote_char = ch
		elif ch == '#' and (i == 0 or value[i - 1] == ' '):
			return value[:i].strip()
	return value.strip()


def _parse_version(value: str) -> int:
	raw = _strip_quotes(value).strip()
	if not raw:
		return 0
	try:
		parsed = float(raw)
	except ValueError:
		return -1
	return int(parsed) if math.isfinite(parsed) and parsed.is_integer() else -1


def _apply_field(skill: SkillDefinition, key: str, value: str) -> None:
	if key == 'name':
		skill.name = _strip_quotes(value)
	elif key == 'description':
		skill.description = _strip_quotes(value)
	elif key == 'license':
		skill.license = _strip_quotes(value)
	elif key == 'compatibility':
		skill.compatibility = _strip_quotes(value)
	elif key == 'allowed-tools':
		skill.allowed_tools = [item for item in re.split(r'\s+', _strip_quotes(value)) if item]
	elif key == 'sites':
		skill.sites = _parse_list(value)
	elif key == 'keywords':
		skill.keywords = _parse_list(value)
	elif key == 'tools':
		skill.tools = _parse_list(value)
	elif key in ('extra_tools', 'extra-tools'):
		skill.extra_tools = _parse_list(value)
	elif key == 'kind':
		skill.kind = _strip_quotes(value).lower()
	elif key == 'status':
		skill.status = _strip_quotes(value).lower()
	elif key == 'version':
		skill.version = _parse_version(value)


def parse_skill_markdown(markdown: str) -> SkillDefinition | None:
	normalized = markdown.replace('\r\n', '\n').replace('\r', '\n')
	if not normalized.startswith('---\n'):
		return None
	end = normalized.find('\n---', 4)
	if end < 0:
		return None
	header = normalized[4:end]
	skill = SkillDefinition()
	kind_given = False
	in_metadata = False
	for line in header.split('\n'):
		stripped = line.strip()
		if not stripped or stripped.startswith('#'):
			continue
		indented = line[0].isspace()
		colon = line.find(':')
		if colon <= 0:
			continue
		key = line[:colon].strip()
		value = _strip_comment(line[colon + 1 :])
		if not indented:
			in_metadata = key == 'metadata' and len(value) == 0
			if not in_metadata:
				_apply_field(skill, key, value)
				kind_given = kind_given or key == 'kind'
			continue
		if in_metadata:
			skill.metadata[key] = _strip_quotes(value)
			_apply_field(skill, key, value)
			kind_given = kind_given or key == 'kind'
	if not kind_given:
		skill.kind = 'site' if any(site != '*' for site in skill.sites) else 'flow'
	skill.body = normalized[end + 4 :].strip()
	if not skill.name:
		return None
	_split_sections(skill)
	return skill


def validate_skill(skill: SkillDefinition, dir_name: str = '') -> list[str]:
	problems: list[str] = []
	if len(skill.name) > _SKILL_NAME_MAX or _SKILL_NAME_PATTERN.fullmatch(skill.name) is None:
		problems.append(f'name "{skill.name}" must be 1-{_SKILL_NAME_MAX} lowercase letters, digits and single hyphens')
	if dir_name and dir_name != skill.name:
		problems.append(f'name "{skill.name}" must match its directory "{dir_name}"')
	if not skill.description.strip() or len(skill.description) > _SKILL_DESCRIPTION_MAX:
		problems.append(f'description must be 1-{_SKILL_DESCRIPTION_MAX} characters')
	if len(skill.compatibility) > _SKILL_COMPATIBILITY_MAX:
		problems.append(f'compatibility must be at most {_SKILL_COMPATIBILITY_MAX} characters')
	if skill.status not in SKILL_STATUSES:
		problems.append(f'status "{skill.status}" must be one of {" / ".join(SKILL_STATUSES)}')
	if skill.kind not in SKILL_KINDS:
		problems.append(f'kind "{skill.kind}" must be one of {" / ".join(SKILL_KINDS)}')
	if skill.version < 1:
		problems.append('version must be a positive integer')
	if skill.kind == 'site' and not any(site != '*' for site in skill.sites):
		problems.append('a site skill must list the sites it is for')
	if not skill.body:
		problems.append('body is empty')
	problems.extend(_macro_problems(skill))
	return problems


def tokenize_for_skill(text: str) -> list[str]:
	tokens: list[str] = []
	lower = text.lower()
	for word in _LATIN_WORD.findall(lower):
		if len(word) >= 2:
			tokens.append(word)
	for run in _CJK_RUN.findall(lower):
		for j in range(len(run) - 1):
			tokens.append(run[j : j + 2])
		if len(run) == 1:
			tokens.append(run)
	return tokens


def host_of_url(url: str) -> str:
	match = _URL_HOST.match(url.strip())
	return match.group(1).lower() if match is not None else ''


def site_matches(pattern: str, host: str) -> bool:
	if not host or pattern == '*':
		return False
	normalized = pattern.lower().strip()
	if not normalized:
		return False
	if normalized.startswith('*.'):
		suffix = normalized[2:]
		return bool(suffix) and (host == suffix or host.endswith(f'.{suffix}'))
	return host == normalized or host.endswith(f'.{normalized}')


class SkillStore:
	def __init__(self, include_candidates: bool = False) -> None:
		self._skills: list[SkillDefinition] = []
		self._active: list[SkillDefinition] = []
		self._host_index: dict[str, list[SkillDefinition]] = {}
		self._rejected: list[SkillAddResult] = []
		self._include_candidates = include_candidates

	def add(self, markdown: str, source: str = 'builtin', dir_name: str = '') -> SkillAddResult:
		result = SkillAddResult()
		skill = parse_skill_markdown(markdown)
		if skill is None:
			result.detail = 'not a SKILL.md: frontmatter with a name is missing'
			self._rejected.append(result)
			return result
		skill.source = source
		result.name = skill.name
		problems = validate_skill(skill, dir_name)
		if problems:
			result.detail = '; '.join(problems)
			self._rejected.append(result)
			return result
		for i, existing in enumerate(self._skills):
			if existing.name != skill.name:
				continue
			if skill.version < existing.version:
				result.detail = f'version {skill.version} is older than the loaded {existing.version} ({existing.source})'
				self._rejected.append(result)
				return result
			self._skills[i] = skill
			result.accepted = True
			result.detail = f'replaced version {existing.version} ({existing.source})'
			self._reindex()
			return result
		self._skills.append(skill)
		result.accepted = True
		self._reindex()
		return result

	def add_markdown(self, markdown: str) -> bool:
		return self.add(markdown).accepted

	def rejected(self) -> list[SkillAddResult]:
		return list(self._rejected)

	def _is_active(self, skill: SkillDefinition) -> bool:
		return skill.status == 'verified' or (self._include_candidates and skill.status == 'candidate')

	def _reindex(self) -> None:
		self._active = [skill for skill in self._skills if self._is_active(skill)]
		self._host_index.clear()
		for skill in self._active:
			for raw_site in skill.sites:
				pattern = raw_site.lower()
				if pattern == '*':
					continue
				key = pattern[2:] if pattern.startswith('*.') else pattern
				bucket = self._host_index.setdefault(key, [])
				if skill not in bucket:
					bucket.append(skill)

	def for_host(self, host: str) -> list[SkillDefinition]:
		found: list[SkillDefinition] = []
		rest = host.lower()
		while rest:
			for skill in self._host_index.get(rest, ()):
				if skill not in found:
					found.append(skill)
			dot = rest.find('.')
			rest = '' if dot < 0 else rest[dot + 1 :]
		return found

	def size(self) -> int:
		return len(self._active)

	def get(self, name: str) -> SkillDefinition | None:
		wanted = name.strip().lower()
		if not wanted:
			return None
		for skill in self._active:
			if skill.name.lower() == wanted:
				return skill
		return None

	def catalog(self) -> list[SkillCatalogEntry]:
		return [
			SkillCatalogEntry(
				name=skill.name,
				kind=skill.kind,
				description=skill.description,
				sites=[site for site in skill.sites if site != '*'],
				sections=[section.title for section in skill.sections if section.title],
			)
			for skill in self._active
		]

	def search(self, task: str, current_url: str, limit: int) -> list[SkillMatch]:
		host = host_of_url(current_url)
		task_lower = task.lower()
		task_token_set = set(tokenize_for_skill(task))
		matches: list[SkillMatch] = []
		for skill in self._active:
			score = 0.0
			site_matched = False
			is_site_skill = any(site != '*' for site in skill.sites)
			named_site = False
			for raw_kw in skill.keywords:
				keyword = raw_kw.lower()
				if not keyword:
					continue
				is_latin_short = _LATIN_WORD.fullmatch(keyword) is not None and len(keyword) <= 3
				if is_latin_short:
					hit = re.search(rf'(^|[^a-z0-9]){re.escape(keyword)}([^a-z0-9]|$)', task_lower) is not None
				else:
					hit = keyword in task_lower
				if not hit:
					continue
				if is_site_skill and not is_latin_short:
					score += 1 if named_site else 4
					named_site = True
				else:
					score += 3 if len(keyword) >= 3 else 2
			for site_pattern in skill.sites:
				if site_matches(site_pattern, host):
					site_matched = True
					score += 5
					break
			description_tokens = tokenize_for_skill(f'{skill.name} {skill.description}')
			seen: set[str] = set()
			overlap = 0
			for token in description_tokens:
				if token not in seen and token in task_token_set:
					overlap += 1
				seen.add(token)
			score += min(overlap, 6) * 0.5
			if score >= 1.5:
				matches.append(SkillMatch(skill=skill, score=score, site_matched=site_matched))
		matches.sort(key=lambda item: -item.score)
		return matches[: max(0, limit)]

	def all(self) -> list[SkillDefinition]:
		return list(self._active)

	def list_summaries(self) -> list[str]:
		return [f'- {skill.name}: {skill.description}' for skill in self._active]


def _menu_line(entry: SkillCatalogEntry) -> str:
	where = f'site: {", ".join(entry.sites[:2])}' if entry.kind == 'site' and entry.sites else 'general procedure'
	sections = '; '.join(f'{i + 1}) {title}' for i, title in enumerate(entry.sections))
	parts_line = f'\n  parts: {sections}' if sections else ''
	return f'- {entry.name} ({where}) \u2014 {entry.description}{parts_line}'


def skill_pick_instructions(store: SkillStore) -> str:
	catalog = store.catalog()
	if not catalog:
		return ''
	lines = '\n'.join(_menu_line(entry) for entry in catalog)
	return (
		'Also pick the skills (written know-how for a site, or a general procedure) that will help carry out the '
		'task, from the list below, and output them in "skills": a list of {"name": "<skill name>", "sections": '
		'[<part numbers>]}. List only the part numbers the task needs; leave "sections" out to take a whole skill '
		'(always for one without parts).\n'
		'- A site skill only when the task will be done ON that site. A site name that only appears inside an address, '
		'an e-mail address or a phone number does not count (forwarding to someone@163.com is not a 163 Mail task).\n'
		'- A general procedure only when the task clearly needs it: writing formatted text into an editor, choosing '
		'dates or options in a picker, reading or composing mail, collecting matching items across a list or pages '
		'(even when only a few qualify), filling a form with several fields. The login / verification procedure only when the task itself '
		'says to log in or enter a code: otherwise assume the user is already logged in ("my mailbox", "my profile" '
		'do not need it).\n'
		f'- At most {MAX_SKILL_PICKS} skills; [] when none fits. Do not pick a skill just because it is about a similar site.\n'
		f'Skills:\n{lines}'
	)


def _to_section_index(raw: object) -> int:
	if raw is None or isinstance(raw, (Mapping, list, tuple, set)):
		return 0
	if isinstance(raw, bool):
		return 1 if raw else 0
	if isinstance(raw, int):
		return raw
	if isinstance(raw, float):
		return math.floor(raw) if math.isfinite(raw) else 0
	if isinstance(raw, str):
		stripped = raw.strip()
		if not stripped:
			return 0
		try:
			num = float(stripped)
		except ValueError:
			return 0
		return math.floor(num) if math.isfinite(num) else 0
	return 0


def clean_name(raw: str) -> str:
	"""Remove a list/blockquote marker only. The remaining name must still match the catalog."""
	return re.sub(r'^(?:>+\s*|[-*•]\s+)', '', raw.strip()).strip()


def parse_skill_picks(raw: object, store: SkillStore) -> list[SkillPick] | None:
	if not isinstance(raw, list):
		return None
	picks: list[SkillPick] = []
	for item in raw:
		if len(picks) >= MAX_SKILL_PICKS:
			break
		if isinstance(item, SkillPick):
			record: Mapping[str, object] = {'name': item.name, 'sections': item.sections}
		elif isinstance(item, str):
			record = {'name': item}
		elif isinstance(item, Mapping):
			record = item
		else:
			record = {}
		raw_name = record.get('name')
		name = clean_name(raw_name) if isinstance(raw_name, str) else ''
		skill = store.get(name)
		if skill is None or any(existing.name == skill.name for existing in picks):
			continue
		pick = SkillPick(name=skill.name)
		count = sum(1 for section in skill.sections if section.title)
		wanted = record.get('sections')
		if wanted is not None and not isinstance(wanted, list):
			continue
		if isinstance(wanted, list):
			for raw_sec in wanted:
				index = _to_section_index(raw_sec)
				if 1 <= index <= count and index not in pick.sections:
					pick.sections.append(index)
			if count > 0 and wanted and not pick.sections:
				continue
		pick.sections.sort()
		picks.append(pick)
	return picks


def _macro_usage(macro: SkillMacro) -> str:
	args = ', '.join(
		f'"{param.name}": "{"|".join(param.values) if param.values else f"<{param.description}>"}"'
		f'{"" if param.required else " (optional)"}'
		for param in macro.params
	)
	return (
		f'Macro {macro.name}: {macro.description} Run it with {SKILL_RUN_TOOL}({{"macro": "{macro.name}", '
		f'"args": {{{args}}}}}) \u2014 it opens the address for you and checks where it landed.'
	)


def render_section(section: SkillSection) -> str:
	index = 0

	def _replace_block(_match: re.Match[str]) -> str:
		nonlocal index
		macro = section.macros[index] if index < len(section.macros) else None
		index += 1
		return _macro_usage(macro) if macro is not None else ''

	rendered = _MACRO_BLOCK_CAPTURE.sub(_replace_block, section.text)
	return re.sub(r'\n{3,}', '\n\n', rendered).strip()


def _render_section_with_preamble(skill: SkillDefinition, section: SkillSection) -> str:
	rendered = render_section(section)
	if skill.preamble:
		return f'{skill.preamble}\n\n{rendered}'.strip()
	return rendered


def format_skill(skill: SkillDefinition, sections: list[SkillSection] | None = None) -> str:
	parts: list[str] = []
	if skill.preamble:
		parts.append(skill.preamble)
	chosen = sections if sections else skill.sections
	for section in chosen:
		parts.append(render_section(section))
	body = '\n\n'.join(parts).strip()
	return f'## Skill: {skill.name}\n{body}'


_DEFAULT_STORE: SkillStore | None = None


def create_builtin_skill_store(builtin_dir: Path | None = None) -> SkillStore:
	root = builtin_dir if builtin_dir is not None else BUILTIN_SKILL_DIR
	store = SkillStore()
	if not root.is_dir():
		return store
	for entry in sorted(root.iterdir(), key=lambda path: path.name):
		if not entry.is_dir():
			continue
		skill_file = entry / 'SKILL.md'
		if skill_file.is_file():
			store.add(skill_file.read_text(encoding='utf-8'), source='builtin', dir_name=entry.name)
	return store


def _default_skill_store() -> SkillStore:
	global _DEFAULT_STORE
	if _DEFAULT_STORE is None:
		_DEFAULT_STORE = create_builtin_skill_store()
	return _DEFAULT_STORE


def _parse_part_number(raw: str) -> int:
	stripped = raw.strip()
	if not stripped:
		return 0
	try:
		num = float(stripped)
	except ValueError:
		return 0
	return int(num) if math.isfinite(num) and num.is_integer() else 0


def _js_length(text: str) -> int:
	# Count UTF-16 code units to keep the opening budget stable for supplementary characters.
	return len(text.encode('utf-16-le', errors='surrogatepass')) // 2


class SkillSession:
	"""Track loaded Jev skill sections and available templates for one task."""

	def __init__(self, store: SkillStore | None = None) -> None:
		self._store: SkillStore = store if store is not None else _default_skill_store()
		self._given: dict[str, set[int]] = {}
		self.last_opening_used_fallback: bool = False

	@property
	def names(self) -> list[str]:
		return [entry.name for entry in self._store.catalog()]

	def menu(self) -> str:
		return skill_pick_instructions(self._store)

	def _has_known_skill_pick(self, picks: object) -> bool:
		if not isinstance(picks, list):
			return False
		for item in picks:
			if isinstance(item, SkillPick):
				raw_name: object = item.name
			elif isinstance(item, str):
				raw_name = item
			elif isinstance(item, Mapping):
				raw_name = item.get('name')
			else:
				raw_name = None
			if isinstance(raw_name, str) and self._store.get(clean_name(raw_name)) is not None:
				return True
		return False

	def opening(self, task: str, url: str, picks: object = None) -> str:
		parsed = parse_skill_picks(picks, self._store)
		# Distinguish: omitted/None or all-unknown picks (keyword fallback), explicit [] (empty),
		# and known skill with all-invalid section numbers (do NOT silently widen via keyword fallback).
		if picks and parsed == []:
			if self._has_known_skill_pick(picks):
				self.last_opening_used_fallback = False
				return self._opening_from_picks([])
			parsed = None
		if parsed is None:
			self.last_opening_used_fallback = True
			return self._opening_by_keywords(task, url)
		self.last_opening_used_fallback = False
		return self._opening_from_picks(parsed)

	def _opening_from_picks(self, picks: list[SkillPick]) -> str:
		parts: list[str] = []
		held: list[str] = []
		used = 0
		for pick in picks:
			skill = self._store.get(pick.name)
			if skill is None:
				continue
			wanted = (
				[section for section in skill.sections if section.index in pick.sections]
				if pick.sections
				else list(skill.sections)
			)
			fitting: list[SkillSection] = []
			size = _js_length(skill.preamble)
			for section in wanted:
				length = _js_length(section.text)
				if used + size + length > OPENING_SKILL_CHARS and fitting:
					break
				fitting.append(section)
				size += length
			if used + size > OPENING_SKILL_CHARS and parts:
				held.append(skill.name)
				continue
			used += size
			self._mark_given(skill, fitting)
			parts.append(format_skill(skill, fitting))
			if len(fitting) < len(wanted):
				held.append(skill.name)
		others = [entry.name for entry in self._store.catalog() if entry.name not in self._given or entry.name in held]
		if others and parts:
			parts.append(
				f'(More skills, load one with skill_load by name only if the task turns out to need it: {", ".join(others)}.)'
			)
		return '\n\n'.join(parts)

	def _opening_by_keywords(self, task: str, url: str) -> str:
		matches = self._store.search(task, url, 5)
		sections: list[str] = []
		others: list[str] = []
		loaded = 0
		for match in matches:
			strong = match.site_matched or match.score >= STRONG_SCORE
			if strong and loaded < MAX_AUTO_LOADED:
				loaded += 1
				self._mark_given(match.skill, match.skill.sections)
				sections.append(format_skill(match.skill))
			else:
				others.append(f'- {match.skill.name}: {match.skill.description}')
		if others:
			sections.append('## Available skills (load with skill_load when relevant)\n' + '\n'.join(others))
		return '\n\n'.join(sections)

	def load(self, name: str) -> str:
		hash_idx = name.find('#')
		skill_key = (name[:hash_idx] if hash_idx >= 0 else name).strip()
		skill = self._store.get(skill_key)
		if skill is None:
			return (
				f'ERROR skill_not_found: "{name}". Use a name listed above, or search with '
				'skill_load({"query": "<what you are trying to do>"}).'
			)
		wanted = _parse_part_number(name[hash_idx + 1 :]) if hash_idx >= 0 else 0
		if hash_idx >= 0 and not any(section.index == wanted for section in skill.sections):
			return f'ERROR skill_part_not_found: {skill.name} has parts 1-{len(skill.sections)}.'
		given = self._given.get(skill.name, set())
		rest = [section for section in skill.sections if (hash_idx < 0 or section.index == wanted) and section.index not in given]
		if not rest:
			return 'This skill is already loaded above.'
		self._mark_given(skill, rest)
		return format_skill(skill, rest)

	def resolve_refs(self, refs: list[str]) -> tuple[list[str] | None, list[str], list[str]]:
		"""Resolve optional hints after accepting a delegation. Invalid IDs never enable new macros."""
		if not refs:
			return [], [], []
		valid: list[str] = []
		additions: list[str] = []
		invalid: list[str] = []
		siblings: list[str] = []
		for raw in dict.fromkeys(refs):
			name, sep, part = raw.strip().partition('#')
			skill = self._store.get(clean_name(name))
			number = _parse_part_number(part) if sep else 0
			if skill is None or (sep and not any(s.index == number for s in skill.sections)):
				invalid.append(raw)
				if skill is not None:
					siblings.extend(key for key in self.sections if key.partition('#')[0] == skill.name)
				continue
			has_parts = any(s.title for s in skill.sections)
			key = f'{skill.name}#{number}' if sep and has_parts else skill.name
			given = self._given.get(skill.name, set())
			if not given or (sep and number not in given):
				additions.append(self.load(key))
			if sep or not has_parts:
				valid.append(key)
			else:
				valid.extend(f'{skill.name}#{i}' for i in sorted(self._given[skill.name]))
		return list(dict.fromkeys(valid or siblings)) or None, additions, invalid

	def _mark_given(self, skill: SkillDefinition, sections: list[SkillSection]) -> None:
		given = self._given.setdefault(skill.name, set())
		for section in sections:
			given.add(section.index)

	def _loaded_macros(self) -> list[SkillMacro]:
		macros: list[SkillMacro] = []
		for skill_name, indexes in self._given.items():
			skill = self._store.get(skill_name)
			if skill is None:
				continue
			for section in skill.sections:
				if section.index in indexes:
					macros.extend(section.macros)
		return macros

	def find(self, query: str, url: str) -> str:
		wanted = query.strip()
		if not wanted:
			return 'ERROR invalid_arguments: give skill_load a "name" to load, or a non-empty "query" to search.'
		matches = self._store.search(wanted, url, 5)
		if not matches:
			return f'No skill matches "{wanted}". Continue with the general method.'
		lines = [
			f'- {match.skill.name}{" (already loaded)" if match.skill.name in self._given else ""}: {match.skill.description}'
			for match in matches
		]
		return f'Skills matching "{wanted}" (load one with skill_load by name):\n' + '\n'.join(lines)

	def expand(self, macro: str, args: dict[str, str]) -> tuple[str, str, str]:
		name = macro.strip()
		loaded = self._loaded_macros()
		target = next((item for item in loaded if item.name == name), None)
		if target is None:
			available = ', '.join(item.name for item in loaded) or 'none'
			raise ValueError(f'ERROR macro_not_found: "{name}". Macros you can run: {available}.')
		if not isinstance(args, Mapping):
			raise ValueError(f'ERROR macro_args: {target.name} \u2014 args must be a dict. Nothing was opened.')
		expansion = expand_macro(target, args)
		if expansion.error:
			raise ValueError(f'ERROR macro_args: {target.name} \u2014 {expansion.error}. Nothing was opened.')
		return (expansion.url, target.expect_url, target.expect_text)

	@property
	def sections(self) -> dict[str, str]:
		loaded: dict[str, str] = {}
		for skill_name, indexes in self._given.items():
			skill = self._store.get(skill_name)
			if skill is None:
				continue
			has_parts = any(section.title for section in skill.sections)
			for section in skill.sections:
				if section.index not in indexes:
					continue
				key = f'{skill.name}#{section.index}' if has_parts else skill.name
				loaded[key] = _render_section_with_preamble(skill, section)
		return loaded

	def label_sections(self, body: str) -> str:
		"""Place copyable IDs on the actual headings, not on numbered steps in the body."""
		titles = {}
		for name, given in self._given.items():
			skill = self._store.get(name)
			if skill:
				for section in skill.sections:
					if section.index in given and section.title:
						titles[name, section.title] = f'{name}#{section.index}'
		name = ''
		lines = body.split('\n')
		for i, line in enumerate(lines):
			if line.startswith('## Skill: '):
				name = line.removeprefix('## Skill: ')
			elif line.startswith('## ') and (ref := titles.get((name, line[3:].strip()))):
				lines[i] = f'{line} [{ref}]'
		return '\n'.join(lines)

	def is_flow(self, ref: str) -> bool:
		skill = self._store.get(ref.partition('#')[0])
		return skill is not None and skill.kind == 'flow'

	def matches(self, ref: str, url: str) -> bool:
		hash_idx = ref.find('#')
		skill_name = (ref[:hash_idx] if hash_idx >= 0 else ref).strip()
		skill = self._store.get(skill_name)
		if skill is None or skill.kind != 'site':
			return False
		if hash_idx >= 0:
			wanted = _parse_part_number(ref[hash_idx + 1 :])
			if not any(section.index == wanted for section in skill.sections):
				return False
		host = host_of_url(url)
		if not host:
			return False
		return any(site_matches(pattern, host) for pattern in skill.sites)
