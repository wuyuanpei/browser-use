"""First-principles identity value provenance and pre-send recipient guard (P1-A)."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from browser_use.agent.jev.views import ActionRecord, Candidate, Observation, ValueBinding

SelfEvidenceKind = Literal['compose_sender', 'account_profile', 'masked_expansion']


@dataclass(frozen=True)
class SelfIdentityEvidence:
	email: str
	kind: SelfEvidenceKind
	step: int
	url: str


_EVIDENCE_PRIORITY: dict[SelfEvidenceKind, int] = {
	'compose_sender': 3,
	'account_profile': 2,
	'masked_expansion': 1,
}

_FULL_EMAIL_RE = re.compile(
	r'(?<![A-Za-z0-9._%+*•·-])([A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@[A-Za-z0-9.-]+\.[A-Za-z]{2,24})(?![A-Za-z0-9._%+*•·-])'
)
_LONE_EMAIL_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}$')
_MASKED_EMAIL_RE = re.compile(
	r'(?<![A-Za-z0-9._%+*•·-])([A-Za-z0-9._%+-]*[*•·]{2,}[A-Za-z0-9._%+-]*@[A-Za-z0-9.-]+\.[A-Za-z]{2,24})(?![A-Za-z0-9._%+*•·-])'
)
_SELF_EMAIL_TASK_RE = re.compile(
	r'(?:发给我自己|发送给自己|发给自己|给自己发|发给本人|给我自己|发到我(?:的|自己)|我自己的邮箱|自己(?:的)?邮箱|'
	r'发给我(?:的)?邮箱|邀请(?:我)?自己|给自己(?:发|写|寄)|send\s+(?:an?\s+)?(?:email|mail|invite|invitation|calendar)?\s*to\s+myself|'
	r'to\s+my\s+own\s+email|email\s+myself)',
	re.IGNORECASE,
)
_RECIPIENT_FIELD_RE = re.compile(
	r'(?:收件人|接收人|发送给|邀请人|参与人|收信人|recipient|mail[\s_-]*to|\bto\b)',
	re.IGNORECASE,
)
_RECIPIENT_STOP_RE = re.compile(
	r'(?:收件人|接收人|抄送|密送|邀请人|参与人|收信人|recipient|\bcc\s*[:：]|\bbcc\s*[:：]|\bto\s*[:：])',
	re.IGNORECASE,
)
_NON_RECIPIENT_FIELD_RE = re.compile(
	r'(?:主题|标题|正文|内容|附件|备注|说明|地点|位置|搜索|查找|密码|subject|title|body|content|search|password)',
	re.IGNORECASE,
)
_PLACEHOLDER_RECIPIENT_RE = re.compile(
	r'(?:当前账号|自己的?邮箱|本人邮箱|我自己的?|my\s+own\s+email|current\s+account|self\s+email|'
	r'^\s*(?:myself|self|me|我自己|本人|自己)\s*$|<[^>]+>|\{[^}]+\}|\[[^\]]+\])',
	re.IGNORECASE,
)
_COMPOSE_SENDER_LINE_RE = re.compile(
	r'(?:发件人|发信人|发送账号|\bfrom\s*[:：]|\bsender\s*[:：])',
	re.IGNORECASE,
)
_COMPOSE_SENDER_CONTROL_RE = re.compile(
	r'(?:发件人|发信人|发送账号|\bfrom\b|\bsender\b)',
	re.IGNORECASE,
)
_SENDER_LOOKAHEAD_STOP_RE = re.compile(
	r'(?:收件人|接收人|抄送|密送|主题|标题|正文|内容|附件|联系人|通讯录|最近联系人|'
	r'\bto\b|\bcc\b|\bbcc\b|\bsubject\b|\brecent\b|\bmy\s+contacts\b|\bcontacts?\b)',
	re.IGNORECASE,
)
_ACCOUNT_LINE_RE = re.compile(
	r'(?:当前账号|登录账号|我的账号|邮箱账号|当前登录|账号信息|\baccount\s*[:：]|signed\s+in\s+as|logged\s+in\s+as)',
	re.IGNORECASE,
)
_ACCOUNT_UI_CUE_RE = re.compile(
	r'(?:当前账号|登录账号|我的账号|个人中心|账号设置|账户信息|头像|\bprofile\b|\baccount\b|\bavatar\b|user[\s_-]*menu|\bheader\b)',
	re.IGNORECASE,
)
_EXCLUDED_ACCOUNT_UI_RE = re.compile(
	r'(?:收件箱|发件箱|已发送|草稿箱|邮件列表|联系人|通讯录|收件人|抄送|密送|发件人|发信人|来自|'
	r'mail[\s_-]*list|\binbox\b|\bmessage\b|\bthread\b|\bcontact\b|\brecipient\b|\bsender\b)',
	re.IGNORECASE,
)
_ACCOUNT_SETTINGS_PAGE_RE = re.compile(
	r'(?:设置|账号|账户|安全|个人资料|\bprofile\b|\baccount\b|\bsettings\b|\bsecurity\b)',
	re.IGNORECASE,
)
_COMPOSE_EDITOR_CUE_RE = re.compile(
	r'(?:存草稿|定时发送|添加抄送|添加密送|写新邮件|新建日程|发送邀请|save\s+draft|schedule\s+send|add\s+cc|add\s+bcc)',
	re.IGNORECASE,
)
_READ_ONLY_MAIL_CUE_RE = re.compile(
	r'(?:全部回复|转发邮件|举报垃圾|移至废纸篓|快速回复|发件时间|\breply\s+all\b|\bforward\b)',
	re.IGNORECASE,
)
_READ_ONLY_BUTTON_RE = re.compile(r'^(?:回复|全部回复|转发|reply|reply\s+all|forward)$', re.IGNORECASE)
_SUBJECT_FIELD_RE = re.compile(r'(?:主题|标题|\bsubject\b)', re.IGNORECASE)
_SELF_COMPOSE_CONTROL_RE = re.compile(
	r'(?:给自己写(?:一封)?信|发给自己|写信给自己|write\s+to\s+myself|send\s+to\s+myself)',
	re.IGNORECASE,
)
_FRESH_COMPOSE_CONTROL_RE = re.compile(
	r'^(?:写\s*信|新建邮件|写邮件|compose|new\s+mail|new\s+email)$',
	re.IGNORECASE,
)
_SEND_CONTROL_RE = re.compile(
	r'^(?:发送|立即发送|发送邮件|发\s*送|发送邀请|send|send\s+mail|send\s+email|send\s+invite)$',
	re.IGNORECASE,
)
_QUOTED_LABEL_RE = re.compile(r'"([^"]*)"')


def is_self_email_task(goal: str | None) -> bool:
	"""Return True when the user asks to email/invite themselves without supplying a literal full email in goal."""
	if not goal:
		return False
	return bool(_SELF_EMAIL_TASK_RE.search(goal)) and _FULL_EMAIL_RE.search(goal) is None


def is_recipient_field(candidate: Candidate) -> bool:
	"""Return True when an editable candidate represents an email/invite recipient input."""
	if not candidate.editable or candidate.rich_text:
		return False
	label_parts = [
		candidate.name,
		candidate.placeholder or '',
		candidate.aria_label or '',
		candidate.context.get('nearby_text', ''),
		candidate.context.get('field_hint', ''),
		candidate.context.get('table_row', ''),
		candidate.context.get('row', ''),
	]
	combined = ' '.join(p for p in label_parts if p).strip()
	if not combined:
		return False
	if _RECIPIENT_FIELD_RE.search(combined):
		if candidate.role == 'searchbox' or candidate.input_type == 'search':
			return False
		primary = ' '.join(
			p for p in (candidate.name, candidate.placeholder or '', candidate.context.get('nearby_text', '')) if p
		)
		if primary and not _RECIPIENT_FIELD_RE.search(primary) and _NON_RECIPIENT_FIELD_RE.search(primary):
			return False
		return True
	return False


def is_send_control(candidate: Candidate) -> bool:
	if candidate.risky_effect == 'send':
		return True
	return bool(candidate.name and _SEND_CONTROL_RE.fullmatch(candidate.name.strip()))


def _matches_masked(full_email: str, masked_email: str) -> bool:
	"""Return True iff full_email genuinely expands masked_email (at least 1 char replacing the mask span)."""
	fl, _, fd = full_email.lower().partition('@')
	ml, _, md = masked_email.lower().partition('@')
	if not fd or fd != md:
		return False
	parts = re.split(r'[*•·]+', ml)
	if len(parts) < 2:
		return False
	prefix, suffix = parts[0], parts[-1]
	if not fl.startswith(prefix) or not fl.endswith(suffix):
		return False
	return len(fl) > len(prefix) + len(suffix)


def is_stripped_mask_guess(email: str, masked_emails: Iterable[str], observed_full: Collection[str]) -> bool:
	"""Detect hallucinations like 155****3011@163.com -> 1553011@163.com (mask chars deleted verbatim)."""
	low = email.strip().lower()
	if not low or low in {o.lower() for o in observed_full}:
		return False
	el, _, ed = low.partition('@')
	if not ed:
		return False
	for masked in masked_emails:
		ml, _, md = masked.strip().lower().partition('@')
		if ed != md:
			continue
		stripped = re.sub(r'[*•·]+', '', ml)
		if stripped and el == stripped:
			return True
	return False


def _has_masked_or_placeholder(value: str) -> str | None:
	stripped = value.strip()
	if not stripped:
		return 'Recipient value is empty.'
	if _MASKED_EMAIL_RE.search(stripped) or ('@' in stripped and any(ch in stripped for ch in ('*', '•', '·'))):
		return f'Proposed recipient "{stripped}" is masked and cannot be used as a real email address.'
	if _PLACEHOLDER_RECIPIENT_RE.search(stripped) and not _FULL_EMAIL_RE.search(stripped):
		return f'Proposed recipient "{stripped}" is a placeholder description, not a verified email address.'
	return None


def _recipient_inputs_on_page(obs: Observation) -> list[Candidate]:
	return [c for c in obs.candidates.get('TYPE_TEXT', ()) if is_recipient_field(c)]


def _is_compose_screen(obs: Observation) -> bool:
	"""Identify a compose/invite screen while excluding read-only received-email views."""
	if _recipient_inputs_on_page(obs):
		return True
	clicks = obs.candidates.get('CLICK', ())
	has_send = any(is_send_control(c) for c in clicks)
	if not has_send:
		return False
	visible = obs.visible_text or ''
	has_read_only_btn = any(c.name and _READ_ONLY_BUTTON_RE.fullmatch(c.name.strip()) for c in clicks)
	if has_read_only_btn or _READ_ONLY_MAIL_CUE_RE.search(visible):
		return False
	has_compose_input = any(
		c.editable
		and (
			c.rich_text
			or _SUBJECT_FIELD_RE.search(' '.join(p for p in (c.name, c.placeholder or '', c.context.get('nearby_text', '')) if p))
		)
		for c in obs.candidates.get('TYPE_TEXT', ())
	)
	has_compose_cue = bool(_COMPOSE_EDITOR_CUE_RE.search(visible)) or (
		bool(_RECIPIENT_FIELD_RE.search(visible)) and bool(_SUBJECT_FIELD_RE.search(visible))
	)
	return has_compose_input or has_compose_cue


def _is_account_settings_page(obs: Observation) -> bool:
	return bool(_ACCOUNT_SETTINGS_PAGE_RE.search(f'{obs.url} {obs.title}'))


def _extract_segment_emails(line: str, start_re: re.Pattern[str], stop_re: re.Pattern[str] | None = None) -> list[str]:
	"""Extract full emails after start_re while stopping before stop_re (e.g. excluding 收件人/抄送/密送)."""
	match = start_re.search(line)
	if match is None:
		return []
	seg = line[match.end() :]
	if stop_re is not None:
		stop = stop_re.search(seg)
		if stop is not None:
			seg = seg[: stop.start()]
	unmasked = _MASKED_EMAIL_RE.sub(' ', seg)
	return _FULL_EMAIL_RE.findall(unmasked)


def _extract_recipient_segment(line: str) -> str | None:
	"""Return the recipient portion of a visible text line, excluding any sender segment."""
	match = _RECIPIENT_FIELD_RE.search(line)
	if match is None:
		return None
	seg = line[match.end() :]
	sender_stop = _COMPOSE_SENDER_LINE_RE.search(seg)
	if sender_stop is not None:
		seg = seg[: sender_stop.start()]
	return seg


def _iter_observations(obs: Observation | None, history_obs: Sequence[Observation]) -> list[Observation]:
	ordered: list[Observation] = []
	seen_ids: set[int] = set()
	for item in (*history_obs, obs):
		if item is None or item.state_error:
			continue
		obj_id = id(item)
		if obj_id in seen_ids:
			continue
		seen_ids.add(obj_id)
		ordered.append(item)
	return ordered


def _collect_compose_sender_emails(obs: Observation) -> list[str]:
	"""Channel 1: extract sender emails strictly on compose/invite screens."""
	if not _is_compose_screen(obs):
		return []
	found: dict[str, str] = {}
	lines = (obs.visible_text or '').splitlines()
	for idx, line in enumerate(lines):
		match = _COMPOSE_SENDER_LINE_RE.search(line)
		if match is None:
			continue
		same_line = _extract_segment_emails(line, _COMPOSE_SENDER_LINE_RE, _RECIPIENT_STOP_RE)
		if same_line:
			for addr in same_line:
				found.setdefault(addr.lower(), addr)
			continue
		seg = line[match.end() :]
		if _RECIPIENT_STOP_RE.search(seg) or _MASKED_EMAIL_RE.search(seg):
			continue
		# Some webmail UIs (e.g. QQ Mail) render "From:\n<display name>\n<\nuser@qq.com\n>" across adjacent lines.
		checked = 0
		for nxt_raw in lines[idx + 1 :]:
			nxt = nxt_raw.strip()
			if not nxt:
				continue
			checked += 1
			if checked > 4:
				break
			if (
				_MASKED_EMAIL_RE.search(nxt)
				or _RECIPIENT_STOP_RE.search(nxt)
				or _SENDER_LOOKAHEAD_STOP_RE.search(nxt)
				or _COMPOSE_EDITOR_CUE_RE.search(nxt)
				or _COMPOSE_SENDER_LINE_RE.search(nxt)
			):
				break
			addrs = _FULL_EMAIL_RE.findall(nxt)
			if addrs:
				for addr in addrs:
					found.setdefault(addr.lower(), addr)
				break
	for op in ('SELECT', 'CLICK'):
		for cand in obs.candidates.get(op, ()):
			if is_recipient_field(cand):
				continue
			meta_parts = [
				cand.name,
				cand.aria_label or '',
				cand.context.get('nearby_text', ''),
				cand.context.get('field_hint', ''),
				cand.context.get('row', ''),
				cand.context.get('table_row', ''),
				cand.context.get('section', ''),
			]
			meta = ' '.join(p for p in meta_parts if p)
			if not meta or not _COMPOSE_SENDER_CONTROL_RE.search(meta):
				continue
			if _RECIPIENT_STOP_RE.search(meta) and not _COMPOSE_SENDER_LINE_RE.search(meta):
				continue
			value_sources = [cand.name, cand.value or '', cand.option_text or '', cand.aria_label or '']
			for src in value_sources:
				if not src:
					continue
				stop = _RECIPIENT_STOP_RE.search(src)
				seg = src[: stop.start()] if stop is not None else src
				for addr in _FULL_EMAIL_RE.findall(_MASKED_EMAIL_RE.sub(' ', seg)):
					found.setdefault(addr.lower(), addr)
	return list(found.values())


def _collect_account_profile_emails(obs: Observation) -> list[str]:
	"""Channel 2: extract logged-in account emails from explicit account lines and header/profile UI."""
	found: dict[str, str] = {}
	for line in (obs.visible_text or '').splitlines():
		for addr in _extract_segment_emails(line, _ACCOUNT_LINE_RE, _RECIPIENT_STOP_RE):
			found.setdefault(addr.lower(), addr)
	compose = _is_compose_screen(obs)
	for cand in obs.candidates.get('CLICK', ()):
		if is_recipient_field(cand):
			continue
		ctx_values = ' '.join(v for v in cand.context.values() if v)
		combined_meta = f'{cand.name} {cand.aria_label or ""} {ctx_values}'.strip()
		if not combined_meta:
			continue
		if _EXCLUDED_ACCOUNT_UI_RE.search(combined_meta):
			continue
		# 2a: Explicit account/profile/header UI control.
		if _ACCOUNT_UI_CUE_RE.search(combined_meta):
			for src in (cand.name, cand.aria_label or ''):
				for addr in _FULL_EMAIL_RE.findall(_MASKED_EMAIL_RE.sub(' ', src)):
					found.setdefault(addr.lower(), addr)
			continue
		# 2b: Top-header lone account email button/link (strictly excluding mail-list rows and compose controls).
		if (
			not compose
			and cand.rect is not None
			and cand.rect.get('y', 999) <= 80
			and cand.role in {'button', 'link', 'menuitem', 'combobox'}
			and not any(k in cand.context for k in ('table_row', 'row', 'item_position'))
			and _LONE_EMAIL_RE.fullmatch((cand.name or '').strip())
		):
			email = cand.name.strip()
			found.setdefault(email.lower(), email)
	return list(found.values())


def _collect_masked_emails(obs: Observation) -> list[str]:
	"""Collect masked account emails (e.g. 155****3011@163.com) while ignoring recipient input values."""
	masked: dict[str, str] = {}
	for line in (obs.visible_text or '').splitlines():
		# Never extract provenance from a recipient line.
		if _RECIPIENT_FIELD_RE.search(line) and not (_COMPOSE_SENDER_LINE_RE.search(line) or _ACCOUNT_LINE_RE.search(line)):
			continue
		for m in _MASKED_EMAIL_RE.findall(line):
			masked.setdefault(m.lower(), m)
	for op in ('CLICK', 'SELECT', 'TYPE_TEXT'):
		for cand in obs.candidates.get(op, ()):
			if is_recipient_field(cand):
				continue
			sources = [cand.name, cand.aria_label or '', cand.option_text or '']
			if op != 'TYPE_TEXT':
				sources.append(cand.value or '')
			for src in sources:
				for m in _MASKED_EMAIL_RE.findall(src):
					masked.setdefault(m.lower(), m)
	return list(masked.values())


def _collect_settings_page_emails(obs: Observation) -> list[str]:
	"""Collect full emails on explicit account/settings pages solely for masked_expansion."""
	if not _is_account_settings_page(obs):
		return []
	found: dict[str, str] = {}
	for line in (obs.visible_text or '').splitlines():
		if _RECIPIENT_FIELD_RE.search(line) and not (_COMPOSE_SENDER_LINE_RE.search(line) or _ACCOUNT_LINE_RE.search(line)):
			continue
		unmasked = _MASKED_EMAIL_RE.sub(' ', line)
		for addr in _FULL_EMAIL_RE.findall(unmasked):
			found.setdefault(addr.lower(), addr)
	for op in ('CLICK', 'SELECT'):
		for cand in obs.candidates.get(op, ()):
			if is_recipient_field(cand):
				continue
			for src in (cand.name, cand.aria_label or '', cand.value or '', cand.option_text or ''):
				for addr in _FULL_EMAIL_RE.findall(_MASKED_EMAIL_RE.sub(' ', src)):
					found.setdefault(addr.lower(), addr)
	return list(found.values())


def extract_self_identity_evidence(
	obs: Observation | None,
	history_obs: Sequence[Observation] = (),
) -> tuple[list[SelfIdentityEvidence], list[str]]:
	"""Extract typed self-account provenance and masked self emails strictly from trusted channels.

	Never reads captures.records, never pools arbitrary inbox/contact emails, and never reads recipient inputs.
	"""
	observations = _iter_observations(obs, history_obs)
	best_by_email: dict[str, SelfIdentityEvidence] = {}
	masked_seen: dict[str, str] = {}
	settings_candidates: list[tuple[str, int, str]] = []

	def _record(email: str, kind: SelfEvidenceKind, step: int, url: str) -> None:
		low = email.lower()
		ev = SelfIdentityEvidence(email=email, kind=kind, step=step, url=url)
		prev = best_by_email.get(low)
		if prev is None or (_EVIDENCE_PRIORITY[kind], step) >= (_EVIDENCE_PRIORITY[prev.kind], prev.step):
			best_by_email[low] = ev

	for item in observations:
		for m in _collect_masked_emails(item):
			masked_seen.setdefault(m.lower(), m)
		for addr in _collect_compose_sender_emails(item):
			_record(addr, 'compose_sender', item.step, item.url)
		for addr in _collect_account_profile_emails(item):
			_record(addr, 'account_profile', item.step, item.url)
		for addr in _collect_settings_page_emails(item):
			settings_candidates.append((addr, item.step, item.url))

	masked_list = list(masked_seen.values())
	if masked_list:
		for addr, step, url in settings_candidates:
			if any(_matches_masked(addr, m) for m in masked_list):
				_record(addr, 'masked_expansion', step, url)

	ordered_evidence = sorted(
		best_by_email.values(),
		key=lambda ev: (-_EVIDENCE_PRIORITY[ev.kind], -ev.step, ev.email.lower()),
	)
	return ordered_evidence, masked_list


def find_self_compose_control(obs: Observation | None) -> Candidate | None:
	if obs is None:
		return None
	for c in obs.candidates.get('CLICK', ()):
		if c.name and _SELF_COMPOSE_CONTROL_RE.search(c.name):
			return c
	return None


def bind_recipient_value(
	proposed: str | None,
	*,
	goal: str | None,
	target: Candidate,
	obs: Observation | None,
	history_obs: Sequence[Observation] = (),
) -> ValueBinding:
	"""Validate or auto-bind an email recipient value from strict self-account provenance."""
	if not is_recipient_field(target):
		return ValueBinding(field=target.key, value=proposed, source='user')

	goal_emails_low = {e.lower() for e in _FULL_EMAIL_RE.findall(goal or '')}
	self_evidence, masked_emails = extract_self_identity_evidence(obs, history_obs)
	verified_by_low = {ev.email.lower(): ev for ev in self_evidence}
	authorized_low = set(verified_by_low) | goal_emails_low
	native_ctrl = find_self_compose_control(obs)
	native_hint = f' Or click the native "{native_ctrl.name}" control.' if native_ctrl is not None else ''
	self_task = is_self_email_task(goal)

	def _auto_bind_unique_self() -> ValueBinding | None:
		if self_task and len(self_evidence) == 1:
			ev = self_evidence[0]
			return ValueBinding(field=target.key, value=ev.email, source='observed', evidence_id=ev.kind)
		return None

	if proposed is None:
		if (bound := _auto_bind_unique_self()) is not None:
			return bound
		return ValueBinding(
			field=target.key,
			value=None,
			source='unresolved',
			reason=f'No verified recipient address available for {target.element()}.{native_hint}',
		)

	stripped = proposed.strip()
	prop_emails = _FULL_EMAIL_RE.findall(stripped)
	if prop_emails and all(e.lower() in goal_emails_low for e in prop_emails):
		return ValueBinding(field=target.key, value=stripped, source='user')

	bad_reason = _has_masked_or_placeholder(stripped)
	if bad_reason is not None:
		if (bound := _auto_bind_unique_self()) is not None:
			return bound
		return ValueBinding(
			field=target.key,
			value=None,
			source='unresolved',
			reason=(
				f'{bad_reason} Do not type masked or placeholder recipients; read the full sender address (发件人) '
				f'or account settings first.{native_hint}'
			),
		)

	if prop_emails:
		for addr in prop_emails:
			if is_stripped_mask_guess(addr, masked_emails, authorized_low):
				if (bound := _auto_bind_unique_self()) is not None:
					return bound
				return ValueBinding(
					field=target.key,
					value=None,
					source='unresolved',
					reason=(
						f'Rejected unverified recipient "{addr}" (looks like masked account with "*" removed). '
						f'Read the full observed sender address (发件人) or account settings instead of guessing.{native_hint}'
					),
				)

	if self_task:
		if prop_emails and all(e.lower() in authorized_low for e in prop_emails):
			first_ev = verified_by_low.get(prop_emails[0].lower())
			return ValueBinding(
				field=target.key,
				value=stripped,
				source='observed',
				evidence_id=first_ev.kind if first_ev is not None else 'user',
			)
		if (bound := _auto_bind_unique_self()) is not None:
			return bound
		return ValueBinding(
			field=target.key,
			value=None,
			source='unresolved',
			reason=(
				f'Rejected unverified self-recipient "{stripped}" with no trusted self-account provenance. '
				f'Read the compose 发件人 or account settings before typing.{native_hint}'
			),
		)

	return ValueBinding(field=target.key, value=stripped, source='user')


def _extract_action_label_name(target_label: str | None) -> str:
	if not target_label:
		return ''
	matches = _QUOTED_LABEL_RE.findall(target_label)
	if matches:
		return matches[0].strip()
	return target_label.strip()


def _action_is_send_click(act: ActionRecord) -> bool:
	if act.operation != 'CLICK' or act.status != 'executed_ok':
		return False
	label = _extract_action_label_name(act.target_label)
	return bool(label and _SEND_CONTROL_RE.fullmatch(label))


def _action_is_fresh_compose_click(act: ActionRecord) -> bool:
	if act.operation != 'CLICK' or act.status != 'executed_ok':
		return False
	label = _extract_action_label_name(act.target_label)
	if not label or _SELF_COMPOSE_CONTROL_RE.search(label):
		return False
	return bool(_FRESH_COMPOSE_CONTROL_RE.fullmatch(label))


def _compose_route_key(url: str | None) -> str:
	"""Normalize compose URLs so SPA draft-id hash queries (e.g. #/compose -> #/compose?mailid=...) stay one session."""
	if not url:
		return ''
	cleaned = url.strip()
	parts = urlsplit(cleaned)
	if parts.fragment:
		frag = parts.fragment.split('?', 1)[0].rstrip('/') if parts.fragment.startswith('/') else parts.fragment.rstrip('/')
		return f'{parts.scheme}://{parts.netloc}{parts.path.rstrip("/")}#{frag}'
	return cleaned.rstrip('/')


def compose_route_key(url: str | None) -> str:
	"""Public wrapper around compose route normalization."""
	return _compose_route_key(url)


def _url_origin(url: str | None) -> tuple[str, str]:
	if not url:
		return '', ''
	parts = urlsplit(url.strip())
	return parts.scheme.lower(), parts.netloc.lower()


def _action_is_tab_switch(act: ActionRecord) -> bool:
	if 'switch' in act.bu_action:
		return True
	if act.target_key and act.target_key.startswith('tab:'):
		return True
	return bool(act.target_label and act.target_label.startswith('[tab:'))


def _action_tab_id(act: ActionRecord) -> str | None:
	if 'switch' in act.bu_action:
		tab_id = act.bu_action.get('switch', {}).get('tab_id')
		if isinstance(tab_id, str) and tab_id:
			return tab_id[-4:]
	if act.target_node_scope and act.target_node_scope[0]:
		return act.target_node_scope[0][-4:]
	return None


def _current_compose_session_actions(executed_actions: Sequence[ActionRecord], current_url: str) -> list[ActionRecord]:
	"""Return executed_ok actions strictly scoped to the current compose session.

	Preserves the compose session across temporary tab excursions (e.g. clicking a link preview
	that opens a new tab and switching back to the same compose tab), while still resetting on
	Send, GO_BACK on the compose tab, fresh Compose navigation, or cross-tab compose mismatches.
	"""
	cur = _compose_route_key(current_url)
	cur_origin = _url_origin(current_url)
	session_rev: list[ActionRecord] = []
	in_tab_excursion = False
	require_matching_tab_id = False
	active_tab_id: str | None = None

	for act in reversed(executed_actions):
		if act.status != 'executed_ok':
			continue
		after = _compose_route_key(act.url_after)
		before = _compose_route_key(act.url_before)
		is_switch = _action_is_tab_switch(act)
		act_tab = _action_tab_id(act)

		if in_tab_excursion:
			if not cur:
				break
			if after == cur:
				if active_tab_id and act_tab and act_tab != active_tab_id:
					continue
				if require_matching_tab_id and (not active_tab_id or act_tab != active_tab_id):
					continue
				in_tab_excursion = False
				require_matching_tab_id = False
			elif before == cur and after != cur:
				if _action_is_send_click(act) or act.operation == 'GO_BACK':
					break
				if active_tab_id and act_tab and act_tab != active_tab_id:
					continue
				if is_switch:
					if require_matching_tab_id and (not active_tab_id or act_tab != active_tab_id):
						continue
					in_tab_excursion = False
					require_matching_tab_id = False
					continue
				same_tab_proven = bool(active_tab_id and act_tab and act_tab == active_tab_id)
				external_link = (
					not require_matching_tab_id
					and act_tab is None
					and bool(cur_origin[1])
					and _url_origin(act.url_after) != cur_origin
				)
				if same_tab_proven or external_link:
					in_tab_excursion = False
					require_matching_tab_id = False
					continue
				break
			else:
				continue

		if _action_is_send_click(act) or act.operation == 'GO_BACK':
			break
		if cur:
			if after and after != cur:
				break
			if act.operation == 'TYPE_TEXT' and not after and before and before != cur:
				break
		if active_tab_id and act_tab and act_tab != active_tab_id:
			continue
		if active_tab_id is None and act_tab is not None:
			active_tab_id = act_tab
		if is_switch and cur:
			if before and before != cur:
				in_tab_excursion = True
				require_matching_tab_id = False
				continue
			if before == cur:
				# Switched directly from another compose tab into this compose tab: only earlier
				# actions proven to belong to active_tab_id can belong to this compose session.
				if active_tab_id is None:
					break
				in_tab_excursion = True
				require_matching_tab_id = True
				continue
		session_rev.append(act)
		if _action_is_fresh_compose_click(act):
			break
		if cur and before and before != cur:
			# This non-switch action navigated into the current compose URL; exclude everything from earlier pages.
			break
	session_rev.reverse()
	return session_rev


def check_pre_send_recipient(
	goal: str | None,
	obs: Observation,
	target: Candidate,
	*,
	executed_actions: Sequence[ActionRecord] = (),
	history_obs: Sequence[Observation] = (),
) -> ValueBinding | None:
	"""Guard against clicking Send when the email recipient is empty, masked, placeholder, or unverified."""
	if not is_send_control(target):
		return None
	recipient_fields = _recipient_inputs_on_page(obs)
	self_task = is_self_email_task(goal)
	is_compose = bool(recipient_fields) or (self_task and _is_compose_screen(obs))
	if not is_compose:
		return None

	goal_emails_low = {e.lower() for e in _FULL_EMAIL_RE.findall(goal or '')}
	self_evidence, masked_emails = extract_self_identity_evidence(obs, history_obs)
	authorized_low = {ev.email.lower() for ev in self_evidence} | goal_emails_low
	native_ctrl = find_self_compose_control(obs)
	native_hint = f' Use "{native_ctrl.name}" or read the full sender address first.' if native_ctrl is not None else ''

	native_self_clicked = False
	last_recipient_text: str | None = None
	if self_task:
		session_actions = _current_compose_session_actions(executed_actions, obs.url)
		for act in session_actions:
			if act.operation == 'CLICK' and act.target_label and _SELF_COMPOSE_CONTROL_RE.search(act.target_label):
				native_self_clicked = True
				last_recipient_text = None
			elif act.operation == 'TYPE_TEXT' and act.text is not None:
				label = act.target_label or ''
				if _RECIPIENT_FIELD_RE.search(label):
					last_recipient_text = act.text.strip()
					native_self_clicked = False
	native_self_active = native_self_clicked and last_recipient_text is None

	def _self_emails_verified(emails: Sequence[str]) -> bool:
		if not emails:
			return False
		if all(e.lower() in authorized_low for e in emails):
			return True
		if not native_self_active:
			return False
		if masked_emails:
			return all(e.lower() in authorized_low or any(_matches_masked(e, m) for m in masked_emails) for e in emails)
		return len({e.lower() for e in emails}) == 1

	# Step 1: Live recipient <input> value check.
	live_values = [(f, (f.value or '').strip()) for f in recipient_fields if (f.value or '').strip()]
	has_valid_live_email = False
	for field, val in live_values:
		bad = _has_masked_or_placeholder(val)
		if bad is not None:
			return ValueBinding(field=field.key, value=val, source='unresolved', reason=f'Blocked send: {bad}{native_hint}')
		val_emails = _FULL_EMAIL_RE.findall(val)
		for addr in val_emails:
			if addr.lower() not in goal_emails_low and is_stripped_mask_guess(addr, masked_emails, authorized_low):
				return ValueBinding(
					field=field.key,
					value=val,
					source='unresolved',
					reason=f'Blocked send: recipient "{addr}" appears to be an unverified guess from a masked address.{native_hint}',
				)
		if self_task:
			if not val_emails or not _self_emails_verified(val_emails):
				return ValueBinding(
					field=field.key,
					value=val,
					source='unresolved',
					reason=(
						f'Blocked send: self-recipient "{val}" is not verified against trusted self-account provenance.'
						f'{native_hint}'
					),
				)
		if val_emails:
			has_valid_live_email = True
	if has_valid_live_email:
		return None

	# Step 2: Current compose recipient-line chip readback (excluding sender line).
	chip_emails: list[str] = []
	for line in (obs.visible_text or '').splitlines():
		seg = _extract_recipient_segment(line)
		if seg is None:
			continue
		if _MASKED_EMAIL_RE.search(seg):
			return ValueBinding(
				field='recipient',
				value=seg.strip(),
				source='unresolved',
				reason=f'Blocked send: recipient line contains a masked email address.{native_hint}',
			)
		seg_val = re.sub(r'^[\s:：]+', '', seg).strip()
		seg_emails = _FULL_EMAIL_RE.findall(seg_val)
		if seg_val and not seg_emails and _PLACEHOLDER_RECIPIENT_RE.search(seg_val):
			return ValueBinding(
				field='recipient',
				value=seg_val,
				source='unresolved',
				reason=f'Blocked send: recipient line contains placeholder "{seg_val}".{native_hint}',
			)
		for addr in seg_emails:
			if addr.lower() not in goal_emails_low and is_stripped_mask_guess(addr, masked_emails, authorized_low):
				return ValueBinding(
					field='recipient',
					value=addr,
					source='unresolved',
					reason=f'Blocked send: recipient chip "{addr}" appears to be a stripped-mask guess.{native_hint}',
				)
			chip_emails.append(addr)

	for cand in obs.candidates.get('CLICK', ()):
		if not cand.name:
			continue
		ctx = ' '.join(cand.context.values())
		if not _RECIPIENT_FIELD_RE.search(ctx):
			continue
		if _COMPOSE_SENDER_LINE_RE.search(ctx) or _COMPOSE_SENDER_LINE_RE.search(cand.name):
			continue
		if _MASKED_EMAIL_RE.search(cand.name) or ('@' in cand.name and any(ch in cand.name for ch in ('*', '•', '·'))):
			return ValueBinding(
				field='recipient',
				value=cand.name,
				source='unresolved',
				reason=f'Blocked send: recipient chip "{cand.name}" is masked.{native_hint}',
			)
		cand_emails = _FULL_EMAIL_RE.findall(cand.name)
		if not cand_emails and _PLACEHOLDER_RECIPIENT_RE.search(cand.name):
			return ValueBinding(
				field='recipient',
				value=cand.name,
				source='unresolved',
				reason=f'Blocked send: recipient chip "{cand.name}" is a placeholder.{native_hint}',
			)
		for addr in cand_emails:
			if addr.lower() not in goal_emails_low and is_stripped_mask_guess(addr, masked_emails, authorized_low):
				return ValueBinding(
					field='recipient',
					value=addr,
					source='unresolved',
					reason=f'Blocked send: recipient chip "{addr}" appears to be a stripped-mask guess.{native_hint}',
				)
			chip_emails.append(addr)

	if not self_task:
		return None

	if chip_emails:
		if _self_emails_verified(chip_emails):
			return None
		return ValueBinding(
			field='recipient',
			value=', '.join(dict.fromkeys(chip_emails)),
			source='unresolved',
			reason=(
				f'Blocked send: recipient chip "{", ".join(dict.fromkeys(chip_emails))}" is not verified against '
				f'trusted self-account provenance.{native_hint}'
			),
		)

	# Step 3: Current compose session action fallback (strictly after latest Send click or cross-URL navigation).
	if last_recipient_text is not None:
		bad = _has_masked_or_placeholder(last_recipient_text)
		if bad is not None:
			return ValueBinding(field='recipient', value=last_recipient_text, source='unresolved', reason=f'Blocked send: {bad}')
		typed_emails = _FULL_EMAIL_RE.findall(last_recipient_text)
		if typed_emails and all(
			e.lower() in authorized_low and not is_stripped_mask_guess(e, masked_emails, authorized_low) for e in typed_emails
		):
			return None
		return ValueBinding(
			field='recipient',
			value=last_recipient_text,
			source='unresolved',
			reason=(
				f'Blocked send: last typed recipient "{last_recipient_text}" is not verified against '
				f'trusted self-account provenance.{native_hint}'
			),
		)

	if native_self_clicked:
		return None

	return ValueBinding(
		field='recipient',
		value=None,
		source='unresolved',
		reason=(
			'Blocked send: no verified recipient email is set for this self-send task. '
			f'Enter your observed full account email before clicking Send.{native_hint}'
		),
	)
