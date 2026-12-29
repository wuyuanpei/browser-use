"""Pure rules shared by observation, decision routing, and evidence collection."""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from urllib.parse import urlsplit, urlunsplit

from browser_use.agent.jev.views import LINKS_LIMIT_CHARS, Candidate

TWO_LEVEL_SUFFIXES = frozenset(
	'com.cn net.cn org.cn gov.cn edu.cn ac.cn com.hk com.tw org.tw com.sg com.my co.in co.uk org.uk ac.uk gov.uk '
	'co.jp ne.jp or.jp ac.jp co.kr or.kr com.au net.au org.au edu.au gov.au co.nz org.nz com.br com.mx com.ar com.tr co.za'.split()
)

_EFFECT_LABELS = {
	'bookmark': ('收藏', '取消收藏', '已收藏', 'bookmark', 'add to favorites', 'remove from favorites'),
	'like': ('点赞', '取消点赞', 'like', 'unlike'),
	'follow': ('关注', '取消关注', '已关注', '回关', '互相关注', 'follow', 'unfollow'),
	'send': ('发送', '发送邮件', 'send'),
	'publish': ('发布', 'publish', 'post'),
	'delete': ('删除', '确认删除', 'delete'),
	'share': ('创建分享', 'create share link'),
	'pay': ('支付', '付款', '立即支付', 'pay', 'pay now'),
	'order': ('下单', '提交订单', '立即购买', 'place order', 'buy now'),
	'booking': ('确认预订', '预订', 'confirm booking', 'book now', 'reserve'),
}
_SETTING_NAME = re.compile(r'(?:(?:启用|开启|停用|禁用).+功能|(?:enable|disable) .+)')
_DELETE_NON_DESTRUCTIVE = re.compile(r'^删除线(?:$|[\s(\[（【:：\-_/·•a-zA-Z]|样式|格式|效果|快捷|按钮)')
_NON_SUBMISSION_SUFFIX = re.compile(
	r'^(?:[\s:：\-_/·•]*(?:设置|选项|配置|偏好|权限|规则|规范|说明|帮助)|'
	r'[\s:：\-_/·•]+(?:settings?|options?|config(?:uration)?|preferences?|permissions?|rules?|help))$',
	re.IGNORECASE,
)
_MULTILINE_EDITOR_MIN_HEIGHT = 140
SEND_EFFECTS = frozenset({'send', 'publish', 'share'})
SOCIAL_TOGGLES = frozenset({'like', 'bookmark', 'follow'})
_SITE_FAMILIES = (
	frozenset({'taobao.com', 'tmall.com'}),
	frozenset({'jd.com', '3.cn', 'jd.hk'}),
	frozenset({'weibo.com', 'weibo.cn'}),
	frozenset({'163.com', '126.com', 'yeah.net'}),
	frozenset({'qq.com', 'weixin.qq.com'}),
)
_REGULATORY_HOSTS = frozenset({'beian.miit.gov.cn', 'beian.gov.cn', 'beian.mps.gov.cn'})


def is_regulatory_host(host: str) -> bool:
	return bool(host) and any(host == domain or host.endswith('.' + domain) for domain in _REGULATORY_HOSTS)


def is_regulatory_url(url: object) -> bool:
	if not isinstance(url, str) or not url:
		return False
	try:
		host = (urlsplit(url).hostname or '').lower().rstrip('.')
	except ValueError:
		return False
	return is_regulatory_host(host)


def http_url(value: object) -> bool:
	if not isinstance(value, str):
		return False
	try:
		parts = urlsplit(value)
		return parts.scheme in {'http', 'https'} and bool(parts.hostname)
	except ValueError:
		return False


def document_key(url: str) -> str:
	parts = urlsplit(url)
	return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, ''))


def content_lines(text: str) -> list[str]:
	return [line for raw in text.splitlines() if (line := ' '.join(raw.split()))]


def observed_link_pairs(links: list[dict[str, str]]) -> list[dict[str, str]]:
	seen: set[tuple[str, str]] = set()
	result: list[dict[str, str]] = []
	remaining = LINKS_LIMIT_CHARS
	for link in links:
		url, text = link.get('url'), link.get('text')
		if not isinstance(url, str) or not http_url(url) or not isinstance(text, str) or not text.strip() or len(text) > 300:
			continue
		size = len(url) + len(text)
		if size <= remaining and (url, text) not in seen:
			result.append({'url': url, 'text': text})
			seen.add((url, text))
			remaining -= size
	return result


def registrable_domain(host: str) -> str:
	host = host.strip().rstrip('.').lower()
	if '.' not in host:
		return host
	try:
		ipaddress.ip_address(host)
		return host
	except ValueError:
		pass
	labels = host.split('.')
	count = 3 if '.'.join(labels[-2:]) in TWO_LEVEL_SUFFIXES else 2
	return '.'.join(labels[-count:])


def site_of(url: str) -> str | None:
	return registrable_domain(urlsplit(url).hostname or '') if http_url(url) else None


def same_site_family(a: str | None, b: str | None) -> bool:
	return a == b or (a is not None and b is not None and any(a in group and b in group for group in _SITE_FAMILIES))


def is_ordinary_submit(tag: str, input_type: str | None, button_type: str | None, in_form: bool) -> bool:
	if tag == 'input':
		return input_type in {'submit', 'image'}
	return tag == 'button' and in_form and (button_type or 'submit').lower() == 'submit'


def select_match_text(options: list[tuple[str, str | None]], k: int) -> str | None:
	"""Return an argument that BU's first text-or-value match resolves to option k."""
	earlier: set[str] = set()
	for text, value in options[:k]:
		earlier.add(text.lower())
		earlier.add(text.lower() if value is None else value.lower())
	text, value = options[k]
	for key in (value, text):
		if key and key.lower() not in earlier:
			return key
	return None


_FORBIDS_SAVE_RE = re.compile(
	r'(?:不要|不用|切勿|请勿|无需|别|勿)\s*(?:点|点击|按)?\s*(?:保存|提交(?:或|和|/)?保存)|'
	r"(?:do\s+not|don't|never)\s+(?:click|press|hit|tap)?\s*(?:the\s+)?save(?:\s+(?:button|changes|draft))?\b",
	re.IGNORECASE,
)
_CONDITIONAL_SAVE_RE = re.compile(
	r'先\s*(?:不要|别|勿)\s*(?:点|点击|按)?\s*保存.*?(?:再|后|完成后|确认后).{0,12}(?:点|点击|按)?\s*保存|'
	r"(?:do\s+not|don't)\s+(?:click\s+)?save\s+(?:until|before)\b",
	re.IGNORECASE,
)
_FORBIDS_SUBMIT_RE = re.compile(
	r'(?:不要|不用|切勿|请勿|无需|别|勿)\s*(?:点|点击|按)?\s*(?:保存(?:或|和|/)?)?提交|'
	r"(?:do\s+not|don't|never)\s+(?:click|press|hit|tap)?\s*(?:the\s+)?submit(?:\s+(?:button|form|application))?\b",
	re.IGNORECASE,
)
_CONDITIONAL_SUBMIT_RE = re.compile(
	r'先\s*(?:不要|别|勿)\s*(?:点|点击|按)?\s*提交.*?(?:再|后|完成后|确认后).{0,12}(?:点|点击|按)?\s*提交|'
	r"(?:do\s+not|don't)\s+(?:click\s+)?submit\s+(?:until|before)\b",
	re.IGNORECASE,
)
_SAVE_CONTROL_LABELS = frozenset(
	{
		'保存',
		'保存修改',
		'保存更改',
		'保存草稿',
		'确认保存',
		'立即保存',
		'保存并提交',
		'save',
		'save changes',
		'save draft',
		'save and submit',
		'save & submit',
	}
)
_SUBMIT_CONTROL_LABELS = frozenset(
	{
		'提交',
		'确认提交',
		'立即提交',
		'提交申请',
		'提交表单',
		'提交订单',
		'保存并提交',
		'submit',
		'submit form',
		'submit application',
		'save and submit',
		'save & submit',
	}
)


def forbids_save(goal: str) -> bool:
	return bool(goal and _FORBIDS_SAVE_RE.search(goal) and not _CONDITIONAL_SAVE_RE.search(goal))


def forbids_submit(goal: str) -> bool:
	return bool(goal and _FORBIDS_SUBMIT_RE.search(goal) and not _CONDITIONAL_SUBMIT_RE.search(goal))


def _norm_control_label(name: str) -> str:
	return re.sub(r'^[\s+＋]+', '', strip_icon_glyphs(name)).strip().casefold()


def is_save_control(role: str, name: str) -> bool:
	return role in {'button', 'menuitem', 'switch'} and _norm_control_label(name) in _SAVE_CONTROL_LABELS


def is_submit_control(role: str, name: str) -> bool:
	return role in {'button', 'menuitem', 'switch'} and _norm_control_label(name) in _SUBMIT_CONTROL_LABELS


def strip_icon_glyphs(name: str) -> str:
	return ''.join(ch for ch in name if unicodedata.category(ch) != 'Co')


def risky_effect(
	role: str, name: str, extra_labels: list[str] | None = None, *, action_hint: str | None = None, in_nav: bool = False
) -> str | None:
	if role in {'link', 'tab', 'navigation'}:
		return None
	if role not in {'button', 'menuitem', 'switch'}:
		return action_hint if (not in_nav and action_hint in SOCIAL_TOGGLES) else None
	normalized = re.sub(r'^[\s+＋]+', '', strip_icon_glyphs(name)).strip().casefold()
	if normalized:
		for effect, labels in _EFFECT_LABELS.items():
			for label in sorted(labels, key=len, reverse=True):
				if normalized.startswith(label):
					if effect == 'delete' and _DELETE_NON_DESTRUCTIVE.match(normalized):
						break
					remainder = normalized[len(label) :]
					if (
						not remainder
						or (not label.isascii() and effect != 'follow')
						or remainder[0].isspace()
						or unicodedata.category(remainder[0]).startswith('P')
						or (effect == 'follow' and unicodedata.category(remainder[0]).startswith('S'))
					):
						if effect != 'delete' and remainder and _NON_SUBMISSION_SUFFIX.fullmatch(remainder):
							break
						return None if in_nav and effect in SOCIAL_TOGGLES else effect
		if _SETTING_NAME.fullmatch(normalized):
			return 'account_setting'
		if extra_labels and any(normalized == label.strip().casefold() for label in extra_labels):
			return 'custom'
	if not in_nav and action_hint in SOCIAL_TOGGLES:
		return action_hint
	return None


def same_document_candidate(field: Candidate, control: Candidate) -> bool:
	"""Return False only when both candidates carry confirmed distinct document identities."""
	return field.document_key is None or control.document_key is None or field.document_key == control.document_key


def is_multiline_document_editor(field: Candidate) -> bool:
	return (field.rich_text or field.tag == 'textarea') and (
		field.tag in {'body', 'html'} or (field.rect is not None and field.rect['h'] >= _MULTILINE_EDITOR_MIN_HEIGHT)
	)


def enter_effect(field: Candidate, click_candidates: list[Candidate]) -> tuple[str, Candidate] | None:
	"""Find the control whose effect Enter in this form or editor can trigger."""
	if is_multiline_document_editor(field):
		return None
	same_doc = [c for c in click_candidates if same_document_candidate(field, c)]
	if field.form_key is not None:
		if field.rich_text or field.tag == 'textarea':
			# Compact <form><textarea> / chat boxes can trigger a Send button on Enter, but not Publish/Submit.
			controls = [c for c in same_doc if c.form_key == field.form_key and c.risky_effect == 'send']
		else:
			controls = [
				c
				for c in same_doc
				if c.form_key == field.form_key and c.risky_effect and (c.is_submit or c.risky_effect not in SOCIAL_TOGGLES)
			]
		controls.sort(key=lambda c: not c.is_submit)
	else:
		allowed = {'send'} if (field.rich_text or field.tag == 'textarea') else SEND_EFFECTS
		controls = [c for c in same_doc if c.dialog_key == field.dialog_key and c.risky_effect in allowed]
	for control in controls:
		if control.risky_effect:
			return control.risky_effect, control
	return None
