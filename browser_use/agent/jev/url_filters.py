"""Validate HTTP pages and render bounded, typed filter values for the Planner."""

import re
import unicodedata
from datetime import date, datetime
from urllib.parse import parse_qsl

from pydantic import AnyHttpUrl, TypeAdapter, ValidationError

_HTTP_PAGE = TypeAdapter(AnyHttpUrl)
_IDENTIFIERS = ('vertical', 'time_interval', 'sort', 'order', 'category', 'time_range')
_ALIASES = {'check_in': 'checkin', 'check_out': 'checkout'}
_ALLOWED = {*_IDENTIFIERS, 'checkin', 'checkout', 'atten', 'timescope', 'q'}
_DATE = r'[0-9]{4}-[0-9]{2}-[0-9]{2}'
_ENDPOINT = rf'({_DATE})(?:-([0-9]{{1,2}}))?'
_UNSAFE_VALUE = re.compile(r'[%\x00-\x1f\x7f\ufffd]|//|https?:', re.IGNORECASE)


def is_http_page(url: str) -> bool:
	try:
		page = _HTTP_PAGE.validate_python(url, strict=True)
	except ValidationError:
		return False
	host = page.host
	return bool(host and not host.startswith('.') and '..' not in host and page.username is None and page.password is None)


# The earlier offline replay imports this name. Eligibility alone never decides whether to wait.
is_known_transient_interstitial = is_http_page


def _values(query: str) -> dict[str, str]:
	values: dict[str, str] = {}
	for key, value in parse_qsl(query, keep_blank_values=True):
		if not key.isascii():
			continue
		key = key.lower()
		key = _ALIASES.get(key, key)
		if key not in _ALLOWED:
			continue
		# Keep a rejected key present so a later occurrence cannot revive it.
		if key in values or len(value) > 40 or _UNSAFE_VALUE.search(value):
			value = ''
		values[key] = value
	return values


def _valid_timescope(value: str) -> bool:
	match = re.fullmatch(rf'custom:{_ENDPOINT}:{_ENDPOINT}', value)
	if not match:
		return False
	start, start_hour, end, end_hour = match.groups()
	if bool(start_hour) != bool(end_hour):
		return False
	try:
		first = datetime.fromisoformat(start).replace(hour=int(start_hour or 0))
		last = datetime.fromisoformat(end).replace(hour=int(end_hour or 0))
		return first <= last
	except ValueError:
		return False


def _normalized(text: str) -> str:
	return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _verified_fields(query: str, target_query: str | None) -> dict[str, str]:
	values = _values(query)
	fields: dict[str, str] = {}
	# Put a verified stay first so the field and character limits cannot split its three values.
	start, end = values.get('checkin', ''), values.get('checkout', '')
	if re.fullmatch(_DATE, start) and re.fullmatch(_DATE, end):
		try:
			nights = (date.fromisoformat(end) - date.fromisoformat(start)).days
		except ValueError:
			nights = 0
		if nights > 0:
			fields.update(checkin=start, checkout=end, nights=str(nights))
	for key in _IDENTIFIERS:
		if re.fullmatch(r'[a-zA-Z0-9_-]{1,32}', values.get(key, '')):
			fields[key] = values[key]
	if values.get('atten') in {'0', '1'}:
		fields['atten'] = values['atten']
	if _valid_timescope(values.get('timescope', '')):
		fields['timescope'] = values['timescope']
	if (target := _normalized(target_query or '')) and (term := _normalized(values.get('q', ''))):
		fields['q_match'] = 'match' if term == target else 'mismatch'
	return fields


def format_verified_url_filters(url: str, *, target_query: str | None = None, aligned: bool = True) -> str | None:
	"""Return one bounded filter line, omitting the raw search term even when it matches."""
	if not aligned:
		return None
	address, _, query = url.partition('#')[0].partition('?')
	if not query or re.search(r'[\x00-\x1f\x7f]', query) or not is_http_page(address):
		return None
	line = ''
	for key, value in list(_verified_fields(query, target_query).items())[:6]:
		addition = (', ' if line else 'Verified URL filters: ') + f'{key}={value}'
		if len(line) + len(addition) <= 160:
			line += addition
	return line or None
