"""Exact interstitial routes and verified, non-secret Planner filter fields."""

import re
import unicodedata
from collections import Counter
from collections.abc import Collection
from datetime import date, datetime
from urllib.parse import SplitResult, parse_qs, parse_qsl, urlsplit

_ZHIHU = {
	'vertical': {'answer'},
	'time_interval': {'a_day', 'a_week', 'a_month', 'three_months', 'half_a_year', 'a_year'},
	'sort': {'upvoted_count', 'created'},
}
_DATE = r'[0-9]{4}-[0-9]{2}-[0-9]{2}'
_WEIBO_DATE = rf'({_DATE})(?:-([0-9]{{1,2}}))?'
_UNSAFE_VALUE = re.compile(r'[%\x00-\x1f\x7f\ufffd]|://|https?:', re.IGNORECASE)


def _http_url(url: str) -> SplitResult | None:
	# urlsplit silently strips literal tabs and newlines.
	if re.search(r'[\x00-\x1f\x7f]', url):
		return None
	try:
		parts = urlsplit(url)
	except ValueError:
		return None
	return parts if parts.scheme in {'http', 'https'} and parts.username is None else None


def is_known_transient_interstitial(url: str) -> bool:
	parts = _http_url(url)
	return (
		parts is not None
		and parts.hostname in {'wx.mail.qq.com', 'mail.qq.com'}
		and parts.path in {'/list/readtemplate', '/cgi-bin/readtemplate'}
		and parse_qs(parts.query, keep_blank_values=True).get('name') == ['login_jump.html']
	)


def _values(query: str, allowed: Collection[str]) -> dict[str, str]:
	pairs = parse_qsl(query, keep_blank_values=True)
	# Count before validation so an invalid or empty duplicate still disqualifies the field.
	counts = Counter(key.lower() for key, _ in pairs)
	return {
		key.lower(): value
		for key, value in pairs
		if key in allowed and counts[key.lower()] == 1 and 0 < len(value) <= 40 and not _UNSAFE_VALUE.search(value)
	}


def _valid_timescope(value: str) -> bool:
	match = re.fullmatch(rf'custom:{_WEIBO_DATE}:{_WEIBO_DATE}', value)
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


def _verified_fields(parts: SplitResult, target_query: str | None) -> dict[str, str]:
	if parts.hostname == 'www.zhihu.com' and parts.path == '/search':
		values = _values(parts.query, _ZHIHU)
		return {key: values[key] for key, choices in _ZHIHU.items() if values.get(key) in choices}
	if parts.hostname == 's.weibo.com' and parts.path == '/weibo':
		values = _values(parts.query, ('atten', 'timescope', 'q'))
		fields: dict[str, str] = {}
		if values.get('atten') in {'0', '1'}:
			fields['atten'] = values['atten']
		if _valid_timescope(values.get('timescope', '')):
			fields['timescope'] = values['timescope']
		if (target := _normalized(target_query or '')) and (query := _normalized(values.get('q', ''))):
			fields['q_match'] = 'match' if query == target else 'mismatch'
		return fields
	if parts.hostname == 'hotels.ctrip.com' and (parts.path == '/hotels/list' or parts.path.startswith('/hotels/detail/')):
		values = _values(parts.query, ('checkin', 'checkIn', 'checkout', 'checkOut'))
		start, end = values.get('checkin', ''), values.get('checkout', '')
		if re.fullmatch(_DATE, start) and re.fullmatch(_DATE, end):
			try:
				nights = (date.fromisoformat(end) - date.fromisoformat(start)).days
			except ValueError:
				return {}
			if nights > 0:
				return {'checkin': start, 'checkout': end, 'nights': str(nights)}
	return {}


def format_verified_url_filters(url: str, *, target_query: str | None = None, aligned: bool = True) -> str | None:
	"""Return one bounded filter line, omitting the raw search term even when it matches."""
	if not aligned or not (parts := _http_url(url)):
		return None
	line = ''
	for key, value in list(_verified_fields(parts, target_query).items())[:6]:
		addition = (', ' if line else 'Verified URL filters: ') + f'{key}={value}'
		if len(line) + len(addition) <= 160:
			line += addition
	return line or None
