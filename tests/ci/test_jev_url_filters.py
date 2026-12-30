"""Only verified filter values belong in the new Planner header."""

import pytest

from browser_use.agent.jev.url_filters import format_verified_url_filters, is_http_page
from browser_use.agent.jev.views import PAGE_TEXT_LIMIT, JevSettings
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_executor import close_driver
from tests.ci.test_jev_latency_phase1 import _make_summary

PAGE = 'https://arbitrary.test/any/path?'
DOM = '<browser_state>\nCurrent tab: search\nInteractive elements:\n[1]<button>Search\n</browser_state>\n'


@pytest.mark.parametrize(
	'base', ['https://arbitrary.test/any/path', 'http://localhost:8080/', 'https://[::1]/a', 'https://例子.测试/目录']
)
def test_http_pages_use_identical_filter_semantics(base):
	url = base + '?sort=upvoted_count&vertical=answer&time_interval=half_a_year&order=Desc-2&category=A9_x&time_range=last_30d'
	assert is_http_page(url)
	assert format_verified_url_filters(url) == (
		'Verified URL filters: vertical=answer, time_interval=half_a_year, sort=upvoted_count, '
		'order=Desc-2, category=A9_x, time_range=last_30d'
	)
	assert format_verified_url_filters(url, aligned=False) is None


@pytest.mark.parametrize(
	'url',
	[
		'',
		'//missing.test/',
		'http:relative',
		'https:///path',
		'https://[invalid/',
		'https://user:pass@example.test/',
		'https://host:bad/',
		'https://host:99999/',
		'https://bad host/',
		'https://bad\nhost/',
		'https://a..b/',
		'about:blank',
		'chrome://settings/',
		'file:///local',
		'data:text/plain,ok',
		'ftp://example.test/',
	],
)
def test_invalid_or_non_http_input_never_triggers_or_echoes(url):
	assert not is_http_page(url + '?sort=new')
	assert format_verified_url_filters(url + '?sort=new') is None


def test_sensitive_and_unknown_keys_and_fragment_are_never_rendered():
	private = (
		'token=abc&xsec_token=xyz&secret=short&auth=xx&sig=hi&ticket=123&session=ab&uid=99&cookie=id&sid=1&pass=xyz&key=key1'
	)
	secret = private + '&Q=private&keyword=classified&search=hidden&next=https%3A%2F%2Fexample.test&debug=1'
	assert format_verified_url_filters(PAGE + secret) is None
	assert (
		format_verified_url_filters(PAGE + secret + '&order=asc#sort=private&category=hidden')
		== 'Verified URL filters: order=asc'
	)
	assert format_verified_url_filters('https://example.test/#?sort=new') is None
	assert format_verified_url_filters(PAGE + 'sort=created&vertical=answer&Vertical=') == 'Verified URL filters: sort=created'
	assert format_verified_url_filters(PAGE + 'sort=created&%73ort=created') is None
	assert format_verified_url_filters(PAGE + 'Order=old&ORDER=desc&order=asc&atten=1&ATTEN=0') is None
	assert format_verified_url_filters(PAGE + 'sort=asc\n&atten=1') is None
	assert format_verified_url_filters(PAGE + 'checKin=2026-12-29&checkout=2026-12-30') is None


@pytest.mark.parametrize('key', ['sort', 'order', 'vertical', 'category', 'time_interval', 'time_range'])
def test_identifiers_are_bounded_ascii_and_decoded_once(key):
	value = 'aB_9-' + 'x' * 27
	assert format_verified_url_filters(PAGE + key + '=' + value) == f'Verified URL filters: {key}={value}'
	assert format_verified_url_filters(PAGE + key + '=%61sc') == f'Verified URL filters: {key}=asc'
	for invalid in ['', '中文', value + 'X', 'a+b', 'https%3A%2F%2Fhost', 'a%0Ab', '%25', '%2561', 'a%26b', 'abc%zz', 'a.b']:
		assert format_verified_url_filters(PAGE + key + '=' + invalid) is None


def test_field_and_line_budgets_never_split_a_value_or_stay():
	url = PAGE + 'sort=x&order=y&vertical=z&category=t&time_interval=d&time_range=y&atten=0'
	line = format_verified_url_filters(url)
	assert line and len(line.split(', ')) == 6
	long = 'Z' * 32
	url = PAGE + '&'.join(f'{key}={long}' for key in ('sort', 'order', 'vertical', 'time_range', 'time_interval', 'category'))
	line = format_verified_url_filters(url + '&check_in=2026-06-01&check_out=2026-06-04')
	assert line and len(line) <= 160 and len(line.splitlines()) == 1
	assert 'checkin=2026-06-01, checkout=2026-06-04, nights=3' in line
	assert all(field.split('=')[1] in {long, '2026-06-01', '2026-06-04', '3'} for field in line.split(', '))


def test_search_terms_only_produce_a_normalized_match_flag():
	url = PAGE + 'atten=1&timescope=custom%3A2026-12-21%3A2026-12-28&q=ＡＢＣ++书'
	line = 'Verified URL filters: atten=1, timescope=custom:2026-12-21:2026-12-28'
	assert format_verified_url_filters(url) == line
	assert format_verified_url_filters(url, target_query='  ') == line
	assert format_verified_url_filters(url, target_query='abc 书') == line + ', q_match=match'
	assert format_verified_url_filters(url, target_query='其他') == line + ', q_match=mismatch'
	assert format_verified_url_filters(url + '&Q=another', target_query='abc 书') == line
	period = 'custom:2024-02-29-08:2024-02-29-09'
	assert (
		format_verified_url_filters(PAGE + 'atten=0&timescope=' + period) == f'Verified URL filters: atten=0, timescope={period}'
	)


@pytest.mark.parametrize(
	'value',
	['bad%zz', '%FF', '%2561', 'HTTP%3Afoo', 'https://evil.test', 'fake%3A%2F%2Fbad', '%00', '%0A', '%7F', 'x' * 41, 'ok&q='],
)
def test_unsafe_field_is_omitted_even_from_comparison(value):
	assert format_verified_url_filters(PAGE + 'atten=1&q=' + value, target_query='ok') == 'Verified URL filters: atten=1'


@pytest.mark.parametrize(
	'period',
	['2025-02-29:2025-03-02', '2026-12-01:2026-11-30', '2026-01-01-10:2026-01-01-09', '2026-01-01-00:2026-01-01-24'],
)
def test_invalid_ranges_and_boolean_flags(period):
	assert format_verified_url_filters(PAGE + 'atten=2&timescope=custom:' + period) is None


def test_trip_dates_must_be_one_unambiguous_positive_stay():
	stays = 'http://lodging.example.test/booking/'
	line = 'Verified URL filters: checkin=2026-12-29, checkout=2026-12-30, nights=1'
	assert format_verified_url_filters(stays + 'list?checkin=2026-12-29&checkout=2026-12-30') == line
	assert format_verified_url_filters(stays + 'detail/?checkIn=2026-12-29&checkOut=2026-12-30') == line
	assert format_verified_url_filters(PAGE + 'CHECK_IN=2026-12-29&Check_Out=2026-12-30') == line
	assert (
		format_verified_url_filters(PAGE + 'checkin=2026-99-12&checkout=2026-12-30&sort=asc') == 'Verified URL filters: sort=asc'
	)
	for query in (
		'CHECK_IN=2026-12-29&checkin=2026-12-29&checkout=2026-12-30',
		'checkIn=2026-12-29&check_out=2026-12-30&checkOut=2026-12-30',
		'checkIn=2026-12-29&checkin=2026-12-29&checkout=2026-12-30',
		'checkin=2026-12-29&checkOut=2026-12-30&checkout=',
		'checkin=2026-02-29&checkout=2026-03-01',
		'checkin=2026-12-29&checkout=2026-12-29',
		'checkin=2026-12-30&checkout=2026-12-29',
		'checkin=2026-12-29',
	):
		assert format_verified_url_filters(stays + 'list?' + query) is None


@pytest.fixture
async def planner(monkeypatch, tmp_path, request):
	wave4, skills = getattr(request, 'param', ('1', '1'))
	monkeypatch.setenv('JEV_WAVE4_COLLECTION', wave4)
	monkeypatch.setenv('JEV_SKILLS', skills)
	settings = JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace.jsonl', capture_dir=tmp_path)
	agent = make_agent('Read results', [], settings)
	ex = agent._jev
	assert ex is not None and ex.planner_context is not None
	try:
		yield ex
	finally:
		await close_driver(agent)


@pytest.mark.parametrize('truncated', [False, True])
async def test_filter_is_scoped_to_current_header_and_preserves_capture_source(planner, truncated):
	url = PAGE + 'sort=created&token=abc'
	text = 'Search results' + ('\n' + 'x' * PAGE_TEXT_LIMIT if truncated else '')
	planner.agent.state.n_steps = 1
	planner._routed_observation = _make_summary(url=url, text=text)
	planner.planner_context.page = (url, text)
	planner.captures.add(None, 1, {'url': url, 'title': 'Search', 'text': text}, summarize=False)
	first = planner.render_planner_state('Read results', '', DOM)
	browser = first.split('<browser_state>\n', 1)[1].split('</browser_state>', 1)[0]
	assert 'Verified URL filters: sort=created\n' in browser.split('Interactive elements:', 1)[0]
	assert 'token=abc' not in browser
	assert first.count('Verified URL filters:') == 1
	viewport = 'Search results\n[truncated]' if truncated else text
	assert f'<viewport>\n{viewport}\n</viewport>' in first
	assert '"text_source":"viewport of observation step 1"' in first

	planner.planner_context.commit(None, [])
	planner.agent.state.n_steps = 2
	next_url = PAGE + 'q=another'
	planner._routed_observation = _make_summary(url=next_url, text='Other results')
	planner.planner_context.page = (next_url, 'Other results')
	second = planner.render_planner_state('Read results', '', DOM)
	assert second.startswith(first) and 'Other results' in second[len(first) :]
	assert 'Verified URL filters:' not in second[len(first) :]


@pytest.mark.parametrize('planner', [('0', '1'), ('1', '0')], indirect=True)
async def test_disabled_paths_leave_header_alone(planner):
	url = PAGE + 'vertical=answer'
	planner._routed_observation = _make_summary(url=url)
	planner.planner_context.page = (url, 'Form page visible text')
	assert 'Verified URL filters:' not in planner.render_planner_state('Read results', '', DOM)


@pytest.mark.parametrize('failure', ['drift', 'error', 'changed', 'missing'])
async def test_unaligned_route_omits_filters(planner, failure):
	url = PAGE + 'vertical=answer'
	summary = _make_summary(url=url)
	if failure == 'drift':
		summary.jev_alignment_drift = {'changed': True}
	elif failure == 'error':
		summary.state_error = 'Failed to read page'
	elif failure == 'changed':
		assert summary.jev_viewport is not None
		summary.jev_viewport['url'] = PAGE + 'sort=created'
	else:
		summary.jev_viewport = None
	planner._routed_observation = summary
	planner.planner_context.page = (url, 'Form page visible text')
	assert 'Verified URL filters:' not in planner.render_planner_state('Read results', '', DOM)
