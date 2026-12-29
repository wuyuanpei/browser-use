"""Verify the filter line independently of any other URL representation in the prompt."""

import pytest

from browser_use.agent.jev.url_filters import format_verified_url_filters, is_known_transient_interstitial
from browser_use.agent.jev.views import PAGE_TEXT_LIMIT, JevSettings
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_executor import close_driver
from tests.ci.test_jev_latency_phase1 import _make_summary

ZHIHU = 'https://www.zhihu.com/search?'
WEIBO = 'https://s.weibo.com/weibo?'
CTRIP = 'https://hotels.ctrip.com/hotels/'
DOM = '<browser_state>\nCurrent tab: search\nInteractive elements:\n[1]<button>Search\n</browser_state>\n'


def test_exact_interstitial_route_and_single_decoding():
	assert is_known_transient_interstitial('https://wx.mail.qq.com/list/readtemplate?name=login_jump.html')
	assert is_known_transient_interstitial('http://mail.qq.com/cgi-bin/readtemplate?x=1&name=login_jump%2Ehtml')
	for url in (
		'ftp://wx.mail.qq.com/list/readtemplate?name=login_jump.html',
		'https://wx.mail.qq.com.example.org/list/readtemplate?name=login_jump.html',
		'https://mail.qq.com/list/readtemplate/other?name=login_jump.html',
		'https://mail.qq.com/list/readtemplate?name=login_jump.html&name=',
		'https://mail.qq.com/list/readtemplate?name=login_jump%252Ehtml',
		'https://mail.qq.com/list/readtemplate#name=login_jump.html',
		'https://mail.qq.com/list/readtemplate?next=login_jump.html',
	):
		assert not is_known_transient_interstitial(url)


def test_zhihu_exposes_only_verified_filters():
	url = ZHIHU + 'token=abc&xsec_token=xyz&sort=upvoted_count&vertical=answer&time_interval=half_a_year&q=secret'
	assert (
		format_verified_url_filters(url) == 'Verified URL filters: vertical=answer, time_interval=half_a_year, sort=upvoted_count'
	)
	assert format_verified_url_filters(url, aligned=False) is None
	assert format_verified_url_filters(ZHIHU + 'sort=created&vertical=answer&Vertical=') == 'Verified URL filters: sort=created'
	assert format_verified_url_filters(ZHIHU + 'sort=created&%73ort=created') is None
	assert format_verified_url_filters(ZHIHU + 'sort=unknown&vertical=unknown&time_interval=unknown') is None
	assert format_verified_url_filters(ZHIHU + 'token=abc&xsec_token=xyz#sort=created') is None
	assert format_verified_url_filters('https://www.xiaohongshu.com/explore/note?xsec_token=xyz&sort=created') is None
	assert format_verified_url_filters('https://www.zhihu.com/search/other?sort=created') is None
	assert format_verified_url_filters('https://www.zhihu.com.example.org/search?sort=created') is None
	assert format_verified_url_filters('https://[invalid/search?sort=created') is None


def test_weibo_never_echoes_the_query():
	url = WEIBO + 'atten=1&timescope=custom%3A2026-12-21%3A2026-12-28&q=ＡＢＣ++书'
	line = 'Verified URL filters: atten=1, timescope=custom:2026-12-21:2026-12-28'
	assert format_verified_url_filters(url) == line
	assert format_verified_url_filters(url, target_query='  ') == line
	assert format_verified_url_filters(url, target_query='abc 书') == line + ', q_match=match'
	assert format_verified_url_filters(url, target_query='其他') == line + ', q_match=mismatch'
	period = 'custom:2024-02-29-08:2024-02-29-09'
	assert (
		format_verified_url_filters(WEIBO + 'atten=0&timescope=' + period) == f'Verified URL filters: atten=0, timescope={period}'
	)


@pytest.mark.parametrize(
	'value',
	['bad%zz', '%FF', '%2561', 'HTTP%3Afoo', 'https://evil.test', 'fake%3A%2F%2Fbad', '%00', '%0A', '%7F', 'x' * 41, 'ok&q='],
)
def test_unsafe_field_is_omitted_even_from_comparison(value):
	assert format_verified_url_filters(WEIBO + 'atten=1&q=' + value, target_query='ok') == 'Verified URL filters: atten=1'


@pytest.mark.parametrize(
	'period',
	['2025-02-29:2025-03-02', '2026-12-01:2026-11-30', '2026-01-01-10:2026-01-01-09', '2026-01-01-00:2026-01-01-24'],
)
def test_invalid_weibo_ranges_and_atten(period):
	assert format_verified_url_filters(WEIBO + 'atten=2&timescope=custom:' + period) is None


def test_trip_dates_must_be_one_unambiguous_positive_stay():
	line = 'Verified URL filters: checkin=2026-12-29, checkout=2026-12-30, nights=1'
	assert format_verified_url_filters(CTRIP + 'list?checkin=2026-12-29&checkout=2026-12-30') == line
	assert format_verified_url_filters(CTRIP + 'detail/?checkIn=2026-12-29&checkOut=2026-12-30') == line
	for query in (
		'checkIn=2026-12-29&checkin=2026-12-29&checkout=2026-12-30',
		'checkin=2026-12-29&checkOut=2026-12-30&checkout=',
		'checkin=2026-02-29&checkout=2026-03-01',
		'checkin=2026-12-29&checkout=2026-12-29',
		'checkin=2026-12-30&checkout=2026-12-29',
		'checkin=2026-12-29',
	):
		assert format_verified_url_filters(CTRIP + 'list?' + query) is None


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
	url = ZHIHU + 'sort=created&token=abc'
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
	next_url = ZHIHU + 'q=another'
	planner._routed_observation = _make_summary(url=next_url, text='Other results')
	planner.planner_context.page = (next_url, 'Other results')
	second = planner.render_planner_state('Read results', '', DOM)
	assert second.startswith(first) and 'Other results' in second[len(first) :]
	assert 'Verified URL filters:' not in second[len(first) :]


@pytest.mark.parametrize('planner', [('0', '1'), ('1', '0')], indirect=True)
async def test_disabled_paths_leave_header_alone(planner):
	url = ZHIHU + 'vertical=answer'
	planner._routed_observation = _make_summary(url=url)
	planner.planner_context.page = (url, 'Form page visible text')
	assert 'Verified URL filters:' not in planner.render_planner_state('Read results', '', DOM)


@pytest.mark.parametrize('failure', ['drift', 'error', 'changed', 'missing'])
async def test_unaligned_route_omits_filters(planner, failure):
	url = ZHIHU + 'vertical=answer'
	summary = _make_summary(url=url)
	if failure == 'drift':
		summary.jev_alignment_drift = {'changed': True}
	elif failure == 'error':
		summary.state_error = 'Failed to read page'
	elif failure == 'changed':
		assert summary.jev_viewport is not None
		summary.jev_viewport['url'] = ZHIHU + 'sort=created'
	else:
		summary.jev_viewport = None
	planner._routed_observation = summary
	planner.planner_context.page = (url, 'Form page visible text')
	assert 'Verified URL filters:' not in planner.render_planner_state('Read results', '', DOM)
