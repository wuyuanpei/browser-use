"""Test Jev skill selection, loading, search and URL templates."""

from typing import Any

import pytest

from browser_use.agent.jev.skill_catalog import (
	OPENING_SKILL_CHARS,
	SKILLS_OUTPUT_FIELD,
	SkillSession,
	SkillStore,
	create_builtin_skill_store,
	parse_skill_markdown,
	parse_skill_picks,
	validate_skill,
)


def _make_skill_md(
	name: str,
	*,
	description: str = 'Test skill description.',
	kind: str | None = None,
	version: str = '1',
	status: str = 'verified',
	sites: str = '',
	keywords: str = '',
	body: str = '# Heading\n\nBody text with browser_snapshot and agent_note.',
) -> str:
	meta_lines = [f'  version: "{version}"', f'  status: {status}']
	if kind is not None:
		meta_lines.append(f'  kind: {kind}')
	if sites:
		meta_lines.append(f'  sites: "{sites}"')
	if keywords:
		meta_lines.append(f'  keywords: "{keywords}"')
	meta_block = '\n'.join(meta_lines)
	return f'---\nname: {name}\ndescription: "{description}"\nmetadata:\n{meta_block}\n---\n\n{body}\n'


def test_builtin_store_loads_all_25_verified_skills_without_rejections() -> None:
	store = create_builtin_skill_store()
	assert store.size() == 25
	assert store.rejected() == []
	names = [entry.name for entry in store.catalog()]
	assert names[:4] == ['baidu-netdisk', 'bilibili', 'collect-long-list', 'ctrip-travel']
	assert names[12:15] == ['mail', 'mail-139', 'mail-163']
	assert names[-3:] == ['weibo', 'xiaohongshu', 'zhihu']


def test_menu_verbatim_header_and_catalog_formatting() -> None:
	session = SkillSession()
	menu = session.menu()
	assert menu.startswith(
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
		'- At most 3 skills; [] when none fits. Do not pick a skill just because it is about a similar site.\n'
		'Skills:\n'
	)
	assert SKILLS_OUTPUT_FIELD == ', "skills": [{"name": "<skill name>", "sections": [<part numbers>]}]'
	# baidu-netdisk has 4 sites; menu caps displayed sites to first 2 and lists parts
	assert '- baidu-netdisk (site: pan.baidu.com, *.pan.baidu.com) \u2014 Cloud drives' in menu
	assert '\n  parts: 1) Share a file (link and 提取码); 2) Upload a file into a folder' in menu
	# Unsectioned flow skill has "(general procedure)" and no "parts:" line
	assert '- collect-long-list (general procedure) \u2014 Collect matching items' in menu
	assert (
		'collect-long-list (general procedure) \u2014 Collect matching items across feeds, lists or paginated results, including small counts that require searching multiple pages.\n-'
		in menu
	)
	# Empty store produces empty menu
	assert SkillSession(SkillStore()).menu() == ''


def test_parse_frontmatter_legacy_arrays_fences_versions_and_validation() -> None:
	legacy_md = (
		'---\n'
		'name: demo-site # comment\n'
		'description: "Demo #1 site"\n'
		'sites: [demo.com, "*.demo.com"] # trailing comment\n'
		'keywords: [demo, "演示"]\n'
		'version: 2\n'
		'---\r\n'
		'# Demo Preamble\r\n'
		'Use browser_click carefully.\r\n'
		'```markdown\r\n'
		'## Heading inside fence is not a section\r\n'
		'```\r\n'
		'## Part One\r\n'
		'Step 1 with browser_fill.\r\n'
	)
	parsed = parse_skill_markdown(legacy_md)
	assert parsed is not None
	assert parsed.kind == 'site'
	assert parsed.version == 2
	assert parsed.sites == ['demo.com', '*.demo.com']
	assert parsed.keywords == ['demo', '演示']
	assert len(parsed.sections) == 1
	assert parsed.sections[0].title == 'Part One'
	assert '## Heading inside fence' in parsed.preamble
	assert validate_skill(parsed, 'demo-site') == []
	assert validate_skill(parsed, 'wrong-dir') == ['name "demo-site" must match its directory "wrong-dir"']

	store = SkillStore()
	assert store.add(_make_skill_md('alpha', version='2', body='# Alpha v2')).accepted
	older = store.add(_make_skill_md('alpha', version='1', body='# Alpha v1'))
	assert not older.accepted and 'older than the loaded 2' in older.detail
	same = store.add(_make_skill_md('alpha', version='2', body='# Alpha v2 remote'), source='remote')
	assert same.accepted and 'replaced version 2' in same.detail
	# Draft / candidate excluded by default; deprecated replacement removes active skill
	assert store.add(_make_skill_md('beta-draft', status='draft')).accepted
	assert store.add(_make_skill_md('gamma-cand', status='candidate')).accepted
	assert store.get('beta-draft') is None
	assert store.get('gamma-cand') is None
	assert store.size() == 1
	assert store.add(_make_skill_md('alpha', version='3', status='deprecated')).accepted
	assert store.get('alpha') is None
	assert store.size() == 0

	# Macro in preamble or malformed macro fails validation
	bad_macro_in_preamble = _make_skill_md(
		'bad-pre',
		body=(
			'# Title\n'
			'```macro\n'
			'{"name": "bad-pre.go", "description": "go", "url": "https://example.com", "params": []}\n'
			'```\n'
			'## Sec\nText'
		),
	)
	res = store.add(bad_macro_in_preamble)
	assert not res.accepted and 'not in the part before the first one' in res.detail


def test_parse_picks_dedup_bounds_unsectioned_and_missing_fields() -> None:
	store = create_builtin_skill_store()
	assert parse_skill_picks(None, store) is None
	assert parse_skill_picks({'skills': []}, store) is None
	assert parse_skill_picks('zhihu', store) is None
	assert parse_skill_picks([], store) == []

	raw_picks: list[Any] = [
		None,
		123,
		{},
		{'name': 'unknown-skill', 'sections': [1]},
		{'name': '  Zhihu ', 'sections': [4, '2', 4, 0, -1, 99, 'bad']},
		{'name': 'zhihu', 'sections': [1]},  # duplicate after canonicalization
		{'name': 'collect-long-list', 'sections': [1, 2]},  # unsectioned ignores part numbers
		'weibo',
		'bilibili',  # 4th valid skill dropped by MAX_SKILL_PICKS = 3
	]
	picks = parse_skill_picks(raw_picks, store)
	assert picks is not None
	assert [(p.name, p.sections) for p in picks] == [
		('zhihu', [2, 4]),
		('collect-long-list', []),
		('weibo', []),
	]


def test_opening_preserves_browser_tools_rewrites_macros_and_populates_sections() -> None:
	session = SkillSession()
	assert session.sections == {}

	text = session.opening(
		'在知乎搜 AI 回答并整理列表',
		'https://www.zhihu.com/',
		[
			{'name': 'zhihu', 'sections': [4, 2]},
			{'name': 'collect-long-list'},
		],
	)
	assert '## Skill: zhihu' in text
	assert '## Search answers' in text
	assert '## Write an article (editor, links, tables)' in text
	assert '## 热榜 (hot list)' not in text
	# Original browser_* and agent_* tool names preserved verbatim
	assert 'browser_fill' in text
	assert '<browser_state>' in text and '<viewport>' in text and 'COLLECT' in text
	assert 'page_text' not in text and 'full_page' not in text
	assert 'agent_note' in text
	assert 'agent_finish' in text
	# Macro fence replaced with skill_run usage instruction
	assert '```macro' not in text
	assert (
		'Macro zhihu.search: Open Zhihu search results for a keyword; optionally answers only, most upvoted first, '
		'last half year only. Run it with skill_run({"macro": "zhihu.search", "args": {"keyword": "<search keyword>", '
		'"vertical": "answer" (optional), "sort": "upvoted_count" (optional), '
		'"time_interval": "half_a_year" (optional)}}) \u2014 it opens the address for you and checks where it landed.'
	) in text
	assert '(More skills, load one with skill_load by name only if the task turns out to need it: ' in text

	# sections property: only loaded ones, sectioned with #index + preamble, unsectioned by bare name
	secs = session.sections
	assert list(secs.keys()) == ['zhihu#2', 'zhihu#4', 'collect-long-list']
	assert secs['zhihu#4'].startswith('# 知乎\n\nA signin / login URL')
	assert '## Write an article (editor, links, tables)' in secs['zhihu#4']
	assert 'browser_fill' in secs['zhihu#4']
	assert '## Skill:' not in secs['zhihu#4']
	assert 'Macro zhihu.search:' in secs['zhihu#2']
	assert '```macro' not in secs['zhihu#2']
	assert secs['collect-long-list'].startswith('# Collecting many items\n\n1. Count distinct items')

	# Explicit empty array [] means model chose no skills (no keyword fallback)
	empty_session = SkillSession()
	assert empty_session.opening('在知乎看热榜', 'https://www.zhihu.com/hot', []) == ''
	assert empty_session.sections == {}


def test_opening_budget_overflow_holds_remaining_parts_and_skills_for_incremental_load() -> None:
	store = SkillStore()
	part_body = 'x' * 4000
	big_one = _make_skill_md(
		'big-one',
		body=f'# Big One Preamble\n\n## First\n{part_body}\n\n## Second\n{part_body}',
	)
	big_two = _make_skill_md(
		'big-two',
		body=f'# Big Two\n\n{part_body}',
	)
	assert store.add(big_one).accepted
	assert store.add(big_two).accepted
	assert len(part_body) * 2 > OPENING_SKILL_CHARS

	session = SkillSession(store)
	out = session.opening('task', 'https://example.com', [{'name': 'big-one'}, {'name': 'big-two'}])
	assert '## First' in out
	assert '## Second' not in out
	assert '## Skill: big-two' not in out
	# Both partially-held big-one and completely-held big-two appear in More skills footer
	assert 'More skills, load one with skill_load by name only if the task turns out to need it: big-one, big-two.' in out
	assert list(session.sections.keys()) == ['big-one#1']

	# Loading big-one afterwards fetches ONLY the remaining unloaded section #2
	rest = session.load('big-one')
	assert '## Second' in rest
	assert '## First' not in rest
	assert list(session.sections.keys()) == ['big-one#1', 'big-one#2']
	assert session.load('big-one') == 'This skill is already loaded above.'


def test_opening_keyword_fallback_when_picks_is_none_or_malformed() -> None:
	session = SkillSession()
	# None triggers keyword + URL host scoring: zhihu (site match + keyword >= 4) & collect-long-list (strong)
	out = session.opening('在知乎收集前10条搜索结果评论列表', 'https://www.zhihu.com/hot', None)
	assert '## Skill: zhihu' in out
	assert '## Skill: collect-long-list' in out
	assert len([k for k in session.sections if k.startswith('zhihu#')]) == 7
	assert 'collect-long-list' in session.sections

	# Weak-only match lists under Available skills without auto-loading
	weak_store = SkillStore()
	assert weak_store.add(
		_make_skill_md(
			'weak-flow',
			description=' archiving exported reports across quarters ',
			keywords='归档',
		)
	).accepted
	weak_session = SkillSession(weak_store)
	weak_out = weak_session.opening('请帮我归档材料', 'https://example.com', 'malformed-picks')
	assert '## Skill: weak-flow' not in weak_out
	assert '## Available skills (load with skill_load when relevant)\n- weak-flow:' in weak_out
	assert weak_session.sections == {}


def test_find_and_load_incremental_errors_and_deduplication() -> None:
	session = SkillSession()
	assert session.find('   ', 'https://www.zhihu.com').startswith('ERROR invalid_arguments:')
	assert session.find('zzzz_nonexistent_12345', '') == (
		'No skill matches "zzzz_nonexistent_12345". Continue with the general method.'
	)

	found_before = session.find('知乎热榜', 'https://www.zhihu.com')
	assert 'Skills matching "知乎热榜" (load one with skill_load by name):' in found_before
	assert '- zhihu: ' in found_before
	assert '(already loaded)' not in found_before

	assert session.load('no-such-skill').startswith('ERROR skill_not_found: "no-such-skill".')
	assert session.load('zhihu#0') == 'ERROR skill_part_not_found: zhihu has parts 1-7.'
	assert session.load('zhihu#8') == 'ERROR skill_part_not_found: zhihu has parts 1-7.'
	assert session.load('zhihu#abc') == 'ERROR skill_part_not_found: zhihu has parts 1-7.'

	part1 = session.load('zhihu#1')
	assert '## Skill: zhihu' in part1
	assert '## 热榜 (hot list)' in part1
	assert '## Search answers' not in part1
	assert session.load('zhihu#1') == 'This skill is already loaded above.'

	found_after = session.find('知乎热榜', 'https://www.zhihu.com')
	assert '- zhihu (already loaded): ' in found_after

	remaining = session.load('zhihu')
	assert '## 热榜 (hot list)' not in remaining
	assert '## Search answers' in remaining
	assert len(session.sections) == 7
	assert session.load('zhihu') == 'This skill is already loaded above.'


def test_macro_expand_requires_loaded_section_and_validates_parameters() -> None:
	session = SkillSession()
	# Macro not loaded at all
	with pytest.raises(ValueError, match='ERROR macro_not_found: "weibo.search"'):
		session.expand('weibo.search', {'keyword': 'AI'})

	# Loading weibo#2 (热搜榜) still does NOT load macros from weibo#1
	session.load('weibo#2')
	with pytest.raises(ValueError, match='Macros you can run: none'):
		session.expand('weibo.search', {'keyword': 'AI'})

	# Loading weibo#1 enables weibo.search and weibo.advanced_search
	session.load('weibo#1')
	url, expect_url, expect_text = session.expand('weibo.search', {'keyword': 'AI/大模型 C++'})
	assert url == 'https://s.weibo.com/weibo?q=AI%2F%E5%A4%A7%E6%A8%A1%E5%9E%8B%20C%2B%2B&suball=1&Refer=g'
	assert expect_url == 's.weibo.com/weibo'
	assert expect_text == ''

	# Optional parameter included when valid, omitted when empty string
	url_followed, _, _ = session.expand('weibo.search', {'keyword': '股市', 'followed': '1'})
	assert url_followed == 'https://s.weibo.com/weibo?q=%E8%82%A1%E5%B8%82&atten=1&suball=1&Refer=g'
	url_empty_opt, _, _ = session.expand('weibo.search', {'keyword': '股市', 'followed': '  '})
	assert '&atten=' not in url_empty_opt

	# Date-range macro with multiple required params
	adv_url, adv_expect_url, adv_expect_text = session.expand(
		'weibo.advanced_search',
		{'keyword': '旅行', 'followed': '0', 'start': '2026-01-01', 'end': '2026-01-31'},
	)
	assert (
		adv_url
		== 'https://s.weibo.com/weibo?q=%E6%97%85%E8%A1%8C&atten=0&suball=1&timescope=custom:2026-01-01:2026-01-31&Refer=g'
	)
	assert adv_expect_url == 's.weibo.com/weibo'
	assert adv_expect_text == ''

	# Parameter validation errors -> ValueError
	with pytest.raises(ValueError, match='unknown args extra'):
		session.expand('weibo.search', {'keyword': 'AI', 'extra': '1'})
	with pytest.raises(ValueError, match='"keyword" is required'):
		session.expand('weibo.search', {})
	with pytest.raises(ValueError, match='"keyword" is required'):
		session.expand('weibo.search', {'keyword': '   '})
	with pytest.raises(ValueError, match='"followed" must be one of 0 / 1, not "2"'):
		session.expand('weibo.search', {'keyword': 'AI', 'followed': '2'})
	with pytest.raises(ValueError, match='"end" is required'):
		session.expand('weibo.advanced_search', {'keyword': 'AI', 'start': '2026-01-01'})

	# Custom macro with expect.text and multi-placeholder optional segment
	custom_store = SkillStore()
	assert custom_store.add(
		_make_skill_md(
			'custom-site',
			sites='custom.example.com',
			body=(
				'# Custom\n\n## Search\n'
				'```macro\n'
				'{"name": "custom-site.find", "description": "Find items.", '
				'"url": "https://custom.example.com/q?term={term}[&range={from_d}_{to_d}]", '
				'"params": ['
				'{"name": "term", "description": "query"}, '
				'{"name": "from_d", "description": "from", "required": false}, '
				'{"name": "to_d", "description": "to", "required": false}'
				'], "expect": {"url": "custom.example.com/q", "text": "Search Results"}}\n'
				'```'
			),
		)
	).accepted
	custom_session = SkillSession(custom_store)
	custom_session.load('custom-site#1')
	u1, eu1, et1 = custom_session.expand('custom-site.find', {'term': 'book', 'from_d': '2026'})
	assert u1 == 'https://custom.example.com/q?term=book'
	assert (eu1, et1) == ('custom.example.com/q', 'Search Results')
	u2, _, _ = custom_session.expand('custom-site.find', {'term': 'book', 'from_d': '2026', 'to_d': '2027'})
	assert u2 == 'https://custom.example.com/q?term=book&range=2026_2027'


def test_matches_site_domains_subdomains_and_rejects_flow_skills() -> None:
	session = SkillSession()
	assert session.matches('zhihu#4', 'https://www.zhihu.com/question/123')
	assert session.matches('zhihu#4', 'https://zhuanlan.zhihu.com/write')
	assert session.matches('zhihu', 'https://zhihu.com:443/hot')
	assert not session.matches('zhihu#4', 'https://fakezhihu.com/hot')
	assert not session.matches('zhihu#99', 'https://www.zhihu.com/hot')
	assert not session.matches('zhihu#4', 'about:blank')
	assert not session.matches('zhihu#4', '')

	# Multi-domain site skill
	assert session.matches('baidu-netdisk#1', 'https://pan.baidu.com/disk/main')
	assert session.matches('baidu-netdisk#1', 'https://pan.quark.cn/s/xyz')
	assert session.matches('mail-163#1', 'https://mail.126.com/')

	# Flow skills never match any site URL
	assert not session.matches('collect-long-list', 'https://www.zhihu.com/hot')
	assert not session.matches('rich-text-editor#1', 'https://mail.163.com/js6/main.jsp')
	assert not session.matches('mail#1', 'https://mail.163.com/')
	assert not session.matches('unknown-skill', 'https://www.zhihu.com/')


def test_short_latin_keyword_boundaries_max_auto_loaded_and_session_isolation() -> None:
	store = create_builtin_skill_store()
	# "jd" and "163" require non-alphanumeric boundaries so embedded substrings do not false-hit
	no_hit = store.search('order id ajda16300x', 'https://example.org/', 5)
	assert all(m.skill.name not in ('jd-shopping', 'mail-163') for m in no_hit)
	boundary_hit = store.search('check 163 inbox', 'https://example.org/', 5)
	assert any(m.skill.name == 'mail-163' for m in boundary_hit)

	# 3+ strong matches in keyword fallback: at most 2 auto-loaded, remaining listed in Available skills
	session = SkillSession()
	fallback_out = session.opening(
		'在163邮箱写信给收件人并用富文本加粗斜体插入链接',
		'https://mail.163.com/js6/main.jsp',
		None,
	)
	assert fallback_out.count('## Skill: ') == 2
	assert '## Available skills (load with skill_load when relevant)' in fallback_out

	# Separate SkillSession() instances isolate loaded state while sharing the builtin catalog
	other = SkillSession()
	assert other.sections == {}
	other.load('weibo#1')
	assert 'weibo#1' in other.sections
	assert 'weibo#1' not in session.sections
	with pytest.raises(ValueError, match='macro_not_found'):
		session.expand('weibo.search', {'keyword': 'test'})


def test_macro_definition_validation_rules() -> None:
	bad_skill = parse_skill_markdown(
		_make_skill_md(
			'bad-macro',
			sites='example.com',
			body=(
				'# Bad\n\n## One\n'
				'```macro\n'
				'{"name": "wrong.go", "description": "", "url": "http://example.com/q?x={undeclared}[&y={req_opt}]", '
				'"params": ['
				'{"name": "unused", "description": "u"}, '
				'{"name": "req_opt", "description": "r", "required": true}'
				']}\n'
				'```'
			),
		)
	)
	assert bad_skill is not None
	problems = validate_skill(bad_skill)
	assert any('name must be "bad-macro.<lowercase_id>"' in p for p in problems)
	assert any('url must start with https://' in p for p in problems)
	assert any('description is empty' in p for p in problems)
	assert any('{undeclared} is not a declared param' in p for p in problems)
	assert any('param "unused" is not used in the url' in p for p in problems)
	assert any('required param "req_opt" sits in an optional [...] part' in p for p in problems)
