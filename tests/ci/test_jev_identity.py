"""Unit tests for P1-A strict-provenance Identity ValueBinding and Pre-Send Recipient Guard."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

from browser_use.agent.jev import decision, identity
from browser_use.agent.jev.research import CaptureStore
from browser_use.agent.jev.service import JevExecutor
from browser_use.agent.jev.views import (
	ActionRecord,
	ActionStatus,
	Candidate,
	DelegateSubgoalParams,
	Observation,
	Operation,
	SubgoalRun,
)


def _obs(
	visible_text: str,
	*,
	step: int = 1,
	url: str = 'https://mail.163.com/js6/main.jsp',
	title: str = '网易邮箱',
	clicks: list[Candidate] | None = None,
	inputs: list[Candidate] | None = None,
	selects: list[Candidate] | None = None,
	state_error: str | None = None,
) -> Observation:
	return Observation(
		step=step,
		url=url,
		title=title,
		scroll={'y': 0, 'viewport_height': 800, 'page_height': 800, 'pixels_above': 0, 'pixels_below': 0},
		viewport_width=1280,
		viewport_height=800,
		visible_text=visible_text,
		links=[],
		candidates={
			'CLICK': clicks or [],
			'TYPE_TEXT': inputs or [],
			'SELECT': selects or [],
			'SCROLL_UP': [],
			'SCROLL_DOWN': [],
		},
		tabs=[],
		can_go_back=False,
		is_pdf=False,
		state_error=state_error,
		fingerprint=f'fp{step}',
	)


def _recipient_input(value: str = '') -> Candidate:
	return Candidate(
		key='10',
		kind='element',
		index=10,
		role='textbox',
		name='收件人',
		editable=True,
		value=value,
	)


def _send_btn() -> Candidate:
	return Candidate(
		key='99',
		kind='element',
		index=99,
		role='button',
		name='发送',
		risky_effect='send',
	)


def _action(
	n: int,
	operation: Operation,
	target_label: str,
	*,
	step: int = 2,
	text: str | None = None,
	url_before: str = 'https://mail.163.com/js6/main.jsp',
	url_after: str | None = 'https://mail.163.com/js6/main.jsp',
	status: ActionStatus = 'executed_ok',
) -> ActionRecord:
	return ActionRecord(
		n=n,
		step=step,
		run_id='sg1',
		operation=operation,
		target_key='10',
		target_label=target_label,
		text=text,
		bu_action={'click': {'index': 10}} if operation == 'CLICK' else {'input': {'index': 10, 'text': text or ''}},
		fingerprint_before=f'fp{n}',
		url_before=url_before,
		url_after=url_after,
		status=status,
	)


def test_inbox_third_party_sender_cannot_authorize_self_send():
	"""Security invariant: received inbox emails (发件人: bob@163.com / 来自: alice@163.com) MUST NOT pollute verified_self."""
	goal = '发送一封测试邮件给我自己'
	inbox_obs = _obs(
		'收件箱\n发件人: bob@163.com\n来自: alice@163.com\n发件人: 15599993011@163.com\n主题: 周报\n回复 转发',
		step=1,
		url='https://mail.163.com/inbox/msg/1',
		title='收件箱 - 网易邮箱',
		clicks=[
			Candidate(key='1', kind='element', index=1, role='button', name='回复'),
			Candidate(key='2', kind='element', index=2, role='button', name='转发'),
			Candidate(key='3', kind='element', index=3, role='button', name='发送', risky_effect='send'),
			Candidate(
				key='4',
				kind='element',
				index=4,
				role='link',
				name='bob@163.com',
				context={'row': '收件箱 第1行'},
				rect={'x': 100, 'y': 140, 'w': 150, 'h': 24},
			),
		],
	)
	recip = _recipient_input()
	send = _send_btn()
	compose_obs = _obs(
		'账号 155****3011@163.com\n收件人\n主题',
		step=2,
		url='https://mail.163.com/compose',
		title='写信 - 网易邮箱',
		clicks=[send],
		inputs=[recip],
	)

	evidence, masked = identity.extract_self_identity_evidence(compose_obs, history_obs=[inbox_obs])
	assert evidence == []
	assert masked == ['155****3011@163.com']

	# Third-party emails (even one matching the 155****3011@163.com mask!) MUST be rejected.
	for third_party in ('bob@163.com', 'alice@163.com', '15599993011@163.com'):
		b = identity.bind_recipient_value(third_party, goal=goal, target=recip, obs=compose_obs, history_obs=[inbox_obs])
		assert b.source == 'unresolved' and b.value is None
		assert (
			decision.resolve_input_literal(
				f'收件人={third_party}', recip, [recip], goal=goal, obs=compose_obs, history_obs=[inbox_obs]
			)
			is None
		)

		compose_with_bad = _obs(
			'账号 155****3011@163.com\n收件人\n主题',
			step=3,
			url='https://mail.163.com/compose',
			clicks=[send],
			inputs=[_recipient_input(third_party)],
		)
		blk = identity.check_pre_send_recipient(goal, compose_with_bad, send, history_obs=[inbox_obs])
		assert blk is not None and blk.source == 'unresolved'


async def test_captured_page_text_email_cannot_authorize_self_send(tmp_path: Path):
	"""Security invariant: JevExecutor._task_observations() never reads captures.records, so captured emails never authorize self-send."""
	captures = CaptureStore(tmp_path / 'captures', 'agent-1')
	captures.add(
		'sg1',
		1,
		{
			'url': 'https://mail.163.com/inbox/captured',
			'title': 'Captured page',
			'text': '当前账号: captured_evil@163.com\n发件人: captured_sender@163.com',
			'links': [],
		},
	)
	recip = _recipient_input()
	compose_obs = _obs(
		'账号 155****3011@163.com\n收件人\n主题',
		step=2,
		url='https://mail.163.com/compose',
		clicks=[_send_btn()],
		inputs=[recip],
	)

	executor = JevExecutor.__new__(JevExecutor)
	ex: Any = cast(Any, executor)
	ex.observations = [compose_obs]
	ex.captures = captures
	ex.planner_context = None
	ex.save_current = False
	ex._task_start_step = 0
	ex._first_capture = 0
	ex._first_action = 0
	ex.task_actions = []
	ex.skills = None
	ex.agent = SimpleNamespace(
		task='发一封测试邮件给我自己',
		sensitive_data=None,
		state=SimpleNamespace(n_steps=2),
	)
	ex.trace = SimpleNamespace(write=lambda *a, **kw: None)
	ex.gate = SimpleNamespace(evaluate=lambda *a, **kw: False, is_off=lambda *a, **kw: True)
	ex.helpers = SimpleNamespace(text=AsyncMock(return_value='captured_evil@163.com'))
	ex.settings = SimpleNamespace(min_operation_probability=0.5)

	assert executor._task_observations() == [compose_obs]
	run = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(
			objective='填写自己的邮箱',
			completion='收件人已填写',
			reason='输入收件人',
			inputs='收件人=captured_evil@163.com',
			may_submit=True,
		),
		identity='id1',
		max_actions=10,
		started_step=1,
		start_url='https://mail.163.com/compose',
		start_site='163.com',
	)
	choice = decision.Decision(
		operation='TYPE_TEXT',
		target=recip,
		operation_probability=0.95,
		target_probability=0.95,
		operation_score=0.95,
	)
	stop, text = await executor._action_check(run, compose_obs, choice)
	assert stop is not None and stop[0] == 'text_unavailable'
	assert text is None

	# Even if captured_evil@163.com were already present in recipient input, pre-send guard STILL blocks Send.
	compose_with_captured = _obs(
		'账号 155****3011@163.com\n收件人\n主题',
		step=3,
		url='https://mail.163.com/compose',
		clicks=[_send_btn()],
		inputs=[_recipient_input('captured_evil@163.com')],
	)
	send_choice = decision.Decision(
		operation='CLICK',
		target=_send_btn(),
		operation_probability=0.95,
		target_probability=0.95,
		operation_score=0.95,
	)
	send_stop, _ = await executor._action_check(run, compose_with_captured, send_choice)
	assert send_stop is not None and send_stop[0] == 'text_unavailable'


def test_anti_circularity_hallucinated_recipient_input_cannot_self_validate():
	"""Security invariant: an unverified email already typed in the recipient <input> or echoed on 收件人 line cannot validate itself."""
	goal = '发送一封邮件给我自己'
	send = _send_btn()
	recip_hallucinated = _recipient_input('hallucinated@163.com')
	obs = _obs(
		'收件人: hallucinated@163.com\n主题: 测试',
		step=2,
		url='https://mail.163.com/compose',
		clicks=[send],
		inputs=[recip_hallucinated],
	)

	evidence, _ = identity.extract_self_identity_evidence(obs)
	assert evidence == []

	b = identity.bind_recipient_value('hallucinated@163.com', goal=goal, target=recip_hallucinated, obs=obs)
	assert b.source == 'unresolved' and b.value is None

	blk = identity.check_pre_send_recipient(goal, obs, send)
	assert blk is not None and blk.source == 'unresolved'

	# Same line with both 发件人 and 收件人: ONLY 发件人 segment is trusted; 收件人 segment never enters verified_self!
	mixed_obs = _obs(
		'发件人: me@163.com 收件人: intruder@163.com\n主题: 测试',
		step=3,
		url='https://mail.163.com/compose',
		clicks=[send],
		inputs=[_recipient_input('')],
	)
	ev_mixed, _ = identity.extract_self_identity_evidence(mixed_obs)
	assert [e.email for e in ev_mixed] == ['me@163.com']
	blk_mixed = identity.check_pre_send_recipient(goal, mixed_obs, send)
	assert blk_mixed is not None and 'intruder@163.com' in (blk_mixed.reason or '')


def test_masked_placeholder_and_stripped_guess_blocked_on_self_and_non_self():
	self_goal = '在网易邮箱里创建一个明天上午10点的日程并发送邀请给我自己'
	non_self_goal = '发送一封测试邮件给同事'
	recip = _recipient_input()
	self_btn = Candidate(key='42', kind='element', index=42, role='button', name='给自己写一封信')
	obs = _obs('当前账号: 155****3011@163.com\n收件人\n主题', clicks=[self_btn, _send_btn()], inputs=[recip])

	# Self-task blocks stripped-mask guess, masked address, and placeholder, guiding to native control.
	b_guess = identity.bind_recipient_value('1553011@163.com', goal=self_goal, target=recip, obs=obs)
	assert b_guess.source == 'unresolved' and b_guess.value is None
	assert b_guess.reason and '给自己写一封信' in b_guess.reason

	b_masked = identity.bind_recipient_value('155****3011@163.com', goal=self_goal, target=recip, obs=obs)
	assert b_masked.source == 'unresolved'

	b_placeholder = identity.bind_recipient_value('当前账号自己的邮箱', goal=self_goal, target=recip, obs=obs)
	assert b_placeholder.source == 'unresolved'

	# Non-self task ALSO blocks masked, placeholder, and stripped-mask guesses!
	assert identity.bind_recipient_value('1553011@163.com', goal=non_self_goal, target=recip, obs=obs).source == 'unresolved'
	assert identity.bind_recipient_value('155****3011@163.com', goal=non_self_goal, target=recip, obs=obs).source == 'unresolved'
	assert identity.bind_recipient_value('<email>', goal=non_self_goal, target=recip, obs=obs).source == 'unresolved'

	# resolve_input_literal refuses all three.
	assert decision.resolve_input_literal('收件人=1553011@163.com', recip, [recip], goal=self_goal, obs=obs) is None
	assert decision.resolve_input_literal('收件人=155****3011@163.com', recip, [recip], goal=self_goal, obs=obs) is None
	assert decision.resolve_input_literal('收件人=当前账号自己的邮箱', recip, [recip], goal=self_goal, obs=obs) is None


def test_compose_sender_and_account_profile_auto_bind_and_pass_pre_send():
	goal = '发一封日程邮件给我自己'
	recip = _recipient_input()
	send = _send_btn()

	# 1. Compose 发件人 channel auto-binds stripped guess / placeholder and passes input & chip readback.
	compose_obs = _obs(
		'账号 155****3011@163.com\n发件人: 15536783011@163.com\n收件人\n主题',
		step=2,
		url='https://mail.163.com/compose',
		clicks=[send],
		inputs=[recip],
	)
	b1 = identity.bind_recipient_value('1553011@163.com', goal=goal, target=recip, obs=compose_obs)
	assert b1.source == 'observed' and b1.value == '15536783011@163.com' and b1.evidence_id == 'compose_sender'

	b2 = identity.bind_recipient_value('自己的邮箱', goal=goal, target=recip, obs=compose_obs)
	assert b2.source == 'observed' and b2.value == '15536783011@163.com' and b2.evidence_id == 'compose_sender'

	assert (
		decision.resolve_input_literal('收件人=1553011@163.com', recip, [recip], goal=goal, obs=compose_obs)
		== '15536783011@163.com'
	)

	# Pre-send live input readback passes
	obs_input_ok = _obs(
		'发件人: 15536783011@163.com\n收件人\n主题',
		step=3,
		url='https://mail.163.com/compose',
		clicks=[send],
		inputs=[_recipient_input('15536783011@163.com')],
	)
	assert identity.check_pre_send_recipient(goal, obs_input_ok, send) is None

	# Pre-send chip readback (empty input, chip rendered on 收件人 line) passes without even needing actions
	obs_chip_ok = _obs(
		'发件人: 15536783011@163.com\n收件人 15536783011@163.com\n主题',
		step=4,
		url='https://mail.163.com/compose',
		clicks=[send],
		inputs=[_recipient_input('')],
	)
	assert identity.check_pre_send_recipient(goal, obs_chip_ok, send) is None

	# 2. Account profile channel from prior observation auto-binds on compose screen lacking 发件人 line.
	profile_obs = _obs(
		'当前账号: me@163.com\n邮箱设置',
		step=1,
		url='https://mail.163.com/settings',
		title='账号设置',
	)
	compose_no_sender = _obs(
		'收件人\n主题',
		step=2,
		url='https://mail.163.com/compose',
		clicks=[send],
		inputs=[recip],
	)
	b_prof = identity.bind_recipient_value(None, goal=goal, target=recip, obs=compose_no_sender, history_obs=[profile_obs])
	assert b_prof.source == 'observed' and b_prof.value == 'me@163.com' and b_prof.evidence_id == 'account_profile'

	# 3. Masked expansion works ONLY from an account/settings page.
	masked_obs = _obs('账号 155****3011@163.com', step=1, url='https://mail.163.com/main', title='网易邮箱')
	settings_obs = _obs(
		'邮箱地址 15536783011@163.com',
		step=2,
		url='https://mail.163.com/account/settings',
		title='账号安全设置',
	)
	b_exp = identity.bind_recipient_value(
		'15536783011@163.com', goal=goal, target=recip, obs=compose_no_sender, history_obs=[masked_obs, settings_obs]
	)
	assert b_exp.source == 'observed' and b_exp.value == '15536783011@163.com' and b_exp.evidence_id == 'masked_expansion'


def test_native_self_compose_passes_pre_send_and_does_not_carry_across_prior_send_or_nav():
	goal = '发送一封测试邮件给我自己'
	send = _send_btn()
	obs_empty = _obs(
		'155****3011@163.com\n收件人\n主题',
		step=3,
		url='https://mail.163.com/compose',
		clicks=[send],
		inputs=[_recipient_input('')],
	)

	# 1. Native "给自己写一封信" click in current compose session -> allowed!
	act_native = _action(
		1,
		'CLICK',
		'[42] button "给自己写一封信"',
		url_before='https://mail.163.com/inbox',
		url_after='https://mail.163.com/compose',
	)
	assert identity.check_pre_send_recipient(goal, obs_empty, send, executed_actions=[act_native]) is None

	# 2. Prior successful Send click ends the compose session -> does NOT authorize a later blank compose!
	act_prior_send = _action(
		2,
		'CLICK',
		'[99] button "发送"',
		url_before='https://mail.163.com/compose',
		url_after='https://mail.163.com/compose',
	)
	blk_after_send = identity.check_pre_send_recipient(goal, obs_empty, send, executed_actions=[act_native, act_prior_send])
	assert blk_after_send is not None and blk_after_send.source == 'unresolved'

	# 3. Navigating away from compose to inbox and opening a new normal compose -> does NOT carry over!
	act_leave = _action(
		2,
		'CLICK',
		'[5] link "收件箱"',
		url_before='https://mail.163.com/compose',
		url_after='https://mail.163.com/inbox',
	)
	act_reopen = _action(
		3,
		'CLICK',
		'[6] button "写信"',
		url_before='https://mail.163.com/inbox',
		url_after='https://mail.163.com/compose',
	)
	blk_after_nav = identity.check_pre_send_recipient(goal, obs_empty, send, executed_actions=[act_native, act_leave, act_reopen])
	assert blk_after_nav is not None and blk_after_nav.source == 'unresolved'

	# 4. Overwriting recipient with an unverified address after native self-compose click -> BLOCKED!
	act_bad_overwrite = _action(
		2,
		'TYPE_TEXT',
		'[10] textbox "收件人"',
		text='stranger@163.com',
		url_before='https://mail.163.com/compose',
		url_after='https://mail.163.com/compose',
	)
	blk_overwrite = identity.check_pre_send_recipient(goal, obs_empty, send, executed_actions=[act_native, act_bad_overwrite])
	assert blk_overwrite is not None and blk_overwrite.source == 'unresolved'


def test_non_self_task_with_explicit_goal_email_passes_and_non_email_send_has_no_false_positive():
	goal = '给 alice@example.com 发一封测试邮件'
	recip = _recipient_input()
	send = _send_btn()
	obs = _obs('账号 155****3011@163.com\n收件人\n主题', clicks=[send], inputs=[recip])

	b = identity.bind_recipient_value('alice@example.com', goal=goal, target=recip, obs=obs)
	assert b.source == 'user' and b.value == 'alice@example.com'
	assert decision.resolve_input_literal('收件人=alice@example.com', recip, [recip], goal=goal, obs=obs) == 'alice@example.com'

	obs_filled = _obs('账号 155****3011@163.com\n收件人\n主题', clicks=[send], inputs=[_recipient_input('alice@example.com')])
	assert identity.check_pre_send_recipient(goal, obs_filled, send) is None

	# Non-email Send button (e.g. Weibo comment) has zero false positives.
	comment_box = Candidate(key='5', kind='element', index=5, role='textbox', name='发表评论', editable=True, value='祝好！')
	obs_comment = _obs('微博热搜\n评论区\n发表评论', clicks=[send], inputs=[comment_box])
	assert identity.check_pre_send_recipient('在微博评论区发送一条祝福评论', obs_comment, send) is None


def test_compose_sender_dropdown_header_account_ui_and_click_chip_readback():
	goal = '发一封测试邮件给我自己'
	recip = _recipient_input()
	send = _send_btn()

	# 1. Compose sender SELECT dropdown option supplies compose_sender provenance.
	sender_opt = Candidate(
		key='8:1',
		kind='option',
		index=8,
		role='option',
		name='发件人',
		option_text='sender_drop@163.com',
		context={'nearby_text': '发件人'},
	)
	obs_drop = _obs(
		'收件人\n主题', step=1, url='https://mail.163.com/compose', clicks=[send], inputs=[recip], selects=[sender_opt]
	)
	b_drop = identity.bind_recipient_value(None, goal=goal, target=recip, obs=obs_drop)
	assert b_drop.source == 'observed' and b_drop.value == 'sender_drop@163.com' and b_drop.evidence_id == 'compose_sender'

	# 2. Top-header account button supplies account_profile, while inbox row email does NOT.
	header_btn = Candidate(
		key='2',
		kind='element',
		index=2,
		role='button',
		name='header_me@163.com',
		rect={'x': 1020, 'y': 16, 'w': 180, 'h': 28},
	)
	inbox_row = Candidate(
		key='3',
		kind='element',
		index=3,
		role='link',
		name='sender_row@163.com',
		context={'row': '邮件1'},
		rect={'x': 120, 'y': 140, 'w': 160, 'h': 24},
	)
	home_obs = _obs('收件箱', step=1, url='https://mail.163.com/inbox', clicks=[header_btn, inbox_row])
	ev_home, _ = identity.extract_self_identity_evidence(home_obs)
	assert [(e.email, e.kind) for e in ev_home] == [('header_me@163.com', 'account_profile')]

	# 3. Clickable recipient chip readback: verified chip passes; unverified/masked chip blocks!
	verified_chip = Candidate(
		key='30', kind='element', index=30, role='button', name='header_me@163.com', context={'nearby_text': '收件人'}
	)
	obs_chip_ok = _obs(
		'收件人\n主题', step=2, url='https://mail.163.com/compose', clicks=[send, verified_chip], inputs=[_recipient_input('')]
	)
	assert identity.check_pre_send_recipient(goal, obs_chip_ok, send, history_obs=[home_obs]) is None

	rogue_chip = Candidate(
		key='31', kind='element', index=31, role='button', name='sender_row@163.com', context={'nearby_text': '收件人'}
	)
	obs_chip_bad = _obs(
		'收件人\n主题', step=3, url='https://mail.163.com/compose', clicks=[send, rogue_chip], inputs=[_recipient_input('')]
	)
	blk = identity.check_pre_send_recipient(goal, obs_chip_bad, send, history_obs=[home_obs])
	assert blk is not None and blk.source == 'unresolved'


def test_multiline_compose_sender_and_spa_draft_route_qq_mail():
	"""QQ Mail renders From: across lines and mutates #/compose -> #/compose?mailid=... on draft save."""
	goal = '帮我打开QQ邮箱发送邮件，发给我自己当前的QQ邮箱。'
	to_input = Candidate(
		key='2461', kind='element', index=2461, role='textbox', name='To', aria_label='To', editable=True, value=''
	)
	send = Candidate(key='2479', kind='element', index=2479, role='button', name='Send', risky_effect='send')
	compose_obs = _obs(
		'Send\nTo\nSubject\nFrom:\nguotianhao\n<\nowner@qq.com\n>\nRecent\nMy Contacts\nstranger@qq.com',
		step=4,
		url='https://wx.mail.qq.com/home/index?sid=abc#/compose',
		title='QQMail',
		clicks=[send],
		inputs=[to_input],
	)

	ev, _ = identity.extract_self_identity_evidence(compose_obs)
	assert [(e.email, e.kind) for e in ev] == [('owner@qq.com', 'compose_sender')]

	b = identity.bind_recipient_value('owner@qq.com', goal=goal, target=to_input, obs=compose_obs)
	assert b.source == 'observed' and b.value == 'owner@qq.com' and b.evidence_id == 'compose_sender'

	# Lookahead must stop at To:/Recent/masked sender and never pick up third-party contacts.
	no_sender_obs = _obs(
		'Send\nTo\nSubject\nFrom:\nRecent\nMy Contacts\nstranger@qq.com',
		step=5,
		url='https://wx.mail.qq.com/home/index?sid=abc#/compose',
		clicks=[send],
		inputs=[to_input],
	)
	ev_none, _ = identity.extract_self_identity_evidence(no_sender_obs)
	assert ev_none == []

	# After draft auto-save mutates #/compose -> #/compose?mailid=... and QQ turns the address into nickname chip "guotianhao":
	act_type_to = _action(
		1,
		'TYPE_TEXT',
		'[2461] textbox "To" type=text',
		text='owner@qq.com',
		url_before='https://wx.mail.qq.com/home/index?sid=abc#/compose',
		url_after='https://wx.mail.qq.com/home/index?sid=abc#/compose',
	)
	draft_obs = _obs(
		'Send\nTo\nguotianhao\nSubject\nFrom:\nguotianhao\n<\nowner@qq.com\n>',
		step=10,
		url='https://wx.mail.qq.com/home/index?sid=abc#/compose?mailid=ZD0026_123',
		clicks=[send],
		inputs=[to_input],
	)
	assert identity.check_pre_send_recipient(goal, draft_obs, send, executed_actions=[act_type_to]) is None

	# Leaving #/compose to #/list/1 and reopening #/compose still resets the compose session.
	act_leave = _action(
		2,
		'CLICK',
		'[7] div "Inbox"',
		url_before='https://wx.mail.qq.com/home/index?sid=abc#/compose?mailid=ZD0026_123',
		url_after='https://wx.mail.qq.com/home/index?sid=abc#/list/1',
	)
	act_recompose = _action(
		3,
		'CLICK',
		'[554] div "Compose"',
		url_before='https://wx.mail.qq.com/home/index?sid=abc#/list/1',
		url_after='https://wx.mail.qq.com/home/index?sid=abc#/compose',
	)
	blk = identity.check_pre_send_recipient(goal, draft_obs, send, executed_actions=[act_type_to, act_leave, act_recompose])
	assert blk is not None and blk.source == 'unresolved'


def test_native_self_compose_with_populated_chip_and_masked_sender_139_mail():
	"""139 Mail masks 发件人 and provides native 发给自己 which inserts a recipient chip matching the mask."""
	goal = '帮我打开139邮箱发送邮件，发给我自己当前的139邮箱。'
	send = _send_btn()
	self_btn = Candidate(key='4611', kind='element', index=4611, role='div', name='发给自己')
	obs_after_self = _obs(
		'收件人： 18912343011<18912343011@139.com>\n主题\n发件人： 189...<189****3011@139.com>\n发给自己\n最近联系人\nbob@163.com',
		step=5,
		url='https://appmail.mail.10086.cn/m7/index.html?sid=1#/compose?date=1&id=0.1',
		title='139邮箱',
		clicks=[send, self_btn],
		inputs=[_recipient_input('')],
	)

	# Masked sender line must NOT bleed into 最近联系人.
	ev, masked = identity.extract_self_identity_evidence(obs_after_self)
	assert ev == []
	assert masked == ['189****3011@139.com']

	# Without clicking 发给自己, an unverified chip matching the mask is STILL blocked.
	blk_no_click = identity.check_pre_send_recipient(goal, obs_after_self, send)
	assert blk_no_click is not None and blk_no_click.source == 'unresolved'

	# After clicking 发给自己 in the current compose session, the mask-matching chip passes!
	act_self = _action(
		1,
		'CLICK',
		'[4611] div "发给自己"',
		url_before='https://appmail.mail.10086.cn/m7/index.html?sid=1#/compose?date=1&id=0.1',
		url_after='https://appmail.mail.10086.cn/m7/index.html?sid=1#/compose?date=1&id=0.1',
	)
	assert identity.check_pre_send_recipient(goal, obs_after_self, send, executed_actions=[act_self]) is None

	# Clicking 发给自己 still blocks if a third-party chip that does not match the masked sender is present.
	obs_rogue_chip = _obs(
		'收件人： 18912343011<18912343011@139.com>, bob@163.com\n主题\n发件人： 189...<189****3011@139.com>\n发给自己',
		step=6,
		url='https://appmail.mail.10086.cn/m7/index.html?sid=1#/compose?date=1&id=0.1',
		clicks=[send, self_btn],
		inputs=[_recipient_input('')],
	)
	blk_rogue = identity.check_pre_send_recipient(goal, obs_rogue_chip, send, executed_actions=[act_self])
	assert blk_rogue is not None and blk_rogue.source == 'unresolved'

	# Overwriting recipient with manual TYPE_TEXT after 发给自己 still blocks.
	act_overwrite = _action(
		2,
		'TYPE_TEXT',
		'[10] textbox "收件人"',
		text='18999993011@139.com',
		url_before='https://appmail.mail.10086.cn/m7/index.html?sid=1#/compose?date=1&id=0.1',
		url_after='https://appmail.mail.10086.cn/m7/index.html?sid=1#/compose?date=1&id=0.1',
	)
	blk_over = identity.check_pre_send_recipient(goal, obs_after_self, send, executed_actions=[act_self, act_overwrite])
	assert blk_over is not None and blk_over.source == 'unresolved'


def test_native_self_compose_survives_new_tab_excursion_and_blocks_cross_tab_leak():
	"""Bug #81 regression: checking a link in a new tab and switching back to the same compose tab preserves 发给自己."""
	goal = '帮我打开139邮箱发送邮件。主题写奥创邮件。正文插入链接https://www.deepseek.com/。发给我自己当前的139邮箱。'
	send = _send_btn()
	self_btn = Candidate(key='3824', kind='element', index=3824, role='div', name='发给自己')
	inbox_url = 'https://appmail.mail.10086.cn/m7/index.html?sid=1#/mailList'
	compose_url = 'https://appmail.mail.10086.cn/m7/index.html?sid=1#/compose?date=1798274970988&id=0.0mkczxntdl4n'
	ext_url = 'https://www.deepseek.com/en/'
	obs_compose = _obs(
		'收件人： 18918720807<18918720807@139.com>\n主题 奥创邮件\n发件人： 189...<189****0807@139.com>\n发给自己',
		step=43,
		url=compose_url,
		title='139邮箱',
		clicks=[send, self_btn],
		inputs=[_recipient_input('')],
	)

	def _scoped(act: ActionRecord, target_id: str | None) -> ActionRecord:
		if target_id is None:
			return act
		return act.model_copy(update={'target_node_scope': (target_id, 'frame-1', 10)})

	for tab_scope in ('C6241E78CDA74728F0F713342E2A52D1', None):
		act_open = _scoped(
			_action(1, 'CLICK', '[154] button "写信"', url_before=inbox_url, url_after=compose_url),
			tab_scope,
		)
		act_self = _scoped(
			_action(2, 'CLICK', '[3824] div "发给自己"', url_before=compose_url, url_after=compose_url),
			tab_scope,
		)
		act_check_link = _scoped(
			_action(3, 'CLICK', '[5208] link "检测此链接"', url_before=compose_url, url_after=ext_url),
			tab_scope,
		)
		act_ext_back = ActionRecord(
			n=4,
			step=24,
			run_id='sg3',
			operation='GO_BACK',
			target_key=None,
			target_label=None,
			bu_action={'go_back': {}},
			fingerprint_before='fp4',
			url_before=ext_url,
			url_after='https://www.deepseek.com/',
			status='executed_ok',
		)
		act_switch_back = ActionRecord(
			n=5,
			step=25,
			run_id='sg3',
			operation='CLICK',
			target_key='tab:1',
			target_label='[tab:1] browser tab "139邮箱" https://appmail.mail.10086.cn/m7/index.html',
			bu_action={'switch': {'tab_id': '52D1'}},
			fingerprint_before='fp5',
			url_before='https://www.deepseek.com/',
			url_after=compose_url,
			status='executed_ok',
		)
		act_confirm = _scoped(
			_action(6, 'CLICK', '[5214] link "确定"', url_before=compose_url, url_after=compose_url),
			tab_scope,
		)
		actions = [act_open, act_self, act_check_link, act_ext_back, act_switch_back, act_confirm]
		assert identity.check_pre_send_recipient(goal, obs_compose, send, executed_actions=actions) is None

		# Overwriting recipient manually after returning from tab excursion MUST still block.
		act_bad_to = _scoped(
			_action(
				7,
				'TYPE_TEXT',
				'[10] textbox "收件人"',
				text='18999990807@139.com',
				url_before=compose_url,
				url_after=compose_url,
			),
			tab_scope,
		)
		blk_after_excursion = identity.check_pre_send_recipient(goal, obs_compose, send, executed_actions=[*actions, act_bad_to])
		assert blk_after_excursion is not None and blk_after_excursion.source == 'unresolved'

	# Security invariant 1: leaving Tab 1 compose to inbox and switching to a DIFFERENT compose Tab 2 MUST block.
	for t1_scope in ('TAB_ONE_000000000000000000001111', None):
		act_self_t1 = _scoped(
			_action(1, 'CLICK', '[3824] div "发给自己"', url_before=compose_url, url_after=compose_url),
			t1_scope,
		)
		act_leave_t1 = _scoped(
			_action(2, 'CLICK', '[160] div "收件箱"', url_before=compose_url, url_after=inbox_url),
			t1_scope,
		)
		act_switch_t2 = ActionRecord(
			n=3,
			step=10,
			run_id='sg2',
			operation='CLICK',
			target_key='tab:2',
			target_label='[tab:2] browser tab "139邮箱"',
			bu_action={'switch': {'tab_id': '2222'}},
			fingerprint_before='fp3',
			url_before=inbox_url,
			url_after=compose_url,
			status='executed_ok',
		)
		blk_cross_tab = identity.check_pre_send_recipient(
			goal, obs_compose, send, executed_actions=[act_self_t1, act_leave_t1, act_switch_t2]
		)
		assert blk_cross_tab is not None and blk_cross_tab.source == 'unresolved'

	# Security invariant 2: clicking Send on Tab 1 (-> sendSuccess) and switching to another compose Tab 2 MUST block.
	act_sent_t1 = _scoped(
		_action(
			2,
			'CLICK',
			'[3489] button "发送"',
			url_before=compose_url,
			url_after='https://appmail.mail.10086.cn/m7/index.html?sid=1#/sendSuccess?tid=1',
		),
		'TAB_ONE_000000000000000000001111',
	)
	act_switch_after_send = ActionRecord(
		n=3,
		step=10,
		run_id='sg2',
		operation='CLICK',
		target_key='tab:2',
		target_label='[tab:2] browser tab "139邮箱"',
		bu_action={'switch': {'tab_id': '2222'}},
		fingerprint_before='fp3',
		url_before='https://appmail.mail.10086.cn/m7/index.html?sid=1#/sendSuccess?tid=1',
		url_after=compose_url,
		status='executed_ok',
	)
	blk_after_send_switch = identity.check_pre_send_recipient(
		goal,
		obs_compose,
		send,
		executed_actions=[
			_scoped(
				_action(1, 'CLICK', '[3824] div "发给自己"', url_before=compose_url, url_after=compose_url),
				'TAB_ONE_000000000000000000001111',
			),
			act_sent_t1,
			act_switch_after_send,
		],
	)
	assert blk_after_send_switch is not None and blk_after_send_switch.source == 'unresolved'

	# Security invariant 3: switching directly from Compose Tab 1 (where 发给自己 ran) to blank Compose Tab 2 MUST block.
	for t1_scope in ('TAB_ONE_000000000000000000001111', None):
		act_self_t1 = _scoped(
			_action(1, 'CLICK', '[3824] div "发给自己"', url_before=compose_url, url_after=compose_url),
			t1_scope,
		)
		act_switch_compose_t2 = ActionRecord(
			n=2,
			step=5,
			run_id='sg2',
			operation='CLICK',
			target_key='tab:2',
			target_label='[tab:2] browser tab "139邮箱"',
			bu_action={'switch': {'tab_id': '2222'}},
			fingerprint_before='fp2',
			url_before=compose_url,
			url_after=compose_url,
			status='executed_ok',
		)
		blk_two_compose_tabs = identity.check_pre_send_recipient(
			goal, obs_compose, send, executed_actions=[act_self_t1, act_switch_compose_t2]
		)
		assert blk_two_compose_tabs is not None and blk_two_compose_tabs.source == 'unresolved'


async def test_planner_start_tab_return_preserves_native_self_compose(tmp_path: Path):
	"""Planner start_tab return after a new-tab excursion also preserves the compose session at Send time."""
	goal = '帮我打开139邮箱发送邮件。发给我自己当前的139邮箱。'
	compose_url = 'https://appmail.mail.10086.cn/m7/index.html?sid=1#/compose?date=1&id=0.1'
	ext_url = 'https://www.deepseek.com/en/'
	send = _send_btn()
	self_btn = Candidate(key='3824', kind='element', index=3824, role='div', name='发给自己')
	obs_compose = _obs(
		'收件人： 18918720807<18918720807@139.com>\n主题 奥创邮件\n发件人： 189...<189****0807@139.com>\n发给自己',
		step=10,
		url=compose_url,
		title='139邮箱',
		clicks=[send, self_btn],
		inputs=[_recipient_input('')],
	)
	act_self = _action(1, 'CLICK', '[3824] div "发给自己"', step=3, url_before=compose_url, url_after=compose_url).model_copy(
		update={'run_id': 'sg1', 'target_node_scope': ('C6241E78CDA74728F0F713342E2A52D1', 'f1', 3824)}
	)
	act_ext = _action(2, 'CLICK', '[5208] link "检测此链接"', step=5, url_before=compose_url, url_after=ext_url).model_copy(
		update={'run_id': 'sg2', 'target_node_scope': ('C6241E78CDA74728F0F713342E2A52D1', 'f1', 5208)}
	)
	run1 = SubgoalRun(
		id='sg1',
		params=DelegateSubgoalParams(objective='Self', completion='Chip', reason='Self'),
		identity='id1',
		max_actions=10,
		started_step=1,
		start_url=compose_url,
		start_site='10086.cn',
		actions=[act_self],
	)
	run2 = SubgoalRun(
		id='sg2',
		params=DelegateSubgoalParams(objective='Link', completion='Link', reason='Link'),
		identity='id2',
		max_actions=10,
		started_step=4,
		start_url=compose_url,
		start_site='10086.cn',
		actions=[act_ext],
	)
	run3 = SubgoalRun(
		id='sg3',
		params=DelegateSubgoalParams(objective='Send mail', completion='Sent', reason='Send', may_submit=True, start_tab='52D1'),
		identity='id3',
		max_actions=10,
		started_step=6,
		start_url=compose_url,
		start_site='10086.cn',
		actions=[],
	)

	executor = JevExecutor.__new__(JevExecutor)
	ex: Any = cast(Any, executor)
	ex.observations = [obs_compose]
	ex.captures = CaptureStore(tmp_path / 'captures', 'agent-1')
	ex.planner_context = None
	ex.save_current = False
	ex._task_start_step = 0
	ex._first_capture = 0
	ex._first_action = 0
	ex._first_run = 0
	ex.runs = [run1, run2, run3]
	ex.task_actions = [act_self, act_ext]
	ex.skills = None
	ex.agent = SimpleNamespace(task=goal, sensitive_data=None, state=SimpleNamespace(n_steps=10))
	ex.trace = SimpleNamespace(write=lambda *a, **kw: None)
	ex.gate = SimpleNamespace(evaluate=lambda *a, **kw: False, is_off=lambda *a, **kw: True)
	ex.helpers = SimpleNamespace(text=AsyncMock(return_value=None))
	ex.settings = SimpleNamespace(min_operation_probability=0.5)

	send_choice = decision.Decision(
		operation='CLICK',
		target=send,
		operation_probability=0.95,
		target_probability=0.95,
		operation_score=0.95,
	)
	stop, _ = await executor._action_check(run3, obs_compose, send_choice)
	assert stop is None
