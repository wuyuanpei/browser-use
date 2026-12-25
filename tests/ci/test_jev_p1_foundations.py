"""Unit tests for P1 foundations: verification axioms, lazy Anthropic import, compact trace, task_date summary, honest capture prompt."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from browser_use.agent.jev.helpers import ModelHelpers, SummaryReply
from browser_use.agent.jev.prompts import SUMMARY_PROMPT, source_prompt
from browser_use.agent.jev.views import JevSettings
from browser_use.agent.prompts import SystemPrompt
from browser_use.benchmark import archive
from browser_use.benchmark.evaluation import PROMPT_VERSION, VERIFY_PROMPT


def test_h0_verify_prompt_distinguishes_inaccessible_and_write_provenance():
	assert PROMPT_VERSION == '2026-12-25.1'
	assert 'login wall' in VERIFY_PROMPT and 'NEVER establishes that the collection is empty' in VERIFY_PROMPT
	assert 'task_started_at' in VERIFY_PROMPT and '发送不成功' in VERIFY_PROMPT
	assert '.ics' in VERIFY_PROMPT or 'artifact' in VERIFY_PROMPT


def test_c1_lazy_anthropic_import_skipped_for_non_flash_isolated():
	# Run in a fresh subprocess to guarantee anthropic is not loaded during isolated Agent init.
	code = (
		'import sys, tempfile\n'
		'from browser_use import Agent, BrowserSession, ChatDeepSeek\n'
		'from browser_use.agent.jev.views import JevSettings\n'
		'b = BrowserSession(headless=True)\n'
		'llm = ChatDeepSeek(model="deepseek-flash", api_key="k", base_url="https://api.deepseek.com/v1", thinking=False)\n'
		'Agent(task="test", llm=llm, browser_session=b, use_judge=False, directly_open_url=False, '
		'enable_signal_handler=False, use_vision=False, enable_planning=False, '
		'file_system_path=tempfile.mkdtemp(), jev=JevSettings(jev_api_key="k", trace_path=tempfile.mkdtemp() + "/t.jsonl"))\n'
		'assert "anthropic" not in sys.modules, "anthropic SDK should not be imported for isolated DeepSeek Agent"\n'
	)
	proc = subprocess.run(
		[sys.executable, '-c', code],
		capture_output=True,
		text=True,
		timeout=30,
		env=os.environ.copy(),
	)
	assert proc.returncode == 0, f'stderr:\n{proc.stderr}'


def test_c2_attempt_publisher_uses_compact_periodic_and_pretty_final(tmp_path: Path):
	trace_path = tmp_path / 'trace.json'
	periodic_calls = 0
	final_calls = 0

	def write_final(snap):
		nonlocal final_calls
		final_calls += 1
		archive.atomic_json(trace_path, snap, indent=2)

	def write_periodic(snap):
		nonlocal periodic_calls
		periodic_calls += 1
		archive.atomic_json(trace_path, snap, indent=None)

	pub = archive.AttemptPublisher(lambda _: None, write_final, write_disk_periodic=write_periodic)
	pub.publish({'a': 1, 'nested': {'b': [1, 2, 3]}})
	assert periodic_calls == 1 and final_calls == 0
	compact_text = trace_path.read_text(encoding='utf-8')
	assert '\n' not in compact_text
	assert json.loads(compact_text) == {'a': 1, 'nested': {'b': [1, 2, 3]}}

	pub.publish({'a': 2, 'nested': {'b': [1, 2, 3]}}, force=True)
	assert final_calls == 1
	pretty_text = trace_path.read_text(encoding='utf-8')
	assert '\n' in pretty_text
	assert json.loads(pretty_text) == {'a': 2, 'nested': {'b': [1, 2, 3]}}


@pytest.mark.parametrize('use_thinking', [True, False])
@pytest.mark.parametrize('flash_mode', [True, False])
def test_e1_planner_prompts_remove_contradictory_never_saved_text(use_thinking, flash_mode):
	content = str(
		SystemPrompt(
			use_thinking=use_thinking,
			flash_mode=flash_mode,
			jev_mode='isolated',
			jev_component_view=True,
		)
		.get_system_message()
		.content
	)
	assert 'never the saved text' not in content
	assert 'Saved captures include original text excerpts and summaries; verify facts from originals.' in content
	src = source_prompt(content)
	assert 'You see the original text in observations and saved evidence.' in src
	# Legacy templates using the old phrasing still transform cleanly via source_prompt().
	legacy_src = source_prompt('You see only URL, title, summary and counts, never the saved text.')
	assert legacy_src == 'You see the original text in observations and saved evidence. Use summaries only to locate it.'


async def test_e2_summary_receives_fixed_task_date_across_year_boundary():
	assert 'task_date' in SUMMARY_PROMPT
	helpers = ModelHelpers.__new__(ModelHelpers)
	helpers.settings = JevSettings(jev_api_key='test')
	helpers.timeout = 10
	captured: dict = {}

	async def fake_call(role, prompt, payload, schema, *, step=None):
		captured['payload'] = payload
		captured['role'] = role
		return SummaryReply(summary='Verified dates.')

	helpers._call = AsyncMock(side_effect=fake_call)
	out = await helpers.summary(
		{'url': 'https://hotels.ctrip.com', 'text': '入住 2027-01-01 退房 2027-01-02'},
		original_goal='2天后入住，3天后退房',
		task_date=date(2026, 12, 30),
		step=5,
	)
	assert out == 'Verified dates.'
	td = captured['payload']['task_date']
	assert td['today'].startswith('2026-12-30')
	assert td['offsets'] == {'+1d': '2026-12-31', '+2d': '2027-01-01', '+3d': '2027-01-02'}
