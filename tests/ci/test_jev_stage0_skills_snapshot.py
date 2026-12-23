"""Regression tests for Stage 0 post-integration fixes on snapshot, skills, capture scope, and finish_only retries."""

from types import SimpleNamespace
from typing import Any, cast

from browser_use.agent.jev.skill_catalog import SkillSession, create_builtin_skill_store, parse_skill_picks
from browser_use.agent.jev.skill_runtime import Load, Opening
from browser_use.agent.jev.snapshot import PageFrame, render_snapshot
from browser_use.agent.jev.views import JevSettings
from browser_use.dom.views import SerializedDOMState
from browser_use.llm.exceptions import ModelOutputFormatError
from browser_use.llm.messages import UserMessage
from browser_use.llm.views import ChatInvokeCompletion
from tests.ci.test_jev_agent_integration import make_agent
from tests.ci.test_jev_dom_perception import _make_node
from tests.ci.test_jev_research import observation

DOC = ('target-1', 1000.0, 'https://example.test/page')


def test_render_snapshot_does_not_double_wrap_trailing_newline_browser_state():
	wrapped = '<browser_state>\n[1]<button>Submit\n</browser_state>\n'
	frame = PageFrame(browser_state=wrapped, viewport='Submit', document=DOC)
	rendered = render_snapshot(frame, None)
	assert rendered.text.count('<browser_state>') == 1
	assert rendered.text.count('</browser_state>') == 1
	assert '[1]<button>Submit' in rendered.text


async def test_skills_with_outline_experiment_preserves_numeric_indices(monkeypatch, tmp_path):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'outline')
	agent = make_agent(
		'Click the button', [], JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace.jsonl')
	)
	ex = agent._jev
	assert ex is not None and ex.skills is not None and ex.planner_context is not None
	node = _make_node('button', node_id=1)
	summary = cast(
		Any,
		SimpleNamespace(
			url='https://example.test/page',
			state_error=None,
			jev_alignment_drift=None,
			jev_viewport={'target_id': 'target-1', 'document': 1000.0, 'url': 'https://example.test/page', 'links': []},
			dom_state=SerializedDOMState(None, {1: node}),
		),
	)
	ex._routed_observation = summary
	ex._routed_target = (ex.step, 'target-1')
	ex.planner_context.page = ('https://example.test/page', 'Submit')
	browser_state = (
		'<browser_state>\n'
		'Interactive elements:\n'
		'[1]<button type="button" class="primary-action-button-with-extra-attrs">Submit</button>\n'
		'</browser_state>\n'
	)
	body = ex.render_planner_state(
		request='Click the button',
		agent_state='',
		browser_state=browser_state,
	)
	assert '[1]<button' in body
	assert 'Interactive outline' not in body
	await ex.aclose()


def test_parse_skill_picks_and_opening_do_not_widen_invalid_sections_to_whole_skill():
	store = create_builtin_skill_store()
	first = next((s for s in store.catalog() if s.sections), None)
	assert first is not None
	# Invalid out-of-range section number must not silently drop sections=[] and load the whole skill.
	assert parse_skill_picks([{'name': first.name, 'sections': [999]}], store) == []
	# Opening model validator must keep non-empty invalid sections non-empty ([0]).
	parsed = Opening.model_validate({'decision': True, 'skills': [{'name': first.name, 'sections': ['bogus']}]})
	assert parsed.skills is not None and parsed.skills[0].sections == [0]
	# SkillSession.opening must NOT trigger keyword fallback when a known skill had all-invalid sections.
	session = SkillSession(store)
	body = session.opening('write a rich text article', 'https://example.test/', [{'name': first.name, 'sections': [999]}])
	assert body == ''
	assert session.last_opening_used_fallback is False


async def test_skill_load_returns_error_action_result_on_unknown_skill(monkeypatch, tmp_path):
	monkeypatch.setenv('JEV_SKILLS', '1')
	agent = make_agent(
		'Load missing skill', [], JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace.jsonl')
	)
	ex = agent._jev
	assert ex is not None and ex.skills is not None
	result = await agent.tools.registry.execute_action(
		'skill_load',
		Load(name='definitely_nonexistent_skill_xyz').model_dump(),
	)
	assert result.error is not None and result.error.startswith('ERROR ')
	await ex.aclose()


async def test_on_new_task_aligned_resets_capture_deduplication_consistently(tmp_path):
	agent = make_agent(
		'Task A', [], JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace.jsonl')
	)
	ex = agent._jev
	assert ex is not None and ex.planner_context is not None
	page = {'url': 'https://example.test/doc', 'title': 'Doc', 'text': 'Important document body text.', 'links': []}
	ex.captures.add('sg1', 1, page)
	assert ex.captures.is_saved(page['url'], page['text'])
	ex.on_new_task()
	assert not ex.captures.is_saved(page['url'], page['text'])
	obs = observation(page['url'], page['text'])
	research = ex.captures.research_state(obs, 'sg2', first_capture=ex._first_capture)
	assert research is not None and research['collect_available'] is True
	await ex.aclose()


async def test_finish_only_missing_action_retry_feedback_mentions_only_finish(tmp_path):
	seen_feedback: list[str] = []

	class RetryLLM:
		model = 'fake'
		provider = 'fake'
		name = 'fake'
		calls = 0

		async def ainvoke(self, messages, output_format=None, **kwargs):
			self.calls += 1
			if self.calls == 1:
				raise ModelOutputFormatError('action: missing')
			seen_feedback.append(str(messages[-1].content))
			assert output_format is not None
			out = output_format.model_validate(
				{
					'thinking': 'finish now',
					'evaluation_previous_goal': 'ok',
					'memory': 'done',
					'next_goal': 'finish',
					'action': [{'finish': {'success': True, 'reason': 'Done'}}],
				}
			)
			return ChatInvokeCompletion(completion=out, usage=None)

	agent = make_agent('Wrap up', [], JevSettings(jev_api_key='test', trace_path=tmp_path / 'trace.jsonl'))
	agent.llm = RetryLLM()  # type: ignore[assignment]
	assert agent._jev is not None
	agent._jev.finish_only = True
	try:
		await agent._get_model_output_with_retry([UserMessage(content='State')])
		assert len(seen_feedback) == 1
		assert '{"action":[{"finish":{...}}]}' in seen_feedback[0]
		assert 'delegate_subgoal' not in seen_feedback[0]
	finally:
		await agent._jev.aclose()
