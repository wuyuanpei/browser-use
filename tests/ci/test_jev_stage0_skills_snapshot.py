"""Regression tests for Stage 0 post-integration fixes on snapshot, skills, capture scope, and finish_only retries."""

from types import SimpleNamespace
from typing import Any, cast

from browser_use.agent.jev.skill_catalog import SkillPick, SkillSession, create_builtin_skill_store, parse_skill_picks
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


async def test_skills_with_source_experiment_preserves_numeric_indices(monkeypatch, tmp_path):
	monkeypatch.setenv('JEV_SKILLS', '1')
	monkeypatch.setenv('JEV_COST_PILOT', 'Source')
	monkeypatch.setenv('JEV_WAVE4_COLLECTION', '0')
	agent = make_agent(
		'Click the button', [], JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace.jsonl')
	)
	ex = agent._jev
	assert ex is not None and ex.skills is not None and ex.planner_context is not None
	node = _make_node('button', node_id=1)
	nodes: Any = {i: SimpleNamespace(tag_name='button', ax_node=None) for i in range(1, 16)}
	summary = cast(
		Any,
		SimpleNamespace(
			url='https://example.test/page',
			state_error=None,
			jev_alignment_drift=None,
			jev_viewport={'target_id': 'target-1', 'document': 1000.0, 'url': 'https://example.test/page', 'links': []},
			dom_state=SerializedDOMState(None, nodes),
		),
	)
	ex._routed_observation = summary
	ex._routed_target = (ex.step, 'target-1')
	ex.planner_context.page = ('https://example.test/page', 'Submit')
	rows = '\n'.join(f'[{i}]<button type="button" />' for i in range(1, 16))
	browser_state = f'<browser_state>\nInteractive elements:\n{rows}\n</browser_state>\n'
	# Confirm planner_outline would otherwise rewrite these valid BU self-closing rows when skills are off.
	from browser_use.agent.jev.snapshot import PageFrame, planner_outline

	outlined = planner_outline(
		PageFrame(browser_state, 'Submit', ('target-1', 1000.0, 'https://example.test/page')),
		nodes,
	)
	assert 'Interactive outline' in outlined.browser_state
	body = ex.render_planner_state(
		request='Click the button',
		agent_state='',
		browser_state=browser_state,
	)
	assert '[1]button' in body or '[1]<button' in body
	assert 'Interactive outline' not in body
	await ex.aclose()

	# Also verify the skills-off executor path actually applies planner_outline on the same input.
	monkeypatch.delenv('JEV_SKILLS', raising=False)
	agent_off = make_agent(
		'Click the button', [], JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace_off.jsonl')
	)
	ex_off = agent_off._jev
	assert ex_off is not None and ex_off.skills is None and ex_off.planner_context is not None
	ex_off._routed_observation = summary
	ex_off._routed_target = (ex_off.step, 'target-1')
	ex_off.planner_context.page = ('https://example.test/page', 'Submit')
	body_off = ex_off.render_planner_state(
		request='Click the button',
		agent_state='',
		browser_state=browser_state,
	)
	assert 'Interactive outline' in body_off
	await ex_off.aclose()


def test_parse_skill_picks_and_opening_do_not_widen_invalid_sections_to_whole_skill():
	store = create_builtin_skill_store()
	first = next((s for s in store.catalog() if s.sections), None)
	assert first is not None
	# Missing 'sections' and explicit [] still select the whole skill (existing schema contract).
	assert parse_skill_picks([{'name': first.name}], store) == [SkillPick(name=first.name, sections=[])]
	assert parse_skill_picks([{'name': first.name, 'sections': []}], store) == [SkillPick(name=first.name, sections=[])]
	parsed_missing = Opening.model_validate({'decision': True, 'skills': [{'name': first.name}]})
	assert parsed_missing.skills is not None and parsed_missing.skills[0].sections == []
	parsed_empty = Opening.model_validate({'decision': True, 'skills': [{'name': first.name, 'sections': []}]})
	assert parsed_empty.skills is not None and parsed_empty.skills[0].sections == []
	# Explicit null, booleans, non-list scalars, and all-invalid lists must NEVER silently widen to whole-skill [].
	assert parse_skill_picks([{'name': first.name, 'sections': None}], store) == []
	assert parse_skill_picks([{'name': first.name, 'sections': True}], store) == []
	assert parse_skill_picks([{'name': first.name, 'sections': [999]}], store) == []
	assert parse_skill_picks([{'name': first.name, 'sections': 999}], store) == []
	assert parse_skill_picks([{'name': first.name, 'sections': '999'}], store) == []
	# Mixed valid + invalid sections keep ONLY the valid section(s).
	assert parse_skill_picks([{'name': first.name, 'sections': [999, 1]}], store) == [SkillPick(name=first.name, sections=[1])]
	# Opening model validator must keep explicit null, boolean, scalar, and invalid list sections non-empty ([0]).
	for bad in (None, True, 999, '999', ['bogus']):
		parsed_bad = Opening.model_validate({'decision': True, 'skills': [{'name': first.name, 'sections': bad}]})
		assert parsed_bad.skills is not None and parsed_bad.skills[0].sections == [0], f'bad={bad!r}'
	parsed_mixed = Opening.model_validate({'decision': True, 'skills': [{'name': first.name, 'sections': [999, 1]}]})
	assert parsed_mixed.skills is not None and parsed_mixed.skills[0].sections == [999, 1]
	# SkillSession.opening must NOT trigger keyword fallback on explicit [] picks, explicit null sections, or picks past index 3.
	session = SkillSession(store)
	assert session.opening('write a rich text article', 'https://example.test/', []) == ''
	assert session.last_opening_used_fallback is False
	null_opening = Opening.model_validate({'decision': True, 'skills': [{'name': first.name, 'sections': None}]})
	assert session.opening('write a rich text article', 'https://example.test/', null_opening.model_dump()['skills']) == ''
	assert session.last_opening_used_fallback is False
	picks_past_limit = [
		{'name': 'unknown_a', 'sections': [1]},
		{'name': 'unknown_b', 'sections': [1]},
		{'name': 'unknown_c', 'sections': [1]},
		{'name': first.name, 'sections': [999]},
	]
	body = session.opening('write a rich text article', 'https://example.test/', picks_past_limit)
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
	agent = make_agent('Task A', [], JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace.jsonl'))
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
	# Per-task date inputs and finish_only reset on new task, while backend capability latch (_vision_disabled) persists.
	ex._vision_disabled = {'status': 415, 'step': 1}
	ex._date_inputs[(None, 1)] = cast(Any, object())
	ex.finish_only = True
	ex.on_new_task()
	assert ex._vision_disabled == {'status': 415, 'step': 1}
	assert ex._date_inputs == {}
	assert ex.finish_only is False
	await ex.aclose()


async def test_legacy_new_task_completion_gate_ignores_previous_task_captures(tmp_path):
	from browser_use.agent.jev.views import JevChecks

	agent = make_agent(
		'Task A',
		[],
		JevSettings(
			jev_api_key='test',
			context_mode='legacy',
			checks=JevChecks(completion='enforce'),
			trace_path=tmp_path / 'trace.jsonl',
		),
	)
	ex = agent._jev
	assert ex is not None
	ex.captures.add('sg1', 1, {'url': 'https://example.test/a', 'title': 'A', 'text': 'Saved in Task A', 'links': []})
	ex.on_new_task()
	# Task B captures nothing; finish(success=True) without unverified_requirements must still pass completion gate.
	result = await agent.tools.registry.execute_action('finish', {'success': True, 'reason': 'Task B verified'})
	assert result.success is True
	await ex.aclose()


async def test_aligned_new_task_scopes_task_actions_for_system1_state(tmp_path):
	from browser_use.agent.jev.views import ActionRecord, DelegateSubgoalParams, SubgoalRun

	agent = make_agent('Task A', [], JevSettings(jev_api_key='test', context_mode='aligned', trace_path=tmp_path / 'trace.jsonl'))
	ex = agent._jev
	assert ex is not None
	ex.task_actions.append(
		ActionRecord(
			n=1,
			step=1,
			run_id='sg1',
			operation='TYPE_TEXT',
			target_label='input "Old"',
			text='old-secret-task-a',
			bu_action={'input': {'index': 1, 'text': 'old-secret-task-a'}},
			fingerprint_before='fp-1',
			url_before='https://example.test/a',
			status='executed_ok',
		)
	)
	ex.on_new_task()
	assert ex._task_scoped_actions() == []
	obs = observation('https://example.test/b', 'Task B body')
	run = SubgoalRun(
		id='sg2',
		params=DelegateSubgoalParams(objective='Do B', completion='Done B', reason='r'),
		identity='id-sg2',
		max_actions=10,
		started_step=2,
		start_url='https://example.test/b',
		start_site='example.test',
	)
	req = ex._system1_request(run, obs, 'Task B', {'click'}, ['STEP_DONE'], None, None, {}, {'before': 0}, None)
	assert req.state.get('task_actions', []) == []
	assert 'old-secret-task-a' not in str(req.state)
	await ex.aclose()


async def test_finish_only_missing_action_retry_feedback_mentions_only_finish(tmp_path):
	for causeless in (False, True):
		seen_feedback: list[str] = []

		class RetryLLM:
			model = 'fake'
			provider = 'fake'
			name = 'fake'
			calls = 0

			async def ainvoke(self, messages, output_format=None, **kwargs):
				self.calls += 1
				assert output_format is not None
				if self.calls == 1:
					if causeless:
						raise ModelOutputFormatError('raw secret leaked payload')
					try:
						output_format.model_validate({})
					except Exception as exc:
						raise ModelOutputFormatError('action: missing') from exc
				seen_feedback.append(str(messages[-1].content))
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

		agent = make_agent('Wrap up', [], JevSettings(jev_api_key='test', trace_path=tmp_path / f'trace_{causeless}.jsonl'))
		agent.llm = RetryLLM()  # type: ignore[assignment]
		assert agent._jev is not None
		agent._jev.finish_only = True
		try:
			await agent._get_model_output_with_retry([UserMessage(content='State')])
			assert len(seen_feedback) == 1
			assert '{"action":[{"finish":{...}}]}' in seen_feedback[0]
			assert 'delegate_subgoal' not in seen_feedback[0]
			if causeless:
				assert 'raw secret leaked payload' not in seen_feedback[0]
		finally:
			await agent._jev.aclose()
