"""Ultron 对标题集：编号、题面占位、镜像页和上传白名单。"""

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import pytest

from browser_use.benchmark import server
from browser_use.benchmark.tasks import FIXTURE_FILES, TASKS, task_catalog

ORIGIN = 'http://127.0.0.1:8824'


def test_aligned_cases_have_unique_ultron_ids():
	ids = [task['ultron_case_id'] for task in TASKS if task.get('ultron_case_id')]
	assert len(ids) == 99
	assert len(set(ids)) == 99
	# Ultron 中依赖鸿蒙本地路径的两题不进对标集。
	assert not {'5_27', '5_30'} & set(ids)


def test_catalog_resolves_placeholders_without_touching_other_text():
	catalog = {task['id']: task for task in task_catalog(ORIGIN)}
	assert all('{origin}' not in task['goal'] and '{eval_file}' not in task['goal'] for task in catalog.values())
	questionnaire = catalog['13_tencent_questionnaire']
	assert questionnaire['url'] == f'{ORIGIN}/mirrors/wj.qq.com.fc56/index.html'
	assert f'{ORIGIN}/mirrors/wj.qq.com.fc56/index.html。只填1-10题' in questionnaire['goal']
	upload = catalog['33_xiaoyi_baidu_upload']
	eval_file = str(FIXTURE_FILES / 'eval.txt')
	assert eval_file in upload['goal'] and '/storage/Users' not in upload['goal']
	assert upload['upload_files'] == [eval_file]
	assert Path(eval_file).is_file()
	assert [task['id'] for task in catalog.values() if task.get('upload_files')] == ['33_xiaoyi_baidu_upload']


@pytest.fixture
def local_server(monkeypatch):
	httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
	monkeypatch.setattr(server, 'PORT', httpd.server_address[1])
	thread = threading.Thread(target=httpd.serve_forever, daemon=True)
	thread.start()
	yield f'http://127.0.0.1:{httpd.server_address[1]}'
	httpd.shutdown()


@pytest.mark.parametrize(
	'path, mime',
	[
		('/mirrors/wj.qq.com.fc56/index.html', 'text/html'),
		('/mirrors/wj.qq.com.fc56/logo.png', 'image/png'),
		('/mirrors/wj.qq.com.3y5g/vendor/vue.global.prod.js', 'text/javascript'),
	],
)
def test_mirror_files_are_served(local_server, path, mime):
	with urlopen(local_server + path) as response:
		assert response.status == 200
		assert response.headers['Content-Type'].startswith(mime)


@pytest.mark.parametrize('path', ['/mirrors/../tasks.py', '/mirrors/%2e%2e/server.py', '/mirrors/missing.html'])
def test_mirror_route_stays_inside_mirrors(local_server, path):
	from urllib.error import HTTPError

	with pytest.raises(HTTPError) as error:
		urlopen(local_server + path)
	assert error.value.code == 404


def test_attached_chrome_allows_local_mirror_pages_only():
	from browser_use.benchmark.chrome_attachment import ChromeScopeViolation, _require_web_url

	_require_web_url(f'{ORIGIN}/fixture.html?scenario=dense', ORIGIN)
	_require_web_url(f'{ORIGIN}/mirrors/wj.qq.com.fc56/index.html', ORIGIN)
	_require_web_url(f'{ORIGIN}/mirrors/wj.qq.com.3y5g/index.html?tab=1', ORIGIN)
	for blocked in (
		f'{ORIGIN}/',
		f'{ORIGIN}/api/status',
		f'{ORIGIN}/mirrors/',
		f'{ORIGIN}/mirrors/../tasks.py',
		f'{ORIGIN}/mirrors/%2e%2e/server.py',
		f'{ORIGIN}/mirrors/a\\..\\b',
		'http://127.0.0.1:9999/mirrors/wj.qq.com.fc56/index.html',
	):
		with pytest.raises(ChromeScopeViolation):
			_require_web_url(blocked, ORIGIN)


def test_mirror_pages_have_no_remote_dependencies():
	for page in (Path(server.ROOT) / 'static' / 'mirrors').glob('*/index.html'):
		text = page.read_text(encoding='utf-8')
		assert "connect-src 'none'" in text
		assert 'src="http' not in text and 'href="http' not in text


def test_question_texts_match_frozen_ultron_text():
	catalog = {task['id']: task for task in task_catalog(ORIGIN)}
	assert catalog['79_xiaoyi_57_3_8']['goal'].count('13002569408@163.com') == 1
	assert catalog['109_xiaoyi_5_19']['goal'].endswith('填写后发布。')
	assert '国家法律法规数据库' in catalog['12_law_advanced_form']['goal']
	assert json.loads(json.dumps(catalog))  # catalog stays JSON-serialisable for run manifests


def test_isolated_planner_can_upload_only_when_files_are_provided(tmp_path):
	from browser_use import Agent, Tools
	from browser_use.agent.jev.views import JevSettings
	from tests.ci.conftest import create_mock_llm

	upload = tmp_path / 'eval.txt'
	upload.write_text('x', encoding='utf-8')

	def planner_actions(paths):
		agent = Agent(
			task='t',
			llm=create_mock_llm(),
			tools=Tools(),
			use_judge=False,
			jev=JevSettings(
				jev_api_key='test',
				jev_base_url='http://127.0.0.1:9/',
				text_llm=create_mock_llm(),
				answer_llm=create_mock_llm(),
				trace_path=tmp_path / 'trace.jsonl',
			),
			available_file_paths=paths,
		)
		return json.dumps(agent.PlannerAgentOutput.model_json_schema())

	with_file = planner_actions([str(upload)])
	without = planner_actions(None)
	assert '"upload_file"' in with_file
	assert '"upload_file"' not in without and '"delegate_subgoal"' in without
