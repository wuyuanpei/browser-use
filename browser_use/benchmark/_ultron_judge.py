"""Run in the external judger interpreter, never in the browser process."""

import importlib.util
import sys
from pathlib import Path


def run(engine: Path, config: Path, assessment: Path, client: Path | None = None):
	sys.path.insert(0, str(engine))
	if client:
		spec = importlib.util.spec_from_file_location('judger.llm_client', client)
		if not spec or not spec.loader:
			raise ValueError('Invalid client module')
		module = importlib.util.module_from_spec(spec)
		sys.modules[spec.name] = module
		spec.loader.exec_module(module)

	judge = importlib.import_module('judger.judge')

	settings = judge.load_config(config)
	keys = {key for key, value in settings.items() if key.startswith('step3_') and isinstance(value, dict)}
	queries = sorted(assessment.glob('*/query.json'))
	if len(keys) != 2 or (
		not settings.get('step1_llm') and any(not q.with_name('query_analysis.json').exists() for q in queries)
	):
		raise ValueError('Expected step1_llm and exactly two step3_* judges')
	for query in queries:
		sys.argv = [
			'judger.judge',
			'--agent',
			'prepared',
			'--query',
			str(query),
			'--trace',
			str(query.parent),
			'--step',
			'3',
			'--config',
			str(config),
		]
		if query.with_name('query_analysis.json').exists():
			sys.argv.append('--skip-step1')
		judge.main()


if __name__ == '__main__':
	run(*map(Path, sys.argv[1:]))
