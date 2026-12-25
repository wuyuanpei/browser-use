"""Store original viewport captures before asking the summary model."""

import json
from collections import Counter, defaultdict
from collections.abc import Collection
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from browser_use.agent.jev.planner_options import COLLECT_RULE
from browser_use.agent.jev.rules import content_lines, document_key, http_url, observed_link_pairs
from browser_use.agent.jev.views import NEW_TEXT_MAX_CHARS, PAGE_TEXT_LIMIT, Observation, SourceProgressDelegateParams, SubgoalRun


def valid_evidence_ids(refs: list[str], available_ids: Collection[str]) -> list[str]:
	return [ref for ref in dict.fromkeys(refs) if ref in available_ids]


class Capture(BaseModel):
	model_config = ConfigDict(extra='forbid')

	id: str
	agent_id: str
	run_id: str | None
	step: int
	url: str
	title: str
	observed_at: str
	text: str
	links: list[dict[str, str]]
	summary: str | None = None
	summary_status: Literal['pending', 'ok', 'failed', 'skipped'] = 'pending'
	summary_error: str | None = None
	scroll_start: int | None = None
	link_titles: dict[str, str] = Field(default_factory=dict, exclude_if=lambda titles: not titles)

	def recover_link_titles(self, obs: Observation) -> None:
		"""Bind a card's visible heading to its saved URL using the same observation's link candidates."""
		if not self.links:
			return
		lines = Counter(line.strip() for line in self.text.splitlines())
		urls: dict[str, set[str]] = defaultdict(set)
		titles: dict[str, set[str]] = defaultdict(set)
		for candidate in obs.candidates.get('CLICK', []):
			if candidate.kind != 'element' or candidate.role != 'link' or not candidate.href:
				continue
			name, href = candidate.name, candidate.href
			# Candidate labels and hrefs may have been truncated at these limits.
			if name and lines[name] == 1:
				urls[name].add(href)
				if len(name) < 120 and len(href) < 200:
					titles[href].add(name)
		if not titles:
			return
		for link in self.links:
			urls[link['text']].add(link['url'])
		counts = Counter(link['url'] for link in self.links)
		for i, link in enumerate(self.links, 1):
			url, label = link['url'], link['text']
			if counts[url] != 1 or len(titles[url]) != 1 or lines[label]:
				continue
			title = next(iter(titles[url]))
			if urls[title] == {url} and label.startswith(title + ' '):
				self.link_titles[f'{self.id}.{i}'] = title
		# Apply the same URL and label checks before exposing a reference to either consumer.
		if self.link_titles:
			valid = self.answer_links()
			self.link_titles = {key: title for key, title in self.link_titles.items() if key in valid}

	def answer_links(self) -> dict[str, dict[str, str]]:
		"""Index unambiguous visible link labels within this capture. Never guess a URL from nearby text."""
		lines = Counter(line.strip() for line in self.text.splitlines())
		links = {f'{self.id}.{i}': link for i, link in enumerate(self.links, 1)}
		for key, link in links.items():
			if title := self.link_titles.get(key):
				links[key] = {'text': title, 'url': link['url']}
		labels = Counter(link['text'] for link in links.values())
		return {
			key: link
			for key, link in links.items()
			if lines[link['text']] == labels[link['text']] == 1
			and len(link['text']) < 300
			and urlsplit(link['url']).username is None
			and not any(ch.isspace() for ch in link['url'])
		}


class CaptureStore:
	def __init__(self, directory: Path, agent_id: str):
		self.directory = directory
		self.agent_id = agent_id
		self.records: list[Capture] = []
		self._saved_text: dict[str, list[str]] = {}
		self._scroll_previews: list[dict[str, str | int]] = []
		self._scroll_chain: tuple[str, int, str, str, int] | None = None
		self._scroll_full_run: str | None = None

	def start_task(self) -> None:
		"""Allow the new task to collect a fresh copy while retaining prior captures."""
		self._saved_text.clear()
		self._scroll_previews.clear()
		self._scroll_chain = None
		self._scroll_full_run = None

	def is_saved(self, url: str, text: str) -> bool:
		previous = self._saved_text.get(document_key(url), [])
		return bool(previous) and all(any(line in body for body in previous) for line in content_lines(text))

	def available(self, obs: Observation) -> bool:
		return (
			urlsplit(obs.url).scheme in {'http', 'https'}
			and bool(content_lines(obs.visible_text))
			and not self.is_saved(obs.url, obs.visible_text)
		)

	def path(self, record: Capture) -> Path:
		return self.directory / f'{self.agent_id}_p{int(record.id[1:]):04d}.json'

	def write(self, record: Capture) -> None:
		self.directory.mkdir(parents=True, exist_ok=True)
		path = self.path(record)
		temp = path.with_suffix('.tmp')
		data = record.model_dump(exclude={'scroll_start'} if record.scroll_start is None else None)
		temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
		temp.replace(path)

	def add(
		self,
		run_id: str | None,
		step: int,
		page: dict,
		*,
		summarize: bool = True,
		scroll_start: int | None = None,
		observation: Observation | None = None,
	) -> Capture:
		record = Capture(
			id=f'p{len(self.records) + 1}',
			agent_id=self.agent_id,
			run_id=run_id,
			step=step,
			observed_at=datetime.now(UTC).isoformat(),
			url=page['url'],
			title=page['title'],
			text=page['text'],
			links=observed_link_pairs(page.get('links', [])),
			summary_status='pending' if summarize else 'skipped',
			scroll_start=scroll_start,
		)
		if (
			observation is not None
			and not observation.state_error
			and observation.step == step
			and observation.url == record.url
			and observation.visible_text == record.text
			and observation.links == page.get('links')
		):
			record.recover_link_titles(observation)
		self.write(record)
		self.records.append(record)
		if scroll_start is None:
			self._saved_text.setdefault(document_key(record.url), []).append(' '.join(content_lines(record.text)))
		return record

	def retain_scroll(self, run_id: str, target: str, before: Observation, after: Observation) -> Capture | None:
		"""Keep bounded originals for review and only the displaced passages for the next decision."""
		chain = self._scroll_chain
		if before.url != after.url or before.step >= after.step or before.state_error or after.state_error:
			return None
		start = chain[4] if chain and chain[:4] == (run_id, before.step, before.url, target) else before.step
		if start == before.step:
			self._scroll_previews.clear()
		self._scroll_chain = (run_id, after.step, after.url, target, start)
		text = before.visible_text
		if self._scroll_full_run == run_id:
			return None
		if len(text) > PAGE_TEXT_LIMIT:
			self._scroll_full_run = run_id
			return None
		lines = text.split('\n')
		diff = SequenceMatcher(None, lines, after.visible_text.split('\n'))
		pieces = ['\n'.join(lines[i:j]) for tag, i, j, _, _ in diff.get_opcodes() if tag in ('delete', 'replace')]
		preview = '\n[…]\n'.join(pieces).strip()
		if not preview or not (record := self._save_view(run_id, start, before)):
			return None
		# Raw text stays in the capture. Keep the start of each line so a long paragraph
		# cannot displace every subsequent item from the executor's reading context.
		preview = '\n'.join(line if len(line) <= 64 else line[:63] + '…' for line in preview.splitlines())
		self._scroll_previews.append({'id': record.id, 'step': record.step, 'excerpt': preview})
		return record

	def _save_view(self, run_id: str, start: int, obs: Observation) -> Capture | None:
		prior = [r for r in self.records if r.run_id == run_id and r.scroll_start is not None]
		text = obs.visible_text
		if not text.strip() or self._scroll_full_run == run_id:
			return None
		if any(r.scroll_start == start and r.text == text and r.links == observed_link_pairs(obs.links) for r in prior):
			return None
		if len(text) + sum(len(r.text) for r in prior) > PAGE_TEXT_LIMIT:
			self._scroll_full_run = run_id
			return None
		return self.add(
			run_id,
			obs.step,
			{'url': obs.url, 'title': obs.title, 'text': text, 'links': obs.links},
			summarize=False,
			scroll_start=start,
			observation=obs,
		)

	def continue_reading(self, run_id: str, before: Observation, after: Observation) -> None:
		"""An internal collection does not navigate or change the source."""
		chain = self._scroll_chain
		if (
			chain
			and chain[:3] == (run_id, before.step, before.url)
			and before.url == after.url
			and before.visible_text == after.visible_text
		):
			self._scroll_chain = (run_id, after.step, after.url, chain[3], chain[4])

	def retain_last_view(self, run_id: str, obs: Observation) -> Capture | None:
		chain = self._scroll_chain
		if chain and chain[:3] == (run_id, obs.step, obs.url) and not obs.state_error:
			if any(
				r.run_id == run_id
				and r.url == obs.url
				and r.text == obs.visible_text
				and r.links == observed_link_pairs(obs.links)
				for r in self.records
			):
				return None
			return self._save_view(run_id, chain[4], obs)
		return None

	@staticmethod
	def _preview_summary(record: Capture) -> str | None:
		preview = ' '.join(content_lines(record.text))[:200]
		return preview or None

	def _evidence_progress(
		self, obs: Observation, params: SourceProgressDelegateParams, records: list[Capture], *, known_url: bool, aligned: bool
	) -> dict:
		remaining = [item for requirement in params.remaining_requirements if (item := requirement.strip())]
		known_url = known_url and not obs.state_error and http_url(obs.url)
		valid = {r.id: r for r in records}
		refs = valid_evidence_ids(params.evidence_ids, valid)
		# Explicit references take precedence. Favor the current URL among unrequested captures.
		recent = sorted(reversed(valid.values()), key=lambda r: known_url and r.url != obs.url)
		ids = list(dict.fromkeys([*refs, *(r.id for r in recent)]))[:4]
		sources = []
		for ref in ids:
			record = valid[ref]
			relation = 'unknown'
			if known_url:
				if record.url != obs.url:
					relation = 'other_url'
				elif aligned and record.title == obs.title and record.text == obs.visible_text:
					relation = 'current_view'
				else:
					relation = 'same_url_unverified'
			sources.append({'id': ref, 'step': record.step, 'relation': relation})
		return {
			**({'remaining_requirements': remaining} if remaining else {}),
			**({'evidence_ids': refs} if refs else {}),
			**({'sources': sources} if sources else {}),
		}

	def research_state(
		self,
		obs: Observation,
		run_id: str | None = None,
		*,
		progress: SourceProgressDelegateParams | None = None,
		first_capture: int | None = None,
		known_url: bool = False,
		aligned: bool = False,
	) -> dict | None:
		available = self.available(obs)
		full = run_id is not None and self._scroll_full_run == run_id
		scoped = first_capture is not None or progress is not None
		records = self.records
		if scoped:
			records = [
				r
				for r in self.records[first_capture or 0 :]
				if r.step <= obs.step
				and r.text.strip()
				and http_url(r.url)
				and urlsplit(r.url).username is None
				and not any(ch.isspace() or ord(ch) < 32 for ch in r.url)
			]
		evidence = (
			self._evidence_progress(obs, progress, records, known_url=known_url, aligned=aligned) if progress is not None else {}
		)
		if not available and not records and not full and not evidence:
			return None
		pages = []
		chain = self._scroll_chain
		reading = []
		in_chain = chain is not None and chain[:3] == (run_id, obs.step, obs.url)
		if in_chain:
			remaining = NEW_TEXT_MAX_CHARS
			capture_ids = {record.id for record in records} if scoped else None
			for view in reversed(self._scroll_previews):
				if capture_ids is not None and view['id'] not in capture_ids:
					continue
				if remaining <= 1:
					break
				preview = str(view['excerpt'])
				if len(preview) > remaining:
					offset = preview.find('\n', len(preview) - remaining + 1)
					if offset < 0:
						break
					preview = '…\n' + preview[offset + 1 :]
				reading.append({**view, 'excerpt': preview})
				remaining -= len(preview)
			reading.reverse()
		for r in records:
			if r.scroll_start is not None:
				continue
			item = r.model_dump(include={'id', 'url', 'title', 'summary'})
			if item['summary'] is None:
				preview = self._preview_summary(r)
				if preview:
					item['summary'] = preview
			pages.append(item)
		return {
			**({'evidence_progress': evidence} if evidence else {}),
			**({'earlier_views': reading} if reading else {}),
			**({'scroll_storage_full': True} if full else {}),
			'collect_available': available,
			'current_page_saved': self.is_saved(obs.url, obs.visible_text),
			'collected_pages': pages,
		}

	def planner_state(
		self,
		mode: str,
		backend: str,
		run: SubgoalRun | None,
		page: tuple[str, str] | None,
		*,
		include_records: bool = True,
		save_current: bool = False,
		first_capture: int = 0,
		omit_objective: bool = False,
		collect_in_prompt: bool = False,
	) -> str:
		records = self.records[first_capture:]
		last = 'Last subgoal: none.'
		if run and run.handback:
			objective = '' if omit_objective else f' "{run.params.objective}"'
			last = f'Last subgoal: {run.id}{objective} - handed back ({run.handback.reason}) after {len(run.executed_actions)} of {run.max_actions} actions.'
		during = sum(r.run_id == run.id for r in records) if run else 0
		saved = bool(page and self.is_saved(*page))
		available = bool(page and urlsplit(page[0]).scheme in {'http', 'https'} and content_lines(page[1]) and not saved)
		lines = [
			'<jev_state>',
			f'Mode: {mode}. System1 backend: {backend}.',
			last,
			f'Saved pages: {len(records)} total; {len(records) - during} before the last subgoal, {during} during it. ',
		]
		if page is not None:
			lines.append(f'Current page saved: {"yes" if saved else "no"}. COLLECT available: {"yes" if available else "no"}.')
		if available and save_current:
			lines.append(
				'If this viewport contains requested evidence, set save_current=true inside delegate_subgoal or finish '
				'to retain the original text and URL now. No separate save stage is needed.'
			)
		elif available and not collect_in_prompt:
			lines.append(COLLECT_RULE)
		if not include_records:
			return '\n'.join([*lines, '</jev_state>'])
		for record in records:
			summary_text = record.summary
			if summary_text is None:
				preview = self._preview_summary(record)
				summary_text = f'[preview] {preview}' if preview else '(summary unavailable)'
			lines.append(f'- {record.id} | {record.url} | {record.title} | {summary_text}')
			if display_links := _display_capture_links(record):
				lines.append('  links: ' + '; '.join(f'{link["text"]} -> {link["url"]}' for link in display_links))
		return '\n'.join([*lines, '</jev_state>'])


_REGULATORY_HOSTS = frozenset({'beian.miit.gov.cn', 'beian.gov.cn', 'beian.mps.gov.cn'})


def _is_regulatory_host(host: str) -> bool:
	return bool(host) and any(host == domain or host.endswith('.' + domain) for domain in _REGULATORY_HOSTS)


def _display_capture_links(record: Capture, *, limit: int = 6) -> list[dict[str, str]]:
	"""Trim unambiguous regulatory footer noise for Planner display while keeping raw record.links intact."""
	if not record.links:
		return []
	try:
		page_host = (urlsplit(record.url).hostname or '').lower().rstrip('.')
	except ValueError:
		page_host = ''
	primary: list[dict[str, str]] = []
	secondary: list[dict[str, str]] = []
	for link in record.links:
		try:
			host = (urlsplit(link['url']).hostname or '').lower().rstrip('.')
		except ValueError:
			host = ''
		if _is_regulatory_host(host):
			continue
		if page_host and (host == page_host or host.endswith('.' + page_host)):
			primary.append(link)
		else:
			secondary.append(link)
	return (primary + secondary)[:limit]
