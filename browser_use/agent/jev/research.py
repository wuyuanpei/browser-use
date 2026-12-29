"""Store original viewport captures before asking the summary model."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from browser_use.agent.jev.planner_options import COLLECT_RULE
from browser_use.agent.jev.rules import content_lines, document_key, http_url, is_regulatory_host, observed_link_pairs
from browser_use.agent.jev.views import Observation, SubgoalRun


@dataclass(frozen=True)
class ForegroundProjection:
	summary: str
	body: str
	object_identity: str | None = None
	media_note: str | None = None
	close_control_key: str | None = None
	confidence: Literal['high'] = 'high'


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

	foreground_projection: ForegroundProjection | None = Field(default=None, exclude=True)

	@property
	def display_summary(self) -> str | None:
		return self.foreground_projection.summary[:300] if self.foreground_projection else self.summary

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
		self._saved_text: dict[str, list[tuple[Capture, str]]] = {}
		self._exact_url_lines: dict[str, set[str]] = {}

	def start_task(self) -> None:
		"""Allow the new task to collect a fresh copy while retaining prior captures."""
		self._saved_text.clear()
		self._exact_url_lines.clear()

	def is_saved(self, url: str, text: str, *, object_identity: str | None = None) -> bool:
		previous = self._saved_text.get(document_key(url), [])
		if object_identity:
			# Only a verified different object can bypass ordinary text deduplication.
			previous = [
				(record, body)
				for record, body in previous
				if not (projection := record.foreground_projection)
				or not projection.object_identity
				or (record.url, projection.object_identity) == (url, object_identity)
			]
		return bool(previous) and all(any(line in body for _, body in previous) for line in content_lines(text))

	def is_exact_url_covered(self, url: str, text: str) -> bool:
		"""Exact full-URL+fragment coverage check (safe for SPA views sharing one base URL)."""
		lines = content_lines(text)
		if not lines:
			return True
		seen = self._exact_url_lines.get(url)
		return bool(seen) and all(line in seen for line in lines)

	def _observation_saved(self, obs: Observation) -> bool:
		foreground = obs.foreground_state
		return self.is_saved(obs.url, obs.visible_text, object_identity=foreground.object_identity if foreground else None)

	def available(self, obs: Observation) -> bool:
		return (
			urlsplit(obs.url).scheme in {'http', 'https'}
			and bool(content_lines(obs.visible_text))
			and not self._observation_saved(obs)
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
		foreground_projection: ForegroundProjection | None = None,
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
			foreground_projection=foreground_projection,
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
			self._saved_text.setdefault(document_key(record.url), []).append((record, ' '.join(content_lines(record.text))))
		self._exact_url_lines.setdefault(record.url, set()).update(content_lines(record.text))
		return record

	@staticmethod
	def _preview_summary(record: Capture) -> str | None:
		preview = ' '.join(content_lines(record.text))[:200]
		return preview or None

	def research_state(
		self,
		obs: Observation,
		run_id: str | None = None,
		*,
		first_capture: int | None = None,
		collected_objects: list[dict] | None = None,
	) -> dict | None:
		available = self.available(obs)
		scoped = first_capture is not None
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
		if not available and not records and not collected_objects:
			return None
		pages = []
		for r in records:
			if r.scroll_start is not None:
				continue
			item = r.model_dump(include={'id', 'url', 'title', 'summary'})
			item['summary'] = r.display_summary
			if item['summary'] is None:
				preview = self._preview_summary(r)
				if preview:
					item['summary'] = preview
			pages.append(item)
		return {
			**({'collected_objects': collected_objects} if collected_objects else {}),
			'collect_available': available,
			'current_page_saved': self._observation_saved(obs),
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
		first_capture: int = 0,
		omit_objective: bool = False,
		collect_in_prompt: bool = False,
		object_identity: str | None = None,
	) -> str:
		records = self.records[first_capture:]
		last = 'Last subgoal: none.'
		if run and run.handback:
			objective = '' if omit_objective else f' "{run.params.objective}"'
			last = f'Last subgoal: {run.id}{objective} - handed back ({run.handback.reason}) after {len(run.executed_actions)} of {run.max_actions} actions.'
		during = sum(r.run_id == run.id for r in records) if run else 0
		saved = bool(page and self.is_saved(*page, object_identity=object_identity))
		available = bool(page and urlsplit(page[0]).scheme in {'http', 'https'} and content_lines(page[1]) and not saved)
		lines = [
			'<jev_state>',
			f'Mode: {mode}. System1 backend: {backend}.',
			last,
			f'Saved pages: {len(records)} total; {len(records) - during} before the last subgoal, {during} during it. ',
		]
		if page is not None:
			lines.append(f'Current page saved: {"yes" if saved else "no"}. COLLECT available: {"yes" if available else "no"}.')
		if available and not collect_in_prompt:
			lines.append(COLLECT_RULE)
		if not include_records:
			return '\n'.join([*lines, '</jev_state>'])
		for record in records:
			summary_text = record.display_summary
			if summary_text is None:
				preview = self._preview_summary(record)
				summary_text = f'[preview] {preview}' if preview else '(summary unavailable)'
			lines.append(f'- {record.id} | {record.url} | {record.title} | {summary_text}')
			if display_links := _display_capture_links(record):
				lines.append('  links: ' + '; '.join(f'{link["text"]} -> {link["url"]}' for link in display_links))
		return '\n'.join([*lines, '</jev_state>'])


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
		if is_regulatory_host(host):
			continue
		if page_host and (host == page_host or host.endswith('.' + page_host)):
			primary.append(link)
		else:
			secondary.append(link)
	return (primary + secondary)[:limit]
