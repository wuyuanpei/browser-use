"""Identify the source tree serving a benchmark process and its batches."""

import subprocess
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel

from browser_use.utils import get_browser_use_version

_SOURCE_SUFFIXES = {'.md', '.py', '.js'}


class SourceProvenance(BaseModel):
	process_started_at: str
	process_sources_sha256: str
	batch_sources_sha256: str
	sources_match: bool
	git_head: str | None
	git_status: list[str] | None
	git_diff_head_sha256: str | None
	bu_version: str


def source_tree_sha256(root: Path) -> str:
	digest = sha256()
	for path in sorted(root.rglob('*'), key=lambda item: item.relative_to(root).as_posix()):
		if path.suffix in _SOURCE_SUFFIXES and path.is_file():
			digest.update(path.relative_to(root).as_posix().encode('utf-8'))
			digest.update(b'\0')
			digest.update(sha256(path.read_bytes()).digest())
	return digest.hexdigest()


def _git(root: Path, *args: str) -> bytes | None:
	if not (root / '.git').exists():
		return None
	try:
		return subprocess.check_output(['git', *args], cwd=root, stderr=subprocess.DEVNULL, timeout=5)
	except (OSError, subprocess.SubprocessError):
		return None


def batch_source_provenance(root: Path, started_at: str, startup_sha256: str) -> SourceProvenance:
	batch_sha256 = source_tree_sha256(root)
	head = _git(root.parent, 'rev-parse', 'HEAD')
	status = _git(root.parent, 'status', '--porcelain')
	diff = _git(root.parent, 'diff', '--no-ext-diff', '--no-textconv', 'HEAD')
	return SourceProvenance(
		process_started_at=started_at,
		process_sources_sha256=startup_sha256,
		batch_sources_sha256=batch_sha256,
		sources_match=batch_sha256 == startup_sha256,
		git_head=head.decode('ascii', errors='replace').strip() if head is not None else None,
		git_status=status.decode('utf-8', errors='replace').splitlines() if status is not None else None,
		git_diff_head_sha256=sha256(diff).hexdigest() if diff is not None else None,
		bu_version=get_browser_use_version(),
	)
