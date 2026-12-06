"""Curator-owned git store for Layer 2 parallel distilled units (`<data_dir>/distilled/<kind>/<id>.md`).

Adapted from Santhosraj/distill (MIT). Uses repo-local git identity and never touches user-owned vaults.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

import yaml

from ..model import KnowledgeUnit

log = logging.getLogger(__name__)
_FM_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?", re.S)

_README = """# Alexandria Distilled Knowledge Store

Maintained by Alexandria's curator. One Markdown file per distilled unit, grouped by kind.
Edit via `alexandria review` / REST / MCP rather than directly by hand, or run `alexandria reindex`.
"""


class GitStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._git = shutil.which("git")
        self._lock = threading.RLock()

    @property
    def versioned(self) -> bool:
        return self._git is not None and (self.root / ".git").exists()

    def init(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        readme = self.root / "README.md"
        if not readme.exists():
            readme.write_text(_README, encoding="utf-8")
        if self._git is None:
            log.warning("git not found on PATH; distilled store will not be versioned")
            return
        if not (self.root / ".git").exists():
            self._run("init", "-q")
            self._run("config", "user.name", "alexandria curator")
            self._run("config", "user.email", "curator@alexandria.local")
            self._run("add", "README.md")
            self._run("commit", "-q", "-m", "Initialize distilled knowledge store")

    def path_for(self, unit: KnowledgeUnit) -> Path:
        return self.root / unit.kind.value / f"{unit.id}.md"

    def write(self, unit: KnowledgeUnit) -> Path:
        path = self.path_for(unit)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = unit.model_dump(mode="json", exclude={"body", "dirty", "dirty_reason"})
        front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=100)
        path.write_text(f"---\n{front}---\n\n{unit.body.strip()}\n", encoding="utf-8")
        return path

    @staticmethod
    def read(path: Path) -> KnowledgeUnit:
        text = path.read_text(encoding="utf-8")
        m = _FM_RE.match(text)
        if not m:
            raise ValueError(f"{path} has no YAML front matter")
        meta = yaml.safe_load(m.group(1)) or {}
        meta["body"] = text[m.end() :].strip()
        return KnowledgeUnit.model_validate(meta)

    def iter_units(self) -> Iterator[KnowledgeUnit]:
        if not self.root.exists():
            return
        for path in sorted(self.root.glob("*/*.md")):
            if path.name == "README.md":
                continue
            yield self.read(path)

    def commit(self, message: str, paths: Sequence[Path] | None = None) -> str | None:
        if not self.versioned:
            return None
        with self._lock:
            if paths:
                self._run("add", "--", *[str(p.relative_to(self.root)) for p in paths])
            else:
                self._run("add", "-A")
            if not self._run("diff", "--cached", "--name-only").strip():
                return None
            self._run("commit", "-q", "-m", message)
            return self._run("rev-parse", "--short", "HEAD").strip()

    def log(self, limit: int = 20) -> list[str]:
        if not self.versioned:
            return []
        out = self._run("log", f"-{limit}", "--pretty=format:%h %ad %s", "--date=short")
        return [line for line in out.splitlines() if line]

    def history(self, unit: KnowledgeUnit, limit: int = 50) -> list[dict[str, str]]:
        if not self.versioned:
            return []
        path = self.path_for(unit)
        if not path.exists():
            return []
        rel = path.relative_to(self.root).as_posix()
        out = self._run("log", f"-{limit}", "--pretty=format:%h%x09%aI%x09%s", "--", rel)
        rows = []
        for line in out.splitlines():
            sha, when, subject = [*line.split("\t", 2), "", ""][:3]
            rows.append({"commit": sha, "date": when[:10], "at": when, "message": subject})
        return rows

    def _run(self, *args: str) -> str:
        if self._git is None:
            raise RuntimeError("git is not available")
        proc = subprocess.run(  # noqa: S603
            [self._git, *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout
