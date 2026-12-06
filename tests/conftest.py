"""Shared pytest fixtures for Alexandria tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture()
def tmp_workspace(tmp_path: Path) -> Path:
    (tmp_path / "vault").mkdir()
    (tmp_path / "library").mkdir()
    return tmp_path
