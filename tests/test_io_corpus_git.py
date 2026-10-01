"""`git_dirty`: el reporte de latencia dice si el árbol tenía cambios."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from lsm.io.corpus import git_dirty


def test_fuera_de_un_repositorio_no_se_sabe(tmp_path: Path) -> None:
    assert git_dirty(tmp_path) is None


def test_distingue_un_arbol_limpio_de_uno_con_cambios(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("sin git")

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True
        )

    git("init", "-q")
    git("config", "user.email", "prueba@example.com")
    git("config", "user.name", "prueba")
    (tmp_path / "a.txt").write_text("uno", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "uno")

    assert git_dirty(tmp_path) is False
    (tmp_path / "a.txt").write_text("dos", encoding="utf-8")
    assert git_dirty(tmp_path) is True
