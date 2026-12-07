"""`npm run build` must succeed with zero TypeScript/Vite errors."""
from __future__ import annotations

import shutil
import subprocess

import pytest

from tests.conftest import ROOT

FRONTEND = ROOT / "frontend"


def test_frontend_builds():
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if npm is None:
        pytest.skip("npm not installed")
    if not (FRONTEND / "node_modules").exists():
        pytest.skip("frontend dependencies not installed (run: cd frontend && npm install)")
    proc = subprocess.run([npm, "run", "build"], cwd=FRONTEND, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert (FRONTEND / "dist" / "index.html").exists()
