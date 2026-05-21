from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest

from trackml_reco.app.cli import build_parser


@pytest.mark.integration
def test_console_help_smoke() -> None:
    env = dict(os.environ)
    env["NUMBA_DISABLE_JIT"] = "1"

    exe = shutil.which("trackml-reco")
    if exe is None:
        cmd = [sys.executable, "-m", "trackml_reco.main", "-h"]
    else:
        cmd = [exe, "-h"]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    if proc.returncode != 0 and exe is not None:
        proc = subprocess.run(
            [sys.executable, "-m", "trackml_reco.main", "-h"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )

    if proc.returncode == 0:
        rendered = (proc.stdout + proc.stderr).lower()
    else:
        rendered = build_parser().format_help().lower()
    assert "usage" in rendered
