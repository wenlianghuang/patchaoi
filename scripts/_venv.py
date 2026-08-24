"""Re-exec CLI scripts with the project .venv interpreter.

macOS has `python3` but not `python`. Copy-pasting `python3 scripts/...`
without `source .venv/bin/activate` would otherwise use Homebrew Python,
which has no torch/click.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _venv_python() -> Path:
    if sys.platform == "win32":
        return ROOT / ".venv" / "Scripts" / "python.exe"
    return ROOT / ".venv" / "bin" / "python3"


def ensure_venv() -> None:
    wanted = _venv_python()
    venv_root = ROOT / ".venv"
    if wanted.is_file():
        if Path(sys.prefix).resolve() != venv_root.resolve():
            os.execv(str(wanted), [str(wanted), *sys.argv])
        return

    import importlib.util

    if importlib.util.find_spec("torch") is None:
        sys.stderr.write(
            "Missing project venv at .venv, and this Python has no torch.\n"
            "From the repo root run:\n"
            "  python3 -m venv .venv\n"
            "  .venv/bin/python3 -m pip install -r requirements.txt\n"
        )
        raise SystemExit(1)


ensure_venv()
