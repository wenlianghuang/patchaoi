#!/usr/bin/env python3
"""Evaluate a labeled test set (AUROC / PRO / overkill-underkill)."""

from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().with_name("eval_mvtec.py")), run_name="__main__")
