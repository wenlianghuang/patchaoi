#!/usr/bin/env python3
"""Batch-visualize heatmap + mask on a category test set."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import runpy

runpy.run_path(str(Path(__file__).resolve().with_name("vis_mvtec.py")), run_name="__main__")
