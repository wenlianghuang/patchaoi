#!/usr/bin/env python3
"""Batch-visualize heatmap + mask on a category test set."""

from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().with_name("vis_mvtec.py")), run_name="__main__")
