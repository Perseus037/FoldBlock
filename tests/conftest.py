# SPDX-License-Identifier: Apache-2.0
"""Ensure repository root is importable when running `pytest` from any directory."""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
