"""Formal mathematical verification pillars for shipping FUSE engine functions.

External oracle libraries (z3, scipy, mpmath, sympy, networkx) are loaded
dynamically via importlib so static checks run inside engine/.venv without
adding runtime or locked-dev dependencies.
"""

from __future__ import annotations

import importlib
from typing import Any


def load_oracle(module_name: str) -> Any:
    """Dynamically load an ephemeral verification oracle module."""
    return importlib.import_module(module_name)
