# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Portable repository path helpers.

Paths are resolved relative to the hybrid-jaw-exo-sim repo root. Override with
the environment variable ``HYBRID_JAW_EXO_SIM_ROOT`` when the package is
installed elsewhere or the working tree layout differs.

Typical layout::

    <repo>/
      assets/mjcf/exoskeleton/jaw/...
      assets/meshes/...
      data/jaw/...
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the repository root directory.

    Prefer ``HYBRID_JAW_EXO_SIM_ROOT`` when set; otherwise walk up from this
    file (``src/exoforge_evaluation/scripts/_repo_paths.py`` → parents[3]).
    """
    env = os.environ.get("HYBRID_JAW_EXO_SIM_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[3]


def data_jaw() -> Path:
    """Return ``<repo>/data/jaw``."""
    return repo_root() / "data" / "jaw"


def mjcf_jaw() -> Path:
    """Return ``<repo>/assets/mjcf/exoskeleton/jaw``."""
    return repo_root() / "assets" / "mjcf" / "exoskeleton" / "jaw"


def meshes() -> Path:
    """Return ``<repo>/assets/meshes``."""
    return repo_root() / "assets" / "meshes"


def resolve_path(path: str | Path | None) -> Path | None:
    """Resolve a path: absolute paths are unchanged; relative paths use repo root."""
    if path is None:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    return (repo_root() / p).resolve()
