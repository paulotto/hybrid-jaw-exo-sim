# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""BioRob 2026 paper experiment scripts.

Prefer::

    python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45

Do not import ``run`` from this package ``__init__`` (that triggers a runpy
warning when using ``python -m ...run``).
"""

from exoforge_evaluation.scripts.biorob_2026.configs import (
    CONFIGS,
    get_config,
    get_pipeline_config,
    list_configs,
)

__all__ = [
    "CONFIGS",
    "get_config",
    "get_pipeline_config",
    "list_configs",
]
