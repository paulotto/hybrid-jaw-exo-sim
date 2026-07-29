# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Run BioRob 2026 record+evaluate experiments from named configs.

Usage::

    python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45
    python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45 --visualize

    from exoforge_evaluation.scripts.biorob_2026 import run
    run.main(["--config", "17_4_MPa_0_46_only_muscle"])
"""

from __future__ import annotations

import argparse
import logging
from typing import Any, Optional, Sequence

from exoforge_evaluation.metrics.kinematic_metrics import SiteFilter
from exoforge_evaluation.scripts import record_and_evaluate as rae
from exoforge_evaluation.scripts.biorob_2026.configs import get_config, list_configs

logger = logging.getLogger(__name__)


def apply_config(name: str, overrides: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Apply a named BioRob config onto ``record_and_evaluate`` module vars.

    Also refreshes SiteFilter / IK-achievable path fields that are derived from
    TRACKING_SITE / REFERENCE_PATH / IK_MODEL_PATH / FK_MODEL_PATH at import time.
    """
    cfg = get_config(name)
    if overrides:
        cfg.update(overrides)

    for key, value in cfg.items():
        setattr(rae, key, value)

    site = rae.TRACKING_SITE
    if site is not None:
        rae.ROM_SITE_FILTER = SiteFilter.from_name(site)
        rae.TRACKING_ERROR_SITE_FILTER = SiteFilter.from_name(site)
        rae.IK_ACHIEVABLE_TRACKING_ERROR_SITE_FILTER = SiteFilter.from_name(site)

    rae.IK_ACHIEVABLE_TRACKING_ERROR_REFERENCE_PATH = rae.REFERENCE_PATH
    rae.IK_ACHIEVABLE_TRACKING_ERROR_IK_MODEL_PATH = rae.IK_MODEL_PATH
    rae.IK_ACHIEVABLE_TRACKING_ERROR_FK_MODEL_PATH = rae.FK_MODEL_PATH

    logger.info("Applied BioRob config %r", name)
    return cfg


def run_config(name: str, overrides: Optional[dict[str, Any]] = None):
    """Apply config and run the full record + evaluate pipeline."""
    apply_config(name, overrides=overrides)
    return rae.run_pipeline()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="BioRob 2026 record-and-evaluate runner",
    )
    parser.add_argument(
        "--config",
        "-c",
        required=True,
        choices=list_configs(),
        help="Named paper configuration to run",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Open the MuJoCo viewer during recording (much slower)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    overrides: dict[str, Any] = {}
    if args.visualize:
        overrides["VISUALIZE"] = True

    try:
        run_config(args.config, overrides=overrides or None)
    except KeyboardInterrupt:
        logger.info("Interrupted by user; exiting")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
