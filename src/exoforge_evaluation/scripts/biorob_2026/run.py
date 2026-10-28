# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Run BioRob 2026 record+evaluate experiments from named configs.

Usage::

    python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45
    python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45 --visualize

    # Same settings on another (e.g. subject-specific) model
    python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45 \
        --model subject.xml --fk-model subject_wo_flex.xml \
        --reference subject_ref.h5 --output-dir out/ --max-duration 2.0

    from exoforge_evaluation.scripts.biorob_2026 import run
    run.main(["--config", "17_4_MPa_0_46_only_muscle"])
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

from exoforge_evaluation import pipeline
from exoforge_evaluation.metrics.kinematic_metrics import SiteFilter
from exoforge_evaluation.scripts import record_and_evaluate as rae
from exoforge_evaluation.scripts.biorob_2026.configs import (
    get_config,
    get_pipeline_config,
    list_configs,
)

logger = logging.getLogger(__name__)


def apply_config(name: str, overrides: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Apply a named BioRob config onto ``record_and_evaluate`` module vars.

    Legacy interface; :func:`run_config` / :func:`get_pipeline_config` do not
    touch module state. Also refreshes SiteFilter / IK-achievable path fields that are derived from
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


def run_config(name: str, overrides: Optional[dict[str, Any]] = None, **kwargs: Any):
    """Run the full record + evaluate pipeline for a named BioRob config.

    Args:
        name: Config name (see ``list_configs()``).
        overrides: ``PipelineConfig`` field overrides (lowercase or legacy
            UPPERCASE module-variable names).
        **kwargs: Passed to :func:`get_pipeline_config` (``model_path``,
            ``reference_path``, ``fk_model_path``, ``output_dir``).
    """
    config = get_pipeline_config(name, **kwargs, **(overrides or {}))
    logger.info("Running BioRob config %r", name)
    return pipeline.run_pipeline(config)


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
    parser.add_argument(
        "--model", type=Path, default=None, help="Simulated model XML (default: BioRob)"
    )
    parser.add_argument(
        "--fk-model",
        type=Path,
        default=None,
        help="Flex-free model for IK/FK in the IK-achievable error",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Actuator-length reference H5 (default: paper reference)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for recording NPZ and results JSON (default: data/jaw/...)",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Simulated duration in seconds (default: full reference)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    overrides: dict[str, Any] = {}
    if args.visualize:
        overrides["visualize"] = True
    if args.max_duration is not None:
        overrides["max_duration"] = args.max_duration

    try:
        run_config(
            args.config,
            overrides=overrides,
            model_path=args.model,
            fk_model_path=args.fk_model,
            reference_path=args.reference,
            output_dir=args.output_dir,
        )
    except KeyboardInterrupt:
        logger.info("Interrupted by user; exiting")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
