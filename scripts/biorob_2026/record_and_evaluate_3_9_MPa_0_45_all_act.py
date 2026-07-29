#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""BioRob 2026: 3.9 MPa, ν=0.45 — all actuators (tendons + prefixed muscles)."""

from exoforge_evaluation.scripts.biorob_2026 import run

if __name__ == "__main__":
    raise SystemExit(run.main(["--config", "3_9_MPa_0_45_all_act"]))
