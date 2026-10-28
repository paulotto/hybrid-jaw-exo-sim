#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
BioRob 2026 regression check on truncated runs.

A full paper run simulates 21.4 s of the soft-mask model and takes ~5 h on a
CPU, so the paper JSONs (``data/jaw/evaluation_results``) cannot be re-run in
the test suite. This test instead:

1. runs the paper configurations through the explicit-config API
   (``get_pipeline_config`` + ``pipeline.run_pipeline``) for the first 1000
   simulation steps (30 ms, ~29 recorded frames, ~40 s per config), and
2. compares every aggregated metric with ``data/biorob_truncated_baseline.json``,
   produced by the unmodified origin/main code with the paper's settings (see
   the fixture's ``description``).

That the configurations themselves match the paper JSONs is checked in
``test_pipeline_api.py::TestBioRobConfigs::test_reproduces_paper_configuration``.

Run with ``pytest -m slow -k biorob_regression``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from exoforge_evaluation import pipeline
from exoforge_evaluation.scripts.biorob_2026.configs import get_pipeline_config

_BASELINE = json.loads(
    (Path(__file__).parent / "data" / "biorob_truncated_baseline.json").read_text()
)


def _assert_same(actual, expected, path=""):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for k in expected:
            _assert_same(actual[k], expected[k], f"{path}.{k}")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        # Deterministic single-threaded MuJoCo: identical on the same platform;
        # the tolerance only absorbs float32 round-off across platforms.
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-9, err_msg=path)
    else:
        assert actual == expected, path


@pytest.mark.slow
@pytest.mark.timeout(900)
@pytest.mark.parametrize("name", sorted(_BASELINE["configs"]))
def test_truncated_biorob_run_matches_baseline(name, tmp_path):
    config = get_pipeline_config(
        name,
        output_dir=tmp_path,
        recording_end_frame=_BASELINE["recording_end_frame"],
        skip_recording_if_exists=False,
        verbose=False,
        install_signal_handlers=False,
    )
    recording, _ = pipeline.run_pipeline(config)
    expected = _BASELINE["configs"][name]

    assert recording.num_frames == expected["num_frames"]
    # Read the saved results JSON, as the baseline was built from it
    saved = json.loads(Path(config.evaluation_output_path).read_text())
    actual = {
        metric: series["aggregated"]["values"]
        for metric, series in saved["metrics"].items()
        if series.get("aggregated")
    }
    _assert_same(actual, expected["metrics"])
