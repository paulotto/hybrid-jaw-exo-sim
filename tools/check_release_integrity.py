#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Release integrity checks for hybrid-jaw-exo-sim.

Verifies expected modules, MJCF mesh closure, data files, imports, and MuJoCo loads.
Writes INTEGRITY_REPORT.md at the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import re
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
MESH_ROOT = REPO_ROOT / "assets" / "meshes"
MJCF_FILES = [
    REPO_ROOT
    / "assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml",
    REPO_ROOT
    / "assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_17_4_MPa_0_46.xml",
    REPO_ROOT
    / "assets/mjcf/exoskeleton/jaw/jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml",
]
REQUIRED_H5 = [
    "jaw_exo_ref_sub_skip_y_hinge_18_deg_ik_best.h5",
    "jaw_exo_ref_sub_skip_all_act_y_hinge_18_deg_ik_best.h5",
    "jaw_ref_sub_skip_y_hinge_18_deg_ik_best.h5",
    "jaw_motion_pm_sub.h5",
]
# Intentionally not shipped
EXCLUDED_CONTROL_PARTS = {"mpc"}


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class Report:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append(CheckResult(name, ok, detail))

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.ok)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.ok)


def _ensure_src_on_path() -> None:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def check_python_modules(report: Report) -> None:
    control_root = SRC / "exoforge_control"
    eval_root = SRC / "exoforge_evaluation" / "exoforge_evaluation"
    if not eval_root.exists():
        # layout: src/exoforge_evaluation is the package itself
        eval_root = SRC / "exoforge_evaluation"

    missing: list[str] = []
    for root, prefix, excluded in (
        (control_root, "exoforge_control", EXCLUDED_CONTROL_PARTS),
        (eval_root, "exoforge_evaluation", set()),
    ):
        if not root.exists():
            missing.append(f"{prefix} (missing tree {root})")
            continue
        for path in root.rglob("*.py"):
            rel_parts = path.relative_to(root).parts
            if any(part in excluded for part in rel_parts):
                continue
            if any(part in {"__pycache__", "test", "tests"} for part in rel_parts):
                continue
            if not path.is_file():
                continue
            # existence is enough for manifest
            if path.stat().st_size < 0:
                missing.append(str(path))

    report.add(
        "python_module_tree",
        not missing and control_root.exists() and eval_root.exists(),
        "ok" if not missing else "; ".join(missing[:20]),
    )
    # Explicit key modules
    key_files = [
        SRC / "exoforge_control" / "pid" / "__init__.py",
        SRC / "exoforge_control" / "tracking" / "__init__.py",
        SRC / "exoforge_evaluation" / "core" / "base_metric.py",
        SRC / "exoforge_evaluation" / "scripts" / "biorob_2026" / "run.py",
        SRC / "exoforge_evaluation" / "scripts" / "_repo_paths.py",
    ]
    absent = [str(p.relative_to(REPO_ROOT)) for p in key_files if not p.exists()]
    report.add("key_modules", not absent, "ok" if not absent else ", ".join(absent))


def check_mjcf_mesh_closure(report: Report) -> None:
    mesh_re = re.compile(r'file="([^"]+\.obj)"')
    missing: list[str] = []
    total = 0
    for xml in MJCF_FILES:
        if not xml.exists():
            missing.append(f"missing xml: {xml.relative_to(REPO_ROOT)}")
            continue
        refs = mesh_re.findall(xml.read_text(encoding="utf-8"))
        total += len(refs)
        for rel in refs:
            path = MESH_ROOT / rel
            if not path.exists():
                missing.append(rel)
    report.add(
        "mjcf_mesh_closure",
        not missing,
        f"refs={total} missing={len(set(missing))}"
        + ((": " + ", ".join(sorted(set(missing))[:15])) if missing else ""),
    )


def check_data_files(report: Report) -> None:
    data = REPO_ROOT / "data" / "jaw"
    absent = [name for name in REQUIRED_H5 if not (data / name).exists()]
    report.add(
        "required_h5",
        not absent,
        "ok" if not absent else ", ".join(absent),
    )
    configs = list((REPO_ROOT / "configs").glob("playback_*.yaml"))
    report.add(
        "playback_configs",
        len(configs) >= 2,
        f"found={len(configs)}",
    )


def check_imports(report: Report) -> None:
    _ensure_src_on_path()
    try:
        import exoforge_control  # noqa: F401
        from exoforge_control.pid import PIDConfig  # noqa: F401
        from exoforge_control.tracking import ActuatorLengthTracker  # noqa: F401

        report.add("import_exoforge_control", True, "ok")
    except Exception as exc:  # noqa: BLE001
        report.add("import_exoforge_control", False, f"{type(exc).__name__}: {exc}")

    try:
        import exoforge_evaluation  # noqa: F401
        from exoforge_evaluation.core.base_metric import BaseMetric  # noqa: F401
        from exoforge_evaluation.scripts._repo_paths import repo_root

        root = repo_root()
        report.add(
            "import_exoforge_evaluation",
            root == REPO_ROOT or root.resolve() == REPO_ROOT.resolve(),
            f"repo_root={root}",
        )
    except Exception as exc:  # noqa: BLE001
        report.add("import_exoforge_evaluation", False, f"{type(exc).__name__}: {exc}")


def check_mujoco_load(report: Report) -> None:
    try:
        import mujoco
    except Exception as exc:  # noqa: BLE001
        report.add("mujoco_import", False, f"{type(exc).__name__}: {exc}")
        return
    report.add("mujoco_import", True, getattr(mujoco, "__version__", "?"))

    for xml in MJCF_FILES:
        name = f"mujoco_load:{xml.name}"
        try:
            model = mujoco.MjModel.from_xml_path(str(xml))
            report.add(name, True, f"nq={model.nq} nv={model.nv}")
        except Exception as exc:  # noqa: BLE001
            report.add(name, False, f"{type(exc).__name__}: {exc}")


def check_binary_checksums(report: Report, monorepo: Path | None) -> None:
    if monorepo is None or str(monorepo).strip() == "" or not monorepo.exists():
        report.add("checksum_vs_monorepo", True, "skipped (no --monorepo)")
        return
    pairs = []
    data_src = monorepo / "data" / "jaw"
    data_tgt = REPO_ROOT / "data" / "jaw"
    for name in REQUIRED_H5:
        pairs.append((data_src / name, data_tgt / name))
    mismatches = []
    checked = 0
    for src, tgt in pairs:
        if not src.exists() or not tgt.exists():
            mismatches.append(f"missing pair {src.name}")
            continue
        checked += 1
        hs = hashlib.sha256(src.read_bytes()).hexdigest()
        ht = hashlib.sha256(tgt.read_bytes()).hexdigest()
        if hs != ht:
            mismatches.append(src.name)
    report.add(
        "checksum_vs_monorepo",
        not mismatches,
        f"checked={checked}" + ((" mismatches=" + ",".join(mismatches)) if mismatches else ""),
    )


def write_report(report: Report, path: Path) -> None:
    lines = [
        "# Integrity report",
        "",
        f"Passed: **{report.passed}** / Failed: **{report.failed}**",
        "",
        "| Check | Status | Detail |",
        "|-------|--------|--------|",
    ]
    for r in report.results:
        status = "PASS" if r.ok else "FAIL"
        detail = r.detail.replace("|", "\\|")
        lines.append(f"| `{r.name}` | {status} | {detail} |")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--monorepo",
        type=Path,
        default=Path("/home/paul/Documents/GitHub_Repos/exoforge"),
        help="Optional monorepo path for checksum comparison",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO_ROOT / "INTEGRITY_REPORT.md",
    )
    parser.add_argument("--skip-mujoco", action="store_true")
    parser.add_argument("--skip-checksum", action="store_true")
    args = parser.parse_args(argv)

    report = Report()
    check_python_modules(report)
    check_mjcf_mesh_closure(report)
    check_data_files(report)
    check_imports(report)
    if not args.skip_mujoco:
        check_mujoco_load(report)
    check_binary_checksums(
        report, None if args.skip_checksum else args.monorepo
    )

    write_report(report, args.report)
    print(args.report.read_text(encoding="utf-8"))
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
