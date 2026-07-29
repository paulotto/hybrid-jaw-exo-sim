#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Add or check SPDX / copyright license headers across the repository.

Examples:
    python tools/add_license_headers.py --dry-run
    python tools/add_license_headers.py
    python tools/add_license_headers.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ROOTS = ("src", "scripts", "tools", "configs")
SKIP_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".eggs",
}
SKIP_FILE_NAMES = {
    "LICENSE",
    "LICENSE.md",
    "NOTICE",
    "CITATION.cff",
    "INTEGRITY_REPORT.md",
}
BINARY_SUFFIXES = {
    ".obj",
    ".h5",
    ".hdf5",
    ".npz",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".so",
    ".dylib",
    ".a",
    ".whl",
    ".zip",
    ".tar",
    ".gz",
}
TEXT_SUFFIXES = {
    ".py",
    ".yaml",
    ".yml",
    ".xml",
    ".toml",
    ".cfg",
    ".ini",
    ".sh",
    ".md",
    ".txt",
    ".cmake",
    ".json",
}

SPDX_MARKER = "SPDX-License-Identifier:"


def header_lines(author: str, year: int, license_id: str, style: str) -> list[str]:
    if style == "hash":
        return [
            f"# Copyright {year} {author}",
            f"# SPDX-License-Identifier: {license_id}",
            "",
        ]
    if style == "xml":
        return [
            f"<!-- Copyright {year} {author} -->",
            f"<!-- SPDX-License-Identifier: {license_id} -->",
            "",
        ]
    raise ValueError(f"Unknown style: {style}")


def style_for(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in {".py", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".sh", ".txt"}:
        return "hash"
    if suffix == ".md":
        return "hash"
    if suffix in {".xml"}:
        return "xml"
    return None


def should_skip(path: Path) -> bool:
    if path.name in SKIP_FILE_NAMES:
        return True
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return True
    return False


def has_header(text: str) -> bool:
    return SPDX_MARKER in text[:800]


def split_prefix(text: str, style: str) -> tuple[str, str]:
    """Return (prefix_to_keep, remainder) for shebang / encoding / XML decl."""
    lines = text.splitlines(keepends=True)
    idx = 0
    if style == "hash":
        while idx < len(lines):
            stripped = lines[idx].strip()
            if idx == 0 and stripped.startswith("#!"):
                idx += 1
                continue
            if stripped.startswith("#") and (
                "coding" in stripped or "encoding" in stripped
            ):
                idx += 1
                continue
            break
    elif style == "xml":
        if lines and lines[0].lstrip().startswith("<?xml"):
            idx = 1
    return "".join(lines[:idx]), "".join(lines[idx:])


def apply_header(
    path: Path,
    author: str,
    year: int,
    license_id: str,
    *,
    force: bool,
    dry_run: bool,
) -> str:
    """Return status: skipped|ok|updated|would_update."""
    if should_skip(path):
        return "skipped"
    style = style_for(path)
    if style is None:
        return "skipped"

    text = path.read_text(encoding="utf-8")
    if has_header(text) and not force:
        return "ok"

    prefix, rest = split_prefix(text, style)
    # Avoid duplicating blank line if rest already starts with one
    body = rest.lstrip("\n") if rest.startswith("\n") else rest
    new_header = "\n".join(header_lines(author, year, license_id, style))
    if not new_header.endswith("\n"):
        new_header += "\n"
    new_text = prefix + new_header + body
    if new_text == text:
        return "ok"
    if dry_run:
        return "would_update"
    path.write_text(new_text, encoding="utf-8")
    return "updated"


def iter_files(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            files.append(root)
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if any(part in SKIP_DIR_NAMES or part.endswith(".egg-info") for part in path.parts):
                continue
            files.append(path)
    return sorted(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        help="Root directory to process (repeatable). Defaults: src, scripts, tools, configs",
    )
    parser.add_argument("--author", default="Paul-Otto Müller")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument(
        "--license",
        dest="license_id",
        default="Apache-2.0",
        choices=["Apache-2.0", "MIT", "apache-2.0", "mit"],
    )
    parser.add_argument("--check", action="store_true", help="Exit 1 if headers missing")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Rewrite existing headers")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Glob relative to repo root to exclude (repeatable)",
    )
    args = parser.parse_args(argv)

    license_id = {
        "apache-2.0": "Apache-2.0",
        "mit": "MIT",
    }.get(args.license_id.lower(), args.license_id)

    roots = [REPO_ROOT / r for r in (args.roots or list(DEFAULT_ROOTS))]
    files = iter_files(roots)

    if args.exclude:
        import fnmatch

        filtered = []
        for path in files:
            rel = str(path.relative_to(REPO_ROOT))
            if any(fnmatch.fnmatch(rel, pat) for pat in args.exclude):
                continue
            filtered.append(path)
        files = filtered

    counts = {"ok": 0, "updated": 0, "would_update": 0, "skipped": 0, "missing": 0}
    missing: list[Path] = []

    for path in files:
        if args.check:
            if should_skip(path) or style_for(path) is None:
                counts["skipped"] += 1
                continue
            text = path.read_text(encoding="utf-8")
            if has_header(text):
                counts["ok"] += 1
            else:
                counts["missing"] += 1
                missing.append(path)
            continue

        status = apply_header(
            path,
            args.author,
            args.year,
            license_id,
            force=args.force,
            dry_run=args.dry_run,
        )
        counts[status] = counts.get(status, 0) + 1

    mode = "check" if args.check else ("dry-run" if args.dry_run else "apply")
    print(f"[{mode}] files={len(files)} {counts}")
    if missing:
        print("Missing headers:")
        for path in missing[:50]:
            print(f"  {path.relative_to(REPO_ROOT)}")
        if len(missing) > 50:
            print(f"  ... and {len(missing) - 50} more")
        return 1
    if args.check and counts["missing"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
