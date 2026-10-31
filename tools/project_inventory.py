#!/usr/bin/env python3
"""Write a complete, lightweight inventory without deserializing large data."""
from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def category(path: Path) -> str:
    rel = path.relative_to(ROOT)
    head = rel.parts[0]
    if head == "data":
        return "raw_data" if len(rel.parts) > 1 and rel.parts[1] == "raw" else "processed_data"
    if head in {"runs", "checkpoints"} or "outputs" in rel.parts:
        return "generated_output"
    if head == "reports":
        return "report"
    if head in {"mobileposer", "mobileposer_research", "experiments", "tools"}:
        return "source_or_historical_code"
    if head in {"configs", "registry", "docs"}:
        return "configuration_or_documentation"
    return "project_asset"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="registry/migration/current_inventory.csv")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    tracked = set(
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    )
    rows = []
    for path in sorted(ROOT.rglob("*")):
        if ".git" in path.relative_to(ROOT).parts or path == output:
            continue
        rel = path.relative_to(ROOT).as_posix()
        kind = "symlink" if path.is_symlink() else "directory" if path.is_dir() else "file"
        size = path.lstat().st_size if not path.is_dir() else 0
        rows.append(
            [rel, kind, size, rel in tracked, category(path), str(path.readlink()) if path.is_symlink() else ""]
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "type", "size_bytes", "git_tracked", "category", "link_target"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} entries to {output}")


if __name__ == "__main__":
    main()
