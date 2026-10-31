#!/usr/bin/env python3
"""Check local links in the maintained developer-documentation set."""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def maintained_markdown() -> list[Path]:
    files = [ROOT / "README.md", ROOT / "CONTRIBUTING.md"]
    files.extend(sorted((ROOT / "docs").rglob("*.md")))
    files.extend(sorted((ROOT / "configs").rglob("README.md")))
    files.extend(sorted((ROOT / "reports").glob("*/README.md")))
    return [path for path in files if path.exists()]


def main() -> None:
    errors: list[str] = []
    checked = 0
    for document in maintained_markdown():
        text = document.read_text(encoding="utf-8")
        for raw in LINK.findall(text):
            target = raw.strip().strip("<>").split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            checked += 1
            path = Path(unquote(target))
            resolved = path if path.is_absolute() else document.parent / path
            if not resolved.exists():
                errors.append(
                    f"{document.relative_to(ROOT)} -> {raw} (missing {resolved})"
                )
    if errors:
        raise SystemExit("broken documentation links:\n" + "\n".join(errors))
    print(f"documentation validation passed: {len(maintained_markdown())} files, {checked} local links")


if __name__ == "__main__":
    main()
