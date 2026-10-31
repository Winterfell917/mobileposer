#!/usr/bin/env python3
"""Freeze existing position split identities without rebuilding any dataset."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
OLD_DATA = ROOT / "experiments/week3_pos_rsb/pos_cls+uwb/outputs/data"
SPLITS = {
    "p01_g12_train_g3_val": "real_uwb",
    "p01_g23_train_g1_val": "real_uwb_cv_g1",
    "p01_g13_train_g2_val": "real_uwb_cv_g2",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_splits() -> None:
    out = ROOT / "registry/splits"
    out.mkdir(parents=True, exist_ok=True)
    for split_id, cache_name in SPLITS.items():
        index_path = OLD_DATA / cache_name / "real_uwb_index.pt"
        payload = torch.load(index_path, map_location="cpu", weights_only=False)
        clips = list(payload["clip_dirs"])
        record = {
            "schema_version": 1,
            "split_id": split_id,
            "status": "frozen_from_existing_index",
            "subject_id": "p01",
            "source_root": "data/raw/real_uwb/p01",
            "source_index": str(index_path.relative_to(ROOT)),
            "source_index_sha256": sha256(index_path),
            "train_groups": payload["train_groups"],
            "val_groups": payload["val_groups"],
            "clip_order": clips,
            "train_clips": [clips[int(i)] for i in payload["train_clip_ids"]],
            "val_clips": [clips[int(i)] for i in payload["val_clip_ids"]],
            "excluded_clips": [clips[int(i)] for i in payload["excluded_clip_ids"]],
            "train_windows": int(payload["train_index"].shape[0]),
            "val_windows": int(payload["val_index"].shape[0]),
            "window_identity": "<clip_id>:<start_frame>:90",
            "note": "Extracted from the historical cache; no raw data was rescanned.",
        }
        (out / f"{split_id}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def freeze_dataset_hashes() -> None:
    out = ROOT / "registry/datasets/real_uwb_file_manifest.csv"
    roots = {
        "real_uwb_p01_v1": ROOT / "data/raw/real_uwb/p01",
        "real_uwb_p02_eval_v1": ROOT / "data/raw/real_uwb/p02/test_p02",
        "legacy_position_eval_v1": ROOT / "data/raw/real_uwb/legacy_eval",
    }
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dataset_id", "relative_path", "size_bytes", "sha256"])
        for dataset_id, root in roots.items():
            for path in sorted(p for p in root.rglob("*") if p.is_file()):
                writer.writerow(
                    [dataset_id, path.relative_to(ROOT).as_posix(), path.stat().st_size, sha256(path)]
                )


if __name__ == "__main__":
    freeze_splits()
    freeze_dataset_hashes()
