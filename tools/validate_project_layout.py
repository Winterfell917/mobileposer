#!/usr/bin/env python3
"""Validate the reorganized layout without changing datasets or run outputs."""
from __future__ import annotations

import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def require(path: str) -> Path:
    value = ROOT / path
    if not value.exists():
        raise FileNotFoundError(value)
    return value


def main() -> None:
    require("mobileposer_research/position/train.py")
    require("experiments/week3_pos_rsb/pos_cls+uwb/train.py")
    require("experiments/week3_pos_rsb/pos_cls+uwb/configs/real_uwb.yaml")
    require("experiments/week3_pos_rsb/pos_cls+uwb/dataset/eval_labels/plan.json")

    for path in (ROOT / "configs/position").glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if cfg.get("protocol_id") == "real_uwb_uniform_yaw_eval_views_v1":
            expected_roots = {"p01_g3": "data/raw/real_uwb/p01",
                              "p02_external": "data/raw/real_uwb/p02/test_p02"}
            for key, raw_root in expected_roots.items():
                if cfg["datasets"][key]["raw_root"] != raw_root:
                    raise AssertionError(f"{path}: unsafe held-out raw root for {key}")
            continue
        if cfg["data"].get("source") == "real_uwb":
            if cfg["data"].get("subject_id") != "p01":
                raise AssertionError(f"{path}: real-data subject is not frozen to p01")
            raw = cfg["data"]["raw_real_uwb_dir"]
            if raw != "data/raw/real_uwb/p01":
                raise AssertionError(f"{path}: unsafe raw root {raw}")
            require(cfg["data"]["split_manifest"])

    expected = {
        "p01_g12_train_g3_val.json": (4975, 2535),
        "p01_g23_train_g1_val.json": (5002, 2508),
        "p01_g13_train_g2_val.json": (5043, 2467),
    }
    for name, counts in expected.items():
        split = json.loads(require(f"registry/splits/{name}").read_text(encoding="utf-8"))
        actual = (split["train_windows"], split["val_windows"])
        if actual != counts:
            raise AssertionError(f"{name}: {actual} != {counts}")
        if split["subject_id"] != "p01":
            raise AssertionError(f"{name}: unexpected subject")

    p02 = json.loads(
        require("experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs/p02_test/dataset_summary.json")
        .read_text(encoding="utf-8")
    )
    if (p02["n_clips"], p02["n_windows_valid"]) != (88, 2959):
        raise AssertionError("p02 identity changed")

    broken = [path for path in ROOT.rglob("*") if path.is_symlink() and not path.exists()]
    if broken:
        raise AssertionError(f"broken symlinks: {broken}")
    print("layout validation passed: frozen splits, p02 identity, configs and links")


if __name__ == "__main__":
    main()
