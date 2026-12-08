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

    # Placement contracts are registered in the existing dataset registry.
    # Validating a target contract does not claim the runtime supports it.
    registry = yaml.safe_load(require("registry/datasets/real_uwb.yaml").read_text(encoding="utf-8"))
    protocols = registry["placement_protocols"]
    legacy_id = "watch_wrist_phone_pocket_v1"
    target_id = "watch_wrist_phone_hand_pocket_v2"
    if registry["project_placement_protocol"] != target_id:
        raise AssertionError("project target must be the eight-combination placement contract")
    for protocol_id, phone_names, phone_keys in (
        (legacy_id, ["left_thigh_pocket", "right_thigh_pocket"], ["lp", "rp"]),
        (target_id, ["left_thigh_pocket", "right_thigh_pocket", "left_hand", "right_hand"],
         ["lp", "rp", "lh", "rh"]),
    ):
        protocol = protocols[protocol_id]
        expected_joint = [f"{watch}_{phone}" for watch in ("lw", "rw") for phone in phone_keys]
        if protocol["watch_classes"] != ["left_wrist", "right_wrist"]:
            raise AssertionError(f"{protocol_id}: watch class order changed")
        if protocol["phone_classes"] != phone_names or protocol["joint_classes"] != expected_joint:
            raise AssertionError(f"{protocol_id}: physical placement names or class order changed")
        if (protocol["n_watch_classes"], protocol["n_phone_classes"], protocol["n_joint_classes"]) != (
            2, len(phone_names), len(expected_joint)
        ):
            raise AssertionError(f"{protocol_id}: inconsistent class counts")
        if protocol["joint_encoding"] != f"{len(phone_names)} * y_watch + y_phone":
            raise AssertionError(f"{protocol_id}: inconsistent joint encoding")
    target = protocols[target_id]
    if target["same_side_allowed"] is not True:
        raise AssertionError("same-side watch/phone placements are valid")
    if target["phone_class_side"] != ["left", "right", "left", "right"] or target["phone_class_type"] != [
        "pocket", "pocket", "hand", "hand"
    ]:
        raise AssertionError("phone side/type must match the declared class order")
    require(target["decision"])
    for dataset_id, dataset in registry["datasets"].items():
        if dataset["placement_protocol"] not in protocols:
            raise AssertionError(f"{dataset_id}: unknown placement protocol")
    # Frozen datasets must never be relabelled as eight-class datasets in place.
    for dataset_id in (
        "real_uwb_p01_v1", "real_uwb_p01_g12_g3_uniform_yaw_v1",
        "real_uwb_p01_g3_uniform_yaw_eval_v1", "real_uwb_p02_eval_v1",
        "real_uwb_p02_uniform_yaw_eval_v1", "legacy_position_eval_v1",
    ):
        if registry["datasets"][dataset_id]["placement_protocol"] != legacy_id:
            raise AssertionError(f"{dataset_id}: frozen pocket-only dataset protocol changed")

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
            if cfg["data"].get("placement_protocol") == target_id:
                if cfg["model"].get("n_phone_classes") != 4:
                    raise AssertionError(f"{path}: eight-class config requires a four-class phone head")
                if cfg.get("template_only"):
                    if cfg["data"]["raw_real_uwb_dir"] is not None or cfg["data"]["split_manifest"] is not None:
                        raise AssertionError(f"{path}: template must not pretend to identify a real dataset")
                    continue
                split = json.loads(require(cfg["data"]["split_manifest"]).read_text(encoding="utf-8"))
                if split.get("placement_protocol") != target_id:
                    raise AssertionError(f"{path}: eight-class split protocol mismatch")
                if (ROOT / split["source_root"]).resolve() != (ROOT / cfg["data"]["raw_real_uwb_dir"]).resolve():
                    raise AssertionError(f"{path}: split/data root mismatch")
                continue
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
    print("layout validation passed: placement contracts, frozen splits, p02 identity, configs and links")


if __name__ == "__main__":
    main()
