"""Prepare/run pocket-only flip augmentation on the existing frozen subject folds."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import yaml

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.phone_augmentation import augmentation_recipe
from mobileposer_research.position.placement import EIGHT_PROTOCOL
from tools.eight_subject_cv import FAMILY_DIR, digest, save_json, run_fold

AUG_DIR = f"{FAMILY_DIR}/yaw_phoneflip4_s42_v1"
CACHE = "data/processed/position/eight_max3m_subject_cv_yaw_phoneflip4_s42_v1"


def prepare():
    root = resolve_path(".")
    out = resolve_path(AUG_DIR)
    if out.exists():
        raise FileExistsError(out)
    old_suite = json.loads(resolve_path(f"{FAMILY_DIR}/suite_manifest.json").read_text())
    folds, source_hashes, seen_clips = [], {}, set()
    for old in old_suite["folds"]:
        baseline = yaml.safe_load(resolve_path(old["config"]).read_text())
        split = json.loads(resolve_path(old["split"]).read_text())
        for rel in split["clip_order"]:
            path = resolve_path(split["source_root"]) / rel
            if path in seen_clips:
                continue
            seen_clips.add(path)
            m = json.loads((path / "meta.json").read_text())
            assert m["coordinate"]["orientation"] == "R_MS=R_MI@R_IS"
            assert m["coordinate"]["acceleration"] == "R_MI@R_IS@user_acc_S; m/s2"
            if m["phone_placement"].endswith("pocket"):
                assert (m["phone_facing"], m["phone_head_direction"]) == ("screen_in", "down")
            # Freeze actual cleaned labels/masks and metadata, not just filenames.
            for name in ("labels.pt", "meta.json", "quality.json"):
                file = path / name
                source_hashes[file.relative_to(root).as_posix()] = digest(file)
        cfg = copy.deepcopy(baseline)
        run = f"{AUG_DIR}/{old['id']}"
        config = f"configs/position/real_uwb_eight_yaw_phoneflip4_{old['id']}_s42_v1.yaml"
        cfg["experiment"]["name"] = f"position-real_uwb-eight-yaw-phoneflip4-{old['id']}-s42-v1"
        cfg["data"].update(out_dir=f"{CACHE}/{old['id']}", phone_orientation_aug="pocket_flip4")
        cfg["train"].update(run_dir=run, ckpt_dir=f"{run}/checkpoints", log_dir=f"{run}/logs")
        cfg["eval"].update(checkpoint=f"{run}/checkpoints/best_joint_acc.pt", log_dir=f"{run}/evaluations/{old['val_subject']}")
        with resolve_path(config).open("x") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        test_split = json.loads(resolve_path(old["test_split"]).read_text())
        folds.append({**old, "config": config, "run_dir": run, "reused_baseline": False,
            "test_root": test_split["source_root"], "data_cache": cfg["data"]["out_dir"],
            "baseline_config": old["config"], "baseline_run_dir": old["run_dir"],
            "baseline_file_sha256": {p.relative_to(resolve_path(old["run_dir"])).as_posix(): digest(p)
                                      for p in resolve_path(old["run_dir"]).rglob("*") if p.is_file()}})
    assert len(seen_clips) == 528
    save_json(out / "suite_manifest.json", {"id": "eight-subject-cv-yaw-phoneflip4-s42-v1", "status": "prepared",
        "folds": folds, "source_file_sha256": source_hashes,
        "augmentation": augmentation_recipe("uniform_yaw", "pocket_flip4"),
        "primary_evaluation": "original validation/test, no random or fixed transforms",
        "secondary_evaluation": "frozen pocket identity/x180/y180/z180 views; no yaw; same windows for both models; test only, never select checkpoint"})
    registry = resolve_path("registry/experiments/position.yaml")
    with registry.open("a") as f:
        f.write("\n" + yaml.safe_dump({"eight_class_phoneflip_cv": {
            "id": "eight-subject-cv-yaw-phoneflip4-s42-v1", "status": "prepared",
            "placement_protocol": EIGHT_PROTOCOL, "run_dir": AUG_DIR,
            "manifest": f"{AUG_DIR}/suite_manifest.json", "seed": 42, "epochs": 60,
            "folds": [{k:v for k,v in r.items() if k != "baseline_file_sha256"} for r in folds],
            "note": "Same original folds and windows; only pocket phone orientation augmented; no changes to hand remount, model, optimizer, raw UWB or labels."}}, sort_keys=False))
    registry = resolve_path("registry/datasets/real_uwb.yaml")
    text = registry.read_text()
    entry = yaml.safe_dump({"eight_max3m_subject_cv_yaw_phoneflip4_s42_v1": {
        "placement_protocol": EIGHT_PROTOCOL, "source_dataset": "real_uwb_controlled_front_v1_eight_max3m_v1",
        "status": "prepared_training_views", "cache": CACHE, "experiment_manifest": f"{AUG_DIR}/suite_manifest.json",
        "heading_aug": "uniform_yaw", "phone_orientation_aug": "pocket_flip4",
        "normalization_source": "Per-fold training windows only; exact yaw and flip moments, equal original-window weighting."}}, sort_keys=False)
    registry.write_text(text.replace("datasets:\n", "datasets:\n" + "".join("  "+line+"\n" for line in entry.splitlines()), 1))
    print(f"Prepared {len(folds)} new runs; verified {len(seen_clips)} source clips; output={out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--finish-evaluation", action="store_true", help="Recover evaluation after a verified complete 60-epoch training")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        run_fold(args.fold, args.device, suite_dir=AUG_DIR, finish_evaluation=args.finish_evaluation)


if __name__ == "__main__":
    main()
