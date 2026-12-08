"""Prepare and execute frozen five-fold, three/train-one/val-one/test subject CV."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import yaml

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.placement import EIGHT_PROTOCOL, placement_metadata


FAMILY = "position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1"
FAMILY_DIR = f"runs/position/{FAMILY}"
DATA = "real_uwb_controlled_front_v1_eight_max3m_v1"
BASE_CONFIG = "configs/position/real_uwb_eight_p01p03_train_p04_val_yaw_max3m_s42_v1.yaml"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def prepare():
    """Freeze source membership before training, using only existing manifests."""
    root = resolve_path(".")
    family = resolve_path(FAMILY_DIR)
    if family.exists():
        raise FileExistsError(family)
    base = yaml.safe_load(resolve_path(BASE_CONFIG).read_text())
    clean = resolve_path(f"data/processed/position/{DATA}")
    subjects = [f"p{i:02d}" for i in range(1, 6)]
    members = {s: [] for s in subjects}
    source_hashes = {}
    for part in ("development", "external_test"):
        path = resolve_path(f"registry/splits/{DATA}_{part}.json")
        source_hashes[str(path.relative_to(root))] = digest(path)
        source = json.loads(path.read_text())
        for rel in source["clip_order"]:
            clip = resolve_path(source["source_root"]) / rel
            meta = json.loads((clip / "meta.json").read_text())
            subject = meta["subject_id"]
            assert subject in members
            members[subject].append(clip.relative_to(clean).as_posix())
    all_clips = [p for values in members.values() for p in values]
    assert len(all_clips) == len(set(all_clips)) == 528
    family.mkdir(parents=True)
    baseline = resolve_path(base["train"]["run_dir"])
    baseline_hashes = {p.relative_to(baseline).as_posix(): digest(p)
                       for p in baseline.rglob("*") if p.is_file()}
    folds = []
    for number, (val, test) in enumerate((("p04", "p05"), ("p05", "p01"),
                                         ("p01", "p02"), ("p02", "p03"), ("p03", "p04")), 1):
        train = [s for s in subjects if s not in (val, test)]
        fold_id = f"fold{number:02d}_val-{val}_test-{test}"
        run_rel = f"{FAMILY_DIR}/{fold_id}"
        fold = {"fold": number, "id": fold_id, "train_subjects": train,
                "val_subject": val, "test_subject": test, "run_dir": run_rel,
                "reused_baseline": number == 1, "seed": 42}
        if number == 1:
            (family / fold_id).symlink_to(os.path.relpath(baseline, family), target_is_directory=True)
            fold.update(config=BASE_CONFIG, split=base["data"]["split_manifest"],
                        test_split=f"registry/splits/{DATA}_external_test.json")
        else:
            train_clips = [p for s in train for p in members[s]]
            val_clips = members[val]
            test_clips = members[test]
            assert not (set(train_clips) & set(val_clips) or set(train_clips) & set(test_clips)
                        or set(val_clips) & set(test_clips))
            split_rel = f"registry/splits/eight_max3m_subject_cv_s42_v1_{fold_id}.json"
            common = {**placement_metadata(EIGHT_PROTOCOL), "dataset_id": DATA,
                      "source_manifests_sha256": source_hashes, "fold": number,
                      "train_subjects": train, "val_subject": val, "test_subject": test}
            save_json(resolve_path(split_rel), {**common, "source_root": clean.relative_to(root).as_posix(),
                "clip_order": train_clips + val_clips, "train_clips": train_clips,
                "val_clips": val_clips, "test_clips": []})
            test_root = clean / ("external_test" if test == "p05" else "development") / "clips" / test
            test_rel = f"registry/splits/eight_max3m_subject_cv_s42_v1_{fold_id}_test.json"
            test_paths = [(clean / p).relative_to(test_root).as_posix() for p in test_clips]
            save_json(resolve_path(test_rel), {**common, "source_root": test_root.relative_to(root).as_posix(),
                "clip_order": test_paths, "train_clips": [], "val_clips": [], "test_clips": test_paths})
            cfg = copy.deepcopy(base)
            cfg["experiment"]["name"] = f"{FAMILY}-{fold_id}"
            cfg["data"].update(subject_id="_".join(train + [val]),
                raw_real_uwb_dir=clean.relative_to(root).as_posix(), split_manifest=split_rel,
                out_dir=f"data/processed/position/eight_max3m_subject_cv_yaw_s42_v1/{fold_id}")
            cfg["train"].update(run_dir=run_rel, ckpt_dir=f"{run_rel}/checkpoints", log_dir=f"{run_rel}/logs")
            cfg["eval"].update(checkpoint=f"{run_rel}/checkpoints/best_joint_acc.pt", log_dir=f"{run_rel}/evaluations/{val}")
            config_rel = f"configs/position/real_uwb_eight_subject_cv_{fold_id}_s42_v1.yaml"
            with resolve_path(config_rel).open("x") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            fold.update(config=config_rel, split=split_rel, test_split=test_rel,
                        test_root=test_root.relative_to(root).as_posix(), data_cache=cfg["data"]["out_dir"])
        folds.append(fold)
    manifest = {"id": FAMILY, "protocol": "five fixed subject folds; 3 train / 1 validation / 1 test",
                "status": "prepared", "folds": folds, "source_manifests_sha256": source_hashes,
                "baseline_original_run": base["train"]["run_dir"], "baseline_file_sha256": baseline_hashes,
                "note": "Each subject is test once and validation once; not exhaustive nested CV. No random window split. Former p05 test may train other folds; the original test result remains unchanged."}
    save_json(family / "suite_manifest.json", manifest)
    registry = resolve_path("registry/experiments/position.yaml")
    entry = {"eight_class_subject_cv": {"id": FAMILY, "status": "prepared",
             "placement_protocol": EIGHT_PROTOCOL, "source_dataset": DATA, "run_dir": FAMILY_DIR,
             "manifest": f"{FAMILY_DIR}/suite_manifest.json", "seed": 42, "epochs": 60,
             "folds": folds, "note": manifest["note"]}}
    with registry.open("a") as f:
        f.write("\n" + yaml.safe_dump(entry, sort_keys=False))
    registry = resolve_path("registry/datasets/real_uwb.yaml")
    content = registry.read_text()
    entry = yaml.safe_dump({"eight_max3m_subject_cv_yaw_s42_v1": {
        "placement_protocol": EIGHT_PROTOCOL, "status": "prepared_cross_validation_views",
        "source_dataset": DATA, "cache": "data/processed/position/eight_max3m_subject_cv_yaw_s42_v1",
        "experiment_manifest": f"{FAMILY_DIR}/suite_manifest.json",
        "normalization_source": "Each fold's training subjects only; freshly recomputed uniform yaw moments."}}, sort_keys=False)
    content = content.replace("datasets:\n", "datasets:\n" + "".join("  " + line + "\n" for line in entry.splitlines()), 1)
    registry.write_text(content)
    print(json.dumps(folds, indent=2))


def run_fold(number, device, suite_dir=FAMILY_DIR, finish_evaluation=False):
    """Build train-only normalization, train once, audit/evaluate and verify a fold."""
    root = resolve_path(".")
    suite = json.loads(resolve_path(f"{suite_dir}/suite_manifest.json").read_text())
    fold = next(f for f in suite["folds"] if f["fold"] == number)
    if fold["reused_baseline"]:
        raise ValueError("Fold 1 is frozen; do not retrain or overwrite it")
    run = resolve_path(fold["run_dir"])
    if not finish_evaluation:
        run.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    commands = []

    def call(module, args, log):
        cmd = [sys.executable, "-u", "-m", module, *args]
        commands.append(cmd)
        print(f"{fold['id']}: {module}", flush=True)
        with (run / log).open("x") as f:
            subprocess.run(cmd, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)

    sources = list((root / "mobileposer_research/position").rglob("*.py"))
    sources += list((root / "mobileposer_research/common").rglob("*.py"))
    sources += [resolve_path(fold[k]) for k in ("config", "split", "test_split")]
    hashes = {p.relative_to(root).as_posix(): digest(p) for p in sources}
    if finish_evaluation:
        import torch
        provenance = json.loads((run / "execution_provenance.json").read_text())
        assert hashes == provenance["files_sha256"]
        last = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
        assert last["epoch"] == 60, "Only resume evaluation after all 60 epochs completed"
        save_json(run / "evaluation_recovery.json", {"reason": "Runner exited 143 after training finished; preserve all 60 epochs and checkpoints", "device": device})
    else:
        with tarfile.open(run / "source_snapshot.tar.gz", "x:gz") as tar:
            for p in sources:
                tar.add(p, arcname=p.relative_to(root))
        save_json(run / "execution_provenance.json", {"device": device, "files_sha256": hashes,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "source_snapshot": "source_snapshot.tar.gz", "omp_threads": 1, "mkl_threads": 1})
        call("mobileposer_research.position.data.build_real_uwb", ["--config", fold["config"]], "build.log")
    if fold.get("baseline_config"):
        import torch
        new_cfg = yaml.safe_load(resolve_path(fold["config"]).read_text())
        old_cfg = yaml.safe_load(resolve_path(fold["baseline_config"]).read_text())
        new_index = torch.load(resolve_path(new_cfg["data"]["out_dir"]) / "real_uwb_index.pt", map_location="cpu")
        old_index = torch.load(resolve_path(old_cfg["data"]["out_dir"]) / "real_uwb_index.pt", map_location="cpu")
        assert new_index["clip_dirs"] == old_index["clip_dirs"]
        for key in ("train_index", "val_index"):
            assert torch.equal(new_index[key], old_index[key])
    if not finish_evaluation:
        call("mobileposer_research.position.train", ["--config", fold["config"], "--device", device], "console.log")
    call("mobileposer_research.position.evaluate_real", ["--config", fold["config"], "--split", "val", "--device", device], "evaluate_val.log")
    call("mobileposer_research.position.evaluate_real", ["--config", fold["config"], "--split", "live",
         "--live-dir", fold["test_root"], "--output-dir", f"{fold['run_dir']}/evaluations/{fold['test_subject']}",
         "--device", device], "evaluate_test.log")
    call("tools.summarize_eight_position_run", ["--run", fold["run_dir"], "--val-subject", fold["val_subject"],
         "--test-subject", fold["test_subject"]], "summarize.log")
    import torch
    import csv
    cfg = yaml.safe_load(resolve_path(fold["config"]).read_text())
    cache = resolve_path(fold["data_cache"])
    index = torch.load(cache / "real_uwb_index.pt", map_location="cpu", weights_only=False)
    best = torch.load(run / "checkpoints/best_joint_acc.pt", map_location="cpu", weights_only=False)
    rows = list(csv.DictReader((run / "logs/train_log.csv").open()))
    assert [int(r["epoch"]) for r in rows] == list(range(1, 61))
    assert best["epoch"] == int(max(rows, key=lambda r: float(r["joint_acc"]))["epoch"])
    for name, ids in (("train", index["train_clip_ids"]), ("val", index["val_clip_ids"])):
        actual = {json.loads((resolve_path(cfg["data"]["raw_real_uwb_dir"]) / index["clip_dirs"][i] / "meta.json").read_text())["subject_id"] for i in ids}
        assert actual == (set(fold["train_subjects"]) if name == "train" else {fold["val_subject"]})
    val = json.loads((run / f"evaluations/{fold['val_subject']}/metrics_real_val.json").read_text())
    test = json.loads((run / f"evaluations/{fold['test_subject']}/metrics_real_live.json").read_text())
    assert val["n"] == len(index["val_index"])
    assert abs(val["joint_acc"] - best["metrics"]["joint_acc"]) < 1e-10
    split = json.loads(resolve_path(fold["test_split"]).read_text())
    expected = {str(resolve_path(split["source_root"]) / p) for p in split["test_clips"]}
    assert expected == {c["path"] for c in test["coverage"]["clips"]}
    assert set(test["by_clip"]) <= expected
    for subject, tag in ((fold["val_subject"], "val"), (fold["test_subject"], "live")):
        audit = json.loads((run / f"evaluations/{subject}/protocol_audit_real_{tag}.json").read_text())
        assert audit["n_errors"] == 0
    assert all(digest(resolve_path(p)) == sha for p, sha in hashes.items())
    save_json(run / "verification.json", {"status": "passed", "best_epoch": best["epoch"],
        "train_windows": len(index["train_index"]), "val_windows": val["n"], "test_windows": test["n"],
        "subjects_disjoint": True, "test_matches_frozen_manifest": True,
        "source_config_split_hashes_unchanged": True, "commands": commands,
        "cache_sha256": {p.name: digest(p) for p in (cache / "norm_stats.pt", cache / "real_uwb_index.pt")},
        "checkpoint_sha256": digest(run / "checkpoints/best_joint_acc.pt")})
    print(f"{fold['id']} complete: val={val['joint_acc']:.4f}, test={test['joint_acc']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        run_fold(args.fold, args.device)


if __name__ == "__main__":
    main()
