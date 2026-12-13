"""Use the existing same-action subject splits for the Transformer control."""
import argparse
from statistics import mean

import yaml

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.models import PosClassifier
from tools.eight_generalization_cv import SUBJECTS, membership, read, run_job, write_yaml
from tools.eight_subject_cv import digest, save_json

NAME = "position-eight-transformer-s42-20261213-v1"
RUN = f"runs/position/{NAME}"
BASE = "configs/position/eight_p1235_yaw_20261207_v1/same_actions"
MODEL = "configs/position/eight_transformer_s42_v1/model.yaml"


def plan():
    model = yaml.safe_load(resolve_path(MODEL).read_text())["model"]
    configs, jobs = {}, []
    for test in SUBJECTS:
        ident = f"same_actions/test-{test}"
        folder = f"{RUN}/{ident}"
        stages = {}
        for stage, filename in (("selection", "selection.yaml"), ("final", "final_template.yaml")):
            cfg = yaml.safe_load(resolve_path(f"{BASE}/test-{test}/{filename}").read_text())
            previous = cfg["train"]["run_dir"]
            cfg["experiment"]["name"] = f"{NAME}-{test}-{stage}"
            cfg["model"] = model.copy()
            for section in ("train", "eval"):
                for key, value in cfg[section].items():
                    if isinstance(value, str):
                        cfg[section][key] = value.replace(previous, f"{folder}/{stage}")
            if stage == "final":
                cfg["train"]["epoch_selection_source"] = f"{folder}/selection_decision.json"
            cfg["data"]["out_dir"] = f"data/processed/position/{NAME}/{ident}/{stage}"
            stages[stage] = f"{folder}/configs/{filename}"
            configs[stages[stage]] = cfg
        selection = resolve_path(configs[stages["selection"]]["data"]["split_manifest"])
        splits = {k: (selection.parent / f"{k}.json").relative_to(resolve_path(".")).as_posix()
                  for k in ("selection", "final", "test_all", "p04_all")}
        assert configs[stages["final"]]["data"]["split_manifest"] == splits["final"]
        parts = {k: read(resolve_path(v)) for k, v in splits.items()}
        train = set(parts["selection"]["train_clips"])
        val = set(parts["selection"]["val_clips"])
        final = set(parts["final"]["train_clips"])
        assert not train & val and train | val == final and not parts["final"]["val_clips"]
        assert not final & (set(parts["test_all"]["test_clips"]) | set(parts["p04_all"]["test_clips"]))
        val_subject = SUBJECTS[(SUBJECTS.index(test) + 1) % len(SUBJECTS)]
        inner = [p for p in SUBJECTS if p not in (test, val_subject)]
        for clips, people in ((train, inner), (val, [val_subject]),
                              (parts["test_all"]["test_clips"], [test]),
                              (parts["p04_all"]["test_clips"], ["p04"])):
            assert {path.split("/")[2] for path in clips} == set(people)
        jobs.append(dict(id=ident, run_dir=folder, configs=stages, splits=splits,
                         inner_train_subjects=inner, inner_val_subject=val_subject,
                         test_subject=test, held_actions=[]))
    return configs, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dry-run", "prepare", "run"])
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    root = resolve_path(RUN)
    if args.command == "run":
        jobs = read(root / "suite_manifest.json")["jobs"]
        scores = []
        for job in jobs:
            run_job(job["id"], args.device, family_dir=RUN)
            metrics = read(resolve_path(job["run_dir"]) / "verification.json")
            scores.append(metrics["results"]["test_all"]["joint_acc"])
        print("Subject-equal joint accuracy:", mean(scores))
        return
    configs, jobs = plan()
    model = PosClassifier.from_config(configs[jobs[0]["configs"]["selection"]])
    print(len(jobs), "folds,", sum(p.numel() for p in model.parameters()), "parameters")
    if args.command == "dry-run":
        return
    if root.exists():
        raise FileExistsError(root)
    _, inventory, hashes = membership()
    windows = {r["path"]: r["windows"] for r in inventory}
    for job in jobs:
        job["coverage"] = {}
        for tag, name in job["splits"].items():
            hashes[name] = digest(resolve_path(name))
            split = read(resolve_path(name))
            if tag in ("test_all", "p04_all"):
                job["coverage"][tag] = {"windows": sum(windows[p] for p in split["test_clips"])}
    root.mkdir(parents=True)
    for name, cfg in configs.items():
        write_yaml(resolve_path(name), cfg)
        hashes[name] = digest(resolve_path(name))
    save_json(root / "source_inventory.json", inventory)
    save_json(root / "suite_manifest.json", dict(id=NAME, jobs=jobs, source_manifests_sha256=hashes))


if __name__ == "__main__":
    main()
