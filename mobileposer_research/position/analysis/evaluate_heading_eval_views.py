"""Evaluate frozen checkpoints on separate, reproducible uniform-yaw held-out views."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.analysis.evaluate_shared_yaw import infer, load_model, paired
from mobileposer_research.position.data import load_config
from mobileposer_research.position.data.heading_eval_views import load_view
from mobileposer_research.position.evaluate import metrics_from_pred, sequence_majority_vote


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score(pred: dict, meta: list[dict]) -> dict:
    result = metrics_from_pred(pred)
    result.update(sequence_majority_vote(meta, pred["yw"], pred["yp"], pred["pw"], pred["pp"], "test"))
    return result


def grouped_rows(dataset: str, view_seed: int, meta: list[dict], old: dict, new: dict) -> list[dict]:
    rows = []
    for key in ("action", "phone_facing", "combo"):
        buckets = defaultdict(list)
        for i, item in enumerate(meta):
            value = (f"{'LW' if item['y_watch'] == 0 else 'RW'}+"
                     f"{'LP' if item['y_phone'] == 0 else 'RP'}") if key == "combo" else str(item[key])
            buckets[value].append(i)
        for name, ids in sorted(buckets.items()):
            idx = np.asarray(ids)
            base_ok = (old["yw"][idx] == old["pw"][idx]) & (old["yp"][idx] == old["pp"][idx])
            yaw_ok = (new["yw"][idx] == new["pw"][idx]) & (new["yp"][idx] == new["pp"][idx])
            rows.append({"dataset": dataset, "view_seed": view_seed, "condition": key, "value": name,
                         "windows": len(idx), "clips": len({meta[i]["seq"] for i in ids}),
                         "baseline_joint_acc": float(base_ok.mean()), "yaw_model_joint_acc": float(yaw_ok.mean()),
                         "delta_pp": float(100 * (yaw_ok.mean() - base_ok.mean()))})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def window_rows(dataset: str, seed: int, clips: list[dict], index: torch.Tensor, angles: torch.Tensor,
                root: Path, old: dict, new: dict) -> list[dict]:
    rows = []
    for i, (seq, start) in enumerate(index.tolist()):
        clip = clips[int(seq)]
        rows.append({"dataset": dataset, "view_seed": seed,
                     "clip_path": Path(clip["path"]).relative_to(root).as_posix(), "start_frame": int(start),
                     "yaw_rad": float(angles[i]), "action": clip["action"],
                     "phone_facing": clip["phone_facing"], "true_watch": int(old["yw"][i]),
                     "true_phone": int(old["yp"][i]), "baseline_watch": int(old["pw"][i]),
                     "baseline_phone": int(old["pp"][i]), "yaw_model_watch": int(new["pw"][i]),
                     "yaw_model_phone": int(new["pp"][i]),
                     "baseline_p_phone_right": float(old["p_phone_right"][i]),
                     "yaw_model_p_phone_right": float(new["p_phone_right"][i])})
    return rows


def make_chart(out: Path, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (key, data) in zip(axes, summary["datasets"].items()):
        seeds = [row["view_seed"] for row in data["views"]]
        for name, label, color in (("baseline", "original UWB model", "#9ca3af"),
                                   ("yaw_model", "yaw-trained UWB model", "#4f63d9")):
            vals = [100 * row["metrics"][name]["joint_acc"] for row in data["views"]]
            ax.plot(seeds, vals, marker="o", label=label, color=color)
            ax.axhline(100 * data["unrotated"][name]["joint_acc"], color=color, alpha=.5,
                       linestyle="--", label=f"{label} · unrotated")
        ax.set_title(f"{key} | {data['n_windows']} windows, {data['n_clips']} clips")
        ax.set_xlabel("Frozen yaw view seed")
        ax.set_xticks(seeds)
        ax.set_ylim((55, 100) if key == "p01_g3" else (35, 60))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Joint window accuracy (%)")
    axes[1].set_ylabel("Joint window accuracy (%)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "joint_accuracy_by_yaw_view.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/position/real_uwb_uniform_yaw_eval_views_v1.yaml")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = load_config(resolve_path(args.config))
    analysis_dir = resolve_path(config["analysis_dir"])
    targets = [analysis_dir] + [resolve_path(s["evaluation_dir"]) for s in config["datasets"].values()]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing evaluation: {existing}")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    models = {"baseline": load_model(config["baseline_model_config"], device),
              "yaw_model": load_model(config["source_model_config"], device)}
    source_cfg = models["yaw_model"][0]
    for name, details in models.items():
        details[3]["sha256"] = sha256(resolve_path(details[3]["path"]))
        details[3]["train_norm_stats"] = str(resolve_path(details[0]["data"]["out_dir"]) / "norm_stats.pt")
    summary = {"protocol_id": config["protocol_id"],
               "interpretation": "frozen-checkpoint mathematical yaw stress test; no retraining or model selection; views are not independent recordings",
               "models": {name: details[3] for name, details in models.items()}, "datasets": {}}
    per_view = []
    grouped = []
    run_outputs = {}
    for key, spec in config["datasets"].items():
        clips, index, angles, manifest = load_view(spec, source_cfg, key)
        meta = [{"seq": int(seq), "start": int(start), "y_watch": clips[int(seq)]["y_watch"],
                 "y_phone": clips[int(seq)]["y_phone"], "action": clips[int(seq)]["action"],
                 "phone_facing": clips[int(seq)]["phone_facing"]} for seq, start in index.tolist()]
        raw = {name: infer(clips, index, *details[:3], device) for name, details in models.items()}
        data = {"dataset_id": spec["dataset_id"], "source_dataset": spec["source_dataset"],
                "cache_dir": spec["cache_dir"], "window_identity_sha256": manifest["window_identity_sha256"],
                "n_windows": len(index), "n_clips": len(clips),
                "unrotated": {name: score(pred, meta) for name, pred in raw.items()}, "views": []}
        designated = None
        for view_i, seed in enumerate(manifest["view_seeds"]):
            preds = {name: infer(clips, index, *details[:3], device, yaw_angles_rad=angles[view_i])
                     for name, details in models.items()}
            for name in models:
                if not np.array_equal(raw[name]["yw"], preds[name]["yw"]) or not np.array_equal(raw[name]["yp"], preds[name]["yp"]):
                    raise RuntimeError("labels changed after mathematical yaw")
            metrics = {name: score(pred, meta) for name, pred in preds.items()}
            row = {"view_seed": seed, "metrics": metrics,
                   "paired_models": paired(preds["baseline"], preds["yaw_model"]),
                   "relative_to_unrotated": {name: {
                       "watch_prediction_flip_rate": float((preds[name]["pw"] != raw[name]["pw"]).mean()),
                       "phone_prediction_flip_rate": float((preds[name]["pp"] != raw[name]["pp"]).mean()),
                       "joint_prediction_flip_rate": float(((preds[name]["pw"] != raw[name]["pw"]) |
                                                            (preds[name]["pp"] != raw[name]["pp"])).mean()),
                       "joint_accuracy_delta_pp": float(100 * (metrics[name]["joint_acc"] - data["unrotated"][name]["joint_acc"]))
                   } for name in models}}
            data["views"].append(row)
            per_view.append({"dataset": key, "view_seed": seed, "windows": len(index), "clips": len(clips),
                             **{f"{name}_{metric}": result[metric] for name, result in metrics.items()
                                for metric in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")}})
            grouped.extend(grouped_rows(key, seed, meta, preds["baseline"], preds["yaw_model"]))
            if view_i == 0:
                designated = {"seed": seed, "metrics": metrics,
                              "windows": window_rows(key, seed, clips, index, angles[view_i],
                                                     resolve_path(spec["raw_root"]), preds["baseline"], preds["yaw_model"])}
            print(f"{key} view {seed}: baseline={metrics['baseline']['joint_acc']:.4f} yaw_model={metrics['yaw_model']['joint_acc']:.4f}", flush=True)
        data["across_views"] = {
            name: {metric: {"mean": float(np.mean(values)), "min": float(np.min(values)),
                            "max": float(np.max(values)), "std_population": float(np.std(values))}
                   for metric in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")
                   for values in [[v["metrics"][name][metric] for v in data["views"]]]}
            for name in models
        }
        summary["datasets"][key] = data
        run_outputs[key] = (spec, data, designated)
    analysis_dir.mkdir(parents=True, exist_ok=False)
    (analysis_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    write_csv(analysis_dir / "per_view.csv", per_view)
    write_csv(analysis_dir / "condition_by_view.csv", grouped)
    make_chart(analysis_dir, summary)
    for key, (spec, data, designated) in run_outputs.items():
        out = resolve_path(spec["evaluation_dir"])
        out.mkdir(parents=True, exist_ok=False)
        payload = {"dataset_id": data["dataset_id"], "cache_dir": spec["cache_dir"],
                   "checkpoint": summary["models"]["yaw_model"], "unrotated_reference": data["unrotated"]["yaw_model"],
                   "views": [{"view_seed": v["view_seed"], "metrics": v["metrics"]["yaw_model"],
                              "relative_to_unrotated": v["relative_to_unrotated"]["yaw_model"]} for v in data["views"]],
                   "across_views": data["across_views"]["yaw_model"], "n_windows": data["n_windows"],
                   "n_clips": data["n_clips"], "analysis": config["analysis_dir"]}
        (out / "metrics_by_view.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        (out / f"metrics_view_s{designated['seed']}.json").write_text(
            json.dumps(designated["metrics"]["yaw_model"], indent=2, ensure_ascii=False) + "\n")
        write_csv(out / f"window_predictions_view_s{designated['seed']}.csv", designated["windows"])


if __name__ == "__main__":
    main()
