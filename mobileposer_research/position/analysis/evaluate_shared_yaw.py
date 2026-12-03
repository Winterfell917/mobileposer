"""Paired evaluation of a p01 shared-yaw run against the frozen seed-42 UWB model.

The ordinary p01 group-3 and p02 tests are unchanged. A separate mathematical
heading intervention rotates both model-frame IMUs on the *same* windows, and
the existing 24-clip controlled retest probes real repeated recordings.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.analysis.orientation_retest import validate_and_load
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.live import (
    build_live_index,
    live_window_features,
    load_live_clips,
    load_real_uwb_pack,
)
from mobileposer_research.position.evaluate import metrics_from_pred
from mobileposer_research.position.models import PosClassifier


STATES = ("correct", "phone_only", "watch_only", "both_wrong")
YAWS = (0, 90, 180, 270)


def load_model(config_path: str, device: torch.device) -> tuple[dict, dict, torch.nn.Module, dict]:
    """Load one frozen run, keeping its own train-derived normalization."""
    cfg = load_config(resolve_path(config_path))
    stats = load_norm_stats(resolve_path(cfg["data"]["out_dir"]) / "norm_stats.pt")
    path = resolve_path(cfg["eval"]["checkpoint"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = PosClassifier(
        n_input=int(cfg["data"]["input_dim"]),
        n_hidden=int(cfg["model"]["n_hidden"]),
        n_lstm_layers=int(cfg["model"]["n_lstm_layers"]),
        bidirectional=bool(cfg["model"]["bidirectional"]),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return cfg, stats, model, {"path": str(path), "epoch": int(checkpoint["epoch"])}


@torch.inference_mode()
def infer(clips: list[dict], index: torch.Tensor, cfg: dict, stats: dict,
          model: torch.nn.Module, device: torch.device, yaw_deg: int = 0,
          yaw_angles_rad: torch.Tensor | None = None) -> dict[str, np.ndarray]:
    """Infer on fixed windows; yaw rotates both IMUs, never UWB or labels."""
    if yaw_angles_rad is not None and (yaw_deg != 0 or len(yaw_angles_rad) != len(index)):
        raise ValueError("per-window angles require yaw_deg=0 and one angle per window")
    yaw_rad = None if yaw_deg == 0 else math.radians(yaw_deg)
    batch_size = int(cfg["eval"]["batch_size"])
    rows: dict[str, list[np.ndarray]] = {k: [] for k in ("yw", "yp", "pw", "pp", "p_phone_right")}
    mean, std = stats["mean"], stats["std"]
    for offset in range(0, len(index), batch_size):
        block = index[offset:offset + batch_size].tolist()
        x = torch.stack([
            (live_window_features(
                clips[int(seq)], int(start), int(cfg["data"]["window_len"]),
                float(cfg["data"]["acc_scale"]), use_uwb=True,
                yaw_rad=float(yaw_angles_rad[offset + j]) if yaw_angles_rad is not None else yaw_rad,
            ) - mean) / std
            for j, (seq, start) in enumerate(block)
        ]).to(device)
        watch, phone = model(x)
        rows["yw"].append(np.asarray([clips[int(seq)]["y_watch"] for seq, _ in block], dtype=np.int64))
        rows["yp"].append(np.asarray([clips[int(seq)]["y_phone"] for seq, _ in block], dtype=np.int64))
        rows["pw"].append(watch.argmax(dim=-1).cpu().numpy())
        rows["pp"].append(phone.argmax(dim=-1).cpu().numpy())
        rows["p_phone_right"].append(phone.softmax(dim=-1)[:, 1].cpu().numpy())
    return {key: np.concatenate(parts) for key, parts in rows.items()}


def state(pred: dict[str, np.ndarray]) -> np.ndarray:
    """0 correct, 1 phone-only, 2 watch-only, 3 both wrong."""
    return 2 * (pred["yw"] != pred["pw"]).astype(np.int8) + (pred["yp"] != pred["pp"]).astype(np.int8)


def paired(old: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> dict:
    if not np.array_equal(old["yw"], new["yw"]) or not np.array_equal(old["yp"], new["yp"]):
        raise RuntimeError("paired comparison has different window labels/order")
    old_state, new_state = state(old), state(new)
    matrix = np.bincount(4 * old_state + new_state, minlength=16).reshape(4, 4)
    return {
        "states": STATES,
        "matrix": matrix.tolist(),
        "fixed_joint_errors": int(matrix[1:, 0].sum()),
        "new_joint_errors": int(matrix[0, 1:].sum()),
        "net_joint_errors_removed": int(matrix[1:, 0].sum() - matrix[0, 1:].sum()),
    }


def group_rows(dataset: str, meta: list[dict], old: dict, new: dict) -> list[dict]:
    out: list[dict] = []
    for key in ("action", "phone_facing", "combo"):
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, item in enumerate(meta):
            name = (f"{'LW' if item['y_watch'] == 0 else 'RW'}+"
                    f"{'LP' if item['y_phone'] == 0 else 'RP'}") if key == "combo" else str(item[key])
            buckets[name].append(i)
        for name, ids in sorted(buckets.items()):
            idx = np.asarray(ids)
            a = ((old["yw"][idx] == old["pw"][idx]) & (old["yp"][idx] == old["pp"][idx]))
            b = ((new["yw"][idx] == new["pw"][idx]) & (new["yp"][idx] == new["pp"][idx]))
            out.append({"dataset": dataset, "condition": key, "value": name,
                        "windows": len(ids), "clips": len({meta[i]["seq"] for i in ids}),
                        "baseline_joint": float(a.mean()), "yaw_joint": float(b.mean()),
                        "delta_pp": float(100 * (b.mean() - a.mean())),
                        "fixed_windows": int((~a & b).sum()), "regressed_windows": int((a & ~b).sum())})
    return out


def detailed_rows(dataset: str, clips: list[dict], meta: list[dict], old: dict, new: dict,
                  root: Path) -> tuple[list[dict], list[dict], dict]:
    """Keep paired window identities and summarize independent recording clips."""
    old_state, new_state = state(old), state(new)
    windows: list[dict] = []
    clip_buckets: dict[int, list[int]] = defaultdict(list)
    for i, item in enumerate(meta):
        seq = int(item["seq"])
        clip_buckets[seq].append(i)
        windows.append({
            "dataset": dataset, "clip_path": str(Path(clips[seq]["path"]).relative_to(root)),
            "start_frame": int(item["start"]), "action": item["action"],
            "combo": f"{'LW' if item['y_watch'] == 0 else 'RW'}+{'LP' if item['y_phone'] == 0 else 'RP'}",
            "phone_facing": item["phone_facing"], "true_watch": int(old["yw"][i]),
            "true_phone": int(old["yp"][i]), "baseline_watch": int(old["pw"][i]),
            "baseline_phone": int(old["pp"][i]), "yaw_watch": int(new["pw"][i]),
            "yaw_phone": int(new["pp"][i]), "baseline_state": int(old_state[i]),
            "yaw_state": int(new_state[i]),
            "baseline_p_phone_right": float(old["p_phone_right"][i]),
            "yaw_p_phone_right": float(new["p_phone_right"][i]),
        })
    clip_rows: list[dict] = []
    counts = []
    rng = np.random.default_rng(42)
    for seq, ids in clip_buckets.items():
        idx = np.asarray(ids)
        fixed = int(((old_state[idx] != 0) & (new_state[idx] == 0)).sum())
        regressed = int(((old_state[idx] == 0) & (new_state[idx] != 0)).sum())
        n = len(ids)
        head = windows[ids[0]]
        clip_rows.append({"dataset": dataset, "clip_path": head["clip_path"],
                          "action": head["action"], "combo": head["combo"],
                          "phone_facing": head["phone_facing"], "windows": n,
                          "baseline_joint": float((old_state[idx] == 0).mean()),
                          "yaw_joint": float((new_state[idx] == 0).mean()),
                          "fixed_windows": fixed, "regressed_windows": regressed,
                          "net_windows": fixed - regressed,
                          "delta_pp": 100 * (fixed - regressed) / n})
        counts.append((n, fixed - regressed))
    counts_array = np.asarray(counts, dtype=np.float64)
    samples = rng.integers(0, len(counts), size=(10000, len(counts)))
    draws = counts_array[samples]
    deltas = draws[:, :, 1].sum(axis=1) / draws[:, :, 0].sum(axis=1)
    bootstrap = {
        "unit": "recording_clip_within_one_subject; overlapping_windows_not_independent",
        "n_clips": len(counts), "delta_pp": float(100 * counts_array[:, 1].sum() / counts_array[:, 0].sum()),
        "percentile_95_pp": [float(100 * x) for x in np.quantile(deltas, [0.025, 0.975])],
        "positive_clips": sum(r["net_windows"] > 0 for r in clip_rows),
        "negative_clips": sum(r["net_windows"] < 0 for r in clip_rows),
        "unchanged_clips": sum(r["net_windows"] == 0 for r in clip_rows),
    }
    return windows, clip_rows, bootstrap


def fixed_yaw_robustness(clips: list[dict], index: torch.Tensor, cfg: dict,
                         stats: dict, model: torch.nn.Module, device: torch.device,
                         raw: dict[str, np.ndarray]) -> list[dict]:
    rows: list[dict] = []
    for yaw in YAWS[1:]:
        pred = infer(clips, index, cfg, stats, model, device, yaw)
        rows.append({"yaw_deg": yaw, "n_windows": len(index),
                     "watch_flip_rate": float((pred["pw"] != raw["pw"]).mean()),
                     "phone_flip_rate": float((pred["pp"] != raw["pp"]).mean()),
                     "joint_flip_rate": float(((pred["pw"] != raw["pw"]) | (pred["pp"] != raw["pp"])).mean()),
                     "joint_acc": metrics_from_pred(pred)["joint_acc"],
                     "mean_abs_phone_probability_change": float(np.abs(pred["p_phone_right"] - raw["p_phone_right"]).mean())})
    return rows


def controlled_rows(meta: list[dict], clips: list[dict], predictions: dict[str, dict]) -> list[dict]:
    rows: list[dict] = []
    for subject in ("p01", "p02"):
        for action in ("Boxing", "Waving", "Walking"):
            for yaw in YAWS:
                ids = np.asarray([i for i, item in enumerate(meta)
                                  if clips[item["seq"]]["subject"] == subject
                                  and item["action"] == action
                                  and clips[item["seq"]]["room_yaw_deg"] == yaw])
                if len(ids) != 34:
                    raise RuntimeError(f"controlled retest coverage changed: {subject}/{action}/{yaw}={len(ids)}")
                row = {"subject": subject, "action": action, "room_yaw_deg": yaw, "windows": len(ids)}
                for name, pred in predictions.items():
                    row[f"{name}_phone_acc"] = float((pred["pp"][ids] == 0).mean())
                    row[f"{name}_joint_acc"] = float(((pred["pw"][ids] == 0) & (pred["pp"][ids] == 0)).mean())
                    row[f"{name}_p_phone_right"] = float(pred["p_phone_right"][ids].mean())
                rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(out: Path, summary: dict, grouped: list[dict]) -> None:
    """Compact action and heading figures for reviewing gains and failures."""
    rows = sorted(
        [r for r in grouped if r["dataset"] == "p02_external" and r["condition"] == "action"],
        key=lambda r: r["delta_pp"],
    )
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(y - .18, [100 * r["baseline_joint"] for r in rows], height=.35,
            label="Baseline UWB seed 42", color="#9ca3af")
    ax.barh(y + .18, [100 * r["yaw_joint"] for r in rows], height=.35,
            label="Shared-yaw UWB seed 42", color="#4f63d9")
    ax.set_yticks(y, [f"{r['value']} (n={r['windows']})" for r in rows])
    ax.set_xlim(0, 105)
    ax.set_xlabel("p02 joint accuracy (%)")
    ax.grid(axis="x", alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "01_p02_joint_by_action.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, dataset in zip(axes, ("p01_g3", "p02_external")):
        for name, color in (("baseline", "#9ca3af"), ("yaw_aug", "#4f63d9")):
            rows = summary["datasets"][dataset]["fixed_yaw"][name]
            ax.plot([r["yaw_deg"] for r in rows], [100 * r["phone_flip_rate"] for r in rows],
                    marker="o", color=color, label=name)
        ax.set_title(dataset)
        ax.set_xticks((90, 180, 270))
        ax.set_xlabel("Applied common yaw (degrees)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Phone prediction flip rate vs 0° (%)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "02_common_yaw_phone_flip.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-config", default="configs/position/real_uwb.yaml")
    parser.add_argument("--yaw-config", default="configs/position/real_uwb_p01_g12_g3_yaw_s42_v1.yaml")
    parser.add_argument("--p02-root", default="data/raw/real_uwb/p02/test_p02")
    parser.add_argument("--controlled-root", default="data/raw/real_uwb/orientation_retest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = resolve_path(args.output_dir)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing analysis: {out}")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    models = {
        "baseline": load_model(args.baseline_config, device),
        "yaw_aug": load_model(args.yaw_config, device),
    }
    base_pack = load_real_uwb_pack(models["baseline"][0])
    yaw_pack = load_real_uwb_pack(models["yaw_aug"][0])
    if (base_pack["metadata"]["clip_dirs"] != yaw_pack["metadata"]["clip_dirs"]
            or not torch.equal(base_pack["val_index"], yaw_pack["val_index"])
            or not torch.equal(base_pack["train_index"], yaw_pack["train_index"])):
        raise RuntimeError("baseline and yaw run do not share frozen p01 windows")
    val_index, val_meta, _ = build_live_index(
        yaw_pack["clips"], 90, 15, clip_ids=yaw_pack["metadata"]["val_clip_ids"]
    )
    if not torch.equal(val_index, yaw_pack["val_index"]):
        raise RuntimeError("group-3 validation window identities changed")
    p02_clips = load_live_clips(resolve_path(args.p02_root))
    p02_index, p02_meta, _ = build_live_index(p02_clips, 90, 15)
    if (len(val_index), len(p02_index)) != (2535, 2959):
        raise RuntimeError("expected 2535 validation and 2959 p02 complete windows")
    summary: dict = {"models": {name: details[3] for name, details in models.items()}, "datasets": {}}
    grouped: list[dict] = []
    all_windows: list[dict] = []
    all_clips: list[dict] = []
    for dataset, clips, index, meta in (
        ("p01_g3", yaw_pack["clips"], val_index, val_meta),
        ("p02_external", p02_clips, p02_index, p02_meta),
    ):
        preds = {name: infer(clips, index, *details[:3], device) for name, details in models.items()}
        raw_root = (resolve_path(models["yaw_aug"][0]["data"]["raw_real_uwb_dir"])
                    if dataset == "p01_g3" else resolve_path(args.p02_root))
        window_rows, clip_rows, clip_bootstrap = detailed_rows(
            dataset, clips, meta, preds["baseline"], preds["yaw_aug"], raw_root
        )
        all_windows.extend(window_rows)
        all_clips.extend(clip_rows)
        result = {"n_windows": len(index), "n_clips": len({m["seq"] for m in meta}),
                  "metrics": {name: metrics_from_pred(pred) for name, pred in preds.items()},
                  "paired": paired(preds["baseline"], preds["yaw_aug"]),
                  "clip_bootstrap": clip_bootstrap, "fixed_yaw": {}}
        for name, details in models.items():
            result["fixed_yaw"][name] = fixed_yaw_robustness(
                clips, index, *details[:3], device, preds[name]
            )
        summary["datasets"][dataset] = result
        grouped.extend(group_rows(dataset, meta, preds["baseline"], preds["yaw_aug"]))
        print(dataset, "baseline", result["metrics"]["baseline"]["joint_acc"],
              "yaw_aug", result["metrics"]["yaw_aug"]["joint_acc"])
    controlled_clips, _ = validate_and_load(resolve_path(args.controlled_root))
    controlled_index, controlled_meta, _ = build_live_index(controlled_clips, 90, 15)
    if len(controlled_index) != 816:
        raise RuntimeError("controlled heading retest coverage changed")
    controlled_preds = {name: infer(controlled_clips, controlled_index, *details[:3], device)
                        for name, details in models.items()}
    controlled = controlled_rows(controlled_meta, controlled_clips, controlled_preds)
    summary["controlled_retest"] = {"n_clips": 24, "n_windows": len(controlled_index), "by_subject": {}}
    for subject in ("p01", "p02"):
        sub = [row for row in controlled if row["subject"] == subject]
        summary["controlled_retest"]["by_subject"][subject] = {}
        for name in models:
            summary["controlled_retest"]["by_subject"][subject][name] = {
                "joint_acc": float(np.mean([r[f"{name}_joint_acc"] for r in sub])),
                "mean_phone_acc_yaw_range": float(np.mean([
                    max(r[f"{name}_phone_acc"] for r in sub if r["action"] == action)
                    - min(r[f"{name}_phone_acc"] for r in sub if r["action"] == action)
                    for action in ("Boxing", "Waving", "Walking")
                ])),
            }
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(out / "condition_comparison.csv", grouped)
    write_csv(out / "paired_windows.csv", all_windows)
    write_csv(out / "clip_comparison.csv", all_clips)
    write_csv(out / "controlled_heading_retest.csv", controlled)
    make_figures(out, summary, grouped)
    print("saved", out)


if __name__ == "__main__":
    main()
