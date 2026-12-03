#!/usr/bin/env python3
"""Run the controlled calibration/action-heading sensitivity retest.

The protocol has two complementary controls, all at LW+LP/screen-in:

* p01 changes calibration and action room heading together.  Its action heading
  relative to calibration is therefore 0 degrees in every clip.
* p02 calibrates toward physical room 0 degrees, then performs the action at
  0/90/180/270 degrees.  Its relative heading is therefore manipulated.

This program deliberately uses the frozen real-data checkpoints selected
without these clips.  It creates a new run directory and never changes a
checkpoint, a normalization statistic, or a source recording.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.analysis.multiseed import SEEDS, config_path
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.live import LiveRmsPosDataset, build_live_index, load_live_clip
from mobileposer_research.position.models import PosClassifier


COMBO = "LW+LP"
YAW_ORDER = (0, 90, 180, 270)
ACTIONS = ("Boxing", "Waving", "Walking")
MODES = ("imu", "uwb")


def clip_path(root: Path, subject: str, yaw: int, action: str) -> Path:
    return root / subject / f"yaw_{yaw:03d}" / action / "lw_lp" / "g01_screen_in"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_and_load(root: Path) -> tuple[list[dict], list[dict]]:
    """Load exactly the 24 protocol-declared clips, rather than scan a root."""
    clips: list[dict] = []
    audit: list[dict] = []
    for subject in ("p01", "p02"):
        protocol = read_json(root / subject / "protocol.json")
        plan = read_json(root / subject / "plan.json")
        if protocol["subject"] != subject or len(plan) != 12:
            raise RuntimeError(f"{subject}: protocol/plan does not declare 12 clips")
        planned = {(int(x["experiment"]["room_body_yaw_deg"]), x["action"]) for x in plan}
        expected = {(yaw, action) for yaw in YAW_ORDER for action in ACTIONS}
        if planned != expected:
            raise RuntimeError(f"{subject}: plan combinations differ from expected: {planned ^ expected}")
        for yaw, action in sorted(expected):
            path = clip_path(root, subject, yaw, action)
            missing = [str(path / name) for name in ("labels.pt", "meta.json", "quality.json")
                       if not (path / name).is_file()]
            if missing:
                raise FileNotFoundError("missing required exported files: " + ", ".join(missing))
            meta_json = read_json(path / "meta.json")
            quality = read_json(path / "quality.json")
            clip = load_live_clip(path)
            if (clip["y_watch"], clip["y_phone"], clip["phone_facing"]) != (0, 0, "screen_in"):
                raise RuntimeError(f"{path}: expected LW+LP/screen_in, got {clip['y_watch']}/{clip['y_phone']}/{clip['phone_facing']}")
            # p01's relative yaw is an intentional protocol invariant.  p02
            # stores both terms explicitly in its per-clip experiment metadata.
            exp = meta_json.get("experiment", {})
            room_yaw = int(exp.get("room_body_yaw_deg", yaw))
            if room_yaw != yaw:
                raise RuntimeError(f"{path}: folder yaw={yaw}, metadata yaw={room_yaw}")
            calibration_yaw = (room_yaw if subject == "p01"
                               else int(exp.get("calibration_room_yaw_deg", -999)))
            if subject == "p02" and calibration_yaw != 0:
                raise RuntimeError(f"{path}: p02 must use physical calibration yaw 0, got {calibration_yaw}")
            relative_yaw = (room_yaw - calibration_yaw) % 360
            clip.update({
                "subject": subject, "room_yaw_deg": room_yaw,
                "calibration_yaw_deg": calibration_yaw,
                "relative_yaw_deg": relative_yaw,
                "protocol_id": protocol["protocol_id"],
            })
            clips.append(clip)
            audit.append({
                "subject": subject, "action": action, "room_yaw_deg": room_yaw,
                "calibration_yaw_deg": calibration_yaw, "relative_yaw_deg": relative_yaw,
                "path": str(path.relative_to(root)), "n_frames": clip["n_frames"],
                "n_valid_frames": clip["n_valid"], "quality": quality,
            })
    return clips, audit


def predict(seed: int, mode: str, clips: list[dict], index: torch.Tensor, device: torch.device) -> dict[str, np.ndarray]:
    cfg = load_config(config_path(seed, mode))
    stats = load_norm_stats(resolve_path(cfg["data"]["out_dir"]) / "norm_stats.pt")
    ds = LiveRmsPosDataset(
        clips, index, window_len=int(cfg["data"]["window_len"]),
        acc_scale=float(cfg["data"]["acc_scale"]), mean=stats["mean"], std=stats["std"],
        use_uwb=bool(cfg["data"]["use_uwb"]),
    )
    loader = DataLoader(ds, batch_size=int(cfg["eval"]["batch_size"]), shuffle=False, num_workers=0)
    payload = torch.load(resolve_path(cfg["eval"]["checkpoint"]), map_location="cpu", weights_only=False)
    model = PosClassifier(
        n_input=int(cfg["data"]["input_dim"]), n_hidden=int(cfg["model"]["n_hidden"]),
        n_lstm_layers=int(cfg["model"]["n_lstm_layers"]), bidirectional=bool(cfg["model"]["bidirectional"]),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("pw", "pp", "p_watch_right", "p_phone_right")}
    with torch.inference_mode():
        for x, _, _ in loader:
            watch, phone = model(x.to(device))
            parts["pw"].append(watch.argmax(dim=-1).cpu().numpy())
            parts["pp"].append(phone.argmax(dim=-1).cpu().numpy())
            parts["p_watch_right"].append(watch.softmax(dim=-1)[:, 1].cpu().numpy())
            parts["p_phone_right"].append(phone.softmax(dim=-1)[:, 1].cpu().numpy())
    result = {key: np.concatenate(value) for key, value in parts.items()}
    result["checkpoint"] = np.asarray([str(resolve_path(cfg["eval"]["checkpoint"]))])
    result["checkpoint_epoch"] = np.asarray([int(payload["epoch"])])
    return result


def mean_rotation(matrices: torch.Tensor) -> np.ndarray:
    return Rotation.from_matrix(matrices.detach().cpu().numpy()).mean().as_matrix()


def rotation_delta(base: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Geodesic and vertical-axis component of current * base^-1, in degrees."""
    rotvec = Rotation.from_matrix(current @ base.T).as_rotvec()
    return float(np.linalg.norm(rotvec) * 180 / np.pi), float(rotvec[1] * 180 / np.pi)


def clip_input_rows(clips: list[dict], coverage: dict) -> list[dict]:
    """Summarize raw model-frame input; baseline is same subject/action at room 0."""
    per_clip: dict[tuple[str, str, int], dict] = {}
    for i, clip in enumerate(clips):
        key = (clip["subject"], clip["action"], clip["room_yaw_deg"])
        valid = clip["valid"].bool()
        if not bool(valid.any()):
            raise RuntimeError(f"{key}: no valid frames")
        ow = mean_rotation(clip["ori_w"][valid])
        op = mean_rotation(clip["ori_p"][valid])
        rel = mean_rotation(torch.matmul(clip["ori_w"][valid].transpose(-1, -2), clip["ori_p"][valid]))
        uwb = clip["uwb"][valid].detach().cpu().numpy()
        per_clip[key] = {"watch_matrix": ow, "phone_matrix": op, "relative_matrix": rel,
                         "uwb_mean_m": float(uwb.mean()), "uwb_sd_m": float(uwb.std()),
                         "uwb_min_m": float(uwb.min()), "uwb_max_m": float(uwb.max()),
                         "n_valid_windows": int(coverage["clips"][i]["n_windows_kept"]),
                         "n_possible_windows": int(coverage["clips"][i]["n_windows"])}
    rows = []
    for clip in clips:
        subject, action, yaw = clip["subject"], clip["action"], clip["room_yaw_deg"]
        here, base = per_clip[(subject, action, yaw)], per_clip[(subject, action, 0)]
        watch_geo, watch_y = rotation_delta(base["watch_matrix"], here["watch_matrix"])
        phone_geo, phone_y = rotation_delta(base["phone_matrix"], here["phone_matrix"])
        rel_geo, rel_y = rotation_delta(base["relative_matrix"], here["relative_matrix"])
        rows.append({
            "subject": subject, "action": action, "room_yaw_deg": yaw,
            "calibration_yaw_deg": clip["calibration_yaw_deg"], "relative_yaw_deg": clip["relative_yaw_deg"],
            "watch_vs_yaw0_geodesic_deg": watch_geo, "watch_vs_yaw0_vertical_rotvec_deg": watch_y,
            "phone_vs_yaw0_geodesic_deg": phone_geo, "phone_vs_yaw0_vertical_rotvec_deg": phone_y,
            "interdevice_vs_yaw0_geodesic_deg": rel_geo, "interdevice_vs_yaw0_vertical_rotvec_deg": rel_y,
            **{k: v for k, v in here.items() if not k.endswith("matrix")},
        })
    return rows


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"cannot write empty csv: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(out: Path, clips: list[dict], metrics: list[dict], inputs: list[dict]) -> None:
    plt.rcParams.update({"figure.dpi": 160, "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False})
    # Use English inside figures because the compute environment has no CJK
    # font.  The accompanying Markdown report provides the Chinese captions.
    labels = {"Boxing": "Boxing", "Waving": "Waving", "Walking": "Walking"}
    subject_title = {"p01": "p01: relative heading fixed at 0°", "p02": "p02: fixed 0° calibration; action heading changes"}
    colors = {42: "#4967c7", 43: "#e07a30", 44: "#2d9d78"}
    for value, ylabel, name in [
        ("phone_acc", "Phone-left accuracy", "01_phone_accuracy_by_heading"),
        ("joint_acc", "Joint accuracy", "02_joint_accuracy_by_heading"),
        ("p_phone_right_mean", "Mean P(phone=right)", "03_phone_right_probability_by_heading"),
    ]:
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=value != "p_phone_right_mean")
        for r, subject in enumerate(("p01", "p02")):
            for c, action in enumerate(ACTIONS):
                ax = axes[r, c]
                for seed in SEEDS:
                    for mode, ls, marker in (("imu", "--", "o"), ("uwb", "-", "s")):
                        rows = [x for x in metrics if x["subject"] == subject and x["action"] == action and x["seed"] == seed and x["mode"] == mode]
                        rows.sort(key=lambda x: x["room_yaw_deg"])
                        ax.plot([x["room_yaw_deg"] for x in rows], [x[value] for x in rows], color=colors[seed], linestyle=ls, marker=marker, alpha=.92,
                                label=f"seed {seed} {'IMU+UWB' if mode == 'uwb' else 'IMU'}")
                ax.set_title(f"{subject_title[subject]}\n{labels[action]}", fontsize=10)
                ax.set_xticks(YAW_ORDER)
                ax.set_xlabel("Action heading relative to room 0° (deg)")
                ax.grid(alpha=.25)
                if value == "p_phone_right_mean": ax.axhline(.5, color="black", linestyle=":", linewidth=1)
                if c == 0: ax.set_ylabel(ylabel)
        handles, labs = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labs, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(.5, -.02))
        fig.suptitle("Controlled heading retest: all clips are LW+LP", fontsize=14)
        fig.tight_layout(rect=(0, .08, 1, .94))
        fig.savefig(out / f"{name}.png", bbox_inches="tight")
        fig.savefig(out / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    # Input representation check: p02 should retain direction change in R_MS;
    # p01 provides a calibration-following control.  Relative device orientation
    # is shown separately because common heading may cancel from it.
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    measures = [("watch_vs_yaw0_geodesic_deg", "Watch R_MS difference from 0° (deg)"),
                ("phone_vs_yaw0_geodesic_deg", "Phone R_MS difference from 0° (deg)"),
                ("interdevice_vs_yaw0_geodesic_deg", "Inter-device rotation difference (deg)")]
    for r, subject in enumerate(("p01", "p02")):
        for c, (field, ylab) in enumerate(measures):
            ax = axes[r, c]
            for action in ACTIONS:
                rows = sorted([x for x in inputs if x["subject"] == subject and x["action"] == action], key=lambda x: x["room_yaw_deg"])
                ax.plot([x["room_yaw_deg"] for x in rows], [x[field] for x in rows], marker="o", label=labels[action])
            ax.set_title(subject_title[subject])
            ax.set_xlabel("Action heading relative to room 0° (deg)")
            ax.set_ylabel(ylab)
            ax.set_xticks(YAW_ORDER); ax.grid(alpha=.25)
            if r == 0 and c == 2: ax.legend(fontsize=8)
    fig.suptitle("Does model-frame R_MS retain the controlled heading change?", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / "04_input_orientation_check.png", bbox_inches="tight")
    fig.savefig(out / "04_input_orientation_check.svg", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, subject in zip(axes, ("p01", "p02")):
        for action in ACTIONS:
            rows = sorted([x for x in inputs if x["subject"] == subject and x["action"] == action], key=lambda x: x["room_yaw_deg"])
            ax.plot([x["room_yaw_deg"] for x in rows], [x["uwb_mean_m"] for x in rows], marker="o", label=labels[action])
        ax.set_title(subject_title[subject]); ax.set_xticks(YAW_ORDER); ax.grid(alpha=.25)
        ax.set_xlabel("Action heading relative to room 0° (deg)"); ax.set_ylabel("Mean UWB across valid frames (m)")
        ax.legend(fontsize=8)
    fig.suptitle("UWB distance across controlled headings (descriptive, not independent samples)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / "05_uwb_by_heading.png", bbox_inches="tight")
    fig.savefig(out / "05_uwb_by_heading.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/real_uwb/orientation_retest")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    root, out = resolve_path(args.data), resolve_path(args.output_dir)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing analysis output: {out}")
    out.mkdir(parents=True)
    clips, audit = validate_and_load(root)
    index, meta, coverage = build_live_index(clips, 90, 15)
    # The exported clips have a few missing terminal UWB frames, which remove
    # exactly one 3-s window per clip.  Do not impute a range measurement:
    # require the same non-zero retained-window count for every controlled
    # condition, then compare the complete-window subset fairly.
    kept = [int(x["n_windows_kept"]) for x in coverage["clips"]]
    if not kept or min(kept) == 0 or len(set(kept)) != 1:
        raise RuntimeError(f"unequal/empty valid-window coverage by clip: {kept}")
    save_csv(out / "protocol_clip_audit.csv", audit)
    inputs = clip_input_rows(clips, coverage)
    save_csv(out / "input_orientation_summary.csv", inputs)
    device = torch.device(args.device)
    prediction_rows: list[dict] = []
    metric_rows: list[dict] = []
    for seed in SEEDS:
        all_pred = {}
        for mode in MODES:
            pred = predict(seed, mode, clips, index, device)
            all_pred[mode] = pred
            for i, item in enumerate(meta):
                clip = clips[item["seq"]]
                prediction_rows.append({
                    "seed": seed, "mode": mode, "subject": clip["subject"], "action": clip["action"],
                    "room_yaw_deg": clip["room_yaw_deg"], "calibration_yaw_deg": clip["calibration_yaw_deg"],
                    "relative_yaw_deg": clip["relative_yaw_deg"], "clip_path": str(Path(clip["path"]).relative_to(root)),
                    "start_frame": item["start"], "start_s": item["start"] / 30, "end_s": (item["start"] + 90) / 30,
                    "true_watch": 0, "true_phone": 0, "pred_watch": int(pred["pw"][i]), "pred_phone": int(pred["pp"][i]),
                    "p_watch_right": float(pred["p_watch_right"][i]), "p_phone_right": float(pred["p_phone_right"][i]),
                })
            for subject in ("p01", "p02"):
                for action in ACTIONS:
                    for yaw in YAW_ORDER:
                        ids = [i for i, m in enumerate(meta) if clips[m["seq"]]["subject"] == subject and clips[m["seq"]]["action"] == action and clips[m["seq"]]["room_yaw_deg"] == yaw]
                        if not ids: raise RuntimeError(f"missing inference windows {subject}/{action}/{yaw}")
                        pw, pp = pred["pw"][ids], pred["pp"][ids]
                        metric_rows.append({
                            "seed": seed, "mode": mode, "subject": subject, "action": action, "room_yaw_deg": yaw,
                            "calibration_yaw_deg": clips[meta[ids[0]]["seq"]]["calibration_yaw_deg"],
                            "relative_yaw_deg": clips[meta[ids[0]]["seq"]]["relative_yaw_deg"], "n_windows": len(ids),
                            "watch_acc": float((pw == 0).mean()), "phone_acc": float((pp == 0).mean()),
                            "joint_acc": float(((pw == 0) & (pp == 0)).mean()),
                            "p_watch_right_mean": float(pred["p_watch_right"][ids].mean()),
                            "p_phone_right_mean": float(pred["p_phone_right"][ids].mean()),
                            "phone_pred_right_fraction": float((pp == 1).mean()),
                        })
        # Same windows/labels are required for the paired comparison.
        if not np.array_equal(all_pred["imu"]["pw"].shape, all_pred["uwb"]["pw"].shape):
            raise RuntimeError("IMU and UWB prediction coverage differs")
    save_csv(out / "window_predictions.csv", prediction_rows)
    save_csv(out / "clip_metrics.csv", metric_rows)
    make_figures(out, clips, metric_rows, inputs)
    summary = {
        "purpose": "controlled action-heading sensitivity retest",
        "source": str(root), "output": str(out), "models": {"seeds": list(SEEDS), "modes": list(MODES)},
        "design": {
            "p01": "calibration direction changes together with action direction; relative calibration/action yaw is 0 degrees for all clips",
            "p02": "physical calibration direction is fixed at 0 degrees; action relative yaw is 0/90/180/270 degrees",
            "fixed_label": COMBO, "fixed_phone_facing": "screen_in", "window": "90 frames (3 s), stride 15 frames",
        },
        "n_clips": len(clips), "n_windows": len(index), "clip_windows": [x["n_windows_kept"] for x in coverage["clips"]],
        "note": "Windows from a clip overlap and are not independent replicates. Compare clips/directions; do not treat window counts as independent subjects.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
