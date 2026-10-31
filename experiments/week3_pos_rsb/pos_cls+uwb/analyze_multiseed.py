#!/usr/bin/env python3
"""Summarize paired real-data IMU-only vs IMU+UWB experiments across seeds."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from dataset import load_config, load_norm_stats, resolve_path  # noqa: E402
from dataset.live import LiveRmsPosDataset, load_real_uwb_pack  # noqa: E402
from models import PosClassifier  # noqa: E402

SEEDS = (42, 43, 44)
MODES = ("imu", "uwb")
COMBOS = ("LW+LP", "LW+RP", "RW+LP", "RW+RP")
STATES = ("correct", "phone_only", "watch_only", "mirror")
HEAD_WRONG_STATES = {
    "phone": (1, 3),
    "watch": (2, 3),
}


def config_path(seed: int, mode: str) -> Path:
    suffix = "" if seed == 42 else f"_seed{seed}"
    return EXP_DIR / "configs" / f"real_{mode}{suffix}.yaml"


def log_dir(seed: int, mode: str) -> Path:
    suffix = "" if seed == 42 else f"_seed{seed}"
    return EXP_DIR / "outputs" / "logs" / f"real_{mode}{suffix}"


def error_counts(cm: list[list[int]]) -> dict[str, int]:
    arr = np.asarray(cm, dtype=np.int64)
    return {
        STATES[state]: int(sum(arr[i, i ^ state] for i in range(4)))
        for state in range(4)
    }


@torch.no_grad()
def predict(seed: int, mode: str, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    cfg = load_config(config_path(seed, mode))
    pack = load_real_uwb_pack(cfg)
    stats = load_norm_stats(resolve_path(cfg["data"]["out_dir"]) / "norm_stats.pt")
    dataset = LiveRmsPosDataset(
        pack["clips"],
        pack["val_index"],
        window_len=int(cfg["data"]["window_len"]),
        acc_scale=float(cfg["data"]["acc_scale"]),
        mean=stats["mean"],
        std=stats["std"],
        use_uwb=bool(cfg["data"]["use_uwb"]),
    )
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
    model = PosClassifier(
        n_input=int(cfg["data"]["input_dim"]),
        n_hidden=int(cfg["model"]["n_hidden"]),
        n_lstm_layers=int(cfg["model"]["n_lstm_layers"]),
        bidirectional=bool(cfg["model"]["bidirectional"]),
        dropout=0.0,
    ).to(device)
    payload = torch.load(resolve_path(cfg["eval"]["checkpoint"]), map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    targets, predictions = [], []
    for x, y_watch, y_phone in loader:
        logit_watch, logit_phone = model(x.to(device))
        targets.append((2 * y_watch + y_phone).numpy())
        predictions.append(
            (2 * logit_watch.argmax(-1) + logit_phone.argmax(-1)).cpu().numpy()
        )
    return np.concatenate(targets), np.concatenate(predictions)


def mean_sd(values: list[float]) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    return {"mean": float(x.mean()), "sample_sd": float(x.std(ddof=1))}


def head_flip_counts(transition: np.ndarray, wrong_states: tuple[int, ...]) -> dict[str, float | int]:
    """Collapse the joint 4-state transition into one head's paired 2x2 flow."""
    all_states = set(range(transition.shape[0]))
    wrong = set(wrong_states)
    correct = all_states - wrong
    before_wrong = int(transition[list(wrong), :].sum())
    before_correct = int(transition[list(correct), :].sum())
    wrong_to_correct = int(transition[np.ix_(list(wrong), list(correct))].sum())
    correct_to_wrong = int(transition[np.ix_(list(correct), list(wrong))].sum())
    return {
        "before_wrong": before_wrong,
        "wrong_to_correct": wrong_to_correct,
        "wrong_to_correct_rate": wrong_to_correct / before_wrong,
        "before_correct": before_correct,
        "correct_to_wrong": correct_to_wrong,
        "correct_to_wrong_rate": correct_to_wrong / before_correct,
        "net_correct": wrong_to_correct - correct_to_wrong,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-dir",
        default="experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs/multiseed_real",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    metrics_by_key: dict[tuple[int, str], dict] = {}
    for seed in SEEDS:
        for mode in MODES:
            path = log_dir(seed, mode) / "metrics_real_val.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            metrics_by_key[(seed, mode)] = metrics
            errors = error_counts(metrics["cm_joint4"])
            row = {
                "seed": seed,
                "mode": mode,
                "checkpoint_epoch": int(metrics["checkpoint_epoch"]),
                "watch_acc": float(metrics["watch_acc"]),
                "phone_acc": float(metrics["phone_acc"]),
                "joint_acc": float(metrics["joint_acc"]),
                "seq_joint_acc": float(metrics["seq_joint_acc"]),
                **{f"n_{key}": value for key, value in errors.items()},
            }
            for combo in COMBOS:
                row[f"joint_{combo}"] = float(metrics["by_combo"][combo]["joint_acc"])
            rows.append(row)

    paired: dict[str, dict] = {}
    for seed in SEEDS:
        y_imu, p_imu = predict(seed, "imu", device)
        y_uwb, p_uwb = predict(seed, "uwb", device)
        if not np.array_equal(y_imu, y_uwb):
            raise RuntimeError(f"seed {seed}: paired targets differ")
        state_imu = np.bitwise_xor(y_imu, p_imu)
        state_uwb = np.bitwise_xor(y_uwb, p_uwb)
        transition = np.zeros((4, 4), dtype=np.int64)
        for before, after in zip(state_imu, state_uwb):
            transition[int(before), int(after)] += 1
        head_flips = {
            head: head_flip_counts(transition, wrong_states)
            for head, wrong_states in HEAD_WRONG_STATES.items()
        }
        combo_transitions = {}
        for combo_id, combo in enumerate(COMBOS):
            mask = y_imu == combo_id
            combo_transitions[combo] = {
                "n": int(mask.sum()),
                "both_correct": int((mask & (state_imu == 0) & (state_uwb == 0)).sum()),
                "fixed": int((mask & (state_imu != 0) & (state_uwb == 0)).sum()),
                "regressed": int((mask & (state_imu == 0) & (state_uwb != 0)).sum()),
                "both_wrong": int((mask & (state_imu != 0) & (state_uwb != 0)).sum()),
            }
        paired[str(seed)] = {
            "state_order": list(STATES),
            "transition": transition.tolist(),
            "fixed": int(transition[1:, 0].sum()),
            "regressed": int(transition[0, 1:].sum()),
            "head_flips": head_flips,
            "combo_transitions": combo_transitions,
        }

    deltas = {}
    for seed in SEEDS:
        imu = next(row for row in rows if row["seed"] == seed and row["mode"] == "imu")
        uwb = next(row for row in rows if row["seed"] == seed and row["mode"] == "uwb")
        deltas[str(seed)] = {
            "watch_acc": uwb["watch_acc"] - imu["watch_acc"],
            "phone_acc": uwb["phone_acc"] - imu["phone_acc"],
            "joint_acc": uwb["joint_acc"] - imu["joint_acc"],
            "seq_joint_acc": uwb["seq_joint_acc"] - imu["seq_joint_acc"],
            "by_combo": {
                combo: uwb[f"joint_{combo}"] - imu[f"joint_{combo}"]
                for combo in COMBOS
            },
        }

    aggregate = {
        mode: {
            metric: mean_sd(
                [row[metric] for row in rows if row["mode"] == mode]
            )
            for metric in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")
        }
        for mode in MODES
    }
    aggregate["paired_delta"] = {
        metric: mean_sd([deltas[str(seed)][metric] for seed in SEEDS])
        for metric in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")
    }
    aggregate["paired_delta_by_combo"] = {
        combo: mean_sd([deltas[str(seed)]["by_combo"][combo] for seed in SEEDS])
        for combo in COMBOS
    }

    payload = {
        "protocol": {
            "seeds": list(SEEDS),
            "paired_models": ["IMU-only", "IMU+UWB"],
            "same_split": "groups 1/2 train, group 3 validation",
            "selection": "best validation window-level Joint over 60 epochs",
            "uncertainty": "mean and sample SD across three seeds; validation is also used for checkpoint selection",
        },
        "runs": rows,
        "deltas": deltas,
        "paired_error_transitions": paired,
        "aggregate": aggregate,
    }
    json_path = output_dir / "multiseed_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = output_dir / "multiseed_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    flip_csv_path = output_dir / "head_flip_transitions.csv"
    flip_rows = [
        {"seed": seed, "head": head, **paired[str(seed)]["head_flips"][head]}
        for seed in SEEDS
        for head in ("phone", "watch")
    ]
    with flip_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flip_rows[0]))
        writer.writeheader()
        writer.writerows(flip_rows)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    for seed in SEEDS:
        imu = next(row for row in rows if row["seed"] == seed and row["mode"] == "imu")
        uwb = next(row for row in rows if row["seed"] == seed and row["mode"] == "uwb")
        ax.plot([0, 1], [100 * imu["joint_acc"], 100 * uwb["joint_acc"]], marker="o", linewidth=2, label=f"seed {seed}")
    ax.set_xticks([0, 1], ["IMU-only", "IMU+UWB"])
    ax.set_ylabel("Validation Joint (%)")
    ax.set_title("Paired overall result")
    ax.legend()

    ax = axes[1]
    x = np.arange(len(COMBOS))
    width = 0.23
    for offset, seed in enumerate(SEEDS):
        values = [100 * deltas[str(seed)]["by_combo"][combo] for combo in COMBOS]
        ax.bar(x + (offset - 1) * width, values, width, label=f"seed {seed}")
    ax.axhline(0, color="#374151", linewidth=1)
    ax.set_xticks(x, COMBOS)
    ax.set_ylabel("UWB - IMU Joint (pt)")
    ax.set_title("Gain by wearing combination")
    ax.legend()

    ax = axes[2]
    error_names = ("phone_only", "watch_only", "mirror")
    x = np.arange(len(error_names))
    for index, mode in enumerate(MODES):
        means = []
        sds = []
        for name in error_names:
            values = [row[f"n_{name}"] for row in rows if row["mode"] == mode]
            means.append(np.mean(values))
            sds.append(np.std(values, ddof=1))
        ax.bar(x + (index - 0.5) * 0.34, means, 0.34, yerr=sds, capsize=4, label="IMU-only" if mode == "imu" else "IMU+UWB")
    ax.set_xticks(x, ["Phone only", "Watch only", "Mirror"])
    ax.set_ylabel("Error windows (mean ± sample SD)")
    ax.set_title("Error type across seeds")
    ax.legend()

    fig.tight_layout()
    png_path = output_dir / "multiseed_summary.png"
    svg_path = output_dir / "multiseed_summary.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")

    flip_fig, flip_axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    bar_width = 0.32
    x = np.arange(len(SEEDS))
    for ax, head in zip(flip_axes, ("phone", "watch")):
        fixes = np.asarray([
            paired[str(seed)]["head_flips"][head]["wrong_to_correct"]
            for seed in SEEDS
        ])
        regressions = np.asarray([
            paired[str(seed)]["head_flips"][head]["correct_to_wrong"]
            for seed in SEEDS
        ])
        nets = fixes - regressions
        ax.bar(
            x - bar_width / 2,
            fixes,
            bar_width,
            color="#2ca25f",
            label="Wrong to correct",
        )
        ax.bar(
            x + bar_width / 2,
            -regressions,
            bar_width,
            color="#de2d26",
            label="Correct to wrong",
        )
        ax.scatter(x, nets, color="#111827", marker="D", s=42, zorder=3, label="Net correct gain")
        for index, value in enumerate(fixes):
            ax.text(index - bar_width / 2, value + 7, str(value), ha="center", va="bottom", fontsize=9)
        for index, value in enumerate(regressions):
            ax.text(index + bar_width / 2, -value - 7, str(value), ha="center", va="top", fontsize=9)
        for index, value in enumerate(nets):
            ax.annotate(
                f"net {value:+d}",
                (index, value),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.axhline(0, color="#374151", linewidth=1)
        ax.set_xticks(x, [f"seed {seed}" for seed in SEEDS])
        ax.set_title(f"{head.capitalize()} head")
        ax.set_xlabel("Paired IMU-only vs IMU+UWB run")
    flip_axes[0].set_ylabel("Paired validation windows")
    handles, labels = flip_axes[0].get_legend_handles_labels()
    flip_fig.suptitle("Prediction changes after adding UWB", y=0.98, fontsize=14, fontweight="bold")
    flip_fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=3,
        frameon=False,
    )
    flip_fig.tight_layout(rect=(0, 0, 1, 0.84))
    flip_png_path = output_dir / "head_flip_transitions.png"
    flip_svg_path = output_dir / "head_flip_transitions.svg"
    flip_fig.savefig(flip_png_path, dpi=220, bbox_inches="tight")
    flip_fig.savefig(flip_svg_path, bbox_inches="tight")
    print(f"saved: {json_path}")
    print(f"saved: {csv_path}")
    print(f"saved: {flip_csv_path}")
    print(f"saved: {png_path}")
    print(f"saved: {svg_path}")
    print(f"saved: {flip_png_path}")
    print(f"saved: {flip_svg_path}")


if __name__ == "__main__":
    main()
