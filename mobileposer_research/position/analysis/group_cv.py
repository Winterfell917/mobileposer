#!/usr/bin/env python3
"""Summarize leave-one-recording-group-out real IMU/UWB validation."""
from __future__ import annotations

import csv
import json
import matplotlib.pyplot as plt
import numpy as np

from mobileposer_research.common.paths import resolve_path

LOGS = resolve_path("experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs")
OUT = LOGS / "group_cv_real"
METRICS = ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for group in (1, 2, 3):
        for mode in ("imu", "uwb"):
            name = f"real_{mode}_cv_g{group}" if group != 3 else f"real_{mode}"
            d = json.loads((LOGS / name / "metrics_real_val.json").read_text())
            rows.append({
                "val_group": group,
                "train_groups": ",".join(str(g) for g in (1, 2, 3) if g != group),
                "mode": mode,
                "seed": 42,
                "checkpoint_epoch": d["checkpoint_epoch"],
                "n_windows": d["n"],
                **{key: d[key] for key in METRICS},
                **{f"joint_{combo}": d["by_combo"][combo]["joint_acc"]
                   for combo in ("LW+LP", "LW+RP", "RW+LP", "RW+RP")},
            })
    for group in (1, 2, 3):
        a, b = rows[2 * (group - 1):2 * group]
        assert a["n_windows"] == b["n_windows"]
    deltas = {
        str(group): {key: rows[2 * (group - 1) + 1][key] - rows[2 * (group - 1)][key]
                     for key in METRICS}
        for group in (1, 2, 3)
    }
    aggregate = {
        key: {"mean": float(np.mean([deltas[str(g)][key] for g in (1, 2, 3)])),
              "sample_sd": float(np.std([deltas[str(g)][key] for g in (1, 2, 3)], ddof=1))}
        for key in METRICS
    }
    (OUT / "group_cv_summary.json").write_text(
        json.dumps({"protocol": "leave-one-capture-group-out; seed 42; 60 epochs; "
                   "best checkpoint selected by the same validation fold",
                    "runs": rows, "paired_deltas": deltas, "aggregate_paired_deltas": aggregate},
                   indent=2, ensure_ascii=False))
    with (OUT / "group_cv_runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    x = np.arange(3)
    width = 0.32
    for i, mode in enumerate(("imu", "uwb")):
        vals = [100 * rows[2 * j + i]["joint_acc"] for j in range(3)]
        bars = axes[0].bar(x + (i - 0.5) * width, vals, width,
                           label="IMU-only" if i == 0 else "IMU+UWB")
        axes[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    gains = [100 * deltas[str(g)]["joint_acc"] for g in (1, 2, 3)]
    bars = axes[1].bar(x, gains, width=0.48, color="#2ca25f")
    axes[1].bar_label(bars, fmt="%+.2f pt", padding=3, fontsize=10)
    for ax in axes:
        ax.set_xticks(x, [f"group {g}" for g in (1, 2, 3)])
        ax.set_xlabel("Held-out validation group")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Joint accuracy (%)")
    axes[0].set_title("Best checkpoint by fold")
    axes[0].legend(loc="lower left")
    axes[1].set_ylim(0, max(gains) * 1.35)
    axes[1].set_ylabel("UWB gain (percentage points)")
    axes[1].set_title("Paired gain varies by group")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"group_cv_joint.{ext}", dpi=220, bbox_inches="tight")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
