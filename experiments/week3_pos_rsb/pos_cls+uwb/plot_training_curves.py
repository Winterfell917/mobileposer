#!/usr/bin/env python3
"""Plot loss and validation accuracy curves from a position-classifier CSV log."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--title", default="Real-data UWB training")
    args = parser.parse_args()

    with args.log.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No training rows found in {args.log}")

    epoch = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    watch_acc = [100.0 * float(row["watch_acc"]) for row in rows]
    phone_acc = [100.0 * float(row["phone_acc"]) for row in rows]
    joint_acc = [100.0 * float(row["joint_acc"]) for row in rows]

    best_idx = max(range(len(rows)), key=joint_acc.__getitem__)
    best_epoch = epoch[best_idx]
    best_joint = joint_acc[best_idx]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_loss, ax_acc) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax_loss.plot(epoch, train_loss, color="#2563eb", linewidth=2, label="Train loss")
    ax_loss.plot(epoch, val_loss, color="#dc2626", linewidth=2, label="Validation loss")
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_loss.set_title(args.title)
    ax_loss.legend(loc="upper right", frameon=True)

    ax_acc.plot(epoch, watch_acc, color="#7c3aed", linewidth=2, label="Watch accuracy")
    ax_acc.plot(epoch, phone_acc, color="#059669", linewidth=2, label="Phone accuracy")
    ax_acc.plot(epoch, joint_acc, color="#ea580c", linewidth=2.4, label="Joint accuracy")
    ax_acc.scatter(
        [best_epoch], [best_joint], color="#ea580c", edgecolor="white", s=75, zorder=5
    )
    ax_acc.annotate(
        f"Best joint: {best_joint:.2f}% (epoch {best_epoch})",
        xy=(best_epoch, best_joint),
        xytext=(-8, -32),
        textcoords="offset points",
        ha="right",
        arrowprops={"arrowstyle": "->", "color": "#374151"},
        fontsize=10,
    )
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Validation accuracy (%)")
    ax_acc.set_ylim(max(0.0, min(joint_acc) - 5.0), 100.0)
    ax_acc.legend(loc="lower right", frameon=True, ncol=3)

    for axis in (ax_loss, ax_acc):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(epoch[0], epoch[-1])

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight")
    print(f"saved: {args.output}")
    print(f"saved: {args.output.with_suffix('.svg')}")
    print(f"best_joint={best_joint:.2f}% epoch={best_epoch}")


if __name__ == "__main__":
    main()
