"""Export tables and figures from a completed eight-placement run (no inference)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.placement import EIGHT_PROTOCOL


def write_csv(path, rows):
    """Write an Excel-readable UTF-8 table, preserving integer sample counts."""
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", help="Defaults to <run>/summary; refuses overwrite")
    parser.add_argument("--val-subject", default="p04")
    parser.add_argument("--test-subject", default="p05")
    args = parser.parse_args()
    run = resolve_path(args.run)
    output = resolve_path(args.output) if args.output else run / "summary"
    if output.exists():
        raise FileExistsError(output)
    paths = {f"{args.val_subject}_validation": run / f"evaluations/{args.val_subject}/metrics_real_val.json",
             f"{args.test_subject}_test": run / f"evaluations/{args.test_subject}/metrics_real_live.json"}
    metrics = {name: json.loads(path.read_text()) for name, path in paths.items()}
    with (run / "logs/train_log.csv").open() as f:
        history = list(csv.DictReader(f))
    for name, m in metrics.items():
        if m["placement_protocol"] != EIGHT_PROTOCOL:
            raise ValueError(f"{name}: expected eight-placement metrics")
        cm = np.asarray(m["cm_joint8"])
        assert cm.shape == (8, 8) and cm.sum() == m["n"]
        assert np.isclose(cm.trace() / cm.sum(), m["joint_acc"])
    assert len({m["checkpoint"] for m in metrics.values()}) == 1
    assert len({m["checkpoint_epoch"] for m in metrics.values()}) == 1
    output.mkdir(parents=True)
    summary, groups = [], []
    for name, m in metrics.items():
        summary.append({"dataset": name, "windows": m["n"], "clips": m["n_seq"],
                        "checkpoint_epoch": m["checkpoint_epoch"],
                        **{key: m[key] for key in ("watch_acc", "phone_acc", "joint_acc",
                           "seq_joint_acc", "phone_side_acc", "phone_type_acc")},
                        "macro_joint_recall": float(np.mean([x for x in m["joint_recall"] if x is not None]))})
        for dimension in ("combo", "action", "clip"):
            for key, v in m["by_" + dimension].items():
                groups.append({"dataset": name, "dimension": dimension, "condition": key,
                               "windows": v["n"], "clips": v["n_seq"],
                               **{k: v[k] for k in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")}})
        for kind, order in (("joint8", m["joint_classes"]), ("phone", m["phone_classes"]),
                            ("watch", m["watch_classes"])):
            cm = np.asarray(m["cm_" + kind])
            rows = [{"true_class": c, **dict(zip(order, map(int, cm[i])))} for i, c in enumerate(order)]
            write_csv(output / f"{name}_{kind}_counts.csv", rows)
            if kind == "watch":
                continue
            support = cm.sum(1, keepdims=True)
            percent = np.divide(cm * 100., support, out=np.zeros_like(cm, dtype=float), where=support > 0)
            fig, ax = plt.subplots(figsize=(10, 8) if kind == "joint8" else (7, 6), layout="constrained")
            im = ax.imshow(percent, vmin=0, vmax=100, cmap="Blues")
            ax.set(xticks=range(len(order)), yticks=range(len(order)),
                   xticklabels=order, yticklabels=order, xlabel="Predicted class", ylabel="True class",
                   title=f"{name}: {kind} confusion | N={m['n']}\nCount / row percent; best epoch {m['checkpoint_epoch']}")
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
            for i in range(len(order)):
                for j in range(len(order)):
                    label = f"{cm[i,j]}\n{percent[i,j]:.1f}%" if support[i, 0] else "0\nN/A"
                    ax.text(j, i, label, ha="center", va="center", fontsize=8,
                            color="white" if percent[i,j] > 55 else "black")
            fig.colorbar(im, ax=ax, label="Recall within true class (%)", shrink=.8)
            fig.savefig(output / f"{name}_{kind}_confusion.png", dpi=180)
            plt.close(fig)
    write_csv(output / "metrics_summary.csv", summary)
    write_csv(output / "condition_metrics.csv", groups)
    epoch = [int(row["epoch"]) for row in history]
    best = summary[0]["checkpoint_epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for key in ("train_loss", "val_loss"):
        axes[0].plot(epoch, [float(r[key]) for r in history], label=key)
    axes[0].set(ylabel="Cross entropy (watch + phone)", title="Training and validation loss")
    for key in ("watch_acc", "phone_acc", "joint_acc"):
        axes[1].plot(epoch, [100 * float(r[key]) for r in history], label=key)
    axes[1].set(ylabel="Validation accuracy (%)", title=f"{args.val_subject} validation (checkpoint selection)")
    for ax in axes:
        ax.axvline(best, color="black", ls="--", lw=1, label=f"Best joint: epoch {best}")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "training_curves.png", dpi=180)
    plt.close(fig)
    manifest = {"source_sha256": {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},
                "metrics": summary, "selection": f"max {args.val_subject} validation joint_acc; {args.test_subject} not used for selection",
                "notes": "Single seed. Overlapping windows are not independent samples. Sequence voting is over eight joint IDs."}
    (output / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
