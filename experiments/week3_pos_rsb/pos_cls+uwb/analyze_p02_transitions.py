#!/usr/bin/env python3
"""Present paired UWB gains/losses with conditional denominators and clip traces."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

STATE_LABELS = ("正确", "只错手机", "只错手表", "两个都错")


def summarize(matrix: np.ndarray) -> dict:
    """Disjoint outcomes, conditioning separately on original wrong/right."""
    m = np.asarray(matrix, dtype=np.int64)
    wrong = int(m[1:, :].sum())
    correct = int(m[0, :].sum())
    wrong_outcomes = {
        "fully_fixed": int(m[1:, 0].sum()),
        "partially_fixed": int(m[3, 1:3].sum()),
        "same_error_state": int(m[1, 1] + m[2, 2] + m[3, 3]),
        "switched_wrong_head": int(m[1, 2] + m[2, 1]),
        "worsened_to_both": int(m[1, 3] + m[2, 3]),
    }
    assert sum(wrong_outcomes.values()) == wrong
    new_errors = int(m[0, 1:].sum())
    return {
        "n_windows": wrong + correct,
        "original_wrong": wrong, "original_correct": correct,
        "original_wrong_outcomes": wrong_outcomes,
        "original_correct_outcomes": {
            "retained_correct": int(m[0, 0]), "new_phone_only": int(m[0, 1]),
            "new_watch_only": int(m[0, 2]), "new_both_wrong": int(m[0, 3]),
        },
        "recovery_rate_pct": 100 * wrong_outcomes["fully_fixed"] / wrong if wrong else None,
        "regression_rate_pct": 100 * new_errors / correct if correct else None,
        "new_errors": new_errors,
        "net_correct_gain": wrong_outcomes["fully_fixed"] - new_errors,
        "net_joint_gain_pp": 100 * (wrong_outcomes["fully_fixed"] - new_errors) / m.sum(),
        "matrix": m.tolist(),
    }


def save_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plots(out: Path, results: list[dict]) -> None:
    font = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.7), layout="constrained")
    specifications = [
        ("原错窗后来怎样了？", "original_wrong", "original_wrong_outcomes",
         ["完全修好", "修好一路", "错误状态不变", "错的头互换", "单错变双错"],
         ["#24936e", "#87c9ab", "#b8bec8", "#d7a457", "#c75353"]),
        ("原对窗后来怎样了？", "original_correct", "original_correct_outcomes",
         ["仍正确", "新错手机", "新错手表", "新双错"],
         ["#24936e", "#f1a45d", "#cd7272", "#933a51"]),
    ]
    for ax, (title, denom, field, labels, colors) in zip(axes, specifications):
        left = np.zeros(len(results))
        for j, (label, color) in enumerate(zip(labels, colors)):
            counts = np.array([list(r[field].values())[j] for r in results])
            widths = 100 * counts / np.array([r[denom] for r in results])
            ax.barh(range(len(results)), widths, left=left, label=label, color=color)
            for i, width in enumerate(widths):
                if width >= 8:
                    ax.text(left[i] + width / 2, i, f"{counts[i]}\n{width:.1f}%",
                            ha="center", va="center", fontsize=10)
            left += widths
        ax.set_yticks(range(len(results)), [f"seed {r['seed']}\nn={r[denom]}" for r in results])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("占该起始状态窗口的比例 (%)")
        ax.set_title(title, fontsize=14)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("p02：IMU-only → IMU+UWB，同一窗口配对比较", fontsize=15)
    for ext in ("png", "svg"):
        fig.savefig(out / f"recovery_regression.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.7), layout="constrained")
    for ax, r in zip(np.atleast_1d(axes), results):
        m = np.array(r["matrix"])
        rates = 100 * m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(rates, vmin=0, vmax=100, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{m[i,j]}\n{rates[i,j]:.1f}%", ha="center", va="center",
                        color="white" if rates[i,j] > 50 else "black", fontsize=10)
        ax.set_xticks(range(4), STATE_LABELS, rotation=25)
        ax.set_yticks(range(4), STATE_LABELS)
        ax.set_xlabel("加 UWB 后")
        ax.set_ylabel("原 IMU-only")
        ax.set_title(f"seed {r['seed']}（每行分母独立）")
    fig.colorbar(im, ax=list(np.atleast_1d(axes)), shrink=0.7, label="占该行原状态 (%)")
    for ext in ("png", "svg"):
        fig.savefig(out / f"transition_heatmaps.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(out: Path) -> None:
    summary = json.loads((out / "summary.json").read_text())
    results, regressions, clip_rows, episodes = [], [], [], []
    for seed, entry in summary["error_analysis"]["by_seed"].items():
        m = np.array(entry["matrix"], dtype=np.int64)
        stats = {"seed": int(seed), **summarize(m)}
        with (out / f"window_predictions_seed{seed}.csv").open() as file:
            windows = list(csv.DictReader(file))
        observed = np.zeros((4, 4), dtype=np.int64)
        buckets = defaultdict(list)
        identities = set()
        for row in windows:
            key = (row["clip_path"], int(row["start_frame"]))
            if key in identities:
                raise ValueError(f"Duplicate window for seed {seed}: {key}")
            identities.add(key)
            a, b = int(row["imu_state"]), int(row["uwb_state"])
            # Validate that states actually correspond to the saved predictions.
            for mode, state in (("imu", a), ("uwb", b)):
                gt_watch, gt_phone = row["combo"].split("+")
                pred_watch, pred_phone = row[f"{mode}_prediction"].split("+")
                assert state == 2 * (gt_watch != pred_watch) + (gt_phone != pred_phone)
            observed[a, b] += 1
            buckets[row["clip_path"]].append(row)
            if a == 0 and b != 0:
                regressions.append({**row, "regression_type": STATE_LABELS[b]})
        if not np.array_equal(observed, m):
            raise ValueError(f"seed {seed}: window ledger differs from summary matrix")
        for path, rows in buckets.items():
            cm = np.zeros((4, 4), dtype=np.int64)
            for row in rows:
                cm[int(row["imu_state"]), int(row["uwb_state"])] += 1
            cs = summarize(cm)
            clip_rows.append({
                "seed": seed, "clip_path": path, "n_windows": len(rows),
                "original_correct": cs["original_correct"],
                "fixed": cs["original_wrong_outcomes"]["fully_fixed"],
                "regressed": cs["new_errors"], "net_gain": cs["net_correct_gain"],
                "regression_rate_pct": cs["regression_rate_pct"],
                "new_phone_only": int(cm[0, 1]), "new_watch_only": int(cm[0, 2]),
                "new_both_wrong": int(cm[0, 3]),
            })
            bad = sorted([r for r in rows if int(r["imu_state"]) == 0 and int(r["uwb_state"])],
                         key=lambda r: int(r["start_frame"]))
            for row in bad:
                if (episodes and episodes[-1]["seed"] == seed
                    and episodes[-1]["clip_path"] == path
                    and episodes[-1]["uwb_state"] == int(row["uwb_state"])
                    and int(row["start_frame"]) == episodes[-1]["last_start_frame"] + summary["dataset"]["stride"]):
                    episodes[-1]["last_start_frame"] = int(row["start_frame"])
                    episodes[-1]["end_s"] = float(row["end_s"])
                    episodes[-1]["n_windows"] += 1
                else:
                    episodes.append({"seed": seed, "clip_path": path,
                                     "start_s": float(row["start_s"]), "end_s": float(row["end_s"]),
                                     "last_start_frame": int(row["start_frame"]), "n_windows": 1,
                                     "uwb_state": int(row["uwb_state"]),
                                     "regression_type": STATE_LABELS[int(row["uwb_state"])],
                                     "ground_truth": row["combo"], "uwb_prediction": row["uwb_prediction"]})
        stats["clips_with_regressions"] = sum(r["seed"] == seed and r["regressed"] > 0 for r in clip_rows)
        results.append(stats)
    clip_rows.sort(key=lambda r: (int(r["seed"]), -r["regressed"], r["clip_path"]))
    for r in results:
        seed = str(r["seed"])
        assert sum(int(x["seed"]) == r["seed"] for x in regressions) == r["new_errors"]
        assert sum(x["n_windows"] for x in episodes if x["seed"] == seed) == r["new_errors"]
        assert sum(x["net_gain"] for x in clip_rows if x["seed"] == seed) == r["net_correct_gain"]
    save_csv(out / "clip_recovery_regression.csv", clip_rows, list(clip_rows[0]))
    save_csv(out / "regression_windows.csv", regressions,
             list(regressions[0]) if regressions else ["seed", "clip_path", "start_s", "end_s", "regression_type"])
    save_csv(out / "regression_intervals.csv", episodes,
             list(episodes[0]) if episodes else ["seed", "clip_path", "start_s", "end_s", "n_windows"])
    (out / "recovery_regression.json").write_text(json.dumps({
        "definitions": {
            "recovery_rate": "fully fixed / IMU-only joint-wrong windows",
            "regression_rate": "new joint errors / IMU-only joint-correct windows",
            "partial_recovery": "both wrong -> exactly one wrong; still joint-wrong",
            "interval": "union of consecutive regressed 3-second windows, not exact physical error duration",
        }, "runs": results,
    }, indent=2, ensure_ascii=False))
    plots(out, results)
    text = ["# p02：原错窗修复与原对窗退化", "",
            "分别以 IMU-only 原错窗、原对窗作分母，再跟踪同一窗口在 IMU+UWB 模型上的结果。"
            "这里比较的是两套独立训练的配对模型；转移表示预测结果变化，不能将它理解为给同一模型临时开关 UWB 的因果实验。",
            "", "## 最该汇报的三个数", "",
            "| Seed | 原错窗完全修好 / 原错窗（修复率） | 原对窗变错 / 原对窗（退化率） | 净增正确窗 | Joint 净增 |",
            "|---:|---:|---:|---:|---:|"]
    for r in results:
        text.append(f"| {r['seed']} | {r['original_wrong_outcomes']['fully_fixed']} / {r['original_wrong']} "
                    f"({r['recovery_rate_pct']:.2f}%) | {r['new_errors']} / {r['original_correct']} "
                    f"({r['regression_rate_pct']:.2f}%) | +{r['net_correct_gain']} | +{r['net_joint_gain_pp']:.2f} 点 |")
    text += ["", "![原错窗与原对窗分别追踪](recovery_regression.png)", "",
             "## 原错窗的五种去向", "",
             "完全修好才计入 Joint 提升。修好一路仍算 Joint 错误；两种单错之间互换不能算净修复。各行五项相加等于该 seed 的原错窗数。", "",
             "| Seed | 完全修好 | 双错→单错 | 错误状态不变 | 错的头互换 | 单错→双错 |", "|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        text.append("| " + str(r["seed"]) + " | " + " | ".join(map(str, r["original_wrong_outcomes"].values())) + " |")
    text += ["", "## 原对窗被改错到哪里", "",
             "| Seed | 变成只错手机 | 变成只错手表 | 变成两个都错 | 涉及录制片段数 |", "|---:|---:|---:|---:|---:|"]
    for r in results:
        x = r["original_correct_outcomes"]
        text.append(f"| {r['seed']} | {x['new_phone_only']} | {x['new_watch_only']} | {x['new_both_wrong']} | {r['clips_with_regressions']} |")
    text += ["", "![转移矩阵：数字为窗口数，下方为该行比例](transition_heatmaps.png)", "",
             "## 具体哪些录制退化", "",
             "每个 seed 按新增错误窗口数列出前五条；同时列出该片段被修好的窗口数，以免把局部退化误写为整段净退化。", "",
             "| Seed | 片段相对路径 | 原正确窗 | 新错误窗 | 修好原错窗 | 净正确窗变化 |", "|---:|---|---:|---:|---:|---:|"]
    for r in results:
        for clip in [c for c in clip_rows if int(c["seed"]) == r["seed"] and c["regressed"] > 0][:5]:
            text.append(f"| {r['seed']} | {clip['clip_path']} | {clip['original_correct']} | {clip['regressed']} | {clip['fixed']} | {clip['net_gain']:+d} |")
    text += ["", "完整定位表：", "",
             "- `regression_windows.csv`：每个退化窗口的 seed、片段、起止秒、真值和两模型预测；时间相对该片段正式动作起点，区间为 [start_s, end_s)。",
             "- `regression_intervals.csv`：同一片段、同一退化类型、连续起点的窗口合并区间。区间取窗口覆盖并集；重叠窗口不代表独立错误事件。",
             "- `clip_recovery_regression.csv`：全部片段的修复数、新错误数、净变化与条件退化率。",
             "- `window_predictions_seed*.csv`：全部窗口的预测，后续统计无需重新跑模型。", "",
             "图同时提供 PNG 和 SVG。百分比是这批重叠窗口上的描述性统计；各 seed 测的是同一批片段，不能将其当作多个独立受试者。", ""]
    (out / "recovery_regression_report.md").write_text("\n".join(text), encoding="utf-8")
    print("Saved recovery/regression report, plots, and window traces:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs/logs/p02_test")
    write_report(parser.parse_args().output_dir)
