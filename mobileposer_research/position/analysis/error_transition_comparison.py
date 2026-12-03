#!/usr/bin/env python3
"""Compare paired IMU-only -> IMU+UWB error-state transitions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from mobileposer_research.common.paths import resolve_path


STATE_KEYS = ("correct", "phone_only", "watch_only", "both_wrong")
STATE_LABELS = ("全正确", "仅手机错", "仅手表错", "镜像错")


def prediction_state(truth: str, prediction: str) -> int:
    true_watch, true_phone = truth.split("+")
    pred_watch, pred_phone = prediction.split("+")
    return 2 * (true_watch != pred_watch) + (true_phone != pred_phone)


def load_validation(path: Path, seed: int) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=np.int64)
    seen: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (row["clip"], int(row["start_frame"]))
            if key in seen:
                raise ValueError(f"duplicate validation window: {key}")
            seen.add(key)
            before = prediction_state(row["true_combo"], row[f"imu_seed{seed}"])
            after = prediction_state(row["true_combo"], row[f"uwb_seed{seed}"])
            matrix[before, after] += 1
    return matrix


def load_p02(path: Path) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=np.int64)
    seen: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (row["clip_path"], int(row["start_frame"]))
            if key in seen:
                raise ValueError(f"duplicate p02 window: {key}")
            seen.add(key)
            before = int(row["imu_state"])
            after = int(row["uwb_state"])
            assert before == prediction_state(row["combo"], row["imu_prediction"])
            assert after == prediction_state(row["combo"], row["uwb_prediction"])
            matrix[before, after] += 1
    return matrix


def summarize(name: str, matrix: np.ndarray) -> dict:
    row_totals = matrix.sum(axis=1)
    full_fix = {
        STATE_KEYS[i]: {
            "count": int(matrix[i, 0]),
            "denominator": int(row_totals[i]),
            "rate_pct": 100 * int(matrix[i, 0]) / int(row_totals[i]),
        }
        for i in range(1, 4)
    }
    regressed = int(matrix[0, 1:].sum())
    retained = int(matrix[0, 0])
    regression = {
        "count": regressed,
        "denominator": int(row_totals[0]),
        "rate_pct": 100 * regressed / int(row_totals[0]),
        "retained_correct": retained,
        "to_phone_only": int(matrix[0, 1]),
        "to_watch_only": int(matrix[0, 2]),
        "to_both_wrong": int(matrix[0, 3]),
    }
    fixed = int(matrix[1:, 0].sum())
    return {
        "dataset": name,
        "n_windows": int(matrix.sum()),
        "state_order": list(STATE_KEYS),
        "matrix": matrix.tolist(),
        "row_percentages": (100 * matrix / row_totals[:, None]).tolist(),
        "full_fix": full_fix,
        "correct_regression": regression,
        "all_wrong_full_fix": {
            "count": fixed,
            "denominator": int(row_totals[1:].sum()),
            "rate_pct": 100 * fixed / int(row_totals[1:].sum()),
        },
        "net_correct_gain": fixed - regressed,
        "joint_gain_pp": 100 * (fixed - regressed) / int(matrix.sum()),
    }


def save_long_csv(path: Path, results: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "imu_state", "uwb_state", "count", "row_pct"])
        for result in results:
            for i, source in enumerate(STATE_LABELS):
                for j, target in enumerate(STATE_LABELS):
                    writer.writerow([
                        result["dataset"], source, target,
                        result["matrix"][i][j], result["row_percentages"][i][j],
                    ])


def save_plot(path: Path, results: list[dict]) -> None:
    font = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, len(results), figsize=(12.5, 5.2), layout="constrained")
    for ax, result in zip(np.atleast_1d(axes), results):
        matrix = np.asarray(result["matrix"])
        rates = np.asarray(result["row_percentages"])
        image = ax.imshow(rates, vmin=0, vmax=100, cmap="Blues")
        for i in range(4):
            for j in range(4):
                color = "white" if rates[i, j] >= 50 else "black"
                ax.text(j, i, f"{matrix[i, j]}\n{rates[i, j]:.1f}%",
                        ha="center", va="center", color=color, fontsize=10)
        ax.set_xticks(range(4), STATE_LABELS, rotation=25, ha="right")
        ax.set_yticks(range(4), STATE_LABELS)
        ax.set_xlabel("加入 UWB 后")
        ax.set_ylabel("IMU-only")
        ax.set_title(result["dataset"])
    fig.colorbar(image, ax=list(np.atleast_1d(axes)), shrink=0.76,
                 label="占该行起始状态的比例 (%)")
    fig.suptitle("seed 42：同一窗口错误状态转移", fontsize=16)
    for extension in ("png", "svg"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def pct(item: dict) -> str:
    return f"{item['count']} / {item['denominator']}（{item['rate_pct']:.2f}%）"


def save_report(path: Path, results: list[dict]) -> None:
    lines = [
        "# seed 42 逐窗口错误转移：IMU-only → IMU+UWB",
        "",
        "同一数据集中的两个模型按窗口唯一标识配对。状态定义为：全正确、仅手机错、仅手表错、镜像错（手机和手表均错）。矩阵行表示 IMU-only 状态，列表示 IMU+UWB 状态；每行百分比以该行原状态窗口数为分母。",
        "",
        "## 核心条件比例",
        "",
        "| 数据集 | 仅手机错完全修复 | 仅手表错完全修复 | 镜像错完全修复 | 原全对窗回退 | 净增正确窗 | Joint 提升 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        fix = result["full_fix"]
        lines.append(
            f"| {result['dataset']} | {pct(fix['phone_only'])} | {pct(fix['watch_only'])} | "
            f"{pct(fix['both_wrong'])} | {pct(result['correct_regression'])} | "
            f"{result['net_correct_gain']:+d} | {result['joint_gain_pp']:+.2f} pt |"
        )
    lines += ["", "## 完整转移矩阵", ""]
    for result in results:
        matrix = np.asarray(result["matrix"])
        rates = np.asarray(result["row_percentages"])
        lines += [f"### {result['dataset']}", "",
                  "| IMU-only \\ IMU+UWB | 全正确 | 仅手机错 | 仅手表错 | 镜像错 |",
                  "|---|---:|---:|---:|---:|"]
        for i, label in enumerate(STATE_LABELS):
            cells = " | ".join(f"{matrix[i, j]}（{rates[i, j]:.2f}%）" for j in range(4))
            lines.append(f"| {label} | {cells} |")
        reg = result["correct_regression"]
        lines += ["", f"原全对窗中的回退去向：仅手机错 {reg['to_phone_only']}，仅手表错 "
                  f"{reg['to_watch_only']}，镜像错 {reg['to_both_wrong']}。", ""]
    lines += [
        "![逐窗口错误状态转移热图](error_transition_heatmaps.png)",
        "",
        "注意：这是两套独立训练模型在相同窗口上的配对比较。它能描述加入 UWB 模型后预测如何变化，但不能单独证明变化完全由 UWB 特征因果引起。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-windows",
        default="experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs/multiseed_real/regression_overlap/all_windows.csv",
    )
    parser.add_argument(
        "--p02-windows",
        default="experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs/p02_test/window_predictions_seed42.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs/error_transitions_seed42_20261031",
    )
    args = parser.parse_args()
    output = resolve_path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing analysis: {output}")
    output.mkdir(parents=True)

    matrices = [
        ("原受试者验证集", load_validation(resolve_path(args.validation_windows), args.seed)),
        ("p02 跨人测试集", load_p02(resolve_path(args.p02_windows))),
    ]
    results = [summarize(name, matrix) for name, matrix in matrices]
    (output / "summary.json").write_text(
        json.dumps({"seed": args.seed, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_long_csv(output / "transitions.csv", results)
    save_plot(output / "error_transition_heatmaps", results)
    save_report(output / "report.md", results)
    print(json.dumps({"output": str(output), "results": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
