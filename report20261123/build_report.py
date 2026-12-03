"""Build sourced figures and tables for the 2026-11-23 report, without PPT."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from mobileposer_research.common.paths import resolve_path

RAW = "analyses/position-shared-yaw-s42-2026-11-23-v2/summary.json"
STRESS = "analyses/position-uniform-yaw-eval-views-2026-11-23-v1/summary.json"
CONDITIONS = "analyses/position-shared-yaw-s42-2026-11-23-v2/condition_comparison.csv"
CONFIRMED = "report20261123/sources/confirmed_progress.json"
OLD, NEW, RED, GREY = "#8E9AA9", "#4263D4", "#C94848", "#344458"


def load(path):
    return json.loads(resolve_path(path).read_text(encoding="utf-8"))


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.16)
    ax.set_axisbelow(True)


def save(fig, assets, name, note):
    fig.text(0.02, 0.025, note, fontsize=10, color=GREY)
    fig.savefig(assets / (name + ".png"), dpi=180, facecolor="white")
    fig.savefig(assets / (name + ".pdf"), facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="report20261123")
    args = parser.parse_args()
    out = resolve_path(args.output)
    for name in ("assets", "tables"):
        if (out / name).exists() and any((out / name).iterdir()):
            raise SystemExit(f"Refusing to overwrite existing artifacts: {out / name}")
    if (out / "sources/input_checksums.json").exists():
        raise SystemExit("Refusing to overwrite existing input checksum record")
    for name in ("assets", "tables", "sources"):
        (out / name).mkdir(parents=True, exist_ok=True)
    assets, tables = out / "assets", out / "tables"
    raw, stress, confirmed = load(RAW), load(STRESS), load(CONFIRMED)
    with resolve_path(CONDITIONS).open(encoding="utf-8-sig") as f:
        conditions = list(csv.DictReader(f))
    names = {"p01_g3": "旧 p01 group 3 · 同人验证", "p02_external": "旧 p02 · 跨人测试"}
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ["Noto Sans CJK SC", "Droid Sans Fallback", "WenQuanYi Zen Hei"] if n in fonts), None)
    if font is None:
        raise SystemExit("A Chinese font is required")
    plt.rcParams.update({"font.family": ["DejaVu Sans", font], "font.size": 12, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "axes.titlesize": 15})

    # New collection counts are user-confirmed, not inferred from old data.
    mounts = ["lw_lp", "lw_rp", "rw_lp", "rw_rp"]
    mount_names = ["左腕左袋", "左腕右袋", "右腕左袋", "右腕右袋"]
    fig, ax = plt.subplots(figsize=(12.2, 4.7))
    x = np.arange(4)
    rows = []
    for i, sub in enumerate(confirmed["subjects"]):
        values = [sub["clips_by_mount"][k] for k in mounts]
        assert sum(values) == sub["total_clips"]
        bars = ax.bar(x + (i - 0.5) * .34, values, .34, label=sub["id"], color=[OLD, NEW][i])
        ax.bar_label(bars, labels=[str(v) if v else "未采" for v in values], padding=4, fontsize=13)
        rows.extend({"subject": sub["id"], "mount": k, "clips": v,
                     "approx_action_minutes": v * confirmed["approximate_seconds_per_clip"] / 60}
                    for k, v in zip(mounts, values))
    ax.set_xticks(x, mount_names)
    ax.set_ylim(0, 40)
    ax.set_ylabel("已采录制条数")
    ax.set_title("新规范数据：p01 120 条，p02 90 条；p02 缺右腕右袋")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    style(ax)
    fig.subplots_adjust(bottom=.20, top=.85, left=.08, right=.98)
    save(fig, assets, "01_new_data_coverage", "来源：2026-11-23 本人确认。每配置 10 动作 × 3 次；屏幕朝内。尚未上传，预处理进行中。")
    write_csv(tables / "01_new_data_coverage.csv", list(rows[0]), rows)

    # Paired original metrics. Both models use UWB.
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)
    rows = []
    for ax, (key, label) in zip(axes, names.items()):
        d = raw["datasets"][key]
        keys = ["watch_acc", "phone_acc", "joint_acc"]
        for i, model in enumerate(["baseline", "yaw_aug"]):
            vals = [d["metrics"][model][k] * 100 for k in keys]
            bars = ax.bar(np.arange(3) + (i - .5) * .35, vals, .35,
                          label=["原 UWB 模型", "朝向增强 UWB 模型"][i], color=[OLD, NEW][i])
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=11)
        for metric in keys:
            a, b = [d["metrics"][m][metric] * 100 for m in ["baseline", "yaw_aug"]]
            rows.append({"dataset": key, "metric": metric, "windows": d["n_windows"],
                         "clips": d["n_clips"], "original_pct": a, "yaw_trained_pct": b, "delta_pp": b - a})
        ax.set_title(f"{label}\n{d['n_windows']:,} 窗口 / {d['n_clips']} 片段")
        ax.set_xticks(np.arange(3), ["手表", "手机", "两者同时正确"])
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
        style(ax)
    axes[0].set_ylabel("窗口准确率（%）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1))
    fig.subplots_adjust(bottom=.20, top=.78, left=.07, right=.99, wspace=.12)
    save(fig, assets, "02_original_metrics", "训练 seed 42；两模型在同一原始窗口上配对。新数据未参与。差值按未四舍五入数值计算。")
    write_csv(tables / "02_original_metrics.csv", list(rows[0]), rows)

    # Five views shown individually, not used as independent training seeds.
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)
    rows = []
    for ax, (key, label) in zip(axes, names.items()):
        d = stress["datasets"][key]
        for model, color, title in [("baseline", OLD, "原 UWB"), ("yaw_model", NEW, "朝向增强 UWB")]:
            xs = [v["view_seed"] for v in d["views"]]
            vals = [v["metrics"][model]["joint_acc"] * 100 for v in d["views"]]
            ax.plot(xs, vals, "o-", color=color, linewidth=2, label=title)
            ax.text(xs[-1] + .2, vals[-1], f"均值 {np.mean(vals):.2f}%", fontsize=11, color=color, va="center")
            for v, pct in zip(d["views"], vals):
                rows.append({"dataset": key, "model": model, "view_seed": v["view_seed"],
                             "joint_accuracy_pct": pct, "windows": d["n_windows"], "clips": d["n_clips"]})
        ax.set_title(f"{label}\n{d['n_windows']:,} 窗口 / {d['n_clips']} 片段")
        ax.set_xticks(xs)
        ax.set_xlabel("角度抽样 seed（不是训练 seed）")
        ax.set_xlim(41.6, 48.3)
        ax.set_ylim(30, 103)
        style(ax)
    axes[0].set_ylabel("联合窗口准确率（%）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1))
    fig.subplots_adjust(bottom=.23, top=.78, left=.07, right=.99, wspace=.12)
    save(fig, assets, "03_yaw_stress", "两个训练 seed 42 模型已冻结。5 视图来自相同原窗口，不代表新增受试者或 5 次独立训练。")
    write_csv(tables / "03_yaw_stress.csv", list(rows[0]), rows)

    # Net change and important per-action changes.
    d = raw["datasets"]["p02_external"]
    paired = d["paired"]
    mat = np.asarray(paired["matrix"])
    assert mat.sum() == d["n_windows"]
    assert paired["fixed_joint_errors"] - paired["new_joint_errors"] == paired["net_joint_errors_removed"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.3), gridspec_kw={"width_ratios": [1, 1.6]})
    bars = axes[0].bar(["错→全对", "全对→错", "净增全对"],
                       [paired[k] for k in ["fixed_joint_errors", "new_joint_errors", "net_joint_errors_removed"]],
                       color=[NEW, RED, "#3C8C85"], width=.6)
    axes[0].bar_label(bars, padding=4)
    axes[0].set_ylim(0, 740)
    axes[0].set_ylabel("窗口数")
    axes[0].set_title("旧 p02：2,959 窗口 / 88 片段")
    chosen = ["ArmCrossing", "Waving", "JumpingJacks"]
    selected = [next(r for r in conditions if r["dataset"] == "p02_external" and r["condition"] == "action" and r["value"] == action) for action in chosen]
    for i, col in enumerate(["baseline_joint", "yaw_joint"]):
        vals = [float(r[col]) * 100 for r in selected]
        bars = axes[1].bar(np.arange(3) + (i - .5) * .35, vals, .35,
                           label=["原 UWB", "朝向增强 UWB"][i], color=[OLD, NEW][i])
        axes[1].bar_label(bars, fmt="%.2f", padding=3, fontsize=11)
    axes[1].set_xticks(np.arange(3), [f"{name}\n{r['windows']} 窗口 / {r['clips']} 片段" for name, r in zip(["胸前交叉", "挥手", "开合跳"], selected)])
    axes[1].set_ylim(0, 112)
    axes[1].set_yticks(range(0, 101, 20))
    axes[1].set_ylabel("联合窗口准确率（%）")
    axes[1].set_title("典型动作：改善与退步并存")
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, ncol=2,
               loc="upper center", bbox_to_anchor=(.73, .97))
    for ax in axes:
        style(ax)
    fig.subplots_adjust(bottom=.23, top=.77, left=.07, right=.99, wspace=.28)
    save(fig, assets, "04_failures", "旧 UWB → 朝向增强 UWB；训练 seed 42。3 秒窗口、0.5 秒步长，窗口流量不是独立事件数。")
    write_csv(tables / "04_p02_action_comparison.csv", list(selected[0]), selected)
    write_csv(tables / "05_p02_error_transitions.csv", ["original_state", *paired["states"]],
              [dict(original_state=state, **dict(zip(paired["states"], row))) for state, row in zip(paired["states"], paired["matrix"])])

    checksums = {p: hashlib.sha256(resolve_path(p).read_bytes()).hexdigest() for p in [RAW, STRESS, CONDITIONS, CONFIRMED]}
    with (out / "sources/input_checksums.json").open("x", encoding="utf-8") as f:
        json.dump({"report_date": "2026-11-23", "sha256": checksums}, f, ensure_ascii=False, indent=2)
    print(f"Generated 4 PNG + 4 PDF figures and 5 CSV tables in {out}")


if __name__ == "__main__":
    main()
