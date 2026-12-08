"""Verify and summarize completed subject folds without selecting models by test score."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from mobileposer_research.common.paths import resolve_path
from tools.eight_subject_cv import FAMILY_DIR, digest, save_json
from tools.summarize_eight_position_run import write_csv


def main():
    root = resolve_path(".")
    family = resolve_path(FAMILY_DIR)
    suite = json.loads((family / "suite_manifest.json").read_text())
    out = family / "comparison"
    if out.exists():
        raise FileExistsError(out)
    original = resolve_path(suite["baseline_original_run"])
    assert all(digest(original / p) == sha for p, sha in suite["baseline_file_sha256"].items())
    assert {p.relative_to(original).as_posix() for p in original.rglob("*") if p.is_file()} == set(suite["baseline_file_sha256"])
    rows, conditions, models, seen_paths = [], [], [], set()
    for fold in suite["folds"]:
        run = resolve_path(fold["run_dir"])
        verification = json.loads((run / "verification.json").read_text())
        assert verification["status"] == "passed"
        cfg = yaml.safe_load(resolve_path(fold["config"]).read_text())
        index = torch.load(resolve_path(cfg["data"]["out_dir"]) / "real_uwb_index.pt", map_location="cpu", weights_only=False)
        val = json.loads((run / f"evaluations/{fold['val_subject']}/metrics_real_val.json").read_text())
        test = json.loads((run / f"evaluations/{fold['test_subject']}/metrics_real_live.json").read_text())
        assert test["selected_on_this_validation"] is False
        assert val["checkpoint_epoch"] == test["checkpoint_epoch"]
        paths = set(test["by_clip"])
        assert not paths & seen_paths
        seen_paths |= paths
        rows.append({"fold": fold["fold"], "train_subjects": "+".join(fold["train_subjects"]),
                     "validation_subject": fold["val_subject"], "test_subject": fold["test_subject"],
                     "train_clips": len(index["train_clip_ids"]), "train_windows": len(index["train_index"]),
                     "validation_windows": val["n"], "test_windows": test["n"], "test_clips": test["n_seq"],
                     "best_epoch": test["checkpoint_epoch"], "validation_joint_acc": val["joint_acc"],
                     **{f"test_{k}": test[k] for k in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc",
                         "phone_side_acc", "phone_type_acc")},
                     "test_macro_class_recall": float(np.mean(test["joint_recall"]))})
        models.append(test)
        for dimension in ("combo", "action", "clip"):
            for name, item in test["by_" + dimension].items():
                conditions.append({"fold": fold["fold"], "test_subject": fold["test_subject"],
                    "dimension": dimension, "condition": name, "windows": item["n"], "clips": item["n_seq"],
                    **{k: item[k] for k in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")}})
    assert len(rows) == 5 and sum(m["n"] for m in models) == 28780
    assert len(seen_paths) == 527
    out.mkdir()
    write_csv(out / "fold_metrics.csv", rows)
    write_csv(out / "test_condition_metrics.csv", conditions)
    measures = ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc", "phone_side_acc", "phone_type_acc")
    macro = {key: {"mean": float(np.mean([m[key] for m in models])),
                   "sample_std": float(np.std([m[key] for m in models], ddof=1)),
                   "min": min(m[key] for m in models), "max": max(m[key] for m in models)} for key in measures}
    pooled = {key: sum(m[key] * m["n"] for m in models) / sum(m["n"] for m in models)
              for key in measures if key != "seq_joint_acc"}
    pooled["seq_joint_acc"] = sum(m["seq_joint_acc"] * m["n_seq"] for m in models) / sum(m["n_seq"] for m in models)
    cm = np.sum([m["cm_joint8"] for m in models], axis=0)
    classes = models[0]["joint_classes"]
    write_csv(out / "out_of_fold_joint_confusion_counts.csv", [
        {"true_class": name, **dict(zip(classes, map(int, cm[i])))} for i, name in enumerate(classes)])
    labels = [f"Fold {r['fold']}\nTest {r['test_subject']}" for r in rows]
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    x = np.arange(5)
    for i, (metric, title, color) in enumerate((("watch_acc", "Watch", "#678a9e"),
          ("phone_acc", "Phone", "#658445"), ("joint_acc", "Joint", "#6250ba"))):
        values = [100 * r[f"test_{metric}"] for r in rows]
        bars = ax.bar(x + (i - 1) * .25, values, width=.24, label=title, color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 108), ylabel="Held-out test accuracy (%)",
           title="Five subject folds | 3 train, 1 validation, 1 test | seed 42")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=.2)
    fig.savefig(out / "test_accuracy_by_fold.png", dpi=180); plt.close(fig)
    values = np.asarray([m["joint_recall"] for m in models]) * 100
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    im = ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    ax.set(xticks=range(8), xticklabels=classes, yticks=range(5),
           yticklabels=[r["test_subject"] for r in rows], xlabel="True placement combination",
           ylabel="Held-out subject", title="Test joint recall by subject and placement (%)")
    for i in range(5):
        for j in range(8):
            ax.text(j, i, f"{values[i,j]:.1f}", ha="center", va="center",
                    color="white" if values[i,j] > 55 else "black")
    fig.colorbar(im, ax=ax, label="Recall (%)")
    fig.savefig(out / "test_placement_recall.png", dpi=180); plt.close(fig)
    summary = {"folds": rows, "subject_equal_weight": macro, "pooled_out_of_fold": pooled,
        "test_windows": sum(m["n"] for m in models), "test_clips_with_windows": len(seen_paths),
        "baseline_all_files_unchanged": True,
        "interpretation": "Descriptive fixed cyclic subject CV, not 20 ordered train/val/test splits or full nested CV. Training subsets differ in size. Single seed; fold models share training people. No independent-window confidence interval or test-based model selection."}
    save_json(out / "summary.json", summary)
    report = ["# 八组合清洗数据：五折跨受试者训练评测（2026-12-06）", "",
        f"已完成5折评测：第一折复用2026-12-05的训练，新增4次从头训练。每折3人训练、1人验证、1人测试，",
        "各受试者各充当一次验证和一次测试。固定seed42、60轮、模型结构、学习率及清洗规则，",
        "仅训练窗口做共同yaw增强，每折独立从训练人员计算归一化。按各折验证联合准确率选择权重。", "",
        f"**测试联合准确率按人员等权平均为{macro['joint_acc']['mean']*100:.2f}%，折间样本标准差{macro['joint_acc']['sample_std']*100:.2f}个百分点；",
        f"范围{macro['joint_acc']['min']*100:.2f}%–{macro['joint_acc']['max']*100:.2f}%。**", "",
        "## 划分与结果", "", "| 折 | 训练人员 | 验证 | 测试 | 训练窗口 | 验证窗口 | 测试窗口 | 最佳轮 | 验证联合 | 测试联合 | 测试投票 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        report.append(f"| {r['fold']} | {r['train_subjects']} | {r['validation_subject']} | {r['test_subject']} | {r['train_windows']:,} | {r['validation_windows']:,} | {r['test_windows']:,} | {r['best_epoch']} | {r['validation_joint_acc']*100:.2f}% | {r['test_joint_acc']*100:.2f}% | {r['test_seq_joint_acc']*100:.2f}% |")
    report += ["", "第一折与第一次训练完全相同，未重新挑选权重或覆盖原结果。其余折均完成60轮后，仅用对应验证人员选权重。", "",
        "| 汇总口径 | 手表 | 手机 | 联合 | 片段投票联合 |", "|---|---:|---:|---:|---:|",
        "| 人员等权平均 | " + " | ".join(f"{macro[k]['mean']*100:.2f}%" for k in measures[:4]) + " |",
        "| 所有折测试窗口合并（投票按片段） | " + " | ".join(f"{pooled[k]*100:.2f}%" for k in measures[:4]) + " |", "",
        "合并测试包含28,780个有效窗口、527条有窗口片段，每条片段只在对应人员的测试折计入一次。",
        "原始清洗版保留528条片段文件；p04有1条无完整有效窗口，不计入投票分母。", "",
        f"![各折测试准确率](../{FAMILY_DIR}/comparison/test_accuracy_by_fold.png)", "",
        f"![各人员各佩戴方式召回率](../{FAMILY_DIR}/comparison/test_placement_recall.png)", "",
        "## 怎样解释", "",
        "- 这是按人员隔离的5折轮换，回答成绩对人员划分是否敏感；没有随机切分相邻重叠窗口。",
        "- 不是枚举所有20种有序验证/测试人员配对，也不是完整嵌套交叉验证。固定seed无法回答随机种子敏感性。",
        "- 各人录制量不同，各折训练窗口数不同；变化同时包含训练人员、验证人员、测试人员及训练样本量的影响，不能仅归因某一人。",
        "- 每折训练、验证、测试人员和片段互不重叠，测试人员不参与该折归一化、训练或权重选择。跨折复用人员是交叉验证定义，不是折内泄漏。",
        "- 原p05在其他折可参与训练或验证，因此本套属于开发阶段的交叉验证；继续根据这些结果改方法后，应另留新人员做最终外部测试。",
        "- 折间标准差只是描述差异，折间共享训练数据且窗口重叠，不能把窗口数当独立样本数计算狭窄置信区间。",
        "- 本套全部为IMU+UWB，没有新增IMU-only或未清洗对照，不能据此宣称UWB或清洗带来多少增益。",
        "- 协议审核错误为零，但仍保留共同网格缺少逐帧原生IMU时间戳的警告；不能保证残余时延为零或每个测距都物理准确。", "",
        "## 产物目录", "", f"统一目录：`{FAMILY_DIR}/`。", "",
        "`fold01_val-p04_test-p05`为指向第一次训练目录的相对符号链接，原路径和文件哈希均未变化；",
        "其余`fold02`至`fold05`为独立实体目录。每折包含配置快照、来源哈希和代码快照、checkpoints、",
        "logs/train_log.csv、evaluations/<受试者>、summary混淆图与曲线、verification.json。", "",
        f"- [汇总CSV](../{FAMILY_DIR}/comparison/fold_metrics.csv)",
        f"- [按组合、动作、片段的测试明细](../{FAMILY_DIR}/comparison/test_condition_metrics.csv)",
        f"- [机器可读汇总](../{FAMILY_DIR}/comparison/summary.json)",
        f"- [实验清单](../{FAMILY_DIR}/suite_manifest.json)", "",
        "脚本：`python -m tools.eight_subject_cv prepare`生成冻结划分和独立配置；",
        "`python -m tools.eight_subject_cv run --fold 2 --device cuda:2`构建、训练、评测一折；",
        "`python -m tools.summarize_eight_subject_cv`核验并汇总。已有目录拒绝覆盖，重做需要新版本身份。", ""]
    report_path = root / "docs/eight_class_subject_cv_2026-12-06.md"
    with report_path.open("x") as f:
        f.write("\n".join(report))
    save_json(family / "completion.json", {"status": "complete", "baseline_unchanged": True,
        "folds_completed": 5, "new_trainings": 4, "report": report_path.relative_to(root).as_posix(),
        "comparison": f"{FAMILY_DIR}/comparison/summary.json"})
    print(json.dumps({"folds": rows, "subject_equal_weight": macro, "pooled": pooled}, indent=2))


if __name__ == "__main__":
    main()
