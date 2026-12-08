"""Paired raw/phone-flip evaluation of frozen yaw-only and yaw+flip checkpoints."""
from __future__ import annotations

import argparse
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.live import load_live_clip, build_live_index
from mobileposer_research.position.data.phone_augmentation import FLIP_NAMES
from mobileposer_research.position.evaluate import eval_live_windows
from mobileposer_research.position.metrics import eight_class_metrics
from mobileposer_research.position.models import PosClassifier
from mobileposer_research.position.placement import EIGHT_PROTOCOL, check_checkpoint
from tools.eight_phoneflip_cv import AUG_DIR
from tools.eight_subject_cv import digest, save_json
from tools.summarize_eight_position_run import write_csv

KEYS = ("yw", "yp", "pw", "pp")
MEASURES = ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc", "phone_side_acc", "phone_type_acc")


def read(path):
    return json.loads(path.read_text())


def state(pred):
    # 0 correct, 1 phone only, 2 watch only, 3 both (not necessarily mirror).
    return (pred["yp"] != pred["pp"]).astype(int) + 2*(pred["yw"] != pred["pw"])


@torch.no_grad()
def evaluate_fold(fold, device):
    run = resolve_path(fold["run_dir"])
    assert read(run / "verification.json")["status"] == "passed"
    out = run / "robustness"
    if out.exists():
        raise FileExistsError(out)
    split = read(resolve_path(fold["test_split"]))
    clips = [load_live_clip(resolve_path(split["source_root"]) / p, placement_protocol=EIGHT_PROTOCOL)
             for p in split["test_clips"]]
    cfg = load_config(resolve_path(fold["config"]))
    index, meta, coverage = build_live_index(clips, cfg["data"]["window_len"], cfg["data"]["test_stride"])
    save_json(out / "windows.json", {"meta": meta, "coverage": coverage,
        "note": "Same ordered windows for both models and all four views. Hands unchanged. No yaw. Test only; no checkpoint selection."})
    rows, predictions = [], {}
    for variant, config_key, run_key in (("baseline", "baseline_config", "baseline_run_dir"),
                                         ("phoneflip4", "config", "run_dir")):
        model_run = resolve_path(fold[run_key])
        config = load_config(resolve_path(fold[config_key]))
        stats = load_norm_stats(resolve_path(config["data"]["out_dir"]) / "norm_stats.pt")
        checkpoint = model_run / "checkpoints/best_joint_acc.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        check_checkpoint(payload, config)
        model = PosClassifier.from_config(config, evaluation=True).to(device)
        model.load_state_dict(payload["model"])
        raw = read(model_run / f"evaluations/{fold['test_subject']}/metrics_real_live.json")
        for flip, name in enumerate(FLIP_NAMES):
            metrics, pred = eval_live_windows(model, clips, index, meta, config, stats, device,
                batch_size=256, num_workers=0, window_len=config["data"]["window_len"], k_frames=90, phone_flip=flip)
            if flip == 0:
                assert metrics["cm_joint8"] == raw["cm_joint8"], "Raw re-inference differs from primary evaluation"
                assert metrics["n_seq"] == raw["n_seq"]
            else:
                hand = pred["yp"] >= 2
                assert all(np.array_equal(pred[k][hand], predictions[variant, "identity"][k][hand]) for k in KEYS)
            predictions[variant, name] = pred
            dest = out / variant / name
            save_json(dest / "metrics.json", metrics)
            np.savez_compressed(dest / "predictions.npz", **pred)
            subsets = {}
            for subset, mask in (("all", np.ones(len(meta), bool)), ("pocket", pred["yp"] < 2), ("hand", pred["yp"] >= 2)):
                ids = np.flatnonzero(mask)
                sub = eight_class_metrics({k: pred[k][ids] for k in KEYS}, [meta[i] for i in ids], breakdown=False)
                subsets[subset] = sub
                rows.append({"fold": fold["fold"], "test_subject": fold["test_subject"], "model": variant,
                    "view": name, "subset": subset, "windows": sub["n"], "clips": sub["n_seq"],
                    **{k: sub[k] for k in MEASURES}})
            save_json(dest / "subset_metrics.json", subsets)
            print(f"{fold['id']} {variant} {name}: joint={metrics['joint_acc']:.4f}", flush=True)
        save_json(out / variant / "provenance.json", {"config": fold[config_key], "checkpoint_sha256": digest(checkpoint),
            "norm_sha256": digest(resolve_path(config["data"]["out_dir"]) / "norm_stats.pt"), "best_epoch": payload["epoch"]})
        del model
    transitions = {}
    for name in FLIP_NAMES:
        old, new = predictions["baseline", name], predictions["phoneflip4", name]
        assert all(np.array_equal(old[k], new[k]) for k in ("yw", "yp"))
        for subset, mask in (("all", np.ones(len(meta), bool)), ("pocket", old["yp"] < 2), ("hand", old["yp"] >= 2)):
            cm = np.zeros((4, 4), int)
            np.add.at(cm, (state(old)[mask], state(new)[mask]), 1)
            transitions[f"{name}/{subset}"] = {"counts": cm.tolist(),
                "row_rates": np.divide(cm, cm.sum(1, keepdims=True), out=np.zeros((4,4),float), where=cm.sum(1,keepdims=True)>0).tolist(),
                "recovered": int(cm[1:,0].sum()), "regressed": int(cm[0,1:].sum()),
                "unique_clips": len({meta[i]["path"] for i in np.flatnonzero(mask)})}
    save_json(out / "transitions.json", {"row_model": "baseline", "column_model": "phoneflip4",
        "order": ["correct", "phone_only", "watch_only", "both_wrong"], "views": transitions})
    write_csv(out / "metrics.csv", rows)
    save_json(out / "completion.json", {"status": "complete", "n": len(meta), "identity_matches_primary": True,
        "hands_unchanged_across_views": True, "paired_window_order": True})


def summarize(suite):
    root = resolve_path(AUG_DIR)
    out = root / "comparison"
    if out.exists():
        raise FileExistsError(out)
    import csv
    rows, robustness, condition_rows, transitions = [], [], [], []
    for fold in suite["folds"]:
        run = resolve_path(fold["run_dir"])
        assert read(run / "robustness/completion.json")["status"] == "complete"
        with (run / "robustness/metrics.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                robustness.append({k: (int(v) if k in ("fold", "windows", "clips") else
                    float(v) if k in MEASURES else v) for k,v in r.items()})
        for variant, key in (("baseline", "baseline_run_dir"), ("phoneflip4", "run_dir")):
            path = resolve_path(fold[key])
            val = read(path / f"evaluations/{fold['val_subject']}/metrics_real_val.json")
            test = read(path / f"evaluations/{fold['test_subject']}/metrics_real_live.json")
            assert not test["selected_on_this_validation"]
            rows.append({"fold": fold["fold"], "model": variant, "train_subjects": "+".join(fold["train_subjects"]),
                "val_subject": fold["val_subject"], "test_subject": fold["test_subject"],
                "best_epoch": test["checkpoint_epoch"], "val_joint_acc": val["joint_acc"],
                "test_windows": test["n"], "test_clips": test["n_seq"], **{k:test[k] for k in MEASURES}})
            for dimension in ("combo", "action", "clip"):
                for name, item in test["by_" + dimension].items():
                    condition_rows.append({"fold": fold["fold"], "model": variant, "test_subject": fold["test_subject"],
                        "dimension": dimension, "condition": name, "windows": item["n"], "clips": item["n_seq"],
                        **{k:item[k] for k in MEASURES}})
        transitions.append({"fold": fold["fold"], **read(run / "robustness/transitions.json")})
        original = resolve_path(fold["baseline_run_dir"])
        assert set(fold["baseline_file_sha256"]) == {p.relative_to(original).as_posix() for p in original.rglob("*") if p.is_file()}
        assert all(digest(original / p) == sha for p,sha in fold["baseline_file_sha256"].items())
    assert all(digest(resolve_path(p)) == sha for p,sha in suite["source_file_sha256"].items())
    out.mkdir()
    write_csv(out / "fold_metrics.csv", rows)
    write_csv(out / "robustness_metrics.csv", robustness)
    write_csv(out / "test_condition_metrics.csv", condition_rows)
    save_json(out / "paired_transitions.json", transitions)
    aggregate = {}
    for model in ("baseline", "phoneflip4"):
        selected = [r for r in rows if r["model"] == model]
        aggregate[model] = {"subject_equal_weight": {k: float(np.mean([r[k] for r in selected])) for k in MEASURES},
            "pooled": {k: float(np.average([r[k] for r in selected], weights=[r["test_clips" if k=="seq_joint_acc" else "test_windows"] for r in selected])) for k in MEASURES}}
    pocket_views = {}
    for model in ("baseline", "phoneflip4"):
        pocket_views[model] = {view: float(np.mean([r["joint_acc"] for r in robustness if r["model"]==model and r["subset"]=="pocket" and r["view"]==view])) for view in FLIP_NAMES}
    save_json(out / "summary.json", {"aggregate": aggregate, "pocket_subject_equal_weight": pocket_views,
        "raw_files_and_baselines_unchanged": True, "test_windows": sum(r["test_windows"] for r in rows if r["model"]=="baseline"),
        "test_clips": sum(r["test_clips"] for r in rows if r["model"]=="baseline"),
        "limitations": "Single seed, overlapping windows, synthetic rigid orientation flips only; no true remount test. Five fixed subject folds share training people; not independent experiments."})
    fig, axes = plt.subplots(1, 2, figsize=(13,5), layout="constrained")
    for ax, metric, title in zip(axes, ("val_joint_acc", "joint_acc"), ("Original validation", "Original held-out test")):
        for i, (model, label, color) in enumerate((("baseline", "Yaw only", "#8196ab"), ("phoneflip4", "Yaw + pocket flips", "#6254c7"))):
            vals = [100*r[metric] for r in rows if r["model"]==model]
            b=ax.bar(np.arange(5)+(i-.5)*.36, vals, .35, label=label, color=color)
            ax.bar_label(b, fmt="%.1f", padding=2, fontsize=8)
        ax.set(xticks=range(5), xticklabels=[f"F{f['fold']}\n{f['val_subject' if metric=='val_joint_acc' else 'test_subject']}" for f in suite["folds"]], ylim=(0,108), ylabel="Joint accuracy (%)", title=title)
        ax.grid(axis="y",alpha=.2); ax.legend(loc="lower right")
    fig.savefig(out / "raw_accuracy_comparison.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for i,(model,label,color) in enumerate((("baseline","Yaw only","#8196ab"),("phoneflip4","Yaw + pocket flips","#6254c7"))):
        vals=[100*pocket_views[model][v] for v in FLIP_NAMES]
        b=axes[0].bar(np.arange(4)+(i-.5)*.36,vals,.35,label=label,color=color)
        axes[0].bar_label(b,fmt="%.1f",padding=2)
        vals=[100*np.mean([r["joint_acc"] for r in robustness if r["model"]==model and r["subset"]=="pocket" and r["fold"]==f["fold"]]) for f in suite["folds"]]
        b=axes[1].bar(np.arange(5)+(i-.5)*.36,vals,.35,label=label,color=color)
        axes[1].bar_label(b,fmt="%.1f",padding=2,fontsize=9)
    axes[0].set(xticks=range(4),xticklabels=FLIP_NAMES,title="Pocket only: subject-equal average by fixed view")
    axes[1].set(xticks=range(5),xticklabels=[f["test_subject"] for f in suite["folds"]],title="Pocket only: equal average over four views")
    for ax in axes:
        ax.set(ylim=(0,108),ylabel="Joint accuracy (%)"); ax.legend(loc="upper right");ax.grid(axis="y",alpha=.2)
    fig.savefig(out / "pocket_flip_robustness_v2.png",dpi=180);plt.close(fig)
    lines=["# 口袋手机朝向增强：五次训练与配对评测", "", "## 主要结论", "",
        f"原始测试集联合准确率（五个测试人员等权）从 **{aggregate['baseline']['subject_equal_weight']['joint_acc']*100:.2f}%** 变为 **{aggregate['phoneflip4']['subject_equal_weight']['joint_acc']*100:.2f}%**。",
        f"口袋窗口四种固定朝向视图的平均联合准确率从 **{np.mean(list(pocket_views['baseline'].values()))*100:.2f}%** 变为 **{np.mean(list(pocket_views['phoneflip4'].values()))*100:.2f}%**。",
        "这分别衡量原始分布泛化和合成翻转鲁棒性，不能相互替代，也不能把合成翻转表现当作真实重新放置手机的测试结果。", "",
        "## 实验设置", "", "与上一组完全相同的五个人员划分、seed42、60轮、模型和优化参数。每折从头训练，按原始验证集联合准确率选权重，测试集不参与选模。",
        "唯一训练配方变化：保留双设备共同yaw，口袋手机额外按窗口等概率选择 I/Rx(180°)/Ry(180°)/Rz(180°)，整个窗口固定。手持手机不翻转。",
        "手机姿态右乘F：R'=R F；已有加速度是模型坐标系a_M，手机翻转不改变它。共同yaw仍左乘两设备姿态和a_M。UWB与位置标签不变，360°等同原样。",
        "每折训练归一化按新增强分布重新计算；精确矩方法保持每个原始窗口等权，不把口袋窗口重复加权四倍。验证/测试主结果保持原始数据。", "",
        "## 原始数据结果", "", "| 折 | 训练 | 验证/测试 | 最佳轮 旧→新 | 验证联合 旧→新 | 测试联合 旧→新 | 测试变化(pp) |", "|---|---|---|---:|---:|---:|---:|"]
    for f in suite["folds"]:
        a,b=[r for r in rows if r["fold"]==f["fold"]]
        lines.append(f"| {f['fold']} | {'+'.join(f['train_subjects'])} | {f['val_subject']}/{f['test_subject']} | {a['best_epoch']}→{b['best_epoch']} | {a['val_joint_acc']*100:.2f}%→{b['val_joint_acc']*100:.2f}% | {a['joint_acc']*100:.2f}%→{b['joint_acc']*100:.2f}% | {(b['joint_acc']-a['joint_acc'])*100:+.2f} |")
    lines += ["", "![原始验证与测试对比](comparison/raw_accuracy_comparison.png)", "", "| 汇总口径 | 模型 | 手表 | 手机 | 联合 | 片段投票联合 |", "|---|---|---:|---:|---:|---:|"]
    for group,title in (("subject_equal_weight","人员等权"),("pooled","合并测试窗口；投票按片段")):
        for model in ("baseline","phoneflip4"):
            lines.append(f"| {title} | {model} | "+" | ".join(f"{aggregate[model][group][k]*100:.2f}%" for k in MEASURES[:4])+" |")
    lines += ["", "总计28,780个测试窗口、527条有效片段。窗口重叠，不作独立样本显著性检验。五折不是五个seed，也不是所有划分的穷举。", "",
        "## 固定翻转测试", "", "仅翻转口袋手机，手持数据保持原样；两个模型使用完全相同窗口和各自训练归一化。identity重新推理与原始主测评混淆矩阵一致；手持窗口在四个视图中的预测一致。",
        "下表是口袋子集、测试人员等权的联合准确率；四视图平均是同一批窗口的四种变换，不是四倍独立数据。", "", "| 测试视图 | 旧模型 | 新模型 |", "|---|---:|---:|"]
    for v in FLIP_NAMES:
        lines.append(f"| {v} | {pocket_views['baseline'][v]*100:.2f}% | {pocket_views['phoneflip4'][v]*100:.2f}% |")
    lines += ["", "![口袋翻转鲁棒性](comparison/pocket_flip_robustness_v2.png)", "", "## 如何解释与下一步", "",
        "先同时检查原始分布损失和翻转鲁棒性收益，再决定是否采用新权重。不能只报告增强测试平均值。",
        "仅有固定头朝下、屏幕朝内的数据时，原模型可能利用了安装朝向相关线索；新模型需要在这些线索被改变后识别位置。性能变化与这一解释相容，但单seed的本次对照不能证明唯一原因。",
        "如原始准确率下降而翻转性能提升，下一步用真实朝外/头朝上口袋录制验证，预先固定测试方案；再在训练/验证集比较较低增强概率或其他不变性方法。不要根据本次测试人员得分反复调参后仍称其为未见测试集。",
        "数学翻转假设测量点不移动，不能模拟手机滑动、杠杆臂变化或UWB遮挡。归一化随增强重新计算，属于本次训练配方的一部分。本实验两组都使用UWB，不能回答UWB本身是否有增益。",
        "联合准确率定义为两个位置同时正确，因此必然不超过手表或手机单项准确率；joint低于phone不是融合失败的证据。", "",
        "## 产物与复现", "", "每折：checkpoints、logs、evaluations、summary（曲线、混淆矩阵、CSV）、source_snapshot.tar.gz、verification.json；robustness内保存固定视图指标、逐窗口预测、窗口路径/起点和错误转移矩阵。",
        "comparison/fold_metrics.csv 为主评测，robustness_metrics.csv 含各折/视图/口袋和手持子集，test_condition_metrics.csv 含动作、佩戴和片段分层。paired_transitions.json 为旧→新逐窗口四状态转移。",
        "原始数据和所有旧模型文件经SHA256复核未改动。增强在线按窗口生成，不复制成新的原始片段；缓存保存独立索引、归一化及增强说明。",
        f"缓存：`data/processed/position/eight_max3m_subject_cv_yaw_phoneflip4_s42_v1/`。",
        "第四折训练已完成60轮，执行器在进入评测前退出143；保留原权重和日志，仅恢复评测，见该折evaluation_recovery.json。",
        "复现入口：`python -m tools.eight_phoneflip_cv prepare`（仅全新路径）；`python -m tools.eight_phoneflip_cv run --fold N --device cuda:G`；`python -m tools.compare_eight_phoneflip_cv evaluate --fold N --device cuda:G`；`python -m tools.compare_eight_phoneflip_cv summarize`。现有产物禁止覆盖，重跑须新版本路径。", ""]
    with (root / "README.md").open("x") as f:
        f.write("\n".join(lines))
    save_json(root / "completion.json", {"status":"complete", "folds":5, "epochs_per_fold":60,
        "paired_robustness_evaluation":True, "baseline_files_unchanged":True, "source_files_unchanged":True})
    print(json.dumps(aggregate,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("evaluate","summarize"))
    parser.add_argument("--fold",type=int,choices=range(1,6))
    parser.add_argument("--device",default="cuda:3")
    args=parser.parse_args()
    suite=read(resolve_path(AUG_DIR)/"suite_manifest.json")
    if args.command=="evaluate":
        evaluate_fold(next(f for f in suite["folds"] if f["fold"]==args.fold),torch.device(args.device))
    else:
        summarize(suite)


if __name__=="__main__":
    main()
