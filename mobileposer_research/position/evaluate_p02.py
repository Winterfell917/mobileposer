#!/usr/bin/env python3
"""Evaluate frozen real-data checkpoints on the external p02 subject."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from mobileposer_research.position.analysis.multiseed import SEEDS, config_path
from mobileposer_research.position.data import load_config, load_norm_stats, resolve_path
from mobileposer_research.position.data.live import build_live_index, load_live_clips
from mobileposer_research.position.evaluate import eval_live_windows, live_group_breakdown, metrics_from_pred, sequence_majority_vote
from mobileposer_research.position.evaluate_real import audit_clips
from mobileposer_research.position.models import PosClassifier

DEFAULT_DATA = Path("data/raw/real_uwb/p02/test_p02")
DEFAULT_OUT = Path("analyses/position-p02-external-test")
COMBOS = ("LW+LP", "LW+RP", "RW+LP", "RW+RP")
ERROR_STATES = ("correct", "phone_only", "watch_only", "both_wrong")


def error_state(pred: dict) -> np.ndarray:
    """0 correct, 1 phone-only, 2 watch-only, 3 both heads wrong."""
    return (2 * (pred["yw"] != pred["pw"]).astype(np.int8)
            + (pred["yp"] != pred["pp"]).astype(np.int8))


def error_counts(states: np.ndarray) -> dict:
    counts = np.bincount(states, minlength=4)
    n = int(len(states))
    n_errors = n - int(counts[0])
    return {
        "n_windows": n,
        "n_errors": n_errors,
        "counts": {name: int(counts[i]) for i, name in enumerate(ERROR_STATES)},
        "pct_all": {name: float(100 * counts[i] / n) for i, name in enumerate(ERROR_STATES)},
        "pct_errors": {
            name: float(100 * counts[i] / n_errors) if n_errors else 0.0
            for i, name in enumerate(ERROR_STATES) if i != 0
        },
    }


def paired_error_analysis(imu: np.ndarray, uwb: np.ndarray) -> dict:
    """Rows are IMU-only states; columns are IMU+UWB states on identical windows."""
    if imu.shape != uwb.shape:
        raise ValueError("IMU and UWB error-state arrays have different shapes")
    matrix = np.bincount(4 * imu + uwb, minlength=16).reshape(4, 4)
    if int(matrix.sum()) != len(imu):
        raise RuntimeError("paired error transition matrix does not cover every window")
    return {
        "states": list(ERROR_STATES),
        "matrix": matrix.tolist(),
        "imu_only": error_counts(imu),
        "imu_plus_uwb": error_counts(uwb),
        "fixed_joint_errors": int(matrix[1:, 0].sum()),
        "new_joint_errors": int(matrix[0, 1:].sum()),
        "net_joint_errors_removed": int(matrix[1:, 0].sum() - matrix[0, 1:].sum()),
    }


def evaluate(seed: int, mode: str, clips: list, index: torch.Tensor,
             meta: list, device: torch.device) -> tuple[dict, dict]:
    cfg = load_config(config_path(seed, mode))
    pack_path = resolve_path(cfg["data"]["out_dir"]) / "real_uwb_index.pt"
    training_pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if any("/p02/" in f"/{path}/" for path in training_pack["clip_dirs"]):
        raise RuntimeError(f"p02 appeared in training index: {pack_path}")
    stats = load_norm_stats(resolve_path(cfg["data"]["out_dir"]) / "norm_stats.pt")
    checkpoint = resolve_path(cfg["eval"]["checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = PosClassifier(
        n_input=int(cfg["data"]["input_dim"]),
        n_hidden=int(cfg["model"]["n_hidden"]),
        n_lstm_layers=int(cfg["model"]["n_lstm_layers"]),
        bidirectional=bool(cfg["model"]["bidirectional"]),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(payload["model"])
    metrics, pred = eval_live_windows(
        model, clips, index, meta, cfg, stats, device,
        int(cfg["eval"]["batch_size"]), 0,
        int(cfg["data"]["window_len"]), 30,
    )
    metrics["by_facing"] = live_group_breakdown(
        meta, pred, "phone_facing", float(cfg["data"]["fps"]), 30
    )
    train_actions = {Path(training_pack["clip_dirs"][i]).parts[0]
                     for i in training_pack["train_clip_ids"]}
    metrics["train_actions"] = sorted(train_actions)
    metrics["by_action_novelty"] = {}
    for name, seen in (("seen", True), ("unseen", False)):
        selected = np.asarray([i for i, item in enumerate(meta)
                               if (item["action"] in train_actions) == seen], dtype=np.int64)
        if len(selected) == 0:
            continue
        subset = {key: pred[key][selected] for key in ("yw", "yp", "pw", "pp")}
        subset["n"] = len(selected)
        score = metrics_from_pred(subset)
        score.update(sequence_majority_vote(
            [meta[i] for i in selected], subset["yw"], subset["yp"],
            subset["pw"], subset["pp"], "test"))
        metrics["by_action_novelty"][name] = score
    metrics.update({
        "subject": "p02", "split": "independent_external_test",
        "seed": seed, "mode": mode, "checkpoint": str(checkpoint),
        "checkpoint_epoch": int(payload["epoch"]),
        "selected_on_this_test": False,
        "training_index": str(pack_path),
        "training_clip_count": len(training_pack["train_clip_ids"]),
        "training_p02_clip_count": 0,
    })
    return metrics, pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = resolve_path(args.data)
    out = resolve_path(args.output_dir)
    clips = load_live_clips(data)
    manifest_path = data / "audit_report.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        included = {item["sequence"] for item in manifest["included"]}
        actual = {str(Path(clip["path"]).relative_to(data)) for clip in clips}
        if included != actual:
            raise RuntimeError(
                f"test_p02 export does not match audit_report.json: "
                f"missing={sorted(included - actual)[:5]}, extra={sorted(actual - included)[:5]}"
            )
    out.mkdir(parents=True, exist_ok=True)
    audit = audit_clips([Path(clip["path"]) for clip in clips])
    (out / "protocol_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    if audit["n_errors"]:
        raise RuntimeError(f"p02 protocol audit failed: {audit['errors'][:5]}")

    index, meta, coverage = build_live_index(clips, 90, 15)
    if len(index) == 0:
        raise RuntimeError("no valid paired IMU+UWB windows")
    motion_clips = []
    uwb_valid_frame_counts = []
    for clip in clips:
        lab = torch.load(Path(clip["path"]) / "labels.pt", map_location="cpu", weights_only=False)
        uwb_valid_frame_counts.append(int(lab["uwb_valid"].bool().any(-1).sum()))
        finite = (torch.isfinite(clip["acc_w"]).all(-1)
                  & torch.isfinite(clip["acc_p"]).all(-1)
                  & torch.isfinite(clip["ori_w"]).flatten(1).all(-1)
                  & torch.isfinite(clip["ori_p"]).flatten(1).all(-1))
        motion_clips.append({**clip, "valid": lab["motion_valid"].bool().all(-1) & finite})
    motion_index, motion_meta, motion_coverage = build_live_index(motion_clips, 90, 15)
    combo_counts = Counter(COMBOS[2 * m["y_watch"] + m["y_phone"]] for m in meta)
    clip_combo_counts = Counter(COMBOS[2 * c["y_watch"] + c["y_phone"]] for c in clips)
    valid_clip_ids = {int(row[0]) for row in index.tolist()}
    valid_clip_combo_counts = Counter(
        COMBOS[2 * clips[i]["y_watch"] + clips[i]["y_phone"]] for i in valid_clip_ids
    )
    dataset = {
        "subject": "p02", "root": str(data), "n_clips": len(clips),
        "n_clips_with_valid_windows": len(valid_clip_ids),
        "n_windows_possible": coverage["n_windows_possible"],
        "n_windows_valid": len(index), "n_windows_dropped": coverage["n_windows_dropped"],
        "n_motion_only_windows_valid": len(motion_index),
        "n_motion_only_clips_valid": sum(c["n_windows_kept"] > 0 for c in motion_coverage["clips"]),
        "n_clips_zero_uwb_valid_frames": sum(n == 0 for n in uwb_valid_frame_counts),
        "window_len": 90, "stride": 15, "fps": 30,
        "valid_window_combo_counts": {c: combo_counts[c] for c in COMBOS},
        "motion_only_window_combo_counts": {
            c: sum(COMBOS[2*m["y_watch"]+m["y_phone"]] == c for m in motion_meta)
            for c in COMBOS},
        "all_clip_combo_counts": {c: clip_combo_counts[c] for c in COMBOS},
        "valid_clip_combo_counts": {c: valid_clip_combo_counts[c] for c in COMBOS},
        "all_clip_action_counts": dict(sorted(Counter(c["action"] for c in clips).items())),
        "valid_window_action_counts": dict(sorted(Counter(m["action"] for m in meta).items())),
        "valid_window_facing_counts": dict(sorted(Counter(m["phone_facing"] for m in meta).items())),
        "clips": [
            {"path": str(Path(c["path"]).relative_to(data)),
             "action": c["action"], "combo": COMBOS[2*c["y_watch"]+c["y_phone"]],
             "facing": c["phone_facing"], "n_windows_valid": coverage["clips"][i]["n_windows_kept"],
             "n_uwb_valid_frames": uwb_valid_frame_counts[i],
             "n_windows_possible": coverage["clips"][i]["n_windows"]}
            for i, c in enumerate(clips)
        ],
    }
    (out / "dataset_summary.json").write_text(json.dumps(dataset, indent=2, ensure_ascii=False))

    device = torch.device(args.device)
    rows = []
    full_imu_rows = []
    pair_transitions = {}
    error_by_seed = {}
    error_rows = []
    for seed in SEEDS:
        preds = {}
        for mode in ("imu", "uwb"):
            metrics, pred = evaluate(seed, mode, clips, index, meta, device)
            state_stats = error_counts(error_state(pred))
            metrics["error_states"] = state_stats
            (out / f"metrics_{mode}_seed{seed}.json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False))
            preds[mode] = pred
            for state in ERROR_STATES:
                error_rows.append({
                    "seed": seed, "mode": mode, "state": state,
                    "count": state_stats["counts"][state],
                    "pct_all": state_stats["pct_all"][state],
                    "pct_errors": state_stats["pct_errors"].get(state),
                })
            observed = list(metrics["by_combo"].values())
            rows.append({
                "seed": seed, "mode": mode, "checkpoint_epoch": metrics["checkpoint_epoch"],
                "n_windows": metrics["n"], "n_sequences": metrics["n_seq"],
                **{key: metrics[key] for key in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")},
                **{f"joint_{combo}": metrics["by_combo"].get(combo, {}).get("joint_acc")
                   for combo in COMBOS},
                "observed_combo_macro_joint": float(np.mean([m["joint_acc"] for m in observed])),
            })
        full_metrics, _ = evaluate(seed, "imu", clips, motion_index, motion_meta, device)
        full_metrics["window_policy"] = "motion_valid_only; UWB validity is not required"
        (out / f"metrics_imu_all_motion_seed{seed}.json").write_text(
            json.dumps(full_metrics, indent=2, ensure_ascii=False))
        full_imu_rows.append({
            "seed": seed, "mode": "imu_all_motion",
            "n_windows": full_metrics["n"], "n_sequences": full_metrics["n_seq"],
            **{key: full_metrics[key] for key in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")},
            **{f"joint_{combo}": full_metrics["by_combo"].get(combo, {}).get("joint_acc")
               for combo in COMBOS},
            "observed_combo_macro_joint": float(np.mean([
                m["joint_acc"] for m in full_metrics["by_combo"].values()])),
        })
        a, b = preds["imu"], preds["uwb"]
        for key in ("yw", "yp"):
            if not np.array_equal(a[key], b[key]):
                raise RuntimeError(f"seed {seed}: IMU/UWB labels differ")
        imu_state, uwb_state = error_state(a), error_state(b)
        # Persist identities and predictions so regressions can be located in
        # recordings, and future summaries do not need another inference run.
        with (out / f"window_predictions_seed{seed}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            fields = ["seed", "clip_path", "action", "combo", "phone_facing",
                      "start_frame", "start_s", "end_s", "imu_prediction",
                      "uwb_prediction", "imu_state", "uwb_state"]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for i, item in enumerate(meta):
                writer.writerow({
                    "seed": seed,
                    "clip_path": Path(item["path"]).relative_to(data).as_posix(),
                    "action": item["action"],
                    "combo": COMBOS[2 * item["y_watch"] + item["y_phone"]],
                    "phone_facing": item["phone_facing"],
                    "start_frame": item["start"],
                    "start_s": item["start"] / 30,
                    "end_s": (item["start"] + 90) / 30,
                    "imu_prediction": COMBOS[2 * int(a["pw"][i]) + int(a["pp"][i])],
                    "uwb_prediction": COMBOS[2 * int(b["pw"][i]) + int(b["pp"][i])],
                    "imu_state": int(imu_state[i]), "uwb_state": int(uwb_state[i]),
                })
        error_by_seed[str(seed)] = paired_error_analysis(imu_state, uwb_state)
        error_by_seed[str(seed)]["by_combo"] = {}
        for combo in COMBOS:
            mask = np.asarray([
                COMBOS[2 * item["y_watch"] + item["y_phone"]] == combo
                for item in meta
            ], dtype=bool)
            error_by_seed[str(seed)]["by_combo"][combo] = paired_error_analysis(
                imu_state[mask], uwb_state[mask]
            )
        correct_imu = (a["yw"] == a["pw"]) & (a["yp"] == a["pp"])
        correct_uwb = (b["yw"] == b["pw"]) & (b["yp"] == b["pp"])
        pair_transitions[str(seed)] = {
            "both_correct": int((correct_imu & correct_uwb).sum()),
            "imu_wrong_uwb_correct": int((~correct_imu & correct_uwb).sum()),
            "imu_correct_uwb_wrong": int((correct_imu & ~correct_uwb).sum()),
            "both_wrong": int((~correct_imu & ~correct_uwb).sum()),
        }
    summary = {"dataset": dataset, "runs": rows, "imu_all_motion_runs": full_imu_rows,
               "pair_transitions": pair_transitions,
               "error_analysis": {
                   "denominator": f"same {len(index)} complete IMU+UWB windows for both models",
                   "states": list(ERROR_STATES),
                   "by_seed": error_by_seed,
               },
               "mean_seed_delta": {
                   key: float(np.mean([rows[2*i+1][key] - rows[2*i][key] for i in range(3)]))
                   for key in ("watch_acc", "phone_acc", "joint_acc", "seq_joint_acc")},
               "test_selected_checkpoint": False,
               "note": "External p02 test; paired complete-window subset is shared by IMU and UWB models. "
                       "IMU-all-motion uses a different denominator."}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "imu_all_motion_runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(full_imu_rows[0]))
        writer.writeheader()
        writer.writerows(full_imu_rows)
    with (out / "error_state_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(error_rows[0]))
        writer.writeheader()
        writer.writerows(error_rows)
    from mobileposer_research.position.analysis.p02_transitions import write_report
    write_report(out)
    print("audit errors", audit["n_errors"])
    print("valid windows", len(index), "of", coverage["n_windows_possible"])
    for row in rows:
        print(row["seed"], row["mode"], row["n_windows"], row["n_sequences"],
              f"watch={row['watch_acc']:.4f} phone={row['phone_acc']:.4f} "
              f"joint={row['joint_acc']:.4f} seq={row['seq_joint_acc']:.4f}")
    for row in full_imu_rows:
        print(row["seed"], "imu_all_motion", row["n_windows"], row["n_sequences"],
              f"joint={row['joint_acc']:.4f} seq={row['seq_joint_acc']:.4f}")
    print("saved", out)


if __name__ == "__main__":
    main()
