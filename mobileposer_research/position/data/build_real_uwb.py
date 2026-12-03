#!/usr/bin/env python3
"""Build window indices and normalization stats for recorded UWB data.

The raw ``labels.pt`` files already contain model-frame acceleration and
orientation.  This script never injects a synthetic mount rotation and never
replaces the recorded UWB channel.  Splits are clip/group based so overlapping
windows from one recording cannot leak between train and validation.

Usage (from the repository root):

  python experiments/week3_pos_rsb/pos_cls+uwb/dataset/build_real_uwb.py \
      --config experiments/week3_pos_rsb/pos_cls+uwb/configs/real_uwb.yaml
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

import torch

from mobileposer_research.position.data import feat_dim_for_mode, load_config, resolve_path, set_seed
from mobileposer_research.position.data.live import (
    build_live_index,
    check_heading_aug,
    compute_live_norm_stats,
    load_live_clips,
)


def _counts(clips: list, ids: Iterable[int], key: str) -> Dict[str, int]:
    return dict(sorted(Counter(str(clips[int(i)][key]) for i in ids).items()))


def _label_counts(clips: list, index: torch.Tensor) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for seq_i in index[:, 0].tolist():
        clip = clips[int(seq_i)]
        counts[f"{clip['y_watch']}{clip['y_phone']}"] += 1
    names = {"00": "lw_lp", "01": "lw_rp", "10": "rw_lp", "11": "rw_rp"}
    return {names[k]: int(counts.get(k, 0)) for k in names}


def _select_ids(clips: list, groups: Iterable[int]) -> List[int]:
    wanted = {int(g) for g in groups}
    return [i for i, clip in enumerate(clips) if int(clip["group"]) in wanted]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/position/real_uwb.yaml",
    )
    parser.add_argument("--feat-mode", choices=["full", "acc", "ori"], default="full")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and print coverage without writing outputs",
    )
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    set_seed(int(cfg["experiment"]["seed"]))
    data_cfg = cfg["data"]
    if str(data_cfg.get("source", "")).lower() != "real_uwb":
        raise ValueError("build_real_uwb.py requires data.source: real_uwb")
    out_dir = resolve_path(data_cfg["out_dir"])
    if not args.dry_run and out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite populated data cache: {out_dir}")

    raw_root = resolve_path(data_cfg["raw_real_uwb_dir"])
    if not raw_root.exists():
        raise FileNotFoundError(raw_root)
    clips = load_live_clips(raw_root, skip_trial=bool(data_cfg.get("skip_trial", True)))

    expected_fps = float(data_cfg["fps"])
    bad_fps = [c["path"] for c in clips if abs(float(c["fps"]) - expected_fps) > 1e-6]
    if bad_fps:
        raise ValueError(f"{len(bad_fps)} clips do not use fps={expected_fps}: {bad_fps[:3]}")

    train_groups = {int(x) for x in data_cfg["train_groups"]}
    val_groups = {int(x) for x in data_cfg["val_groups"]}
    overlap = train_groups & val_groups
    if overlap:
        raise ValueError(f"train_groups and val_groups overlap: {sorted(overlap)}")
    split_manifest_path = data_cfg.get("split_manifest")
    if split_manifest_path:
        manifest = json.loads(resolve_path(split_manifest_path).read_text(encoding="utf-8"))
        relative = [Path(c["path"]).relative_to(raw_root).as_posix() for c in clips]
        id_by_path = {path: i for i, path in enumerate(relative)}
        expected = set(manifest["clip_order"])
        missing = sorted(expected - set(id_by_path))
        if missing:
            raise FileNotFoundError(
                f"split manifest references {len(missing)} missing clips: {missing[:3]}"
            )
        train_ids = [id_by_path[path] for path in manifest["train_clips"]]
        val_ids = [id_by_path[path] for path in manifest["val_clips"]]
    else:
        train_ids = _select_ids(clips, train_groups)
        val_ids = _select_ids(clips, val_groups)
    if not train_ids or not val_ids:
        raise RuntimeError(
            f"empty split: train_clips={len(train_ids)} val_clips={len(val_ids)}"
        )

    used = set(train_ids) | set(val_ids)
    excluded = [i for i in range(len(clips)) if i not in used]
    train_index, _, train_coverage = build_live_index(
        clips,
        int(data_cfg["window_len"]),
        int(data_cfg["train_stride"]),
        clip_ids=train_ids,
    )
    val_index, _, val_coverage = build_live_index(
        clips,
        int(data_cfg["window_len"]),
        int(data_cfg["test_stride"]),
        clip_ids=val_ids,
    )
    if train_index.shape[0] == 0 or val_index.shape[0] == 0:
        raise RuntimeError(
            f"zero usable windows: train={len(train_index)} val={len(val_index)}"
        )

    use_uwb = bool(data_cfg.get("use_uwb", True))
    heading_aug = check_heading_aug(str(data_cfg.get("heading_aug", "none")))
    dim = feat_dim_for_mode(args.feat_mode, use_uwb=use_uwb)
    if int(data_cfg["input_dim"]) != dim:
        raise ValueError(
            f"config input_dim={data_cfg['input_dim']} but feat_mode={args.feat_mode} "
            f"and use_uwb={use_uwb} require {dim}"
        )

    print(
        f"real UWB clips={len(clips)} train={len(train_ids)} val={len(val_ids)} "
        f"excluded={len(excluded)}"
    )
    print(
        f"windows train={len(train_index)}/{train_coverage['n_windows_possible']} "
        f"val={len(val_index)}/{val_coverage['n_windows_possible']}"
    )
    print(f"train groups={sorted(train_groups)} actions={_counts(clips, train_ids, 'action')}")
    print(f"val groups={sorted(val_groups)} actions={_counts(clips, val_ids, 'action')}")
    print(f"train labels={_label_counts(clips, train_index)}")
    print(f"val labels={_label_counts(clips, val_index)}")

    stats = compute_live_norm_stats(
        clips,
        train_index,
        window_len=int(data_cfg["window_len"]),
        acc_scale=float(data_cfg["acc_scale"]),
        use_uwb=use_uwb,
        feat_mode=args.feat_mode,
        heading_aug=heading_aug,
    )
    print(
        f"norm dim={dim}; UWB mean/std="
        f"{float(stats['mean'][-1]):.4f}/{float(stats['std'][-1]):.4f} m"
        if use_uwb
        else f"norm dim={dim}"
    )
    if args.dry_run:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    clip_dirs = [Path(c["path"]).relative_to(raw_root).as_posix() for c in clips]
    payload = {
        "schema_version": 1,
        "source": "real_uwb",
        "heading_aug": heading_aug,
        "raw_root": str(raw_root),
        "clip_dirs": clip_dirs,
        "train_groups": sorted(train_groups),
        "val_groups": sorted(val_groups),
        "split_manifest": str(split_manifest_path) if split_manifest_path else None,
        "train_clip_ids": train_ids,
        "val_clip_ids": val_ids,
        "excluded_clip_ids": excluded,
        "train_index": train_index,
        "val_index": val_index,
        "train_coverage": train_coverage,
        "val_coverage": val_coverage,
        "train_label_counts": _label_counts(clips, train_index),
        "val_label_counts": _label_counts(clips, val_index),
        "protocol": (
            "Recorded model-frame a_M + R_MS + recorded watch-phone UWB meters; "
            "no synthetic R_BS; clips split by capture group; only fully valid windows."
            + (" Train windows use a fresh shared uniform world-Y yaw per read; "
               "normalization uses exact four-angle uniform-yaw moments; "
               "validation is unrotated." if heading_aug == "uniform_yaw" else "")
        ),
    }
    index_path = out_dir / "real_uwb_index.pt"
    stats_path = out_dir / "norm_stats.pt"
    torch.save(payload, index_path)
    torch.save(
        {
            **stats,
            "input_dim": dim,
            "feat_mode": args.feat_mode,
            "use_uwb": use_uwb,
            "source": "real_uwb",
            "heading_aug": heading_aug,
            "protocol": payload["protocol"],
        },
        stats_path,
    )
    summary = {
        k: v
        for k, v in payload.items()
        if k not in {"train_index", "val_index", "train_coverage", "val_coverage"}
    }
    summary["train_windows"] = int(train_index.shape[0])
    summary["val_windows"] = int(val_index.shape[0])
    summary["train_coverage"] = {
        k: v for k, v in train_coverage.items() if k != "clips"
    }
    summary["val_coverage"] = {
        k: v for k, v in val_coverage.items() if k != "clips"
    }
    (out_dir / "real_uwb_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved {index_path}")
    print(f"saved {stats_path}")


if __name__ == "__main__":
    main()
