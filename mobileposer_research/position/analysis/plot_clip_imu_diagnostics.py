"""Plot p02 IMU window time series against matched p01 training distributions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import torch

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import build_live_index, load_live_clip


COMBOS = ["LW+LP", "LW+RP", "RW+LP", "RW+RP"]
CLIPS = [
    ("Boxing/rw_lp/g01_screen_in", "16_Boxing_右腕左袋朝内_IMU时序与训练分布"),
    ("Sitting/lw_lp/g01_screen_in", "17_Sitting_左腕左袋朝内_IMU时序与训练分布"),
    ("ArmCrossing/rw_rp/g01_screen_out", "18_ArmCrossing_右腕右袋朝外_IMU时序与训练分布"),
    ("Waving/lw_lp/g01_screen_out", "19_Waving_左腕左袋朝外_IMU时序与训练分布"),
]
STATE_STYLE = {
    (0, 1): ("回退：全对→仅手机错", "#E76F51"),
    (1, 0): ("修复：仅手机错→全对", "#2A9D8F"),
    (1, 1): ("持续：仅手机错→仅手机错", "#8D99AE"),
    (0, 0): ("保持全对", "#457B9D"),
}
METRICS = [
    ("phone_acc", "手机加速度强度", "m/s²", "#3465A4"),
    ("phone_rot", "手机朝向变化速度", "°/s", "#7B2CBF"),
    ("watch_acc", "手表加速度强度", "m/s²", "#D17A22"),
    ("watch_rot", "手表朝向变化速度", "°/s", "#2A9D6F"),
]


def combo_of(clip: dict) -> str:
    return COMBOS[2 * int(clip["y_watch"]) + int(clip["y_phone"])]


def angular_speed_deg_s(rotation: torch.Tensor, fps: float) -> np.ndarray:
    r = rotation.detach().cpu().numpy()
    delta = np.einsum("tji,tjk->tik", r[:-1], r[1:])
    cosine = np.clip((np.trace(delta, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    speed = np.degrees(np.arccos(cosine)) * float(fps)
    return np.concatenate(([np.nan], speed))


def frame_features(clip: dict) -> dict[str, np.ndarray]:
    fps = float(clip["fps"])
    return {
        "phone_acc": np.linalg.norm(clip["acc_p"].detach().cpu().numpy(), axis=1),
        "phone_rot": angular_speed_deg_s(clip["ori_p"], fps),
        "watch_acc": np.linalg.norm(clip["acc_w"].detach().cpu().numpy(), axis=1),
        "watch_rot": angular_speed_deg_s(clip["ori_w"], fps),
    }


def summarize_windows(clip: dict, starts: list[int], clip_path: str) -> pd.DataFrame:
    feature = frame_features(clip)
    rows = []
    for start in starts:
        row = {"clip_path": clip_path, "start_frame": int(start)}
        for name in feature:
            values = feature[name][start : start + 90]
            row[f"{name}_mean"] = float(np.nanmean(values))
            row[f"{name}_std"] = float(np.nanstd(values))
        rows.append(row)
    return pd.DataFrame(rows)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    x, w = values[order], weights[order]
    cumulative = np.cumsum(w) - 0.5 * w
    cumulative /= w.sum()
    return float(np.interp(q, cumulative, x))


def matched_reference(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    weights = 1.0 / frame.groupby("clip_path")["clip_path"].transform("size").to_numpy()
    result = {}
    for name, _, _, _ in METRICS:
        values = frame[f"{name}_mean"].to_numpy()
        finite = np.isfinite(values) & np.isfinite(weights)
        result[name] = {
            "q05": weighted_quantile(values[finite], weights[finite], 0.05),
            "median": weighted_quantile(values[finite], weights[finite], 0.50),
            "q95": weighted_quantile(values[finite], weights[finite], 0.95),
        }
    return result


def contiguous_spans(frame: pd.DataFrame):
    states = list(zip(frame["imu_state"].astype(int), frame["uwb_state"].astype(int)))
    starts, ends = frame["start_s"].to_numpy(), frame["end_s"].to_numpy()
    begin = 0
    for index in range(1, len(states) + 1):
        if index == len(states) or states[index] != states[begin]:
            yield starts[begin], ends[index - 1], states[begin]
            begin = index


def draw(frame: pd.DataFrame, reference: dict, output: Path, overwrite: bool) -> None:
    targets = [output.with_suffix(".png"), output.with_suffix(".svg")]
    if not overwrite and any(path.exists() for path in targets):
        raise FileExistsError(f"Refusing to overwrite existing figure: {output}")
    center = (frame["start_s"] + frame["end_s"]) / 2.0
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True)
    for ax, (name, label, unit, color) in zip(axes, METRICS):
        for start, end, state in contiguous_spans(frame):
            _, shade = STATE_STYLE.get(state, (str(state), "#BBBBBB"))
            ax.axvspan(start, end, color=shade, alpha=0.12)
        ref = reference[name]
        ax.axhspan(ref["q05"], ref["q95"], color="#90BE6D", alpha=0.20, label="匹配p01训练窗口5%–95%范围")
        ax.axhline(ref["median"], color="#4F772D", lw=1.7, ls="--", label="匹配p01训练窗口中位数")
        mean = frame[f"{name}_mean"].to_numpy()
        std = frame[f"{name}_std"].to_numpy()
        ax.plot(center, mean, color=color, lw=2.3, label="p02窗口均值")
        ax.fill_between(center, np.maximum(0, mean - std), mean + std, color=color, alpha=0.18, label="p02窗口均值±窗口内标准差")
        ax.set_ylabel(f"{label}\n（{unit}）")
        ax.grid(axis="y", color="#E5E5E5", lw=0.8)
        ax.legend(loc="upper right", ncol=2, fontsize=9, frameon=False)
    axes[-1].set_xlabel("动作开始后的时间（秒）；统计点位于3秒窗口中心")
    axes[-1].set_xlim(frame["start_s"].iloc[0], frame["end_s"].iloc[-1])
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color, alpha=0.18, edgecolor="none", label=label)
        for state, (label, color) in STATE_STYLE.items()
        if ((frame["imu_state"] == state[0]) & (frame["uwb_state"] == state[1])).any()
    ]
    axes[0].legend(
        handles=axes[0].get_legend_handles_labels()[0] + handles,
        labels=axes[0].get_legend_handles_labels()[1] + [handle.get_label() for handle in handles],
        loc="upper right",
        ncol=3,
        fontsize=8.5,
        frameon=False,
    )
    first = frame.iloc[0]
    fig.suptitle(
        f"{first['clip_path']}：p02 IMU时序与匹配p01训练分布\n"
        f"匹配条件：{first['action']} / {first['combo']} / {first['phone_facing']}；训练参照片段 {int(first['reference_clips'])} 条",
        fontsize=17,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(targets[0], dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(targets[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="Seed-42 enriched p02 window CSV")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--table-dir", required=True)
    parser.add_argument("--manifest", default="registry/splits/p01_g12_train_g3_val.json")
    parser.add_argument("--p02-root", default="data/raw/real_uwb/p02/test_p02")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    font_path = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    plt.rcParams["axes.unicode_minus"] = False

    predictions = pd.read_csv(Path(args.predictions))
    output_dir, table_dir = Path(args.output_dir), Path(args.table_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(resolve_path(args.manifest).read_text())
    p01_root = resolve_path(manifest["source_root"])
    p02_root = resolve_path(args.p02_root)
    train_paths = list(manifest["train_clips"])
    train_cache: dict[str, dict] = {}
    p02_rows, reference_rows = [], []

    for clip_path, output_name in CLIPS:
        window = predictions[predictions["clip_path"] == clip_path].sort_values("start_frame").copy()
        if window.empty:
            raise ValueError(f"Missing p02 prediction windows: {clip_path}")
        p02_clip = load_live_clip(p02_root / clip_path)
        metrics = summarize_windows(p02_clip, window["start_frame"].astype(int).tolist(), clip_path)
        window = window.merge(metrics, on=["clip_path", "start_frame"], validate="one_to_one")
        combo, action, facing = window.iloc[0][["combo", "action", "phone_facing"]]

        matched = []
        for rel in train_paths:
            if rel not in train_cache:
                train_cache[rel] = load_live_clip(p01_root / rel)
            clip = train_cache[rel]
            if clip["action"] != action or combo_of(clip) != combo or clip["phone_facing"] != facing:
                continue
            index, _, _ = build_live_index([clip], 90, 15)
            starts = index[:, 1].astype(int).tolist() if isinstance(index, np.ndarray) else index[:, 1].long().tolist()
            matched.append(summarize_windows(clip, starts, rel))
        if not matched:
            raise ValueError(f"No matched p01 training reference for {clip_path}")
        matched_frame = pd.concat(matched, ignore_index=True)
        reference = matched_reference(matched_frame)
        window["reference_clips"] = matched_frame["clip_path"].nunique()
        for name, _, _, _ in METRICS:
            for key, value in reference[name].items():
                window[f"{name}_train_{key}"] = value
            reference_rows.append(
                {
                    "p02_clip": clip_path,
                    "action": action,
                    "combo": combo,
                    "phone_facing": facing,
                    "metric": name,
                    "reference_clips": matched_frame["clip_path"].nunique(),
                    **reference[name],
                }
            )
        p02_rows.append(window)
        draw(window, reference, output_dir / output_name, args.overwrite)

    p02_table = table_dir / "four_clip_imu_window_metrics.csv"
    reference_table = table_dir / "four_clip_imu_matched_reference.csv"
    if not args.overwrite and (p02_table.exists() or reference_table.exists()):
        raise FileExistsError("Refusing to overwrite existing IMU diagnostic tables")
    pd.concat(p02_rows, ignore_index=True).to_csv(p02_table, index=False, encoding="utf-8-sig")
    pd.DataFrame(reference_rows).to_csv(reference_table, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
