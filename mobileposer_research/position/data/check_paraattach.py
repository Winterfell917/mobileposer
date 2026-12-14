"""Read the completed cache, check its physics/index, and exercise both classifier heads."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math

import numpy as np
import torch

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.models import PosClassifier
from . import load_config
from .build_paraattach import ANOMALY_LOG, DEFAULT_CONFIG, anomaly_counts, count_anomalies, split_for
from .paraattach import (FPS, JOINTS, PLACEMENTS, SPLITS, ParaAttach, acceleration_peaks,
                         configured_smooth_n, region_generator, rotation_jumps, sample_for_split, variant_count)
from .paraattach_dataset import ParaAttachDataset, load_index, read_clip


def _acceleration_error(p, a, smooth_n):
    """Independently select each frame's two neighbours, including edge fallbacks."""
    t = torch.arange(1, p.shape[1] - 1)
    wide = (t >= smooth_n) & (t + smooth_n < p.shape[1])
    h = torch.where(wide, smooth_n, 1)
    scale = torch.where(wide, (FPS / smooth_n) ** 2, float(FPS ** 2))
    expected = (p[:, t - h] + p[:, t + h] - 2 * p[:, t]) * scale[None, :, None, None]
    return max((a[:, 1:-1] - expected).abs().max().item(), a[:, [0, -1]].abs().max().item())


def _anomaly_reports(path):
    with path.open(encoding="utf-8") as log:
        for line in log:
            yield json.loads(line)


def _check_mounts(clip, regions):
    if len(clip["attach_config"]) != clip["variants"]:
        raise ValueError("missing attachment variant")
    for mount in clip["attach_config"]:
        if tuple(mount) != JOINTS:
            raise ValueError("unexpected attachment order")
        for name, joint in zip(PLACEMENTS, JOINTS):
            region, p = regions[name], mount[joint]
            for key, value in (("axial_pos", p["axial_pos"]), ("radius_m", p["radius"]),
                               ("axis_twist_deg", math.degrees(p["axis_twist"])),
                               ("normal_twist_deg", math.degrees(p["normal_twist"]))):
                lo, hi = region[key]
                if not lo - 1e-5 <= value <= hi + 1e-5:
                    raise ValueError(f"{clip['source']} {name} {key} outside configured region")
    # A leaf inherits the forearm length. Its offset rotates with the wrist.
    joints = clip["joint22"]
    anchors = joints[:, list(JOINTS)]
    length = (anchors - joints[:, [20, 21, 4, 5, 18, 19]]).norm(dim=-1)
    offset = clip["imu_position"] - (anchors + clip["trans"][:, None])
    expected = []
    for mount in clip["attach_config"]:
        alpha = torch.tensor([mount[j]["axial_pos"] for j in JOINTS])
        radii = torch.tensor([mount[j]["radius"] for j in JOINTS])
        expected.append(((alpha * length).square() + radii.square()).sqrt())
    return (offset.norm(dim=-1) - torch.stack(expected)).abs().max().item()


def _check_strata(clip, regions):
    """Check coverage independently of the random draw order."""
    for name, joint in zip(PLACEMENTS[2:], JOINTS[2:]):
        midpoint = math.radians(sum(regions[name]["normal_twist_deg"]) / 2)
        groups = {(m[joint]["normal_flip"], m[joint]["normal_twist"] >= midpoint)
                  for m in clip["attach_config"]}
        if len(groups) != 4:
            raise ValueError(f"{clip['source']}: incomplete flip/angle coverage for {name}")


def _check_hand_tpose(clip, body, counts):
    """Undo motion before comparing phone +Y with body front and elbow-to-wrist."""
    rotation = body.forward_kinematics(R=clip["pose22"])
    joints = clip["joint22"]
    arm = torch.nn.functional.normalize(joints[:, 20:22] - joints[:, 18:20], dim=-1)
    # The forearm moves with the elbow, the phone moves with the wrist.
    arm_rest = (rotation[:, 18:20].transpose(-1, -2) @ arm.unsqueeze(-1)).squeeze(-1)
    phone_y = clip["orientation"][:, :, 4:6, :, 1]
    y_rest = (rotation[:, 20:22].transpose(-1, -2) @ phone_y.unsqueeze(-1)).squeeze(-1)
    front = y_rest[..., 2]  # T-pose +Z is body front.
    sign = front[:, :1].sign()
    if (front * sign <= 1e-5).any():
        raise ValueError(f"{clip['source']}: ambiguous or inconsistent T-pose phone direction")
    for i, hand in enumerate(("left", "right")):
        counts[f"{hand}_front"] += int((sign[:, 0, i] > 0).sum())
        counts[f"{hand}_back"] += int((sign[:, 0, i] < 0).sum())
    tilt = torch.tensor([[abs(m[j]["normal_twist"]) for j in (20, 21)]
                         for m in clip["attach_config"]])
    # Front-facing +Y tilts toward the fingertips, back-facing +Y toward the elbow.
    observed = (y_rest * arm_rest).sum(-1)
    return (observed - sign * tilt.sin()[:, None]).abs().max().item()


@torch.no_grad()
def check(cfg):
    data = cfg["data"]
    root = resolve_path(data["out_dir"])
    index = load_index(cfg)
    stats = torch.load(root / "norm_stats.pt", weights_only=True, map_location="cpu")
    summary = json.loads((root / "summary.json").read_text())
    if summary["build_id"] != index["build_id"]:
        raise ValueError("summary and index refer to different builds")
    smooth_n = configured_smooth_n(data)
    if any(x.get("smooth_n", 1) != smooth_n for x in (summary, index)):
        raise ValueError("inconsistent smooth_n")
    thresholds = data.get("anomaly_thresholds")
    if thresholds:
        reports = _anomaly_reports(root / ANOMALY_LOG)
        counts = anomaly_counts(thresholds["acceleration_m_s2"])
        raw_root = resolve_path(data["raw_dir"])
    for skip in summary["skipped"]:
        # Short clips cannot supply a single second difference. Verify this from the source.
        with np.load(resolve_path(data["raw_dir"]) / skip["source"], allow_pickle=False) as raw:
            fps = float(raw["mocap_framerate"])
            if (skip["error"] != "fewer than 3 resampled frames" or fps < FPS or fps % FPS
                    or len(raw["poses"][::int(fps / FPS)]) >= 3):
                raise ValueError(f"unexpected exclusion: {skip}")
    seen, checked = set(), Counter()
    by_template = Counter()
    generator = region_generator(data["regions"])
    replayed = Counter()
    stratified = 0
    errors = Counter()
    limits = dict(root_m=1e-6, mount_m=2e-5, rotation=2e-5, acceleration_m_s2=1e-4, distance_m=1e-6)
    hand_counts = Counter()
    if cfg.get("checks", {}).get("hand_tpose"):
        body = ParaAttach().body_model
        limits["hand_tpose_projection"] = 2e-5
    total_frames = 0
    peak = (0., "")
    for seq, record in enumerate(index["records"]):
        split, source = record["split"], record["source"]
        if source in seen or split != split_for(source, data):
            raise ValueError(f"duplicate or incorrectly split motion: {source}")
        seen.add(source)
        clip = read_clip(root, record, index)
        if "smpl_files" in data:
            if clip["gender"] != record["gender"] or clip["gender"] not in data["smpl_files"]:
                raise ValueError(f"{source}: inconsistent SMPL template selection")
            by_template[clip["gender"]] += 1
        mount_error = _check_mounts(clip, data["regions"])
        if clip["attach_config"] != sample_for_split(generator, cfg, source, split):
            raise ValueError(f"{source}: saved mounts differ from seeded replay")
        replayed[split] += len(clip["attach_config"])
        if split == "train" and data.get("train_sampling") == "stratified":
            _check_strata(clip, data["regions"])
            stratified += 1
        n = record["frames"]
        total_frames += n
        k = variant_count(data["variants"], split)
        stride = data["train_stride" if split == "train" else "test_stride"]
        starts = range(1, n - data["window_len"], stride)
        count = len(starts) * k * 8
        rows = index[f"{split}_index"][checked[split]:checked[split] + count]
        if count != record["windows"] or len(rows) != count:
            raise ValueError(f"wrong window count: {source}")
        if count:
            grid = rows.reshape(k, 8, len(starts), 4)
            if not ((grid[..., 0] == seq).all()
                    and (grid[..., 1] == torch.arange(k)[:, None, None]).all()
                    and (grid[..., 2] == torch.arange(8)[None, :, None]).all()
                    and (grid[..., 3] == torch.tensor(starts)).all()):
                raise ValueError(f"window labels, boundaries or variants inconsistent: {source}")
        checked[split] += count
        p, a = clip["imu_position"], clip["acceleration"]
        if not all(torch.isfinite(clip[key]).all() for key in
                   ("joint22", "trans", "pose22", "imu_position", "orientation", "acceleration", "uwb_distance_m")):
            raise ValueError(f"non-finite cache: {source}")
        if thresholds:
            path = raw_root / "_recovered" / source if source in summary["recovered"] else raw_root / source
            with np.load(path, allow_pickle=False) as raw:
                fps = float(raw["mocap_framerate"])
                jumps = rotation_jumps(raw["poses"], fps, thresholds["rotation_jump_deg"])
            peaks = acceleration_peaks(a, thresholds["acceleration_m_s2"])
            if jumps or peaks:
                count_anomalies(counts, split, jumps, peaks)
                if next(reports, None) != dict(source=source, split=split, source_fps=fps, fps=FPS,
                                               rotation_jumps=jumps, acceleration_peaks=peaks):
                    raise ValueError(f"{source}: anomaly report differs from raw motions or cached signals")
        d = torch.stack([(p[:, :, w] - p[:, :, 2 + f]).norm(dim=-1)
                         for w in range(2) for f in range(4)], dim=-1)
        err = dict(root_m=clip["joint22"][:, 0].abs().max().item(), mount_m=mount_error,
                   acceleration_m_s2=_acceleration_error(p, a, smooth_n),
                   distance_m=(d - clip["uwb_distance_m"]).abs().max().item())
        if "hand_tpose_projection" in limits:
            err["hand_tpose_projection"] = _check_hand_tpose(clip, body, hand_counts)
        for r in (clip["pose22"], clip["orientation"]):
            gram = r.transpose(-1, -2) @ r
            right = torch.cross(r[..., 0], r[..., 1], dim=-1)
            err["rotation"] = max(err.get("rotation", 0), (gram - torch.eye(3)).abs().max().item(),
                                  (right - r[..., 2]).abs().max().item())
        for name, value in err.items():
            if value > limits[name]:
                raise ValueError(f"{source}: {name} error {value}")
            errors[name] = max(errors[name], value)
        peak = max(peak, (a.norm(dim=-1).max().item(), source))

    if thresholds and (next(reports, None) is not None or summary["anomalies"] != dict(
            file=ANOMALY_LOG, thresholds=thresholds, by_split=counts)):
        raise ValueError("anomaly log or summary mismatch")
    if "smpl_files" in data and dict(by_template) != summary["by_template"]:
        raise ValueError("SMPL template counts differ from the build summary")
    if (len(seen) + len(summary["skipped"]) != summary["input_count"]
            or any(checked[s] != len(index[f"{s}_index"]) for s in SPLITS)):
        raise ValueError("manifest coverage mismatch")
    if stats["training_frame_occurrences"] != checked["train"] * data["window_len"]:
        raise ValueError("normalization count differs from training index")
    train = ParaAttachDataset(cfg, "train", stats, index)
    indices = [(train.rows[:, 2] == combo).nonzero()[0, 0].item() for combo in range(8)]
    x, w, p = (torch.stack(values) for values in zip(*(train[i] for i in indices)))
    if not torch.equal(4 * w + p, torch.arange(8)) or x.shape != (8, data["window_len"], 25):
        raise ValueError("failed eight-combination readback")
    model = PosClassifier.from_config(cfg, evaluation=True).eval()
    lw, lp = model(x)
    if lw.shape != (8, 2) or lp.shape != (8, 4) or not all(torch.isfinite(t).all() for t in (x, lw, lp)):
        raise ValueError("invalid model input or output")
    return dict(build_id=index["build_id"], motions=len(seen), frames=total_frames,
                smooth_n=smooth_n, anomalies=summary.get("anomalies"),
                variants=data["variants"], replayed_mount_sets=dict(replayed),
                stratified_training_motions=stratified,
                hand_tpose_mounts=dict(hand_counts),
                skipped_too_short=len(summary["skipped"]),
                windows=dict(checked), windows_per_class={s: checked[s] // 8 for s in SPLITS},
                max_error=dict(errors), max_acc_norm_m_s2=peak[0], max_acc_source=peak[1],
                input=list(x.shape), watch=list(lw.shape), phone=list(lp.shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--report", help="save to a new JSON file, relative to the project root")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = json.dumps(check(load_config(resolve_path(args.config))), indent=2)
    if args.report:
        with resolve_path(args.report).open("x") as f:
            f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
