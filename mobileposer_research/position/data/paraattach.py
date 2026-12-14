"""AMASS body extraction and clip-constant, position-dependent device simulation."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from artificial_imu.animo.para_imu_attach import AttachmentConfigGenerator, ParaAttach
from artificial_imu.animo.para_imu_attach.core import G
from artificial_imu.animo.skeleton.smpl_body import JOINT_NAME
from mobileposer.amass_motion import AMASS_TO_MODEL, sample_frames, smpl24_axes
from mobileposer.articulate.math import axis_angle_to_rotation_matrix
from mobileposer_research.position.placement import EIGHT_PROTOCOL, placement_metadata

# Channel order is physical placement order, independent of legacy mesh slots.
META = placement_metadata(EIGHT_PROTOCOL)
PLACEMENTS = META["watch_classes"] + META["phone_classes"]
# Keep the physical channel order, sharing a diagnostic limit across left/right.
ACC_GROUPS = tuple(name.split("_", 1)[1] for name in PLACEMENTS)
JOINTS = (18, 19, 1, 2, 20, 21)
SPLITS = ("train", "val", "test")
FPS = 30


def variant_count(variants, split):
    """Legacy builds use a single count for all splits."""
    return variants[split] if isinstance(variants, dict) else variants


def mount_seed(cfg):
    return cfg["data"].get("mount_seed", cfg["experiment"]["seed"])


def configured_smooth_n(data):
    # V1–V5 predate both fields. Preserve their signal definition and recipe hashes.
    if "smooth_n" not in data and "anomaly_thresholds" not in data:
        return 1
    return data.get("smooth_n", 2)


def rotation_jumps(poses, fps, threshold_deg):
    """Shortest relative angle of each body joint at the native AMASS frame rate."""
    if poses.ndim != 2 or poses.shape[1] != 156:
        raise ValueError("expected raw SMPL+H poses [T,156]")
    axes = poses[:, :66].reshape(-1, 3)
    if not np.isfinite(axes).all():
        raise ValueError("non-finite raw body rotation")
    if len(poses) < 2:
        return []
    q = Rotation.from_rotvec(axes).as_quat().reshape(-1, 22, 4)
    # q and -q represent the same rotation, including across the +/- pi boundary.
    dot = np.einsum("tji,tji->tj", q[:-1], q[1:])
    angles = np.degrees(2 * np.arccos(np.minimum(np.abs(dot), 1.0)))
    return [dict(raw_frame_from=t, raw_frame_to=t + 1, time_s=(t + 1) / fps,
                 joint_id=j, joint=JOINT_NAME[j], angle_deg=float(angles[t, j]))
            for t, j in np.argwhere(angles > threshold_deg).tolist()]


def acceleration_limits(threshold_m_s2):
    """Expand V6's scalar or V7's placement groups in physical device order."""
    if isinstance(threshold_m_s2, dict):
        if set(threshold_m_s2) != set(ACC_GROUPS):
            raise ValueError("acceleration_m_s2 requires wrist, thigh_pocket and hand")
        limits = tuple(threshold_m_s2[group] for group in ACC_GROUPS)
    else:
        limits = (threshold_m_s2,) * len(PLACEMENTS)
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in limits):
        raise ValueError("acceleration_m_s2 limits must be finite and positive")
    return limits


def acceleration_peaks(acceleration, threshold_m_s2):
    """One event per variant, frame and device, before windowing or normalization."""
    limits = acceleration_limits(threshold_m_s2)
    norms = acceleration.norm(dim=-1)
    events = []
    for v, t, j in (norms > norms.new_tensor(limits)).nonzero().tolist():
        event = dict(variant=v, frame=t, time_s=t / FPS, placement=PLACEMENTS[j],
                     norm_m_s2=norms[v, t, j].item())
        if isinstance(threshold_m_s2, dict):
            event["threshold_m_s2"] = limits[j]
        events.append(event)
    return events


@torch.no_grad()
def extract_motion(path: Path, body, *, rotation_jump_deg=None) -> dict:
    """Run the original SMPL FK without root translation or mesh skinning."""
    with np.load(path, allow_pickle=False) as raw:
        fps = float(raw["mocap_framerate"])
        if not math.isfinite(fps) or fps < FPS or fps % FPS:
            raise ValueError(f"{path}: cannot decimate {fps} Hz exactly to {FPS} Hz")
        step = int(fps / FPS)
        arrays = {key: raw[key] for key in ("poses", "trans", "betas")}
        diagnostics = {}
        if rotation_jump_deg is not None:
            diagnostics["rotation_jumps"] = rotation_jumps(arrays["poses"], fps, rotation_jump_deg)
        poses, translations, betas = sample_frames(arrays, step)
        gender = raw["gender"].item()
    if isinstance(gender, bytes):
        gender = gender.decode("utf-8")
    gender = str(gender).strip().lower()
    if isinstance(body, dict):
        if gender not in body:
            raise ValueError(f"{path}: unsupported AMASS gender {gender!r}")
        body = body[gender]
    n = len(poses)
    if poses.shape != (n, 156) or translations.shape != (n, 3) or betas.shape != (10,) or not n:
        raise ValueError(f"{path}: expected SMPL+H poses [T,156], trans [T,3], >=10 betas")
    axes = smpl24_axes(torch.from_numpy(poses))
    pose = axis_angle_to_rotation_matrix(axes).view(n, 24, 3, 3)
    pose[:, 0] = AMASS_TO_MODEL @ pose[:, 0]
    trans = torch.from_numpy(translations) @ AMASS_TO_MODEL.T
    shape = torch.as_tensor(betas, dtype=torch.float32)
    _, joints = body.forward_kinematics(pose, shape, tran=None, calc_mesh=False)
    joint22 = (joints[:, :22] - joints[:, :1]).contiguous()
    pose22 = pose[:, :22].contiguous()
    if not all(torch.isfinite(x).all() for x in (pose22, joint22, trans, shape)):
        raise ValueError(f"{path}: non-finite motion")
    return dict(pose22=pose22, joint22=joint22, trans=trans, betas=shape, gender=gender,
                source_fps=fps, fps=FPS, **diagnostics)


def region_generator(regions: dict) -> AttachmentConfigGenerator:
    if set(regions) != set(PLACEMENTS):
        raise ValueError(f"expected exactly these regions: {PLACEMENTS}")
    params = dict(zip(JOINTS, (regions[name] for name in PLACEMENTS)))
    for joint, p in params.items():
        # A retired recipe changed signs after the flip. Never silently replay
        # that configuration with the native signed ParaAttach convention.
        if p.get("normal_twist_mode", "signed") != "signed":
            raise ValueError(f"unsupported normal_twist_mode at joint {joint}, use signed normal_twist_deg")

    def bounds(key, scale=1.0):
        result = {}
        for joint, p in params.items():
            lo, hi = (float(x) * scale for x in p[key])
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError(f"invalid {key} at joint {joint}")
            if key == "axial_pos" and not 0 <= lo <= hi <= 1:
                raise ValueError(f"invalid {key} at joint {joint}")
            if key == "radius_m" and (lo < 0 or (lo == 0 and joint not in (20, 21))):
                raise ValueError(f"invalid {key} at joint {joint}")
            result[joint] = (lo, hi)
        return result

    return AttachmentConfigGenerator(
        joint_ids=list(JOINTS), axial_pos_range=bounds("axial_pos"),
        radius_range=bounds("radius_m"), axis_twist_range=bounds("axis_twist_deg", math.pi / 180),
        normal_twist_range=bounds("normal_twist_deg", math.pi / 180),
        normal_flip_prob={j: p["normal_flip_prob"] for j, p in params.items()},
    )


def sample_mounts(generator, source: str, seed: int, variants: int, *, stratified=False) -> list:
    # Sampling must not depend on file traversal, skipped sequences, or worker count.
    digest = hashlib.sha256(f"{seed}/{source}".encode()).digest()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int.from_bytes(digest[:8], "big"))
        mounts = [generator.sample() for _ in range(variants)]
        if stratified:
            if variants != 4:
                raise ValueError("stratified sampling requires four mounts")
            # Each phone independently covers both flip states in each signed angle half.
            # The negative range on the right hand retains its T-pose convention.
            for joint in JOINTS[2:]:
                lo, hi = generator.normal_twist_range[joint]
                mid = (lo + hi) / 2
                for mount, group in zip(mounts, torch.randperm(4).tolist()):
                    flip, upper = divmod(group, 2)
                    a, b = (mid, hi) if upper else (lo, mid)
                    mount[joint]["normal_flip"] = bool(flip)
                    mount[joint]["normal_twist"] = torch.empty((), dtype=torch.float64).uniform_(a, b).item()
        return mounts


def sample_for_split(generator, cfg, source, split):
    data = cfg["data"]
    return sample_mounts(generator, source, mount_seed(cfg), variant_count(data["variants"], split),
                         stratified=split == "train" and data.get("train_sampling") == "stratified")


@torch.no_grad()
def simulate(motion: dict, mounts: list, simulator: ParaAttach, *, smooth_n=2) -> dict:
    """Each variant supplies six candidate trajectories, reused across eight pairs."""
    if len(motion["trans"]) < 3 or motion["fps"] != FPS or not mounts:
        raise ValueError("need >=3 frames at 30 Hz and at least one mount")
    results = []
    for config in mounts:
        if tuple(config) != JOINTS or not all(isinstance(p, dict) for p in config.values()):
            raise ValueError("wrong joint order or device count")
        state = simulator.forward(motion["pose22"][None], motion["joint22"][None],
                                  motion["trans"][None], config)
        simulator.calc_signal(state, fps=FPS, smooth_n=smooth_n)
        pos = state["imu_position"][0]
        acc = state["acc_signal"][0] - G
        ori = state["ori_signal"][0]  # R_MS already includes the mount.
        distance = (pos[:, :2, None] - pos[:, None, 2:]).norm(dim=-1).flatten(1)
        results.append((pos, acc, ori, distance))
    fields = ("imu_position", "acceleration", "orientation", "uwb_distance_m")
    signals = {key: torch.stack(values) for key, values in zip(fields, zip(*results))}
    if not all(torch.isfinite(x).all() for x in signals.values()):
        raise ValueError("non-finite simulated signals")
    return dict(**signals, attach_config=mounts)
