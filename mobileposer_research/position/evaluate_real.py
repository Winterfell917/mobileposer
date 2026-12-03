#!/usr/bin/env python3
"""Audit recorded IMU/UWB protocol and evaluate the frozen real-data split.

This entry point deliberately uses real_uwb_index.pt for ``val`` rather than
silently re-windowing the whole raw directory as eval.py --split live does.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from mobileposer_research.position.data import load_config, load_norm_stats, resolve_path, set_seed
from mobileposer_research.position.data.live import build_live_index, load_live_clips, load_real_uwb_pack
from mobileposer_research.position.evaluate import eval_live_windows
from mobileposer_research.position.models import PosClassifier


def _rotation_error(r: torch.Tensor) -> tuple[float, float]:
    r = r.float().reshape(-1, 3, 3)
    eye = torch.eye(3)
    orth = (r.transpose(-1, -2) @ r - eye).abs().amax().item()
    det = (torch.linalg.det(r) - 1).abs().amax().item()
    return float(orth), float(det)


def audit_clip(path: Path) -> dict:
    lab = torch.load(path / "labels.pt", map_location="cpu", weights_only=False)
    meta_path = path / "meta.json"
    quality_path = path / "quality.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
    errors, warnings = [], []
    schema = int(lab.get("schema_version", 0))
    devices = list(lab.get("devices", []))
    if devices != ["apple_watch", "iphone"]:
        errors.append(f"unexpected devices/order: {devices}")
    fps = float(lab.get("fps", 0))
    if abs(fps - 30.0) > 1e-4:
        errors.append(f"fps={fps}, expected 30")
    grid = lab.get("grid_time_s")
    if not torch.is_tensor(grid) or grid.ndim != 1:
        errors.append("missing one-dimensional grid_time_s")
        n = 0
    else:
        n = len(grid)
        if n > 1:
            step_err = (grid[1:].double() - grid[:-1].double() - 1 / fps).abs().max().item()
            if step_err > 1e-3:
                errors.append(f"30 Hz grid step error={step_err:.6f}s")
        if abs(float(grid[0])) > 1e-3:
            warnings.append("grid_time_s does not start at zero")
    motion = lab.get("motion_valid")
    uwb_valid = lab.get("uwb_valid")
    if not torch.is_tensor(motion) or tuple(motion.shape) != (n, 2):
        errors.append("motion_valid shape is not [T,2]")
    if not torch.is_tensor(uwb_valid) or tuple(uwb_valid.shape) != (n, 2):
        errors.append("uwb_valid shape is not [T,2]")

    matrix = {}
    calibration_audit = {}
    if schema >= 3:
        ori, acc = lab.get("orientation"), lab.get("acceleration")
        if not torch.is_tensor(ori) or tuple(ori.shape) != (n, 2, 3, 3):
            errors.append("v3 orientation shape is not [T,2,3,3]")
        else:
            orth, det = _rotation_error(ori)
            matrix = {"orthogonality_max": orth, "determinant_error_max": det}
            if orth > 1e-2 or det > 1e-2:
                errors.append(f"v3 orientation is not SO(3): {matrix}")
        if not torch.is_tensor(acc) or tuple(acc.shape) != (n, 2, 3):
            errors.append("v3 acceleration shape is not [T,2,3]")
        convention = meta.get("convention", {})
        if "shared iPhone R_MI @ RIS" not in convention.get("orientation", ""):
            warnings.append("metadata does not declare shared iPhone R_MI @ RIS")
        calibration = meta.get("calibration", {})
        watch = calibration.get("apple_watch", {})
        phone = calibration.get("iphone", {})
        comparison = phone.get("r_mi_comparison", {})
        for key in ("offline_exact_vs_trace_replay_deg", "online_saved_vs_offline_exact_deg"):
            value = comparison.get(key)
            calibration_audit[key] = value
            if value is None:
                warnings.append(f"calibration provenance missing {key}")
            elif float(value) > 0.1:
                warnings.append(f"calibration {key}={value} exceeds 0.1 degrees")
        calibration_audit["npose_sample_count"] = phone.get("npose_sample_count")
        calibration_audit["walk_sample_count"] = phone.get("walk_sample_count")
        if not phone.get("npose_sample_count") or not phone.get("walk_sample_count"):
            warnings.append("calibration sample count unavailable")
        if watch.get("calibration_source") != "iphone" or watch.get("calibrated_independently") is not False:
            warnings.append("watch calibration source is not explicitly inherited from iPhone")
        if watch.get("R_MI") is not None and phone.get("R_MI") is not None:
            rw = torch.tensor(watch["R_MI"])
            rp = torch.tensor(phone["R_MI"])
            shared_diff = float((rw - rp).abs().max())
            matrix["shared_r_mi_max_abs_diff"] = shared_diff
            if shared_diff > 1e-4:
                errors.append(f"v3 watch/phone R_MI differ by {shared_diff:.5f}")
            for name, value in (("watch_R_MI", rw), ("phone_R_MI", rp)):
                orth, det = _rotation_error(value)
                if orth > 1e-2 or det > 1e-2:
                    errors.append(f"{name} not SO(3): orth={orth}, det={det}")
        else:
            warnings.append("R_MI matrix missing from calibration metadata")
    else:
        r_mi, r_is, a_s = lab.get("R_MI"), lab.get("RIS"), lab.get("aS")
        if not torch.is_tensor(r_mi) or tuple(r_mi.shape) != (2, 3, 3):
            errors.append("legacy R_MI shape is not [2,3,3]")
        else:
            matrix["r_mi_max_abs_diff"] = float((r_mi[0] - r_mi[1]).abs().max())
            orth, det = _rotation_error(r_mi)
            if orth > 1e-2 or det > 1e-2:
                errors.append(f"legacy R_MI not SO(3): orth={orth}, det={det}")
        if not torch.is_tensor(r_is) or tuple(r_is.shape) != (n, 2, 3, 3):
            errors.append("legacy RIS shape is not [T,2,3,3]")
        if not torch.is_tensor(a_s) or tuple(a_s.shape) != (n, 2, 3):
            errors.append("legacy aS shape is not [T,2,3]")

    motion_stamps = lab.get("motion_timestamp_s")
    timing = {"per_frame_imu_timestamps_saved": torch.is_tensor(motion_stamps)}
    if torch.is_tensor(motion_stamps) and motion_stamps.dtype == torch.float32:
        warnings.append("absolute IMU timestamps stored as float32; sub-second timing is unrecoverable")
    if n and torch.is_tensor(lab.get("uwb_timestamp_s")):
        raw_stamps = lab["uwb_timestamp_s"]
        stamps = raw_stamps.double()
        if tuple(stamps.shape) != (n, 2):
            errors.append("uwb_timestamp_s shape is not [T,2]")
        elif raw_stamps.dtype == torch.float32:
            warnings.append("absolute UWB timestamps stored as float32; hold age cannot be checked")
        elif "record_start_unix_s" in meta and torch.is_tensor(uwb_valid):
            target = grid.double()[:, None] + float(meta["record_start_unix_s"])
            age = target - stamps
            valid_age = age[uwb_valid.bool() & torch.isfinite(age)]
            if len(valid_age):
                timing["uwb_valid_age_max_s"] = float(valid_age.max())
                timing["uwb_valid_age_min_s"] = float(valid_age.min())
                if float(valid_age.max()) > 0.55 or float(valid_age.min()) < -0.05:
                    errors.append("valid UWB hold age outside [-0.05, 0.55]s")
    else:
        warnings.append("UWB timestamps unavailable for hold-age check")
    offsets = quality.get("time_offset_resolution") or meta.get("offline_import", {}).get("time_offset_resolution", {})
    timing["time_offset_methods"] = {
        device: offsets.get(device, {}).get("method") for device in devices
    }
    timing["session_ids"] = quality.get("streams", {}).get("session_ids") or meta.get("offline_import", {}).get("session_ids")
    timing["per_source"] = quality.get("per_source", {})
    sessions = timing["session_ids"] or {}
    if schema >= 3 and sessions.get("apple_watch") != sessions.get("iphone"):
        errors.append("watch and phone session IDs differ or are missing")
    if schema >= 3 and not quality:
        warnings.append("v3 quality.json missing: native motion timing cannot be audited")
    if schema >= 3 and not timing["per_frame_imu_timestamps_saved"]:
        warnings.append("v3 saves common grid, not per-frame IMU timestamps; residual cross-device lag unverified")
    return {"path": str(path), "schema_version": schema, "frames": n,
            "matrix": matrix, "calibration": calibration_audit,
            "timing": timing, "errors": errors, "warnings": warnings}


def audit_clips(paths: list[Path]) -> dict:
    rows = [audit_clip(path) for path in paths]
    errors = [(r["path"], message) for r in rows for message in r["errors"]]
    warnings = Counter(message for r in rows for message in r["warnings"])
    methods = Counter(
        (device, method)
        for r in rows for device, method in r["timing"]["time_offset_methods"].items()
    )
    def max_saved(path: tuple[str, ...]) -> float | None:
        values = []
        for row in rows:
            value = row
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if value is not None:
                values.append(float(value))
        return max(values) if values else None

    report = {
        "n_clips": len(rows),
        "schema_counts": dict(Counter(str(r["schema_version"]) for r in rows)),
        "n_errors": len(errors), "errors": errors,
        "warning_counts": dict(warnings),
        "time_offset_method_counts": {f"{d}:{m}": count for (d, m), count in methods.items()},
        "uwb_valid_age_max_s": max((r["timing"].get("uwb_valid_age_max_s", 0) for r in rows), default=None),
        "watch_native_max_gap_s": max_saved(("timing", "per_source", "apple_watch", "max_timestamp_gap_s")),
        "phone_native_max_gap_s": max_saved(("timing", "per_source", "iphone", "max_timestamp_gap_s")),
        "saved_vs_offline_r_mi_max_deg": max_saved(("calibration", "online_saved_vs_offline_exact_deg")),
        "claims": {
            "verified": "Saved rotations are SO(3), v3 R_MI is shared where metadata exists; 30 Hz grid and valid UWB sample ages checked.",
            "metadata_only": "v3 R_MI comes from iPhone and is applied to both devices; time offset estimates and sample-gap summaries come from importer metadata/quality.json.",
            "not_verified": "v3 labels.pt lacks per-frame native IMU timestamps and original motion samples; physical axes and residual cross-device lag cannot be independently proven from these exports.",
        },
        "clips": rows,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/position/real_uwb.yaml")
    parser.add_argument("--split", choices=["val", "live"], default="val")
    parser.add_argument("--live-dir", help="external recorded labels root; required for --split live")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir", help="evaluation output directory; defaults to eval.log_dir")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="evaluation loader workers; 0 is safe on restricted servers")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config))
    if str(cfg["data"].get("source")) != "real_uwb":
        raise ValueError("eval_real.py requires data.source: real_uwb")
    set_seed(int(cfg["experiment"]["seed"]))
    if args.split == "live" and not args.live_dir:
        parser.error("--split live requires --live-dir; default is the frozen group-3 validation split")
    pack = load_real_uwb_pack(cfg) if args.split == "val" else None
    if pack:
        train_ids = set(pack["metadata"]["train_clip_ids"])
        val_ids = set(pack["metadata"]["val_clip_ids"])
        if train_ids & val_ids or not val_ids:
            raise RuntimeError("saved real-data split is empty or leaks clips between train and validation")
    root = resolve_path(cfg["data"]["raw_real_uwb_dir"] if args.split == "val" else args.live_dir)
    clips = pack["clips"] if pack else load_live_clips(root)
    audit = audit_clips([Path(c["path"]) for c in clips])
    out_dir = resolve_path(args.output_dir or cfg["eval"]["log_dir"])
    tag = "real_val" if args.split == "val" else "real_live"
    audit_path = out_dir / f"protocol_audit_{tag}.json"
    metrics_path = out_dir / f"metrics_{tag}.json"
    if args.output_dir and (audit_path.exists() or metrics_path.exists()):
        raise FileExistsError(f"refusing to overwrite existing evaluation in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"audit: clips={audit['n_clips']} errors={audit['n_errors']} warnings={audit['warning_counts']}")
    print(f"audit report: {audit_path}")
    if audit["n_errors"]:
        raise RuntimeError(f"protocol audit failed: {audit['errors'][:5]}")
    if args.audit_only:
        return
    index, meta, coverage = build_live_index(
        clips, int(cfg["data"]["window_len"]), int(cfg["data"]["test_stride"]),
        clip_ids=pack["metadata"]["val_clip_ids"] if pack else None,
    )
    if pack and not torch.equal(index, pack["val_index"]):
        raise RuntimeError("saved validation index differs from current raw clips; rebuild explicitly")
    if not len(index):
        raise RuntimeError("no complete valid windows")
    stats = load_norm_stats(resolve_path(cfg["data"]["out_dir"]) / "norm_stats.pt")
    n_input = int(cfg["data"]["input_dim"])
    if len(stats["mean"]) != n_input:
        raise RuntimeError("normalization dimension and model input dimension differ")
    model = PosClassifier(n_input=n_input, n_hidden=cfg["model"]["n_hidden"],
                          n_lstm_layers=cfg["model"]["n_lstm_layers"],
                          bidirectional=cfg["model"]["bidirectional"], dropout=0.0)
    ckpt_path = resolve_path(args.checkpoint or cfg["eval"]["checkpoint"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    device = torch.device(args.device)
    model.to(device)
    metrics, _ = eval_live_windows(
        model, clips, index, meta, cfg, stats, device, int(cfg["eval"]["batch_size"]),
        args.num_workers, int(cfg["data"]["window_len"]), 30,
    )
    metrics.update({"split": args.split, "checkpoint": str(ckpt_path),
                    "checkpoint_epoch": ckpt.get("epoch"), "raw_root": str(root),
                    "coverage": coverage, "protocol_audit": str(audit_path),
                    "selected_on_this_validation": args.split == "val"})
    output = metrics_path
    output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{args.split}: windows={metrics['n']} watch={metrics['watch_acc']:.4f} "
          f"phone={metrics['phone_acc']:.4f} joint={metrics['joint_acc']:.4f} "
          f"seq_joint={metrics['seq_joint_acc']:.4f}")
    print(f"metrics: {output}")


if __name__ == "__main__":
    main()
