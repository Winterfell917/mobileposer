"""Read-only inspection of a controlled-front eight-placement delivery.

Run as ``python -m tools.audit_eight_class_delivery --root ... --output ...``.
Writes only a new analysis directory; never changes delivered files or splits.
Windows paths are normalized in memory for inspection, not silently migrated.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import load_live_clip, pick_uwb_m, rotate_model_heading
from mobileposer_research.position.placement import EIGHT_PROTOCOL, check_metadata, placement_labels


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relative_path(value):
    return Path(value.replace("\\", "/"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = resolve_path(args.root), resolve_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    errors, rows, compatibility, hash_errors = [], [], Counter(), []
    registry = read_json(root / "registry/datasets/real_uwb_controlled_front_v1_eight.json")
    check_metadata(registry, EIGHT_PROTOCOL, context="delivery registry")
    registered = set()
    for rel, files in registry["files"].items():
        folder = root / relative_path(rel)
        for name, expected in files.items():
            p = folder / name
            registered.add(p)
            if not p.is_file() or sha(p) != expected:
                hash_errors.append(str(p.relative_to(root)))
    actual = {p for p in root.rglob("*") if p.is_file() and p.name in ("labels.pt", "meta.json", "quality.json")}
    split_subjects, split_sessions, split_hashes = defaultdict(set), defaultdict(set), defaultdict(set)
    sums = {key: [torch.zeros(25, dtype=torch.float64), torch.zeros(25, dtype=torch.float64), 0] for key in ("none", "uniform_yaw")}
    cache_comparisons, split_checks = {}, {}
    for area in ("development", "external_test"):
        manifest = read_json(root / f"registry/splits/{area}.json")
        check_metadata(manifest, EIGHT_PROTOCOL, context=area)
        paths = [relative_path(s).as_posix() for s in manifest["clip_order"]]
        parts = {}
        for part in ("train", "val", "test"):
            for rel in manifest[part + "_clips"]:
                key = relative_path(rel).as_posix()
                if key in parts:
                    errors.append([area, key, "duplicate partition membership"])
                parts[key] = part
        if len(paths) != len(set(paths)) or set(paths) != set(parts):
            errors.append([area, "clip_order differs from partition union or duplicates"])
        split_checks[area] = {"delivered_source_root": manifest["source_root"], "server_source_root": str(root / area),
                             "backslash_clip_paths": sum("\\" in s for s in manifest["clip_order"])}
        cache = torch.load(root / area / "window_sets" / area / "real_uwb_index.pt", map_location="cpu", weights_only=False)
        expected_windows = []
        for clip_id, rel in enumerate(paths):
            folder = root / area / rel
            try:
                lab = torch.load(folder / "labels.pt", map_location="cpu", weights_only=False)
                meta, quality = read_json(folder / "meta.json"), read_json(folder / "quality.json")
                yw, yp = placement_labels(lab, meta, EIGHT_PROTOCOL)
                assert (int(lab["y_watch"]), int(lab["y_phone"])) == (yw, yp), "explicit labels disagree"
                assert lab["devices"] == ["apple_watch", "iphone"], "device order"
                assert float(lab["fps"]) == 30.0, "fps"
                acc, ori, grid = lab["acceleration"], lab["orientation"], lab["grid_time_s"]
                n = len(grid)
                assert acc.shape == (n, 2, 3) and ori.shape == (n, 2, 3, 3), "IMU shape"
                for k in ("motion_valid", "uwb_valid", "uwb_distance_m", "uwb_timestamp_s"):
                    assert lab[k].shape == (n, 2), k + " shape"
                assert abs(float(grid[0])) < 1e-6 and float((grid.diff()-1/30).abs().max()) < 1e-6, "grid"
                valid_motion = lab["motion_valid"].bool()
                assert torch.isfinite(acc[valid_motion]).all() and torch.isfinite(ori[valid_motion]).all(), "nonfinite valid IMU"
                rotations = ori[valid_motion].double()
                orth = float((rotations.transpose(-1,-2) @ rotations - torch.eye(3)).abs().max())
                det = float((torch.linalg.det(rotations)-1).abs().max())
                assert max(orth,det) < 1e-2, "non-SO3 orientation"
                uwb, valid_uwb = pick_uwb_m(lab["uwb_distance_m"], lab["uwb_valid"], 0, 1)
                raw_valid = lab["uwb_valid"].bool()
                assert torch.isfinite(lab["uwb_distance_m"][raw_valid]).all(), "nonfinite valid UWB"
                assert (lab["uwb_distance_m"][raw_valid] >= 0).all(), "negative UWB"
                ages = (grid[:,None]-lab["uwb_timestamp_s"])[raw_valid]
                assert torch.isfinite(ages).all(), "nonfinite valid UWB ages"
                assert float(ages.min()) >= -1e-6 and float(ages.max()) <= 0.500001, "relative UWB hold age"
                valid = valid_motion.all(1) & valid_uwb & torch.isfinite(acc).flatten(1).all(1) & torch.isfinite(ori).flatten(1).all(1)
                starts = [s for s in range(0,n-90+1,15) if bool(valid[s:s+90].all())]
                possible = len(range(0,n-90+1,15))
                used_frames = torch.zeros(n, dtype=torch.bool)
                for s in starts:
                    used_frames[s:s+90] = True
                part, subject, combo = parts[rel], meta["subject_id"], meta["wear"]
                assert subject == relative_path(rel).parts[1] and combo == relative_path(rel).parts[2], "path/metadata mismatch"
                assert combo == registry["joint_classes"][4*yw+yp], "combo/label mismatch"
                assert quality["passed"] and quality["usable_for_position"] and not quality["errors"], "quality gate failed"
                cal = read_json(root / area / relative_path(meta["calibration_file"]))
                rmi_max, grav_max = 0.0, 0.0
                for device in lab["devices"]:
                    rmi = torch.tensor(meta["calibration"][device]["R_MI"],dtype=torch.float64)
                    saved = torch.tensor(cal["rmi"][device]["candidate_RMI"],dtype=torch.float64)
                    rmi_max = max(rmi_max,float((rmi-saved).abs().max()))
                    assert rmi.shape == (3,3) and torch.isfinite(rmi).all(), "RMI shape/finite"
                    assert float((rmi.T@rmi-torch.eye(3)).abs().max())<1e-5 and abs(float(torch.linalg.det(rmi))-1)<1e-5, "RMI non-SO3"
                    assert not cal["rmi"][device]["validation_issues"], "calibration issues"
                    grav_max = max(grav_max,cal["rmi"][device]["gravity_error_to_down_p95_deg"])
                assert rmi_max < 1e-8, "calibration/clip RMI mismatch"
                try:
                    load_live_clip(folder, placement_protocol=EIGHT_PROTOCOL)
                    compatibility["accepted"] += 1
                except Exception as exc:
                    compatibility[str(exc)] += 1
                expected_windows += [(part,clip_id,s) for s in starts]
                split_subjects[part].add(subject)
                split_sessions[part].add(meta["recording_session_id"])
                split_hashes[part].add(sha(folder/"labels.pt"))
                rows.append(dict(path=(Path(area)/rel).as_posix(),partition=part,subject=subject,combo=combo,
                    action=meta["action"],repeat=meta["repeat"],schema=lab["schema_version"],frames=n,
                    seconds=n/30,valid_seconds=int(valid.sum())/30,windows=len(starts),possible_windows=possible,
                    motion_valid_fraction=float(valid_motion.all(1).double().mean()),uwb_valid_fraction=float(valid_uwb.double().mean()),
                    uwb_min=float(uwb[valid_uwb].min()),uwb_max=float(uwb[valid_uwb].max()),uwb_mean=float(uwb[valid_uwb].mean()),
                    uwb_gt3_valid_frames=int(((uwb>3)&valid_uwb).sum()),
                    uwb_gt3_used_frames=int(((uwb>3)&used_frames).sum()),
                    uwb_gt3_windows=sum(bool((uwb[s:s+90]>3).any()) for s in starts),
                    uwb_used_frames=int(used_frames.sum()),
                    uwb_age_min=float(ages.min()),uwb_age_max=float(ages.max()),rotation_error=max(orth,det),
                    calibration_gravity_p95_max_deg=grav_max,session=meta["recording_session_id"],
                    clock_verified=bool(quality.get("clock_sync_accuracy_verified")),
                    watch_hz=quality["native"]["sources"]["apple_watch"]["median_hz"],
                    phone_hz=quality["native"]["sources"]["iphone"]["median_hz"]))
                if part == "train":
                    weights = torch.zeros(n,dtype=torch.float64)
                    for s in starts:
                        weights[s:s+90] += 1
                    for mode, angles in (("none",[None]),("uniform_yaw",[0,np.pi/2,np.pi,3*np.pi/2])):
                        for angle in angles:
                            a,r = acc,ori
                            if angle is not None:
                                a,r = rotate_model_heading(acc,ori,angle)
                            x = torch.cat((a[:,0]/30,r[:,0].flatten(1),a[:,1]/30,r[:,1].flatten(1),uwb[:,None]),1).double()
                            x = torch.where((weights>0)[:,None],x,0)
                            sums[mode][0] += (x*weights[:,None]).sum(0)
                            sums[mode][1] += (x.square()*weights[:,None]).sum(0)
                            sums[mode][2] += int(weights.sum())
            except Exception as exc:
                errors.append([area,rel,type(exc).__name__,str(exc)])
        saved = [tuple(w) for w in cache["windows"]]
        cache_comparisons[area] = {"windows_equal":saved==expected_windows,
            "window_multisets_equal":Counter(saved)==Counter(expected_windows),
            "cached_duplicate_windows":len(saved)-len(set(saved)),
            "missing_windows":list((Counter(expected_windows)-Counter(saved)).elements())[:10],
            "unexpected_windows":list((Counter(saved)-Counter(expected_windows)).elements())[:10],
            "clip_order_equal":[relative_path(p).as_posix() for p in cache["clip_dirs"]]==paths,
            "cached_windows":len(saved),"recomputed_windows":len(expected_windows),"index_fields":list(cache)}
    stats = {area:torch.load(root/area/"window_sets"/area/"norm_stats.pt",map_location="cpu",weights_only=False) for area in ("development","external_test")}
    normalization = {"test_equals_train":all(torch.equal(stats["development"][k],stats["external_test"][k]) for k in ("mean","std")),
                     "delivered_stats_fields":list(stats["development"])}
    for mode,(sx,sx2,n) in sums.items():
        mean=sx/n
        std=(sx2/n-mean.square()).clamp_min(1e-8).sqrt()
        normalization[mode]={"mean_max_abs_diff":float((mean-stats["development"]["mean"]).abs().max()),
                             "std_max_abs_diff":float((std-stats["development"]["std"]).abs().max())}
    def aggregate(keys):
        groups=defaultdict(list)
        for row in rows:
            groups[tuple(row[k] for k in keys)].append(row)
        return [dict(zip(keys,key),clips=len(items),**{k:sum(r[k] for r in items) for k in ("windows","possible_windows","seconds","valid_seconds")}) for key,items in sorted(groups.items())]
    missing=[]
    actions=sorted({r["action"] for r in rows})
    for subject in sorted({r["subject"] for r in rows}):
        for combo in registry["joint_classes"]:
            for action in actions:
                if not any(r["subject"]==subject and r["combo"]==combo and r["action"]==action for r in rows):
                    missing.append(dict(subject=subject,combo=combo,action=action))
    summary={"root":str(root),"files_checked":len(registered),"hash_errors":hash_errors,
             "unregistered_clip_files":[str(p.relative_to(root)) for p in sorted(actual-registered)],
             "errors":errors,"by_subject":aggregate(["subject","partition"]),"by_partition":aggregate(["partition"]),
             "by_subject_combo":aggregate(["subject","combo"]),"actions":actions,"missing_subject_combo_action":missing,
             "loader_compatibility":dict(compatibility),"split_paths":split_checks,"window_caches":cache_comparisons,
             "normalization":normalization,"excluded":registry["excluded"],
             "cross_partition_overlap":{a+"/"+b:{"subjects":sorted(split_subjects[a]&split_subjects[b]),
                 "sessions":sorted(split_sessions[a]&split_sessions[b]),"label_hashes":sorted(split_hashes[a]&split_hashes[b])}
                 for a,b in (("train","val"),("train","test"),("val","test"))},
             "extrema":{k:{"min":min(r[k] for r in rows),"max":max(r[k] for r in rows)} for k in
                 ("seconds","uwb_min","uwb_max","uwb_age_min","uwb_age_max","rotation_error","calibration_gravity_p95_max_deg","watch_hz","phone_hz")},
             "clock_accuracy_verified_clips":sum(r["clock_verified"] for r in rows)}
    summary["uwb_review"] = {
        "threshold_m":3.0,"purpose":"Review flag only, not a validated exclusion threshold; kept all supplied data unchanged.",
        "clips_with_valid_gt3":sum(r["uwb_gt3_valid_frames"]>0 for r in rows),
        "clips_with_used_gt3":sum(r["uwb_gt3_used_frames"]>0 for r in rows),
        "valid_frames_gt3":sum(r["uwb_gt3_valid_frames"] for r in rows),
        "used_frames_gt3":sum(r["uwb_gt3_used_frames"] for r in rows),
        "windows_gt3":sum(r["uwb_gt3_windows"] for r in rows),
        "worst_clips":sorted(rows,key=lambda r:r["uwb_max"],reverse=True)[:15],
    }
    output.mkdir(parents=True)
    (output/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    for name,items in (("clips",rows),("subject_combo",summary["by_subject_combo"]),("missing_conditions",missing)):
        if items:
            with (output/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
                writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    print(json.dumps({k:summary[k] for k in ("files_checked","hash_errors","errors","by_subject","loader_compatibility","window_caches","normalization","extrema")},indent=2))
    print("Report:",output/"summary.json")


if __name__ == "__main__":
    main()
