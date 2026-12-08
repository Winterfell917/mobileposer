"""Adapt a verified controlled-front delivery to the server v3 interface.

Run from the repository with python -m tools.import_controlled_front_eight.
All tensors are preserved; only schema/provenance metadata and paths change.
Source files are read-only. Existing destinations are rejected.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import shutil

import torch

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import load_live_clips, build_live_index
from mobileposer_research.position.evaluate_real import audit_clips
from mobileposer_research.position.placement import EIGHT_PROTOCOL, check_metadata, placement_labels, placement_metadata


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portable_path(value):
    p = Path(value.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or ":" in str(p):
        raise ValueError(f"invalid relative path: {value}")
    return p


def repo_path(path):
    return path.relative_to(resolve_path(".")).as_posix()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def adapt(lab, meta, quality, source_rel, source_hashes, dataset_id):
    """Check delivery semantics before declaring a server schema; no re-rotation."""
    assert lab["schema_version"] == 2 and lab["protocol_id"] == "real_uwb_controlled_front_v1"
    assert meta["coordinate"]["orientation"] == "R_MS=R_MI@R_IS"
    assert meta["coordinate"]["acceleration"] == "R_MI@R_IS@user_acc_S; m/s2"
    assert meta["coordinate"]["model_axes"] == {"Y": "up", "Z": "declared_forward"}
    assert meta["convention"]["r_mi_mode"] == "per_device"
    yw, yp = placement_labels(lab, meta, EIGHT_PROTOCOL)
    assert (int(lab["y_watch"]), int(lab["y_phone"])) == (yw, yp)
    assert quality["passed"] and quality["usable_for_position"] and not quality["errors"]
    assert lab["devices"] == ["apple_watch", "iphone"] and float(lab["fps"]) == 30
    n = len(lab["grid_time_s"])
    assert lab["acceleration"].shape == (n,2,3) and lab["orientation"].shape == (n,2,3,3)
    assert lab["uwb_timestamp_s"].dtype == torch.float64
    age = (lab["grid_time_s"][:,None]-lab["uwb_timestamp_s"])[lab["uwb_valid"].bool()]
    assert torch.isfinite(age).all() and float(age.min()) >= -1e-6 and float(age.max()) <= 0.500001
    session = meta["recording_session_id"]
    assert meta["session_id"] == session and quality["session_id"] == session
    for device in lab["devices"]:
        assert f"{device}-events-{session}.ndjson" in meta["source_files"]
        rmi = torch.tensor(meta["calibration"][device]["R_MI"], dtype=torch.float64)
        assert torch.isfinite(rmi).all() and rmi.shape == (3,3)
        assert (rmi.T@rmi-torch.eye(3)).abs().max() < 1e-5 and abs(torch.linalg.det(rmi)-1) < 1e-5
    new_lab, new_meta, new_quality = dict(lab), copy.deepcopy(meta), copy.deepcopy(quality)
    new_lab.update(schema_version=3, source_schema_version=2, **placement_metadata(EIGHT_PROTOCOL))
    new_meta["dataset_id"] = dataset_id
    new_meta["source_dataset_id"] = meta["dataset_id"]
    new_meta["uwb_timestamp_basis"] = "clip_relative"
    new_meta["time_origin_unix_ns"] = str(meta["grid_first_unix_ns"])
    new_meta["calibration_file"] = portable_path(meta["calibration_file"]).as_posix()
    new_meta["server_import"] = {
        "adapter": "controlled_front_eight_to_server_v3_v1", "source_clip": source_rel,
        "source_sha256": source_hashes, "source_schema_version": 2,
        "tensors_changed": False, "rmi_reapplied": False,
        "uwb_timestamp_basis": "clip_relative", "uwb_range_filter": "none_review_only",
    }
    # These are recorded identities and clock assumptions, not new measurements.
    new_quality["streams"] = {"session_ids": {d: session for d in lab["devices"]}}
    new_quality["time_offset_resolution"] = copy.deepcopy(meta["clock_models"])
    new_quality["per_source"] = {
        d: {**quality["native"]["sources"][d], "max_timestamp_gap_s":quality["native"]["sources"][d]["max_gap_s"]}
        for d in lab["devices"]
    }
    return new_lab, new_meta, new_quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split-prefix", required=True)
    parser.add_argument("--dataset-id", required=True)
    args = parser.parse_args()
    source, output = resolve_path(args.source), resolve_path(args.output)
    split_targets = {a: resolve_path(f"registry/splits/{args.split_prefix}_{a}.json") for a in ("development","external_test")}
    for target in (output, *split_targets.values()):
        if target.exists():
            raise FileExistsError(target)
    source_registry = source/"registry/datasets/real_uwb_controlled_front_v1_eight.json"
    registry = read_json(source_registry)
    check_metadata(registry, EIGHT_PROTOCOL, context="source registry")
    for rel, files in registry["files"].items():
        for name, expected in files.items():
            p = source/portable_path(rel)/name
            if sha(p) != expected:
                raise ValueError(f"source checksum mismatch: {p}")
    mappings, manifests, target_hashes = [], {}, {}
    for area in split_targets:
        source_split = source/f"registry/splits/{area}.json"
        split = read_json(source_split)
        check_metadata(split, EIGHT_PROTOCOL, context=area)
        rename = {}
        seen = set()
        for rel in split["clip_order"]:
            folder = source/area/portable_path(rel)
            lab = torch.load(folder/"labels.pt",map_location="cpu",weights_only=False)
            meta, quality = read_json(folder/"meta.json"), read_json(folder/"quality.json")
            new_rel = Path("clips")/meta["subject_id"]/meta["action"]/meta["wear"]/meta["clip_id"]
            new_rel = portable_path(new_rel.as_posix())
            if new_rel in seen:
                raise ValueError(f"duplicate target: {new_rel}")
            seen.add(new_rel)
            target = output/area/new_rel
            source_hashes = {name:sha(folder/name) for name in ("labels.pt","meta.json","quality.json")}
            new_lab, new_meta, new_quality = adapt(lab,meta,quality,repo_path(folder),source_hashes,args.dataset_id)
            target.mkdir(parents=True)
            torch.save(new_lab,target/"labels.pt")
            write_json(target/"meta.json",new_meta)
            write_json(target/"quality.json",new_quality)
            saved = torch.load(target/"labels.pt",map_location="cpu",weights_only=False)
            for key, value in lab.items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(saved[key],value,rtol=0,atol=0,equal_nan=True)
            calibration_rel = portable_path(meta["calibration_file"])
            calibration_target = output/area/calibration_rel
            if not calibration_target.exists():
                calibration_target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source/area/calibration_rel,calibration_target)
            target_hashes[repo_path(target)] = {name:sha(target/name) for name in source_hashes}
            rename[rel] = new_rel.as_posix()
            mappings.append({"source":repo_path(folder),"target":repo_path(target),"source_sha256":source_hashes})
        converted = {**split,"source_root":repo_path(output/area),"dataset_id":args.dataset_id,
                     "source_manifest":repo_path(source_split),"source_manifest_sha256":sha(source_split)}
        for key in ("clip_order","train_clips","val_clips","test_clips"):
            converted[key] = [rename[p] for p in split[key]]
        partitions = [p for k in ("train_clips","val_clips","test_clips") for p in converted[k]]
        assert len(partitions)==len(set(partitions)) and set(partitions)==set(converted["clip_order"])
        write_json(split_targets[area],converted)
        manifests[area] = {"path":repo_path(split_targets[area]),"sha256":sha(split_targets[area])}
    audits, coverage = {}, {}
    for area in split_targets:
        clips = load_live_clips(output/area,placement_protocol=EIGHT_PROTOCOL)
        audit = audit_clips([Path(c["path"]) for c in clips],placement_protocol=EIGHT_PROTOCOL)
        write_json(output/f"audit/{area}.json",audit)
        if audit["n_errors"]:
            raise RuntimeError(f"converted {area} audit failed; inspect {output}/audit")
        split = read_json(split_targets[area])
        index, _, cov = build_live_index(clips,90,15)
        local = torch.load(source/area/"window_sets"/area/"real_uwb_index.pt",map_location="cpu",weights_only=False)
        # Compare identities, independent of the two caches' ordering.
        reverse = {m["target"]:m["source"] for m in mappings}
        actual = Counter((reverse[repo_path(Path(clips[int(i)]["path"]))],int(start)) for i,start in index.tolist())
        expected = Counter((repo_path(source/area/portable_path(local["clip_dirs"][int(i)])),int(start)) for _,i,start in local["windows"])
        assert actual == expected, "window identities changed during import"
        audits[area] = {"errors":audit["n_errors"],"warnings":audit["warning_counts"]}
        coverage[area] = {"clips":len(clips),"windows":len(index),"window_identity_preserved":True}
    manifest = {"dataset_id":args.dataset_id,**placement_metadata(EIGHT_PROTOCOL),"source_root":repo_path(source),
                "source_registry_sha256":sha(source_registry),"adapter_sha256":sha(Path(__file__)),
                "splits":manifests,"clips":len(mappings),"coverage":coverage,"audits":audits,
                "tensors_changed":False,"uwb_range_filter":"none_review_only","source_to_target":mappings,
                "output_files":target_hashes}
    write_json(output/"import_manifest.json",manifest)
    print(json.dumps({k:manifest[k] for k in ("dataset_id","clips","coverage","audits","splits")},indent=2))


if __name__ == "__main__":
    main()
