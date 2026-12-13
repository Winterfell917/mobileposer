"""Eight-placement training/evaluation and legacy checkpoint contract checks."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.placement import (
    EIGHT_PROTOCOL, POCKET_PROTOCOL, placement_metadata, config_protocol, check_checkpoint,
)
from mobileposer_research.position.models import PosClassifier
from mobileposer_research.position.data.live import load_live_clip
from mobileposer_research.position.metrics import eight_class_metrics


def tiny_config():
    return {"data": {"source": "real_uwb", "placement_protocol": EIGHT_PROTOCOL, "input_dim": 25},
            "model": {"n_hidden": 8, "n_lstm_layers": 1, "bidirectional": True, "dropout": 0.0,
                      "n_phone_classes": 4}}


class EightPlacementTest(unittest.TestCase):
    def test_relative_uwb_timing_preserves_causal_hold_semantics(self):
        from mobileposer_research.position.evaluate_real import audit_clip
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            lab = {"schema_version":3,"devices":["apple_watch","iphone"],"fps":30,
                   "grid_time_s":torch.arange(3,dtype=torch.float64)/30,
                   "acceleration":torch.zeros(3,2,3),"orientation":torch.eye(3).repeat(3,2,1,1),
                   "motion_valid":torch.ones(3,2,dtype=torch.bool),"uwb_valid":torch.ones(3,2,dtype=torch.bool),
                   "uwb_timestamp_s":torch.full((3,2),-.1,dtype=torch.float64)}
            meta = {**placement_metadata(EIGHT_PROTOCOL),"watch_placement":"left_wrist",
                    "phone_placement":"left_hand","convention":{"r_mi_mode":"per_device"},
                    "calibration":{d:{"R_MI":torch.eye(3).tolist()} for d in lab["devices"]},
                    "uwb_timestamp_basis":"clip_relative"}
            (path/"meta.json").write_text(json.dumps(meta))
            (path/"quality.json").write_text(json.dumps({"streams":{"session_ids":{d:"session" for d in lab["devices"]}}}))
            torch.save(lab,path/"labels.pt")
            report = audit_clip(path,placement_protocol=EIGHT_PROTOCOL)
            self.assertEqual(report["errors"],[])
            self.assertAlmostEqual(report["timing"]["uwb_valid_age_min_s"],.1)
            for timestamp in (.1,-.6,float('nan')):
                lab["uwb_timestamp_s"][0,0] = timestamp
                torch.save(lab,path/"labels.pt")
                self.assertTrue(audit_clip(path,placement_protocol=EIGHT_PROTOCOL)["errors"])

    def test_heads_backward_and_legacy_state_compatibility(self):
        cfg = tiny_config()
        model = PosClassifier.from_config(cfg)
        x = torch.randn(8, 4, 25)
        w, p = model(x)
        self.assertEqual(w.shape, (8, 2))
        self.assertEqual(p.shape, (8, 4))
        loss = torch.nn.functional.cross_entropy(w, torch.arange(8)//4)
        loss += torch.nn.functional.cross_entropy(p, torch.arange(8)%4)
        loss.backward()
        self.assertTrue(torch.isfinite(model.head_phone.weight.grad).all())
        legacy_cfg = copy.deepcopy(cfg)
        legacy_cfg["data"].pop("placement_protocol")
        legacy_cfg["model"].pop("n_phone_classes")
        legacy = PosClassifier(n_input=25, n_hidden=8, n_lstm_layers=1, dropout=0)
        reloaded = PosClassifier.from_config(legacy_cfg)
        reloaded.load_state_dict(legacy.state_dict(), strict=True)
        for a, b in zip(legacy(x), reloaded(x)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        old_checkpoint = {"model": legacy.state_dict(), "cfg": legacy_cfg}
        check_checkpoint(old_checkpoint, legacy_cfg)
        with self.assertRaises(ValueError):
            check_checkpoint(old_checkpoint, cfg)
        bad = tiny_config()
        bad["model"]["n_phone_classes"] = 2
        with self.assertRaises(ValueError):
            config_protocol(bad)

    def test_eight_class_metrics_do_not_alias_side_type_or_joint(self):
        pred = {"yw": np.array([0, 1, 1]), "yp": np.array([0, 3, 0]),
                "pw": np.array([1, 0, 1]), "pp": np.array([2, 2, 0])}
        meta = [{"seq": i, "path": str(i), "action": "test"} for i in range(3)]
        m = eight_class_metrics(pred, meta)
        self.assertEqual(np.shape(m["cm_phone"]), (4, 4))
        self.assertEqual(np.shape(m["cm_joint8"]), (8, 8))
        self.assertEqual(m["cm_joint8"][0][6], 1)
        self.assertEqual(m["cm_joint8"][7][2], 1)
        self.assertEqual(m["errors"]["both_wrong"], 2)
        self.assertEqual(m["errors"]["complete_mirror"], 1)
        self.assertEqual(m["by_combo"]["lw_rh"]["n"], 0)
        self.assertIsNone(m["by_combo"]["lw_rh"]["joint_acc"])
        self.assertAlmostEqual(m["seq_joint_acc"], 1/3)

    def test_end_to_end_build_train_eval_explicit_eight_classes(self):
        with tempfile.TemporaryDirectory(prefix="position-eight-test-") as temp:
            root = Path(temp)
            raw = root / "raw"
            metadata = placement_metadata(EIGHT_PROTOCOL)
            clips, train, val = [], [], []
            for group in (1, 2):
                for yw in range(2):
                    for yp in range(4):
                        rel = f"action/{metadata['joint_classes'][4*yw+yp]}/g{group}"
                        path = raw / rel
                        path.mkdir(parents=True)
                        t = 6
                        lab = {"schema_version": 3, "devices": ["apple_watch", "iphone"],
                               "acceleration": torch.randn(t, 2, 3),
                               "orientation": torch.eye(3).repeat(t, 2, 1, 1),
                               "motion_valid": torch.ones(t, 2, dtype=torch.bool),
                               "uwb_valid": torch.ones(t, 2, dtype=torch.bool),
                               "uwb_distance_m": torch.full((t, 2), .5), "fps": 30,
                               "grid_time_s": torch.arange(t, dtype=torch.float64)/30}
                        torch.save(lab, path / "labels.pt")
                        meta = {**metadata, "watch_placement": metadata['watch_classes'][yw],
                                "phone_placement": metadata['phone_classes'][yp],
                                "action": "action", "group": group,
                                "convention": {"r_mi_mode": "per_device"},
                                "calibration": {"apple_watch": {"R_MI": torch.eye(3).tolist()},
                                                "iphone": {"R_MI": [[0,0,1],[0,1,0],[-1,0,0]]}}}
                        (path / "meta.json").write_text(json.dumps(meta))
                        (path / "quality.json").write_text(json.dumps({"streams": {"session_ids": {"apple_watch": rel, "iphone": rel}}}))
                        c = load_live_clip(path, placement_protocol=EIGHT_PROTOCOL)
                        self.assertEqual((c["y_watch"], c["y_phone"]), (yw, yp))
                        with self.assertRaises(ValueError):
                            load_live_clip(path)
                        clips.append(rel)
                        (train if group == 1 else val).append(rel)
            split = {**metadata, "source_root": str(raw), "clip_order": clips,
                     "train_clips": train, "val_clips": val}
            manifest = root / "split.json"
            manifest.write_text(json.dumps(split))
            cfg = tiny_config()
            if getattr(self, "transformer", False):
                cfg["model"] = dict(architecture="transformer", d_model=16, n_heads=2,
                                    n_layers=2, dim_feedforward=32, dropout=0.1, n_phone_classes=4)
            cfg["experiment"] = {"name": "temporary-eight-class-smoke", "seed": 42}
            cfg["data"].update(raw_real_uwb_dir=str(raw), split_manifest=str(manifest),
                               out_dir=str(root / "cache"), fps=30, window_len=4,
                               train_stride=2, test_stride=2, acc_scale=30., use_uwb=True,
                               heading_aug="uniform_yaw", phone_orientation_aug=getattr(self, "phone_aug", "none"))
            cfg["train"] = {"run_dir": str(root / "run"), "ckpt_dir": str(root / "run/checkpoints"),
                            "log_dir": str(root / "run/logs"), "batch_size": 8, "num_workers": 0,
                            "lr": .001, "weight_decay": 0., "epochs": 1, "device": "cpu", "log_every": 1}
            cfg["eval"] = {"checkpoint": str(root / "run/checkpoints/best_joint_acc.pt"),
                           "batch_size": 8, "log_dir": str(root / "evaluation")}
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump(cfg))
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            def run(module, *args, ok=True):
                result = subprocess.run([sys.executable, "-m", "mobileposer_research.position."+module,
                                         "--config", str(config), *args], cwd=resolve_path("."),
                                        env=env, text=True, capture_output=True, timeout=90)
                if ok:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                return result
            run("data.build_real_uwb")
            run("train", "--device", "cpu")
            run("evaluate_real", "--split", "val", "--device", "cpu")
            m = json.loads((root / "evaluation/metrics_real_val.json").read_text())
            self.assertEqual(m["n"], 16)
            self.assertEqual(m["joint_support"], [2]*8)
            self.assertEqual(len(m["cm_phone"]), 4)
            self.assertEqual(len(m["cm_joint8"]), 8)
            checkpoint = torch.load(cfg["eval"]["checkpoint"], weights_only=False)
            check_checkpoint(checkpoint, cfg)
            self.assertEqual(checkpoint["model"]["head_phone.weight"].shape[0], 4)
            # Splits must not leak, and the builder must reject unsafe clip paths.
            split["val_clips"] = train
            manifest.write_text(json.dumps(split))
            self.assertIn("overlap", run("data.build_real_uwb", "--dry-run", ok=False).stderr)
            split["clip_order"][0] = "../outside"
            manifest.write_text(json.dumps(split))
            self.assertIn("escapes", run("data.build_real_uwb", "--dry-run", ok=False).stderr)


    def test_end_to_end_transformer(self):
        self.transformer = True
        self.test_end_to_end_build_train_eval_explicit_eight_classes()

    def test_end_to_end_pocket_flip_training_and_unmodified_validation(self):
        self.phone_aug = "pocket_flip4"
        self.test_end_to_end_build_train_eval_explicit_eight_classes()


if __name__ == "__main__":
    unittest.main()
