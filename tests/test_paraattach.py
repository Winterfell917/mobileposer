"""Physical and storage regression checks for the AMASS eight-placement adapter."""
from collections import Counter
import contextlib
import io
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import yaml

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data import load_config
from artificial_imu.animo.para_imu_attach.core import G
from mobileposer_research.position.data.build_paraattach import (
    DEFAULT_CONFIG, anomaly_counts, build, count_anomalies, load_smpl_models,
)
from mobileposer_research.position.data.calibrate_paraattach import subject_limits
from mobileposer_research.position.data.check_paraattach import (
    _acceleration_error, _check_hand_tpose, _check_strata, check,
)
from mobileposer_research.position.data.paraattach import (
    ParaAttach, acceleration_peaks, configured_smooth_n, extract_motion, region_generator,
    rotation_jumps, sample_for_split, simulate,
)
from mobileposer_research.position.data.paraattach_dataset import (
    ParaAttachDataset, load_index, read_clip, recipe_id, validate_config,
)
from mobileposer_research.position.placement import POCKET_PROTOCOL


class ParaAttachTest(unittest.TestCase):
    def test_smooth_n_cross_frame_difference(self):
        # A one-frame displacement distinguishes a wide difference from adjacent frames.
        pos = torch.zeros(2, 9, 6, 3)
        pos[0, 4, 5, 0] = 1.
        pos[1, :, :, 2] = torch.arange(9.)[:, None].square()

        def linear(p, **kwargs):
            state = dict(imu_position=p, imu_orientation=torch.eye(3).expand(*p.shape[:-1], 3, 3))
            return ParaAttach.calc_signal(state, fps=30, **kwargs)["acc_signal"] - G

        acc = linear(pos)
        torch.testing.assert_close(acc[0, :, 5, 0], torch.tensor([0., 0., 225., 0., -450., 0., 225., 0., 0.]))
        self.assertEqual(linear(pos, smooth_n=1)[0, 4, 5, 0], -1800.)
        self.assertEqual(linear(pos, smooth_n=3)[0, 4, 5, 0], -200.)
        self.assertTrue((acc[1, 1:-1, :, 2] == 1800.).all())
        self.assertGreater(_acceleration_error(pos, acc, 1), 0.)
        for length in (3, 4, 5, 9):
            p = pos[:, :length]
            for lag in (1, 2, 3, 8):
                self.assertLess(_acceleration_error(p, linear(p, smooth_n=lag), lag), 1e-4)
        with self.assertRaisesRegex(ValueError, "smooth_n"):
            linear(pos, smooth_n=0)

    def test_anomaly_config(self):
        cfg = load_config(resolve_path(DEFAULT_CONFIG))
        d = cfg["data"]
        self.assertEqual(d["smooth_n"], 2)
        limits = dict(wrist=100., thigh_pocket=90., hand=95.)
        self.assertEqual(d["anomaly_thresholds"], dict(rotation_jump_deg=45., acceleration_m_s2=limits))
        validate_config(cfg)
        v6 = load_config(resolve_path("configs/position/amass_paraattach_eight_v6.yaml"))
        validate_config(v6)
        self.assertEqual(v6["data"]["anomaly_thresholds"]["acceleration_m_s2"], 100.)
        identity = recipe_id(cfg)
        del d["smooth_n"]
        self.assertEqual(configured_smooth_n(d), 2)
        legacy = load_config(resolve_path("configs/position/amass_paraattach_eight_v5.yaml"))
        self.assertEqual(configured_smooth_n(legacy["data"]), 1)
        d["smooth_n"] = 1
        self.assertNotEqual(identity, recipe_id(cfg))
        for bad in (0, -1, True, 1.5):
            d["smooth_n"] = bad
            with self.assertRaisesRegex(ValueError, "smooth_n"):
                validate_config(cfg)
        d["smooth_n"] = 2
        for key, bad in (("rotation_jump_deg", 181), ("acceleration_m_s2", float("nan")),
                         ("acceleration_m_s2", 0), ("acceleration_m_s2", {"wrist": 100}),
                         ("acceleration_m_s2", dict(limits, hand=True)),
                         ("acceleration_m_s2", dict(limits, thigh_pocket=-1)),
                         ("acceleration_m_s2", dict(limits, wrist=float("inf")))):
            d["anomaly_thresholds"] = dict(rotation_jump_deg=45., acceleration_m_s2=100.)
            d["anomaly_thresholds"][key] = bad
            with self.assertRaisesRegex(ValueError, key):
                validate_config(cfg)

    def test_anomaly_subject_limits(self):
        # A short recording must still contribute its individual high percentile.
        result = subject_limits({"a": [np.zeros(100000)], "b": [np.array([92., 92.])]})
        self.assertEqual(result["threshold_m_s2"], 95)
        self.assertEqual(result["frames"], 100002)
        self.assertEqual(result["above_threshold"], 0)

    def test_anomaly_limits_by_placement(self):
        limits = load_config(resolve_path(DEFAULT_CONFIG))["data"]["anomaly_thresholds"]["acceleration_m_s2"]
        a = torch.zeros(1, 3, 6, 3)
        a[0, 0, :, 0] = torch.tensor([100, 100, 90, 90, 95, 95])
        a[0, 1, :, 0] = 93
        a[0, 2, :, 0] = 96
        peaks = acceleration_peaks(a, limits)
        self.assertEqual([(e["frame"], e["placement"], e["threshold_m_s2"]) for e in peaks],
                         [(1, "left_thigh_pocket", 90), (1, "right_thigh_pocket", 90),
                          (2, "left_thigh_pocket", 90), (2, "right_thigh_pocket", 90),
                          (2, "left_hand", 95), (2, "right_hand", 95)])
        self.assertEqual(acceleration_peaks(a, 100), [])
        counts = anomaly_counts(limits)
        count_anomalies(counts, "test", [], peaks)
        self.assertEqual(counts["test"]["peaks_by_placement"]["left_thigh_pocket"], 2)
        self.assertEqual(sum(counts["test"]["peaks_by_placement"].values()), 6)
        self.assertEqual(sum(counts["train"]["peaks_by_placement"].values()), 0)

    def test_rotation_jump_before_decimation(self):
        poses = np.zeros((6, 156))
        poses[1, 3 * 19] = math.pi / 2  # discarded when sampling 60 Hz at 30 Hz
        poses[:, 0] = np.deg2rad([179, -179] * 3)
        poses[1, 66] = math.pi  # finger rotations are out of scope
        jumps = rotation_jumps(poses, 60, 45)
        self.assertEqual([(e["raw_frame_from"], e["raw_frame_to"], e["joint"]) for e in jumps],
                         [(0, 1, "right_elbow"), (1, 2, "right_elbow")])
        self.assertAlmostEqual(jumps[0]["angle_deg"], 90.)
        self.assertEqual(jumps[0]["time_s"], 1 / 60)
        self.assertEqual(rotation_jumps(poses[::2], 30, 45), [])
        self.assertEqual(rotation_jumps(poses, 60, 91), [])

    def test_acceleration_anomaly_counting(self):
        a = torch.zeros(2, 5, 6, 3)
        a[:, 2, 4, :2] = torch.tensor([80., 80.])
        a[0, 1, 0, 0] = 100.
        peaks = acceleration_peaks(a, 100)
        self.assertNotIn("threshold_m_s2", peaks[0])
        self.assertEqual([(e["variant"], e["frame"], e["placement"]) for e in peaks],
                         [(0, 2, "left_hand"), (1, 2, "left_hand")])
        self.assertAlmostEqual(peaks[0]["norm_m_s2"], math.hypot(80, 80), places=4)
        counts = anomaly_counts()
        count_anomalies(counts, "train", [dict(joint_id=19)], peaks)
        self.assertEqual(counts["train"], dict(flagged_motions=1, rotation_motions=1, rotation_jumps=1,
                                              acceleration_motions=1, acceleration_peaks=2))
        self.assertEqual(counts["test"]["flagged_motions"], 0)

    def test_gender_templates(self):
        cfg = load_config(resolve_path(DEFAULT_CONFIG))
        validate_config(cfg)
        paths = cfg["data"]["smpl_files"]
        if not all(resolve_path(p).is_file() for p in paths.values()):
            self.skipTest("both SMPL templates required")
        models, hashes = load_smpl_models(cfg["data"])
        self.assertNotEqual(hashes["male"], hashes["female"])
        legacy = load_config(resolve_path("configs/position/amass_paraattach_eight_v4.yaml"))
        male, digest = load_smpl_models(legacy["data"])
        self.assertEqual(digest, hashes["male"])

        def extract(gender, body):
            with io.BytesIO() as raw:
                np.savez(raw, poses=np.zeros((6, 156)), trans=np.zeros((6, 3)),
                         betas=np.linspace(-0.5, 0.5, 16), gender=gender, mocap_framerate=60)
                raw.seek(0)
                return extract_motion(raw, body)

        female = extract(b" Female ", models)
        self.assertEqual(female["gender"], "female")
        torch.testing.assert_close(female["joint22"], extract("female", models["female"])["joint22"])
        old = extract("female", male)
        torch.testing.assert_close(extract("male", models)["joint22"], old["joint22"])
        self.assertFalse(torch.allclose(female["joint22"], old["joint22"]))
        for key in ("pose22", "trans", "betas"):
            torch.testing.assert_close(female[key], old[key])
        with self.assertRaisesRegex(ValueError, "unsupported AMASS gender"):
            extract("unknown", models)

    def test_template_config_is_unambiguous(self):
        cfg = load_config(resolve_path(DEFAULT_CONFIG))
        data = cfg["data"]
        data["smpl_file"] = data["smpl_files"]["male"]
        with self.assertRaisesRegex(ValueError, "either"):
            validate_config(cfg)
        del data["smpl_file"]
        del data["smpl_files"]["female"]
        with self.assertRaisesRegex(ValueError, "female"):
            validate_config(cfg)

    def test_split_sampling_and_seed_independence(self):
        cfg = load_config(resolve_path(DEFAULT_CONFIG))
        v3 = load_config(resolve_path("configs/position/amass_paraattach_eight_v3.yaml"))
        validate_config(v3)
        regions = cfg["data"]["regions"]
        gen = region_generator(regions)
        state = torch.random.get_rng_state()
        source = "CMU/01/01_01_poses.npz"
        train, val, test = [sample_for_split(gen, cfg, source, s) for s in ("train", "val", "test")]
        self.assertEqual([len(train), len(val), len(test)], [4, 4, 8])
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(val[:2], sample_for_split(gen, v3, source, "val"))
        self.assertEqual(test[:4], val)
        self.assertNotEqual(val, sample_for_split(gen, cfg, "different", "val"))
        cache_id = recipe_id(cfg)
        cfg["experiment"]["seed"] += 1
        self.assertEqual(recipe_id(cfg), cache_id)
        self.assertEqual(test, sample_for_split(gen, cfg, source, "test"))
        cfg["data"]["mount_seed"] += 1
        self.assertNotEqual(recipe_id(cfg), cache_id)
        self.assertNotEqual(test, sample_for_split(gen, cfg, source, "test"))
        for j in (1, 2, 20, 21):
            mid = 90 if j in (1, 2) else 30
            groups = {(m[j]["normal_flip"], abs(math.degrees(m[j]["normal_twist"])) >= mid)
                      for m in train}
            self.assertEqual(len(groups), 4)
        with self.assertRaisesRegex(ValueError, "coverage"):
            _check_strata(dict(source=source, attach_config=[train[0]] * 4), regions)
        for counts in ({"train": 4, "val": 4}, {"train": 2, "val": 4, "test": 8},
                       {"train": 4, "val": 0, "test": 8}):
            cfg["data"]["variants"] = counts
            with self.assertRaises(ValueError):
                validate_config(cfg)

    def test_tpose_front_and_back_on_both_hands(self):
        cfg = load_config(resolve_path(DEFAULT_CONFIG))
        regions = cfg["data"]["regions"]
        self.assertTrue(cfg["checks"]["hand_tpose"])
        self.assertEqual(regions["left_hand"]["normal_twist_deg"], [0, 60])
        self.assertEqual(regions["right_hand"]["normal_twist_deg"], [-60, 0])
        simulator = ParaAttach()
        pose = torch.eye(3).repeat(3, 22, 1, 1)
        # Turn around, then bend the wrists. Neither should change the T-pose rule.
        pose[1:, 0] = torch.diag(torch.tensor([-1., 1., -1.]))
        pose[2, 20:22] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        _, joints = simulator.body_model.forward_kinematics(R=pose, calc_joint=True)
        motion = dict(pose22=pose, joint22=joints, trans=torch.zeros(3, 3), fps=30)
        arm = torch.nn.functional.normalize(joints[0, 20:22] - joints[0, 18:20], dim=-1)
        for roll in (-60, 0, 60):
            for angle in (0, 30, 60):
                mounts = []
                for flip in (False, True):
                    for name, theta in (("left_hand", angle), ("right_hand", -angle)):
                        regions[name].update(radius_m=[0., 0.], axis_twist_deg=[roll, roll],
                                             normal_twist_deg=[theta, theta], normal_flip_prob=float(flip))
                    mounts.append(region_generator(regions).sample())
                signals = simulate(motion, mounts, simulator)
                y = signals["orientation"][:, 0, 4:6, :, 1]
                direction = torch.tensor([[-1., 1.], [1., -1.]])
                torch.testing.assert_close(y[..., 2].sign(), direction)
                torch.testing.assert_close((y * arm).sum(-1), direction * math.sin(math.radians(angle)))
                counts = Counter()
                clip = dict(**motion, **signals, source="test")
                self.assertLess(_check_hand_tpose(clip, simulator.body_model, counts), 2e-5)
                self.assertEqual(counts, dict(left_front=1, left_back=1, right_front=1, right_back=1))
        # Reproduce the old error for the unflipped left phone facing backward.
        mounts[0][20]["normal_twist"] *= -1
        clip.update(simulate(motion, mounts, simulator))
        self.assertGreater(_check_hand_tpose(clip, simulator.body_model, Counter()), 1.)

    def test_radius_and_signed_angle_config(self):
        regions = load_config(resolve_path(DEFAULT_CONFIG))["data"]["regions"]
        for name in ("left_hand", "right_hand"):
            self.assertEqual(regions[name]["radius_m"], [0., 0.02])
        for name in ("left_thigh_pocket", "right_thigh_pocket"):
            self.assertEqual(regions[name]["normal_twist_deg"], [60, 120])
        for name, key, value in (("left_hand", "radius_m", [-0.01, 0.02]),
                                 ("left_wrist", "radius_m", [0., 0.02]),
                                 ("left_hand", "normal_twist_mode", "y_toward_axis")):
            with self.assertRaisesRegex(ValueError, key):
                region_generator({**regions, name: {**regions[name], key: value}})

    def test_legacy_config_is_rejected(self):
        cfg = load_config(resolve_path(DEFAULT_CONFIG))
        cfg["data"]["placement_protocol"] = POCKET_PROTOCOL
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_acceleration_windows_and_training(self):
        cfg = load_config(resolve_path(DEFAULT_CONFIG))
        if not resolve_path(cfg["data"]["smpl_files"]["female"]).is_file():
            cfg = load_config(resolve_path("configs/position/amass_paraattach_eight_v4.yaml"))
        if "smpl_file" in cfg["data"] and not resolve_path(cfg["data"]["smpl_file"]).is_file():
            self.skipTest("SMPL model unavailable")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, cache = root / "raw", root / "cache"
            for subject, hz, seconds in (("01", 60, 4), ("02", 120, 4), ("03", 60, 1), ("04", 60, 4)):
                folder = raw / ("TotalCapture" if subject == "04" else "CMU") / subject
                folder.mkdir(parents=True)
                time = np.arange(hz * seconds) / hz
                # Constant nonzero acceleration along AMASS Z becomes model Y.
                # Keep a very different validation distribution to detect leakage.
                trans = np.zeros((len(time), 3))
                trans[:, 2] = (2 if subject in ("02", "04") else 0.5) * time**2
                poses = np.zeros((len(time), 156))
                if subject == "03":  # No complete windows. Both diagnostics must still run.
                    poses[1, 3 * 19] = math.pi / 2
                    trans[10, 0] = 1.
                np.savez(folder / "motion_poses.npz", poses=poses,
                         trans=trans, betas=np.zeros(16), gender="female" if subject == "02" else "male",
                         mocap_framerate=hz)
            cfg["data"].update(raw_dir=str(raw), out_dir=str(cache), amass_subsets=["CMU", "TotalCapture"],
                               val_subjects=["CMU/02"], test_subsets=["TotalCapture"])
            cfg["model"].update(n_hidden=8, n_lstm_layers=1, dropout=0.)
            cfg["train"].update(epochs=1, batch_size=16, run_dir=str(root / "run"),
                                ckpt_dir=str(root / "weights"), log_dir=str(root / "log"))
            with contextlib.redirect_stdout(io.StringIO()):
                summary = build(cfg)
            self.assertEqual(summary["short_without_windows"], 1)
            if "anomaly_thresholds" in cfg["data"]:
                train_counts = summary["anomalies"]["by_split"]["train"]
                self.assertEqual(train_counts["flagged_motions"], 1)
                self.assertEqual(train_counts["rotation_jumps"], 2)
                self.assertEqual(train_counts["acceleration_peaks"], 4 * 6 * 3)
                self.assertEqual(summary["smooth_n"], 2)
            if "smpl_files" in cfg["data"]:
                self.assertEqual(summary["by_template"], {"male": 3, "female": 1})
            self.assertEqual(summary["windows"], {"train": 64, "val": 64, "test": 128})
            with self.assertRaises(FileExistsError):
                build(cfg)
            index = load_index(cfg)
            stats = torch.load(cache / "norm_stats.pt", weights_only=True)
            dataset = ParaAttachDataset(cfg, "train", stats, index)
            clip = read_clip(cache, index["records"][0], index)
            self.assertNotEqual(clip["attach_config"][0], clip["attach_config"][1])
            test = ParaAttachDataset(cfg, "test", stats, index)
            self.assertEqual(test.rows[-1, 1].item(), 7)
            self.assertEqual(test[len(test)-1][0].shape, (90, 25))
            self.assertGreater((clip["imu_position"][0] - clip["imu_position"][1]).abs().max(), 0.001)
            actual = clip["acceleration"][:, 1:-1]
            torch.testing.assert_close(actual, actual.new_tensor([0., 1., 0.]).expand_as(actual),
                                       atol=0.003, rtol=0)
            self.assertAlmostEqual(stats["mean"][1].item(), 1/30, places=5)
            examples = []
            for i, (_, variant, combo, start) in enumerate(dataset.rows.tolist()):
                x, w, p = dataset[i]
                self.assertEqual(4*w + p, combo)
                self.assertIn(start, (1, 16))
                frame = x[0] * stats["std"] + stats["mean"]
                for channel, j in ((3, int(w)), (15, 2 + int(p))):
                    torch.testing.assert_close(frame[channel:channel+9],
                                               clip["orientation"][variant, start, j].flatten())
                pos = clip["imu_position"][variant, start]
                torch.testing.assert_close(frame[24], (pos[w] - pos[p+2]).norm())
                examples.append(x)
            frames = torch.cat(examples).double()
            torch.testing.assert_close(frames.mean(0), torch.zeros(25).double(), atol=5e-5, rtol=0)
            report = check(cfg)
            self.assertEqual(report["phone"], [8, 4])
            self.assertEqual(report["replayed_mount_sets"], {"train": 8, "val": 4, "test": 8})
            self.assertEqual(report["stratified_training_motions"], 2)
            config = root / "example.yaml"
            config.write_text(yaml.safe_dump(cfg))
            res = subprocess.run([sys.executable, "-m", "mobileposer_research.position.train",
                                  "--config", str(config), "--device", "cpu"],
                                 cwd=resolve_path("."), capture_output=True, text=True, timeout=90,
                                 env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertTrue((root / "weights/best_joint_acc.pt").exists())
            cfg["data"]["variants"]["test"] = 4
            with self.assertRaises(ValueError):
                load_index(cfg)
