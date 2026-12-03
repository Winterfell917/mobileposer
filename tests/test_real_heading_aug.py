"""Geometry and split invariants for recorded-window heading augmentation."""
from __future__ import annotations

import math
import unittest

import torch

from mobileposer_research.position.data.live import (
    LiveRmsPosDataset,
    compute_live_norm_stats,
    live_window_features,
)
from mobileposer_research.position.data.heading_eval_views import angle_plan, window_identity


class RealHeadingAugTest(unittest.TestCase):
    def setUp(self) -> None:
        t = 6
        eye = torch.eye(3).repeat(t, 1, 1)
        self.clip = {
            "acc_w": torch.tensor([[1.0, 2.0, 3.0]]).repeat(t, 1),
            "ori_w": eye,
            "acc_p": torch.tensor([[-2.0, 4.0, 1.0]]).repeat(t, 1),
            "ori_p": eye.clone(),
            "uwb": torch.arange(t, dtype=torch.float32) * 0.1 + 0.5,
            "y_watch": 0,
            "y_phone": 1,
        }
        self.index = torch.tensor([[0, 0]], dtype=torch.long)

    def test_shared_yaw_preserves_geometry_uwb_and_labels(self) -> None:
        raw = live_window_features(self.clip, 0, 6, 30.0)
        turned = live_window_features(self.clip, 0, 6, 30.0, yaw_rad=math.pi / 2)
        q = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        torch.testing.assert_close(turned[:, 0:3], raw[:, 0:3] @ q.T, atol=1e-7, rtol=0)
        torch.testing.assert_close(turned[:, 12:15], raw[:, 12:15] @ q.T, atol=1e-7, rtol=0)
        torch.testing.assert_close(turned[:, 3:12].reshape(-1, 3, 3), q @ self.clip["ori_w"], atol=1e-7, rtol=0)
        torch.testing.assert_close(turned[:, 15:24].reshape(-1, 3, 3), q @ self.clip["ori_p"], atol=1e-7, rtol=0)
        before_relative = self.clip["ori_w"].transpose(-1, -2) @ self.clip["ori_p"]
        after_relative = turned[:, 3:12].reshape(-1, 3, 3).transpose(-1, -2) @ turned[:, 15:24].reshape(-1, 3, 3)
        torch.testing.assert_close(after_relative, before_relative, atol=1e-7, rtol=0)
        torch.testing.assert_close(turned[:, 24], raw[:, 24], atol=0, rtol=0)
        _, yw, yp = LiveRmsPosDataset([self.clip], self.index, window_len=6, acc_scale=30.0, heading_aug="uniform_yaw")[0]
        self.assertEqual((int(yw), int(yp)), (0, 1))

    def test_train_changes_but_validation_remains_raw(self) -> None:
        train = LiveRmsPosDataset([self.clip], self.index, window_len=6, acc_scale=30.0, heading_aug="uniform_yaw")
        val = LiveRmsPosDataset([self.clip], self.index, window_len=6, acc_scale=30.0)
        torch.manual_seed(1)
        first, *_ = train[0]
        second, *_ = train[0]
        self.assertFalse(torch.equal(first, second))
        torch.testing.assert_close(val[0][0], live_window_features(self.clip, 0, 6, 30.0), atol=0, rtol=0)
        torch.testing.assert_close(first[:, 24], val[0][0][:, 24], atol=0, rtol=0)

    def test_uniform_yaw_stats_are_rotation_invariant(self) -> None:
        stats = compute_live_norm_stats([self.clip], self.index, window_len=6, acc_scale=30.0, heading_aug="uniform_yaw")
        self.assertAlmostEqual(float(stats["mean"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(stats["mean"][2]), 0.0, places=6)
        self.assertAlmostEqual(float(stats["mean"][1]), 2 / 30, places=6)
        self.assertAlmostEqual(float(stats["mean"][24]), float(self.clip["uwb"].mean()), places=6)
        expected_var = float(self.clip["uwb"].var(unbiased=False))
        self.assertAlmostEqual(float(stats["std"][24]) ** 2, expected_var, places=6)

    def test_frozen_evaluation_views_are_reproducible_and_keep_uwb(self) -> None:
        angles = angle_plan([42, 43, 44], 8)
        torch.testing.assert_close(angles, angle_plan([42, 43, 44], 8), atol=0, rtol=0)
        self.assertFalse(torch.equal(angles[0], angles[1]))
        self.assertTrue(bool(((angles >= -math.pi) & (angles < math.pi)).all()))
        raw = live_window_features(self.clip, 0, 6, 30.0)
        for angle in angles[:, 0]:
            rotated = live_window_features(self.clip, 0, 6, 30.0, yaw_rad=float(angle))
            torch.testing.assert_close(rotated[:, 24], raw[:, 24], atol=0, rtol=0)
        digest = window_identity(["clip-a"], self.index, 6)
        self.assertNotEqual(digest, window_identity(["clip-a"], self.index, 5))


if __name__ == "__main__":
    unittest.main()
