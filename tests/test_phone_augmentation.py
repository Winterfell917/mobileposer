"""Physical consistency, equal-weight moments, hand protection and recipe guards."""
import copy
import math
import unittest
import torch

from mobileposer_research.position.data.live import LiveRmsPosDataset, live_window_features, compute_live_norm_stats
from mobileposer_research.position.data.phone_augmentation import flip_matrix, check_aug_metadata


class PhoneAugmentationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        r = torch.linalg.qr(torch.randn(5, 3, 3)).Q
        r[:, :, 0] *= torch.linalg.det(r)[:, None]
        self.clip = {"acc_w": torch.randn(5, 3), "acc_p": torch.randn(5, 3),
                     "ori_w": r, "ori_p": r.roll(1, 0), "uwb": torch.linspace(.3, .8, 5),
                     "y_watch": 0, "y_phone": 0}

    def test_right_rotation_preserves_physical_acceleration_and_other_channels(self):
        c = self.clip
        baseline = live_window_features(c, 0, 5, 30.)
        before = {k: v.clone() for k, v in c.items() if torch.is_tensor(v)}
        for flip in range(4):
            f = flip_matrix(flip, c["ori_p"])
            torch.testing.assert_close(f.T @ f, torch.eye(3))
            self.assertEqual(float(torch.linalg.det(f)), 1.)
            x = live_window_features(c, 0, 5, 30., phone_flip=flip)
            torch.testing.assert_close(x[:, :15], baseline[:, :15], atol=0, rtol=0)
            torch.testing.assert_close(x[:, 24], baseline[:, 24], atol=0, rtol=0)
            r = x[:, 15:24].reshape(-1, 3, 3)
            torch.testing.assert_close(r, c["ori_p"] @ f)
            a_s = torch.einsum('tji,tj->ti', c["ori_p"], c["acc_p"])
            new_a_s = a_s @ f
            torch.testing.assert_close(torch.einsum('tij,tj->ti', r, new_a_s), c["acc_p"])
        for k, v in before.items():
            torch.testing.assert_close(c[k], v, atol=0, rtol=0)

    def test_combined_yaw_hand_exclusion_and_default_validation(self):
        c = self.clip
        q = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        f = flip_matrix(1, c["ori_p"])
        x = live_window_features(c, 0, 5, 30., yaw_rad=math.pi / 2, phone_flip=1)
        torch.testing.assert_close(x[:, 15:24].reshape(-1, 3, 3), q @ c["ori_p"] @ f)
        hand = dict(c, y_phone=2)
        for flip in range(4):
            torch.testing.assert_close(live_window_features(hand, 0, 5, 30., phone_flip=flip),
                                       live_window_features(hand, 0, 5, 30.), atol=0, rtol=0)
        index = torch.tensor([[0, 0]])
        ds = LiveRmsPosDataset([c], index, window_len=5, acc_scale=30., phone_orientation_aug="pocket_flip4")
        views = set()
        for _ in range(40):
            x, yw, yp = ds[0]
            self.assertEqual((int(yw), int(yp)), (0, 0))
            views.add(tuple(x[:, 15:24].flatten().tolist()))
        self.assertEqual(len(views), 4)
        val = LiveRmsPosDataset([c], index, window_len=5, acc_scale=30.)
        torch.testing.assert_close(val[0][0], live_window_features(c, 0, 5, 30.), atol=0, rtol=0)

    def test_moments_equal_explicit_quadrature_without_overweighting_pockets(self):
        hand = copy.deepcopy(self.clip)
        hand.update(y_phone=3, uwb=torch.full((5,), 2.))
        clips = [self.clip, hand]
        index = torch.tensor([[0, 0], [1, 0]])
        for mode in ("full", "acc", "ori"):
            stats = compute_live_norm_stats(clips, index, window_len=5, acc_scale=30.,
                heading_aug="uniform_yaw", phone_orientation_aug="pocket_flip4", feat_mode=mode)
            # Enumerate 4 views for BOTH recordings: hand views repeat unchanged,
            # so each original recording still has equal total probability mass.
            x = torch.cat([live_window_features(c, 0, 5, 30., feat_mode=mode, yaw_rad=a, phone_flip=f)
                for c in clips for a in (0, math.pi/2, math.pi, 3*math.pi/2) for f in range(4)]).double()
            torch.testing.assert_close(stats["mean"], x.mean(0).float(), atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(stats["std"], x.var(0, unbiased=False).clamp_min(1e-8).sqrt().float(), atol=1e-6, rtol=1e-5)
            self.assertAlmostEqual(float(stats["mean"][-1]), 1.275, places=6)

    def test_mismatched_recipe_rejected_legacy_none_allowed(self):
        check_aug_metadata({}, {"data": {}})
        with self.assertRaises(ValueError):
            check_aug_metadata({}, {"data": {"phone_orientation_aug": "pocket_flip4"}})


if __name__ == "__main__":
    unittest.main()
