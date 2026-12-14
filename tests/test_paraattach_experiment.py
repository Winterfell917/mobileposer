"""Contract checks for GPU-resident windows and eight-class evaluation on CPU."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mobileposer_research.position.data.paraattach_dataset import ParaAttachDataset
from mobileposer_research.position.evaluate_paraattach import summarize
from mobileposer_research.position.train_paraattach import WindowBank


class ExperimentTest(unittest.TestCase):
    def test_all_pairs_and_overlap(self):
        rng = torch.Generator().manual_seed(42)
        clips, rows = {}, []
        for i, frames in enumerate((9, 11)):
            clips[i] = dict(
                variants=2,
                acceleration=torch.randn(2, frames, 6, 3, generator=rng),
                orientation=torch.randn(2, frames, 6, 3, 3, generator=rng),
                uwb_distance_m=torch.randn(2, frames, 8, generator=rng),
            )
            rows.extend((i, variant, combo, start) for variant in range(2) for combo in range(8)
                        for start in (1, frames - 6))
        ds = ParaAttachDataset.__new__(ParaAttachDataset)
        ds.clips = clips.copy()
        ds.root = None
        ds.rows = torch.tensor(rows)
        ds.length, ds.scale = 5, 30.
        ds.mean, ds.std = torch.arange(25.) / 10, torch.arange(1., 26.)
        ds.index = dict(variants={"train": 2}, records=[
            dict(i=i, frames=n, split="train") for i, n in enumerate((9, 11))])
        reference = [torch.stack(t) for t in zip(*(ds[i] for i in range(len(ds))))]
        with patch("mobileposer_research.position.train_paraattach.read_clip",
                   side_effect=lambda root, record, idx: clips[record["i"]]):
            bank = WindowBank(ds, torch.device("cpu"))
        batches = list(bank.batches(11))
        self.assertEqual(len(batches[-1][0]), 9)
        for ref, tensors in zip(reference, zip(*batches)):
            torch.testing.assert_close(ref, torch.cat(tensors))
        for x, w, p in bank.batches(13, shuffle=True):
            self.assertEqual(x.shape[1:], (5, 25))
            self.assertTrue(((w * 4 + p) < 8).all())

    def test_vote_per_mount_and_combo(self):
        meta, values = [], []
        for v in range(2):
            for label in range(8):
                for frame in range(3):
                    predicted = label ^ int(frame == 0)
                    values.append((*divmod(label, 4), *divmod(predicted, 4)))
                    meta.append(dict(seq=(1, v, label)))
        metrics = summarize(np.array(values), meta)
        self.assertEqual(metrics["n_seq"], 16)
        self.assertEqual(metrics["seq_joint_acc"], 1.)
        self.assertAlmostEqual(metrics["macro_f1"], 2/3)
        self.assertAlmostEqual(metrics["joint_acc"], 2/3)
        self.assertEqual(metrics["phone_type_acc"], 1.)
        self.assertEqual(metrics["joint_support"], [6]*8)
