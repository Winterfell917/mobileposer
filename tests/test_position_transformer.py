import copy
import unittest

import torch

from mobileposer_research.position.models import PosClassifier
from mobileposer_research.position.placement import EIGHT_PROTOCOL, check_checkpoint, placement_metadata
from tools.eight_transformer_cv import plan, RUN


class TransformerTest(unittest.TestCase):
    def test_full_window_and_checkpoint_identity(self):
        configs, jobs = plan()
        for cfg in configs.values():
            self.assertTrue(cfg["train"]["ckpt_dir"].startswith(RUN + "/"))
            self.assertTrue(cfg["eval"]["checkpoint"].startswith(RUN + "/"))
        cfg = configs[jobs[0]["configs"]["selection"]]
        model = PosClassifier.from_config(cfg)
        x = torch.randn(3, 90, 25, requires_grad=True)
        watch, phone = model(x)
        self.assertEqual(watch.shape, (3, 2))
        self.assertEqual(phone.shape, (3, 4))
        (watch.square().mean() + phone.square().mean()).backward()
        for group in (x.grad[..., :12], x.grad[..., 12:24], x.grad[..., 24:]):
            self.assertTrue(torch.isfinite(group).all() and group.abs().sum() > 0)
        model.eval()
        with torch.no_grad():
            self.assertFalse(torch.allclose(model.encode(x), model.encode(x.flip(1))))
        payload = dict(placement_metadata(EIGHT_PROTOCOL), cfg=cfg, model=model.state_dict())
        check_checkpoint(payload, cfg)
        other = copy.deepcopy(cfg)
        other["model"]["n_heads"] = 8
        with self.assertRaisesRegex(ValueError, "n_heads"):
            check_checkpoint(payload, other)
        other["model"]["architecture"] = "bilstm"
        with self.assertRaisesRegex(ValueError, "architecture"):
            check_checkpoint(payload, other)
