"""Physical invariants of the descriptive sensor diagnostics."""
import unittest

import numpy as np
import torch

from tools.diagnose_eight_action_groups import describe_windows
from mobileposer_research.position.data.live import rotate_model_heading


class ActionDiagnosticFeaturesTest(unittest.TestCase):
    def test_shared_heading_does_not_change_descriptors(self):
        rng = np.random.default_rng(42)
        t = torch.arange(120) * .03
        rotations = []
        for angle in (t, -2*t):
            c, s = angle.cos(), angle.sin()
            r = torch.zeros(120, 3, 3)
            r[:, 0, 0] = c; r[:, 0, 2] = s
            r[:, 1, 1] = 1; r[:, 2, 0] = -s; r[:, 2, 2] = c
            rotations.append(r)
        clip = dict(acc_w=torch.tensor(rng.normal(size=(120,3)),dtype=torch.float32),
                    acc_p=torch.tensor(rng.normal(size=(120,3)),dtype=torch.float32),
                    ori_w=rotations[0],ori_p=rotations[1],uwb=torch.linspace(.2,.8,120))
        before = describe_windows(clip, [0,15,30])
        changed = dict(clip)
        for device in ('w','p'):
            changed['acc_'+device],changed['ori_'+device] = rotate_model_heading(
                clip['acc_'+device],clip['ori_'+device],1.3)
        np.testing.assert_allclose(before,describe_windows(changed,[0,15,30]),atol=2e-4)
        # 0.03 and 0.06 radians per frame at 30 Hz.
        np.testing.assert_allclose(before[:,2],.9,atol=2e-4)
        np.testing.assert_allclose(before[:,3],1.8,atol=2e-4)


if __name__ == '__main__':
    unittest.main()
