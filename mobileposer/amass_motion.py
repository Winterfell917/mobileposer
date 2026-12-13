"""AMASS SMPL+H conventions shared by the original and ParaAttach builders."""
import numpy as np
import torch


AMASS_TO_MODEL = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def sample_frames(raw, step):
    """Take the same source frames for local axis angles and root translations."""
    return (raw["poses"][::step].astype(np.float32),
            raw["trans"][::step].astype(np.float32), raw["betas"][:10])


def smpl24_axes(poses):
    """Map 52 SMPL+H joints to the original SMPL FK input, including hand proxies."""
    axes = poses.reshape(-1, 52, 3)
    body = axes[:, :24].clone()
    body[:, 23] = axes[:, 37]
    return body
