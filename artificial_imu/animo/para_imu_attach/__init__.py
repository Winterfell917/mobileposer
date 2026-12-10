"""
ParaAttach: Parametric IMU-to-Body Attachment Simulator

This package provides utilities for simulating IMU sensor attachments
on the SMPL body model with configurable attachment parameters.

Modules:
    - core: Core attachment simulation logic (ParaAttach, AttachmentConfigGenerator)
    - static_config: Predefined attachment configurations (e.g., CONFIG_6IMU)
    - visualize_attachment: 3D visualization of skeleton + IMU attachments
"""

from .static_config import CONFIG_6IMU
from .core import ParaAttach, AttachmentConfigGenerator
from .wearing import WearingConfig, sample_wearing_config

__all__ = [
    "CONFIG_6IMU",
    "ParaAttach",
    "AttachmentConfigGenerator",
    "WearingConfig",
    "sample_wearing_config",
]

__version__ = "1.0.0"

