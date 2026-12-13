import torch
import math
if __package__.startswith("artificial_imu."):
    from ...articulate.math.angular import euler_angle_to_rotation_matrix
else:  # Standalone animo package when launched from artificial_imu/.
    from articulate.math.angular import euler_angle_to_rotation_matrix


def _sample_euler_axis(n_sample, axis_range, device='cpu'):
    """采样单轴欧拉角（弧度）。

    axis_range 支持两种形态：
      - float：全体样本共用，区间 [-axis_range, axis_range]（角度制）；0 -> 该轴不旋转
      - Tensor [n_sample]：**逐样本**范围（角度制），用于「不同 IMU 用不同漂移强度」
    """
    if torch.is_tensor(axis_range):
        rad = axis_range.to(device=device).reshape(n_sample).to(torch.float32) * (math.pi / 180)
        return torch.empty(n_sample, device=device).uniform_(-1, 1) * rad
    if axis_range == 0:
        return torch.zeros(n_sample, device=device)
    rad = axis_range * math.pi / 180
    return torch.empty(n_sample, device=device).uniform_(-rad, rad)


def euler_space_sampling(n_sample, x_range, y_range, z_range, device='cpu'):
    """
    在欧拉角空间随机采样旋转矩阵。

    对每个样本独立采样 XYZ 三轴欧拉角（角度制），转为弧度后构造旋转矩阵。
    某轴 range=0 时该轴不旋转。

    Args:
        n_sample: int, 采样数量
        x_range: float 或 Tensor[n_sample], X 轴旋转范围（度），实际区间 [-x_range, x_range]
        y_range: float 或 Tensor[n_sample], Y 轴旋转范围（度）
        z_range: float 或 Tensor[n_sample], Z 轴旋转范围（度）
        device: 计算设备

    Returns:
        rot_mats: [n_sample, 3, 3] 旋转矩阵
    """
    euler_angles = torch.zeros(n_sample, 3, device=device)
    for axis, rng in enumerate((x_range, y_range, z_range)):
        euler_angles[:, axis] = _sample_euler_axis(n_sample, rng, device)
    return euler_angles
