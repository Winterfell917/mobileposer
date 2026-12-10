"""
wearing.py: 随机穿戴配置采样（支持"任意数量关节"的 IMU 增强）

为 UnioMotion / ParaAttach 合成训练数据提供"任意子集 + 任意 ego"的穿戴配置采样：
  - 在给定候选关节集合中随机采样 1~10 个 IMU；
  - ego IMU（定义全局坐标系的传感器，其 mounting offset/drift = 单位阵）优先从
    采样结果中的 {0, 15} 中选，否则从采样结果中随机选；
  - 返回 WearingConfig，含 joint_ids / ego_joint / ego_imu_idx / attach_config / build_cond()。

下游集成（替换现有固定 index_imu + yaw_except_idx=-1 的写法）：
  1) ParaAttach.forward(pose, joint, trans, wearing.attach_config)  合成 IMU；
  2) para_attach.apply_random_static_drift(state, yaw_except_idx=wearing.ego_imu_idx)
     让 ego 免 yaw 漂移。若要把 ego 当作真正的"世界系锚点"（mounting offset = 单位阵），
     还应把该 IMU 的 ori_offset 误差置恒等（见 my_trainer._produce_synthetic 的 drift/offset 增强段）；
  3) wearing.build_cond(dim=22) 得到 UnioMotion 的 cond one-hot（标记 ego 关节）。
"""

from __future__ import annotations

import math
import numpy as np
import torch
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .core import AttachConfig  # Dict[JointKey, AttachParam | List[AttachParam]]

DEFAULT_EGO_PRIORITY = (0, 15)
DEFAULT_NUM_JOINTS = 22

# ---- 穿戴半径兜底范围（米）：关节未在 JOINT_WEAR_RADIUS_RANGES 中登记时使用 ----
DEFAULT_WEAR_RADIUS_RANGE = (0.05, 0.12)

# ---- 沿骨骼轴的位置比例范围：0 = 关节近端，1 = 该骨骼段的远端（child 关节处）----
# 上限取 0.95 而非 1.0：留出 5% 余量避免 IMU 正好落在 child 关节中心。
# ⚠️ 对 leaf 关节（10/11 脚、15 头、20/21 腕）骨骼轴退化为 parent->self，
#    axial_pos 接近 1 会把 IMU 推到肢体末端之外（见 scripts/diag_wearing_radius.py 的实测）。
DEFAULT_AXIAL_POS_RANGE = (0.25, 0.95)

# ---- per-joint 穿戴半径范围（米）----
# radius 是「IMU 离骨骼轴的距离」，物理含义即 IMU 所贴附肢段的**体表半径**，
# 故应按该关节对应骨骼段的粗细分段设置，而不是全关节共用一个范围。
#
# 关键：一个关节 j 的骨骼轴是 j -> child(j)（leaf 关节退化为 parent(j) -> j，
# 见 core._select_bone_axis），所以下表按「该关节向下的那段肢体」取值。
#
# 数值依据：成人**体表**佩戴半径实测（躯干 ~0.10-0.14，大腿 ~0.07-0.11，小腿 ~0.04-0.07，
# 上臂 ~0.045-0.075，小臂 ~0.025-0.045，腕/踝 ~0.025-0.04，头 ~0.08-0.10）。
# 每段给出 ±30% 左右的区间以覆盖胖瘦与贴附松紧的个体差异。
#
# ⚠️ 与 body_model.joint_radii 的区别：joint_radii 是 SMPL 的**骨骼胶囊**半径
#    （AnimoSMPLBody.joint_radii，如 spine1=0.05、wrist=0.02），用于碰撞/体积，
#    不等于体表。IMU 贴体表，故本表普遍比 joint_radii 大；仅 spine1 例外 ——
#    那里 joint_radii=0.05 是骨骼（腰椎很细），而体表（腰腹）实际 ~0.10，取后者。
#    joint_radii 逐关节值为 [.10 .10 .10 .05 .05 .05 .10 .02 .02 .10 .01 .01
#                            .05 .08 .08 .10 .05 .05 .02 .02 .02 .02]，可作交叉参考。
#
# 关节索引 = SMPL 22 关节序（与 config.IMU_ATTACH_CONFIG 注释一致：0 腰、4/5 小腿、
# 15 头、18/19 小臂）。左右同序号对称，取相同范围。
JOINT_WEAR_RADIUS_RANGES: Dict[int, Tuple[float, float]] = {
    0:  (0.09, 0.15),   # Pelvis      躯干最粗处（腰带）
    1:  (0.07, 0.11),   # L_Hip       大腿
    2:  (0.07, 0.11),   # R_Hip       大腿
    3:  (0.08, 0.13),   # Spine1      腰腹（体表，非 joint_radii 的 0.05 骨骼）
    4:  (0.04, 0.07),   # L_Knee      小腿
    5:  (0.04, 0.07),   # R_Knee      小腿
    6:  (0.09, 0.14),   # Spine2      下胸廓
    7:  (0.025, 0.045),  # L_Ankle     踝
    8:  (0.025, 0.045),  # R_Ankle     踝
    9:  (0.08, 0.13),   # Spine3      胸廓
    10: (0.025, 0.05),  # L_Foot      脚背（leaf，轴 = 踝->脚）
    11: (0.025, 0.05),  # R_Foot      脚背（leaf）
    12: (0.04, 0.07),   # Neck        颈
    13: (0.05, 0.09),   # L_Collar    锁骨 / 肩上
    14: (0.05, 0.09),   # R_Collar    锁骨 / 肩上
    15: (0.07, 0.11),   # Head        头（leaf，轴 = 颈->头）
    16: (0.045, 0.075),  # L_Shoulder  上臂
    17: (0.045, 0.075),  # R_Shoulder  上臂
    18: (0.025, 0.045),  # L_Elbow     小臂
    19: (0.025, 0.045),  # R_Elbow     小臂
    20: (0.02, 0.035),  # L_Wrist     腕（leaf，轴 = 肘->腕）
    21: (0.02, 0.035),  # R_Wrist     腕（leaf）
}


def _make_attach_param(
    rng: np.random.RandomState,
    radius_range: Tuple[float, float],
) -> Dict[str, Union[float, bool]]:
    """按给定 radius 范围生成一个关节的随机穿戴参数。"""
    return {
        "axial_pos": float(rng.uniform(*DEFAULT_AXIAL_POS_RANGE)),
        "radius": float(rng.uniform(radius_range[0], radius_range[1])),
        "axis_twist": float(rng.uniform(-math.pi, math.pi)),
        "normal_twist": float(rng.uniform(-math.pi, math.pi)),
        "normal_flip": bool(rng.rand() < 0.3),
    }


def random_attach_param(rng: np.random.RandomState) -> Dict[str, Union[float, bool]]:
    """生成一个关节的随机穿戴参数（axial_pos / radius 均取全局兜底范围）。

    ⚠️ radius 用的是全关节共用的 DEFAULT_WEAR_RADIUS_RANGE，不区分肢体粗细；
    UnioMotion 训练请用 joint_attach_param（per-joint 半径表）。
    """
    return _make_attach_param(rng, DEFAULT_WEAR_RADIUS_RANGE)


def joint_attach_param(
    rng: np.random.RandomState,
    joint_id: int,
    radius_ranges: Optional[Dict[int, Tuple[float, float]]] = None,
) -> Dict[str, Union[float, bool]]:
    """per-joint 穿戴参数：radius 按该关节所属肢段的粗细采样，其余参数同全局默认。

    Args:
        rng:           np.random.RandomState
        joint_id:      SMPL 22 关节 id；未登记在表中的关节回退到 DEFAULT_WEAR_RADIUS_RANGE
        radius_ranges: 自定义 per-joint 半径表（供 config 覆盖/消融）；None 用
                       JOINT_WEAR_RADIUS_RANGES

    Returns:
        单关节 attach 参数 dict（可直接喂 ParaAttach.forward 的 attach_config）
    """
    table = JOINT_WEAR_RADIUS_RANGES if radius_ranges is None else radius_ranges
    radius_range = table.get(int(joint_id), DEFAULT_WEAR_RADIUS_RANGE)
    return _make_attach_param(rng, radius_range)


@dataclass
class WearingConfig:
    joint_ids: List[int]                 # 采样出的穿戴关节（升序）
    ego_joint: int                       # ego IMU 所在关节 id
    ego_imu_idx: int                     # ego 在 joint_ids 中的传感器索引（yaw_except_idx 用）
    attach_config: AttachConfig          # 喂给 ParaAttach.forward 的穿戴配置
    num_joints: int = DEFAULT_NUM_JOINTS  # cond one-hot 维度

    def build_cond(self, dim: Optional[int] = None) -> torch.Tensor:
        """返回 ego 的 one-hot cond 向量 [dim]（默认 dim=num_joints），float32。"""
        d = dim if dim is not None else self.num_joints
        cond = torch.zeros(d, dtype=torch.float32)
        cond[self.ego_joint] = 1.0
        return cond

    def __repr__(self) -> str:
        return (f"WearingConfig(joints={self.joint_ids}, ego_joint={self.ego_joint}, "
                f"ego_imu_idx={self.ego_imu_idx}, num_joints={self.num_joints})")


def sample_wearing_config(
    candidate_joints: Iterable[int],
    k_min: int = 1,
    k_max: int = 10,
    ego_priority: Sequence[int] = DEFAULT_EGO_PRIORITY,
    rng: Optional[np.random.RandomState] = None,
    attach_param_sampler: Optional[
        Callable[["np.random.RandomState", int], Dict[str, Union[float, bool]]]
    ] = None,
    num_joints: int = DEFAULT_NUM_JOINTS,
    sort: bool = True,
) -> WearingConfig:
    """在候选关节集合中随机采样 1~k_max 个 IMU，并选出 ego IMU。

    Args:
        candidate_joints: 允许佩戴 IMU 的关节 index 集合（如 range(22) 或子集）。
        k_min, k_max:     采样 IMU 数量下/上限；k_max 默认 10。
                          若候选集合规模 < k_max，则上限取候选规模（不会越界）。
        ego_priority:     ego 优先候选关节（默认 (0, 15)）。
                          采样结果含其中之一时优先选它（多个命中时随机取其一，以增大多样性）；
                          都不含时从采样结果中随机选一个作 ego。
        rng:              np.random.RandomState，未指定则用模块级 np.random（不保证可复现）。
        attach_param_sampler: 生成单关节穿戴参数的函数 (rng, joint_id)->dict；
                              默认 random_attach_param（vis_config 同款范围）。
        num_joints:       cond one-hot 维度（默认 22）。
        sort:             是否对 joint_ids 升序（保证 ego_imu_idx 与传感器顺序一致）。默认 True。

    Returns:
        WearingConfig
    """
    if rng is None:
        rng = np.random

    cand = list(dict.fromkeys(int(j) for j in candidate_joints))  # 去重保序
    if len(cand) == 0:
        raise ValueError("candidate_joints 不能为空")

    eff_max = min(k_max, len(cand))
    eff_min = min(k_min, eff_max)
    k = int(rng.randint(eff_min, eff_max + 1))  # [eff_min, eff_max]

    chosen = [int(x) for x in rng.choice(cand, size=k, replace=False).tolist()]
    if sort:
        chosen.sort()

    sampler = attach_param_sampler or (lambda r, j: random_attach_param(r))

    # --- 选 ego ---
    # priority_set = set(ego_priority)
    # ego_candidates = [j for j in chosen if j in priority_set]
    # if ego_candidates:
    #     # 采样结果命中优先关节：随机取其一（若要严格 0>15 优先级可改成固定顺序取首命中）
    #     ego_joint = int(rng.choice(ego_candidates))
    # else:
    ego_joint = int(rng.choice(chosen))
    ego_imu_idx = chosen.index(ego_joint)

    # --- 构造 attach_config（joint -> 穿戴参数）---
    attach_config: AttachConfig = {}
    for j in chosen:
        attach_config[j] = sampler(rng, j)

    return WearingConfig(
        joint_ids=chosen,
        ego_joint=ego_joint,
        ego_imu_idx=ego_imu_idx,
        attach_config=attach_config,
        num_joints=num_joints,
    )


if __name__ == "__main__":
    rs = np.random.RandomState(0)
    print("=== 从全 22 关节采样 ===")
    for _ in range(5):
        w = sample_wearing_config(range(22), k_min=1, k_max=10, rng=rs)
        print(w, "| cond nonzero @", int(w.build_cond().nonzero().item()))
    print("\n=== 从标准 6 IMU 子集采样（应几乎总选 0/15 之外，因为子集不含 0/15）===")
    sub = (4, 5, 9, 16, 17, 18, 19)
    for _ in range(5):
        w = sample_wearing_config(sub, rng=rs)
        print(w)
