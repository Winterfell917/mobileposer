"""
IMU 穿戴配置三维预览工具

绘制 T-pose 下 3D 人体的骨骼以及穿戴设置下 IMU 所在的位置与朝向。

用法:
    python -m animo.para_imu_attach.visualize_attachment
    python -m animo.para_imu_attach.visualize_attachment --config <path_to_config>
    python -m animo.para_imu_attach.visualize_attachment --random  # 随机生成配置预览
"""

import argparse
import math
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from animo.para_imu_attach.core import ParaAttach, AttachConfig
from animo.para_imu_attach.static_config import CONFIG_6IMU


def _extract_bone_edges(kine_tree: dict) -> List[Tuple[int, int]]:
    """从 kinematic_tree 自动提取所有骨骼连接边，避免硬编码遗漏。"""
    edges = []
    for _, layer_edges in kine_tree.items():
        for parent, child in layer_edges:
            edges.append((int(parent), int(child)))
    return edges


def _get_joint_names(joint_name) -> List[str]:
    """
    将 body model 的 joint_name（dict 或 list）统一转为按索引排序的列表。
    """
    if isinstance(joint_name, dict):
        max_idx = max(joint_name.keys())
        return [joint_name.get(i, f"j{i}") for i in range(max_idx + 1)]
    return list(joint_name)


def get_tpose_skeleton(para: ParaAttach) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    获取 T-pose 下的全局关节旋转与关节位置。

    Returns:
        R_global: [J, 3, 3]  各关节全局旋转
        joint_pos: [J, 3]    各关节全局位置
    """
    J = len(para.joint_name) if para.joint_name is not None else 22
    R_identity = torch.eye(3).unsqueeze(0).repeat(J, 1, 1)

    with torch.no_grad():
        R_global, joint_pos = para.body_model.forward_kinematics(
            R=R_identity,
            trans=None,
            calc_joint=True,
        )

    # 兼容可能的 batch 维度
    while R_global.ndim > 3:
        R_global = R_global[0]
    while joint_pos.ndim > 2:
        joint_pos = joint_pos[0]

    return R_global.float(), joint_pos.float()


def compute_imu_global_states(
    para: ParaAttach,
    attach_config: AttachConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    计算 T-pose 下所有 IMU 的全局位置与朝向。

    流程：
      1. 获取 T-pose 全局关节旋转 R_global 与位置 joint_pos
      2. 用 local offset (通过 _compute_rigid_attachment) 计算
         每个 IMU 相对 target joint 的位置偏移
      3. 用 _construct_imu_orientation_from_normal 计算朝向偏移
      4. 全局化：imu_pos = joint_pos + R_global @ pos_offset
                 imu_ori = R_global @ ori_offset

    Returns:
        imu_positions: [N, 3]
        imu_orientations: [N, 3, 3]  每列是 IMU local X/Y/Z 在世界系下的方向
        target_joints: [N]
        info: attach_info dict
    """
    R_global, joint_pos = get_tpose_skeleton(para)
    J = R_global.shape[0]

    # skeleton_offsets: [1, J, 3]
    joint_offset = para.body_model.joint_offset.to(
        device=R_global.device, dtype=R_global.dtype
    ).unsqueeze(0)

    # 1) 计算位置偏移
    sensor_pos_offset, attach_info, cfg = para._compute_rigid_attachment(
        joint_offset=joint_offset,
        attach_config=attach_config,
    )  # sensor_pos_offset: [1, N, 3]

    target_joint = cfg["target_joint"]  # [N]
    N = target_joint.numel()

    normal_twist = cfg["normal_twist"].expand(1, N, 1)
    normal_flip = cfg["normal_flip"].expand(1, N, 1)

    # 2) 计算朝向偏移
    sensor_ori_offset, _, ori_info = para._construct_imu_orientation_from_normal(
        axis_dir=attach_info["axis_dir"],
        wearing_normal=attach_info["wearing_normal"],
        normal_twist=normal_twist,
        normal_flip=normal_flip,
    )  # [1, N, 3, 3]

    # 3) 全局化
    # R_global[target_joint]: [N, 3, 3]
    R_target = R_global.index_select(0, target_joint)  # [N, 3, 3]
    p_target = joint_pos.index_select(0, target_joint)  # [N, 3]

    pos_off = sensor_pos_offset[0]  # [N, 3]
    ori_off = sensor_ori_offset[0]  # [N, 3, 3]

    imu_positions = p_target + torch.matmul(
        R_target, pos_off.unsqueeze(-1)
    ).squeeze(-1)  # [N, 3]

    imu_orientations = torch.matmul(R_target, ori_off)  # [N, 3, 3]

    attach_info.update(ori_info)
    attach_info["target_joint"] = target_joint

    return imu_positions, imu_orientations, target_joint, attach_info


def draw_skeleton(
    ax,
    joint_pos: torch.Tensor,
    bone_edges: List[Tuple[int, int]],
    joint_names: List[str],
    bone_color: str = "#555555",
):
    """绘制骨骼连接线和关节点。"""
    joint_np = joint_pos.detach().cpu().numpy()

    # 骨骼连接线
    for p, c in bone_edges:
        if p < joint_np.shape[0] and c < joint_np.shape[0]:
            xs = [joint_np[p, 0], joint_np[c, 0]]
            ys = [joint_np[p, 1], joint_np[c, 1]]
            zs = [joint_np[p, 2], joint_np[c, 2]]
            ax.plot(xs, ys, zs, color=bone_color, linewidth=2.0, alpha=0.8)

    # 关节点
    ax.scatter(
        joint_np[:, 0], joint_np[:, 1], joint_np[:, 2],
        c="#1f77b4", s=40, depthshade=True, edgecolors="black", linewidth=0.5,
    )

    # 标注关节名
    for i in range(min(len(joint_names), joint_np.shape[0])):
        ax.text(
            joint_np[i, 0], joint_np[i, 1], joint_np[i, 2],
            joint_names[i], fontsize=6, color="#333333",
        )


def draw_imu(
    ax,
    imu_positions: torch.Tensor,
    imu_orientations: torch.Tensor,
    target_joints: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_names: List[str],
    scale: float = 0.08,
):
    """
    绘制每个 IMU 的位置与朝向坐标系。

    IMU local 坐标轴着色：
        X: red,   Y: green, Z: blue (传感器法线方向)
    """
    pos_np = imu_positions.detach().cpu().numpy()
    ori_np = imu_orientations.detach().cpu().numpy()
    tj_np = target_joints.detach().cpu().numpy()
    jp_np = joint_pos.detach().cpu().numpy()  # [J, 3] 所有关节3D坐标

    axis_colors = ["#e41a1c", "#4daf4a", "#377eb8"]  # X, Y, Z

    for i in range(pos_np.shape[0]):
        p = pos_np[i]
        R = ori_np[i]  # [3, 3], 列是 local axis

        # IMU 位置点
        ax.scatter(
            p[0], p[1], p[2],
            c="#ff7f00", s=80, marker="s",
            depthshade=True, edgecolors="black", linewidth=1.0, zorder=5,
        )

        # 从 joint 到 IMU 的连线（穿戴臂）
        # target_joints[i] 是关节索引，需要用它从 joint_pos 获取3D坐标
        tj_idx = int(tj_np[i])
        tj = jp_np[tj_idx]  # [3] 关节的3D坐标
        ax.plot(
            [tj[0], p[0]], [tj[1], p[1]], [tj[2], p[2]],
            color="#ff7f00", linewidth=1.2, linestyle="--", alpha=0.7,
        )

        # 三个坐标轴
        for k, col in enumerate(axis_colors):
            d = R[:, k] * scale  # 第 k 列 = local axis k
            ax.plot(
                [p[0], p[0] + d[0]],
                [p[1], p[1] + d[1]],
                [p[2], p[2] + d[2]],
                color=col, linewidth=2.5,
            )

        # IMU 编号
        jname = joint_names[tj_idx] if tj_idx < len(joint_names) else f"j{tj_idx}"
        ax.text(
            p[0], p[1], p[2] + scale * 0.5,
            f"IMU{i}\n(j{tj_idx}:{jname})",
            fontsize=7, color="#ff7f00", fontweight="bold",
        )


def visualize_attachment(
    attach_config: AttachConfig,
    title: str = "IMU Attachment Preview (T-pose)",
    equal_aspect: bool = True,
    scale: float = 0.08,
):
    """主可视化函数。"""
    para = ParaAttach()

    # 从 body model 自动获取骨骼边和关节名
    bone_edges = _extract_bone_edges(para.kine_tree)
    joint_names = _get_joint_names(para.joint_name)

    R_global, joint_pos = get_tpose_skeleton(para)

    (
        imu_positions,
        imu_orientations,
        target_joints,
        attach_info,
    ) = compute_imu_global_states(para, attach_config)

    print(f"[INFO] IMU count: {imu_positions.shape[0]}")
    for i in range(imu_positions.shape[0]):
        jid = int(target_joints[i].item())
        jname = joint_names[jid] if jid < len(joint_names) else f"j{jid}"
        print(
            f"  IMU{i}: joint={jid}({jname}), "
            f"pos=({imu_positions[i].tolist()}), "
            f"flip={attach_info['normal_flip'][0, i, 0].item()}"
        )

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")

    draw_skeleton(ax, joint_pos, bone_edges, joint_names)
    draw_imu(ax, imu_positions, imu_orientations, target_joints, joint_pos, joint_names, scale=scale)

    # 图例
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#555555", lw=2, label="Skeleton"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4",
               markersize=8, label="Joint"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#ff7f00",
               markersize=10, label="IMU Position"),
        Line2D([0], [0], color="#e41a1c", lw=2.5, label="IMU local X"),
        Line2D([0], [0], color="#4daf4a", lw=2.5, label="IMU local Y"),
        Line2D([0], [0], color="#377eb8", lw=2.5, label="IMU local Z (normal)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)

    if equal_aspect:
        _set_equal_aspect(ax, joint_pos)

    plt.tight_layout()
    plt.show()


def _set_equal_aspect(ax, joint_pos: torch.Tensor, padding: float = 0.3):
    """手动设置 3D 坐标轴等比例显示。"""
    jp = joint_pos.detach().cpu().numpy()
    all_pts = jp
    min_c = all_pts.min(axis=0) - padding
    max_c = all_pts.max(axis=0) + padding

    # matplotlib 3D 等比例 hack
    ranges = max_c - min_c
    mid = (max_c + min_c) / 2
    max_range = ranges.max() / 2

    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)


def random_config(joint_ids=(0, 1, 4, 5, 9, 16, 17, 18, 19)) -> AttachConfig:
    """生成一个随机 attach_config 用于预览。"""
    cfg: AttachConfig = {}
    for j in joint_ids:
        cfg[int(j)] = {
            "axial_pos": float(np.random.uniform(0.25, 0.75)),
            "radius": float(np.random.uniform(0.05, 0.12)),
            "axis_twist": float(np.random.uniform(-math.pi, math.pi)),
            "normal_twist": float(np.random.uniform(-math.pi, math.pi)),
            "normal_flip": bool(np.random.rand() < 0.3),
        }
    return cfg


def main():
    parser = argparse.ArgumentParser(description="IMU 穿戴配置 3D 预览")
    parser.add_argument(
        "--config", type=str, default=None,
        help="attach_config JSON 文件路径。不指定则使用 CONFIG_6IMU。",
    )
    parser.add_argument(
        "--random", action="store_true",
        help="随机生成一个 attach_config 进行预览。",
    )
    parser.add_argument(
        "--scale", type=float, default=0.08,
        help="IMU 坐标轴显示长度（米），默认 0.08。",
    )
    args = parser.parse_args()

    if args.random:
        config = random_config()
        title = "Random IMU Attachment Preview (T-pose)"
    elif args.config:
        import json
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
        # JSON key 是字符串，转为 int
        config = {int(k): v for k, v in config.items()}
        title = f"IMU Attachment Preview: {args.config}"
    else:
        config = CONFIG_6IMU
        title = "IMU Attachment Preview (CONFIG_6IMU, T-pose)"

    print("[INFO] Attach config:")
    import json
    print(json.dumps(
        {str(k): v for k, v in config.items()},
        indent=2, default=lambda x: bool(x) if isinstance(x, np.bool_) else x,
    ))

    visualize_attachment(config, title=title, scale=args.scale)


if __name__ == "__main__":
    main()
