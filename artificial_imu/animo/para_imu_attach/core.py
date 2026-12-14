"""
ParaAttach: Parametric IMU-to-Body Attachment Simulator

Coordinate Convention
---------------------
World coordinate system:
    - Y-up coordinate system.
    - X: lateral axis.
    - Y: vertical axis.
    - Z: forward axis.

Skeleton attachment convention:
    Each IMU is attached to a selected skeleton joint.
    The corresponding bone cylinder is defined by:

        target_joint -> child_joint

    For leaf joints without children, the axis is defined by:

        parent_joint -> target_joint, continued beyond the target

IMU local coordinate convention:
    - IMU local Z axis is the sensor normal axis.
    - The sensor normal points from the bone/body surface to the IMU.
    - In the zero-normal-twist state, IMU local X axis is aligned with
      the projected bone axis.
    - IMU local Y axis is completed by the right-hand rule.

Attachment parameters:
    axial_pos:
        Position ratio along the bone axis.
        0 means near the target joint.
        1 means near the child joint.
        For leaves, 1 extends by the incoming bone length in the leaf frame.

    radius:
        Nonnegative distance from the bone axis. At zero the normal still
        comes from axis_twist, independently of the position.

    axis_twist:
        Rotation angle around the bone axis.
        It determines the surface normal and the IMU mounting position
        on the bone cylinder.

    normal_twist:
        Rotation angle around the IMU normal axis.
        It determines the in-plane orientation of the IMU board after attachment.

    normal_flip:
        Optional bool flag.
        If True, the IMU is mounted on the reverse side.
        It is implemented as a 180-degree rotation around IMU local X axis:

            R_flip_x = diag([1, -1, -1])

        Thus local X is preserved, while local Y and local Z are flipped.
        This changes IMU local Z from outward normal to inward normal.

Attachment config format:
    {
        joint_id: {
            "axial_pos": float,
            "radius": float,
            "axis_twist": float,
            "normal_twist": float,
            "normal_flip": bool,  # optional, default False
        }
    }

Also supports multiple IMUs on the same joint:
    {
        joint_id: [
            {...},
            {...},
        ]
    }
"""

import math
from typing import Any, Dict, List, Tuple, Union

import torch
import torch.nn.functional as F

from ..skeleton.smpl_body import AnimoSMPLBody
from .utils import *


JointKey = Union[int, str]
AttachParam = Dict[str, Any]
AttachConfig = Dict[JointKey, Union[AttachParam, List[AttachParam]]]

G = torch.FloatTensor([0, 9.8, 0])

def deg2rad(x):
    return x * torch.pi / 180


class ParaAttach:
    # 对有多个 child 的 joint，指定一个主方向 child。
    # 0: pelvis/root -> spine
    # 9: upper spine -> neck
    PREFERRED_CHILD = {
        0: 3,
        9: 12,
    }

    REQUIRED_KEYS = (
        "axial_pos",
        "radius",
        "axis_twist",
        "normal_twist",
    )


    ROOT_JOINT_ID = 0

    def __init__(self, body_model=AnimoSMPLBody()):
        self.body_model = body_model

        # 从 body model 继承骨骼配置
        self.kine_tree = body_model.kinematic_tree
        self.joint_name = body_model.joint_name
        self.joint_radii = body_model.joint_radii

        # 兼容 joint_name 为 dict 或 list 的情况
        if isinstance(self.joint_name, dict):
            num_joints = max(self.joint_name.keys()) + 1
        else:
            num_joints = len(self.joint_name)

        self.child_map = self._build_child_map(num_joints)
        self.parent_map = self._build_parent_map(num_joints)
        self.num_joints = num_joints

        # 为每个 joint 自动设定一个默认穿戴法线参考方向。
        # 只在世界 Y/Z 轴中选择：
        # 哪个轴与该 joint 在 T-pose 下的骨骼轴更垂直，就选哪个。
        self.default_normal_ref, self.default_normal_axis_id = (
            self._build_default_normal_refs(num_joints)
        )


    def _build_child_map(self, num_joints: int) -> torch.Tensor:
        """
        child_map[j] 表示 joint j 对应的圆柱轴 child joint。

        - 有 child：默认取第一个 child；
        - 多 child：用 PREFERRED_CHILD 覆盖；
        - 无 child：child = self。
        """
        child_map = torch.arange(num_joints, dtype=torch.long)

        for _, edges in self.kine_tree.items():
            for parent, child in edges:
                if parent < num_joints and child < num_joints:
                    if int(child_map[parent]) == parent:
                        child_map[parent] = child

        for parent, child in self.PREFERRED_CHILD.items():
            if parent < num_joints and child < num_joints:
                child_map[parent] = child

        return child_map

    def _build_parent_map(self, num_joints: int) -> torch.Tensor:
        """
        parent_map[j] 表示 joint j 的 parent joint。
        root 或未知 parent 设为 -1。
        """
        parent_map = torch.full((num_joints,), -1, dtype=torch.long)

        for _, edges in self.kine_tree.items():
            for parent, child in edges:
                if parent < num_joints and child < num_joints:
                    parent_map[child] = parent

        return parent_map

    
    def _build_default_normal_refs(self, num_joints: int, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        基于 T-pose 自动为每个 joint 选择默认穿戴法线参考方向。

        default_normal_ref 不是最终 wearing normal。
        它只是 axis_twist = 0 时的截面参考方向。

        规则：
            1. 计算 T-pose 下骨骼轴在 world X/Y/Z 三个轴上的投影长度；
            2. 找到投影最长的世界轴；
            3. 若最长投影轴为：
                X -> default normal reference = Y
                Y -> default normal reference = Z
                Z -> default normal reference = X

        特殊规则：
            - leaf joint 的轴向继承父关节骨骼方向，即 parent -> target；
            - root joint 的轴向强制设为 canonical/world Y 方向，
            但保留原本 root axis 的长度，以维持 axial_pos 的尺度。

        Returns:
            default_normal_ref: [J, 3]
            default_normal_axis_id: [J]
                0 = X
                1 = Y
                2 = Z
        """
        with torch.no_grad():
            R = torch.eye(3).unsqueeze(0).repeat(self.num_joints, 1, 1)
            _, tpose_joint = self.body_model.forward_kinematics(
                R=R,
                calc_joint=True,
            )

        # 兼容 [J, 3], [1, J, 3], [1, 1, J, 3] 等输出。
        while tpose_joint.ndim > 2:
            tpose_joint = tpose_joint[0]

        tpose_joint = tpose_joint.float()
        J = min(num_joints, tpose_joint.shape[0])

        child_map = self.child_map[:J]
        parent_map = self.parent_map[:J]

        joint_id = torch.arange(J, dtype=torch.long)
        child_id = child_map

        # 默认使用 joint -> child 作为 T-pose 骨骼轴。
        axis = tpose_joint[child_id] - tpose_joint[joint_id]

        # 对 leaf joint，child_id == joint_id，改用 parent -> target。
        # 这样 leaf joint 的轴向与父关节骨骼方向保持一致。
        leaf_mask = child_id.eq(joint_id)
        has_parent = parent_map.ge(0)
        use_parent_axis = leaf_mask & has_parent

        parent_id = parent_map.clamp_min(0)
        parent_axis = tpose_joint[joint_id] - tpose_joint[parent_id]

        axis = torch.where(use_parent_axis[:, None], parent_axis, axis)

        # Root joint special case:
        # 强制 root axis direction = canonical/world Y，
        # 同时保留原本 root axis length，以保持 axial_pos 尺度。
        if self.ROOT_JOINT_ID < J:
            root_axis_len = axis[self.ROOT_JOINT_ID].norm().clamp_min(eps)
            root_axis = torch.tensor(
                [0.0, 1.0, 0.0],
                dtype=axis.dtype,
                device=axis.device,
            ) * root_axis_len
            axis[self.ROOT_JOINT_ID] = root_axis

        axis_len = axis.norm(dim=-1, keepdim=True)
        axis_dir = axis / axis_len.clamp_min(eps)

        valid_axis = axis_len.squeeze(-1) > eps

        # world axis id:
        # 0 -> X
        # 1 -> Y
        # 2 -> Z
        #
        # projection length on X/Y/Z is abs(axis_dir component).
        proj_len = axis_dir.abs()                  # [J, 3]
        longest_axis_id = proj_len.argmax(dim=-1)  # [J]

        # longest X -> normal Y
        # longest Y -> normal Z
        # longest Z -> normal X
        default_normal_axis_id = torch.remainder(longest_axis_id + 1, 3)

        ref_table = torch.tensor(
            [
                [1.0, 0.0, 0.0],  # X
                [0.0, 1.0, 0.0],  # Y
                [0.0, 0.0, 1.0],  # Z
            ],
            dtype=torch.float32,
        )

        default_normal_ref = ref_table.index_select(
            dim=0,
            index=default_normal_axis_id,
        )

        # 若骨骼轴退化，则默认选 world Z。
        fallback_ref = torch.tensor(
            [0.0, 0.0, 1.0],
            dtype=torch.float32,
        ).view(1, 3)

        default_normal_ref = torch.where(
            valid_axis[:, None],
            default_normal_ref,
            fallback_ref.expand(J, 3),
        )

        default_normal_axis_id = torch.where(
            valid_axis,
            default_normal_axis_id,
            torch.full((J,), 2, dtype=torch.long),
        )

        # 如果 tpose_joint 少于 num_joints，则补 Z。
        if J < num_joints:
            pad_ref = torch.tensor(
                [0.0, 0.0, 1.0],
                dtype=torch.float32,
            ).view(1, 3)

            default_normal_ref = torch.cat(
                [default_normal_ref, pad_ref.expand(num_joints - J, 3)],
                dim=0,
            )

            default_normal_axis_id = torch.cat(
                [
                    default_normal_axis_id,
                    torch.full((num_joints - J,), 2, dtype=torch.long),
                ],
                dim=0,
            )

        return default_normal_ref, default_normal_axis_id
    
    @staticmethod
    def _least_parallel_world_axis(axis_dir: torch.Tensor) -> torch.Tensor:
        """
        为每个 axis_dir 选择一个最不平行的世界坐标轴作为 fallback reference。

        Args:
            axis_dir: [B, N, 3]

        Returns:
            ref: [B, N, 3]
        """
        device = axis_dir.device
        dtype = axis_dir.dtype

        candidates = torch.eye(3, device=device, dtype=dtype)  # [3, 3]
        dots = torch.einsum("bnc,kc->bnk", axis_dir.abs(), candidates)
        idx = dots.argmin(dim=-1)

        return candidates[idx]

    @staticmethod
    def _build_cross_section_basis(
        axis_dir: torch.Tensor,
        normal_ref: torch.Tensor,
        eps: float = 1e-8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        构造骨骼圆柱截面上的二维正交基。

        Args:
            axis_dir: [B, N, 3], 骨骼轴单位方向。
            normal_ref: [B, N, 3], 默认法线参考方向。

        Returns:
            u: [B, N, 3], axis_twist = 0 时的截面方向。
            v: [B, N, 3], axis_twist = +90° 时的截面方向。

        Definition:
            u = projection(normal_ref, plane_perp_to_axis)
            v = axis_dir × u

            wearing_normal(phi) = cos(phi) * u + sin(phi) * v
        """
        u = normal_ref - (normal_ref * axis_dir).sum(dim=-1, keepdim=True) * axis_dir

        invalid = u.norm(dim=-1, keepdim=True) < eps
        if invalid.any():
            alt_ref = ParaAttach._least_parallel_world_axis(axis_dir)
            u_alt = alt_ref - (alt_ref * axis_dir).sum(dim=-1, keepdim=True) * axis_dir
            u = torch.where(invalid, u_alt, u)

        u = F.normalize(u, dim=-1, eps=eps)

        v = torch.cross(axis_dir, u, dim=-1)
        v = F.normalize(v, dim=-1, eps=eps)

        return u, v

    def _get_default_normal_ref_tensor(
        self,
        num_joints: int,
        device,
        dtype,
    ) -> torch.Tensor:
        ref = self.default_normal_ref.to(device=device, dtype=dtype)

        if ref.shape[0] < num_joints:
            pad = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 3)
            ref = torch.cat([ref, pad.expand(num_joints - ref.shape[0], 3)], dim=0)

        return ref[:num_joints]

    def _get_default_normal_axis_id_tensor(
        self,
        num_joints: int,
        device,
    ) -> torch.Tensor:
        axis_id = self.default_normal_axis_id.to(device=device)

        if axis_id.shape[0] < num_joints:
            pad = torch.full(
                (num_joints - axis_id.shape[0],),
                2,
                device=device,
                dtype=torch.long,
            )
            axis_id = torch.cat([axis_id, pad], dim=0)

        return axis_id[:num_joints]

    def _parse_attach_config(
        self,
        attach_config: AttachConfig,
        device,
        dtype,
    ) -> Dict[str, torch.Tensor]:
        """
        将字典格式 attach_config 解析为 tensor。

        Required keys:
            axial_pos
            radius
            axis_twist
            normal_twist

        Optional keys:
            normal_flip, default False

        不设置默认 radius。
        radius 是用户必须显式指定的穿戴参数。
        """
        if not isinstance(attach_config, dict) or len(attach_config) == 0:
            raise ValueError("attach_config should be a non-empty dict.")

        joint_ids = []
        axial_pos_list = []
        radius_list = []
        axis_twist_list = []
        normal_twist_list = []
        normal_flip_list = []

        for joint_id, params in attach_config.items():
            if isinstance(params, dict):
                params_list = [params]
            elif isinstance(params, list):
                params_list = params
            else:
                raise TypeError(
                    f"attach_config[{joint_id}] should be a dict or a list of dicts."
                )

            for imu_idx, p in enumerate(params_list):
                if not isinstance(p, dict):
                    raise TypeError(
                        f"attach_config[{joint_id}][{imu_idx}] should be a dict."
                    )

                for key in self.REQUIRED_KEYS:
                    if key not in p:
                        raise KeyError(
                            f"Missing required key '{key}' in attach_config[{joint_id}]"
                            f"{'[' + str(imu_idx) + ']' if isinstance(params, list) else ''}."
                        )

                axial_pos = float(p["axial_pos"])
                radius = float(p["radius"])
                axis_twist = float(p["axis_twist"])
                normal_twist = float(p["normal_twist"])
                normal_flip = bool(p.get("normal_flip", False))

                if not (0.0 <= axial_pos <= 1.0):
                    raise ValueError(
                        f"axial_pos should be in [0, 1], got {axial_pos} "
                        f"at joint {joint_id}."
                    )

                if not math.isfinite(radius) or radius < 0.0:
                    raise ValueError(
                        f"radius should be finite and nonnegative, got {radius} at joint {joint_id}."
                    )

                joint_ids.append(int(joint_id))
                axial_pos_list.append(axial_pos)
                radius_list.append(radius)
                axis_twist_list.append(axis_twist)
                normal_twist_list.append(normal_twist)
                normal_flip_list.append(normal_flip)

        target_joint = torch.tensor(joint_ids, device=device, dtype=torch.long)

        axial_pos = torch.tensor(
            axial_pos_list,
            device=device,
            dtype=dtype,
        ).view(1, -1, 1)

        radius = torch.tensor(
            radius_list,
            device=device,
            dtype=dtype,
        ).view(1, -1, 1)

        axis_twist = torch.tensor(
            axis_twist_list,
            device=device,
            dtype=dtype,
        ).view(1, -1, 1)

        normal_twist = torch.tensor(
            normal_twist_list,
            device=device,
            dtype=dtype,
        ).view(1, -1, 1)

        normal_flip = torch.tensor(
            normal_flip_list,
            device=device,
            dtype=torch.bool,
        ).view(1, -1, 1)

        return {
            "target_joint": target_joint,      # [N]
            "axial_pos": axial_pos,            # [1, N, 1]
            "radius": radius,                  # [1, N, 1]
            "axis_twist": axis_twist,          # [1, N, 1]
            "normal_twist": normal_twist,      # [1, N, 1]
            "normal_flip": normal_flip,        # [1, N, 1], bool
        }

    def _select_bone_axis(
        self,
        joint_offset: torch.Tensor,
        target_joint: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        根据 target_joint 选择对应的骨骼圆柱轴。

        Args:
            joint_offset: [B, J, 3]
                joint_offset[:, j] 表示 joint j 相对其 parent 的 offset。
            target_joint: [N]

        Returns:
            child_joint: [N]
            axis_vec: [B, N, 3]
            leaf_mask: [N]

        Rules:
            - non-leaf joint:
                axis = target -> child

            - leaf joint:
                axis inherits the parent bone direction,
                i.e., parent -> target

            - root joint:
                axis direction is forced to canonical/world Y,
                while preserving the original root-axis length.
        """
        _, J, _ = joint_offset.shape
        device = joint_offset.device
        dtype = joint_offset.dtype

        child_map = self.child_map.to(device=device)
        parent_map = self.parent_map.to(device=device)

        if child_map.numel() < J:
            child_map = self._build_child_map(J).to(device=device)
        if parent_map.numel() < J:
            parent_map = self._build_parent_map(J).to(device=device)

        child_joint = child_map.index_select(0, target_joint)
        parent_joint = parent_map.index_select(0, target_joint)

        leaf_mask = child_joint.eq(target_joint)
        has_parent = parent_joint.ge(0)

        # 非 leaf：axis = target -> child。
        # 因为 joint_offset[child] 表示 child 相对 target 的 offset。
        child_axis = joint_offset.index_select(dim=1, index=child_joint)

        # leaf：axis = parent -> target。
        # 因为 joint_offset[target] 表示 target 相对 parent 的 offset，
        # 所以它本身就是 parent -> target，方向与父骨骼方向一致。
        incoming_axis = joint_offset.index_select(dim=1, index=target_joint)

        use_parent_axis = (leaf_mask & has_parent).view(1, -1, 1)
        axis_vec = torch.where(use_parent_axis, incoming_axis, child_axis)

        # Root joint special case:
        # 强制 root axis direction = canonical/world Y。
        # 保留原 axis length，使 axial_pos 仍然表现为比例参数。
        root_mask = target_joint.eq(self.ROOT_JOINT_ID)  # [N]

        if root_mask.any():
            root_axis_len = axis_vec.norm(dim=-1, keepdim=True).clamp_min(1e-8)

            root_axis_dir = torch.tensor(
                [0.0, 1.0, 0.0],
                device=device,
                dtype=dtype,
            ).view(1, 1, 3)

            root_axis_vec = root_axis_dir * root_axis_len

            axis_vec = torch.where(
                root_mask.view(1, -1, 1),
                root_axis_vec,
                axis_vec,
            )

        return child_joint, axis_vec, leaf_mask
    def _compute_rigid_attachment(
        self,
        joint_offset: torch.Tensor,
        attach_config: AttachConfig,
        eps: float = 1e-8,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        根据显式 attach_config 计算刚体 IMU position offset。

        Returns:
            sensor_pos_offset: [B, N, 3]
            info: dict
            cfg: parsed tensor config
        """
        assert joint_offset.ndim == 3 and joint_offset.shape[-1] == 3

        B, J, _ = joint_offset.shape
        device = joint_offset.device
        dtype = joint_offset.dtype

        cfg = self._parse_attach_config(attach_config, device, dtype)

        target_joint = cfg["target_joint"]  # [N]
        N = target_joint.numel()

        if int(target_joint.min()) < 0 or int(target_joint.max()) >= J:
            raise ValueError(
                f"attach_config joint index out of range. "
                f"Got {target_joint.tolist()}, but skeleton has J={J} joints."
            )

        axial_pos = cfg["axial_pos"].expand(B, N, 1)
        radius = cfg["radius"].expand(B, N, 1)
        axis_twist = cfg["axis_twist"].expand(B, N, 1)

        child_joint, axis_vec, leaf_mask = self._select_bone_axis(
            joint_offset=joint_offset,
            target_joint=target_joint,
        )

        axis_len = axis_vec.norm(dim=-1, keepdim=True)
        fallback_axis = torch.tensor(
            [0.0, 1.0, 0.0],
            device=device,
            dtype=dtype,
        ).view(1, 1, 3)

        axis_dir = axis_vec / axis_len.clamp_min(eps)
        axis_dir = torch.where(
            axis_len > eps,
            axis_dir,
            fallback_axis.expand_as(axis_dir),
        )

        default_normal_ref_all = self._get_default_normal_ref_tensor(J, device, dtype)
        normal_ref = default_normal_ref_all.index_select(0, target_joint)
        normal_ref = normal_ref.view(1, N, 3).expand(B, N, 3)

        default_normal_axis_id_all = self._get_default_normal_axis_id_tensor(J, device)
        default_normal_axis_id = default_normal_axis_id_all.index_select(
            0,
            target_joint,
        )

        # 截面基向量。
        # axis_twist = 0 时，wearing_normal = cross_section_u。
        cross_section_u, cross_section_v = self._build_cross_section_basis(
            axis_dir=axis_dir,
            normal_ref=normal_ref,
            eps=eps,
        )

        # 骨骼轴上的采样点。
        center_offset = axial_pos * axis_vec

        # 绕骨骼轴旋转，得到穿戴法线。
        wearing_normal = (
            torch.cos(axis_twist) * cross_section_u
            + torch.sin(axis_twist) * cross_section_v
        )
        wearing_normal = F.normalize(wearing_normal, dim=-1, eps=eps)

        normal_offset = radius * wearing_normal

        # 最终 IMU position offset。
        sensor_pos_offset = center_offset + normal_offset

        info = {
            "target_joint": target_joint,                         # [N]
            "child_joint": child_joint,                           # [N]
            "leaf_mask": leaf_mask,                               # [N]
            "default_normal_axis_id": default_normal_axis_id,     # [N], 1=Y, 2=Z
            "normal_ref": normal_ref,                             # [B, N, 3]
            "axis_vec": axis_vec,                                 # [B, N, 3]
            "axis_dir": axis_dir,                                 # [B, N, 3]
            "axis_len": axis_len,                                 # [B, N, 1]
            "cross_section_u": cross_section_u,                   # [B, N, 3]
            "cross_section_v": cross_section_v,                   # [B, N, 3]
            "axial_pos": axial_pos,                               # [B, N, 1]
            "radius": radius,                                     # [B, N, 1]
            "axis_twist": axis_twist,                             # [B, N, 1]
            "center_offset": center_offset,                       # [B, N, 3]
            "wearing_normal": wearing_normal,                     # [B, N, 3], outward normal
            "normal_offset": normal_offset,                       # [B, N, 3]
            "sensor_pos_offset": sensor_pos_offset,               # [B, N, 3]
        }

        return sensor_pos_offset, info, cfg

    @staticmethod
    def _construct_imu_orientation_from_normal(
        axis_dir: torch.Tensor,
        wearing_normal: torch.Tensor,
        normal_twist: torch.Tensor,
        normal_flip: torch.Tensor,
        eps: float = 1e-8,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        构造刚体 IMU orientation offset。

        约定：
            - 未翻转时，IMU local Z axis = wearing_normal；
            - 0-normal-twist 状态下，IMU local X axis = projected bone axis；
            - normal_twist 表示绕 IMU local Z axis 的旋转角；
            - normal_flip=True 时，额外右乘 R_flip_x = diag([1, -1, -1])，
              即绕 IMU local X 轴旋转 180°。

        Args:
            axis_dir: [B, N, 3]
            wearing_normal: [B, N, 3]
            normal_twist: [B, N, 1]
            normal_flip: [B, N, 1], bool

        Returns:
            sensor_ori_offset: [B, N, 3, 3]
                columns 分别是 IMU local X/Y/Z axis
                在 skeleton/body local frame 下的方向。

            zero_twist_ori: [B, N, 3, 3]
                normal_twist = 0 时的 flip-aware IMU orientation offset。

            ori_info: dict
        """
        B, N, _ = axis_dir.shape
        device = axis_dir.device
        dtype = axis_dir.dtype

        z0 = F.normalize(wearing_normal, dim=-1, eps=eps)

        # 0-normal-twist 下，IMU local X axis 对齐投影后的骨骼轴方向。
        x0 = axis_dir - (axis_dir * z0).sum(dim=-1, keepdim=True) * z0

        invalid = x0.norm(dim=-1, keepdim=True) < eps
        if invalid.any():
            alt_ref = ParaAttach._least_parallel_world_axis(z0)
            x_alt = alt_ref - (alt_ref * z0).sum(dim=-1, keepdim=True) * z0
            x0 = torch.where(invalid, x_alt, x0)

        x0 = F.normalize(x0, dim=-1, eps=eps)

        # 右手系：x0 × y0 = z0，因此 y0 = z0 × x0。
        y0 = torch.cross(z0, x0, dim=-1)
        y0 = F.normalize(y0, dim=-1, eps=eps)

        normal_twist = normal_twist.expand(B, N, 1)

        # 按右手法则绕 z0 旋转。
        x_axis_raw = torch.cos(normal_twist) * x0 + torch.sin(normal_twist) * y0
        y_axis_raw = -torch.sin(normal_twist) * x0 + torch.cos(normal_twist) * y0
        z_axis_raw = z0

        x_axis_raw = F.normalize(x_axis_raw, dim=-1, eps=eps)
        y_axis_raw = F.normalize(y_axis_raw, dim=-1, eps=eps)

        sensor_ori_offset_raw = torch.stack(
            [x_axis_raw, y_axis_raw, z_axis_raw],
            dim=-1,
        )

        zero_twist_ori_raw = torch.stack(
            [x0, y0, z0],
            dim=-1,
        )

        normal_flip = normal_flip.expand(B, N, 1).bool()
        flip_mask = normal_flip[..., None]  # [B, N, 1, 1]

        # Default normal flip: rotate 180 degrees around IMU local X axis.
        # Right multiplication applies the flip in the IMU local frame.
        R_flip_x = torch.diag(
            torch.tensor([1.0, -1.0, -1.0], device=device, dtype=dtype)
        ).view(1, 1, 3, 3)

        sensor_ori_offset_flipped = torch.matmul(sensor_ori_offset_raw, R_flip_x)
        zero_twist_ori_flipped = torch.matmul(zero_twist_ori_raw, R_flip_x)

        sensor_ori_offset = torch.where(
            flip_mask,
            sensor_ori_offset_flipped,
            sensor_ori_offset_raw,
        )

        zero_twist_ori = torch.where(
            flip_mask,
            zero_twist_ori_flipped,
            zero_twist_ori_raw,
        )

        # Final axes after optional flip.
        x_axis = sensor_ori_offset[..., :, 0]
        y_axis = sensor_ori_offset[..., :, 1]
        z_axis = sensor_ori_offset[..., :, 2]

        zero_twist_x_axis = zero_twist_ori[..., :, 0]
        zero_twist_y_axis = zero_twist_ori[..., :, 1]
        zero_twist_z_axis = zero_twist_ori[..., :, 2]

        sensor_comp_offset = sensor_ori_offset.transpose(-1, -2)

        ori_info = {
            "normal_flip": normal_flip,
            "zero_twist_x_axis": zero_twist_x_axis,
            "zero_twist_y_axis": zero_twist_y_axis,
            "zero_twist_z_axis": zero_twist_z_axis,
            "zero_twist_x_axis_unflipped": x0,
            "zero_twist_y_axis_unflipped": y0,
            "zero_twist_z_axis_unflipped": z0,
            "x_axis": x_axis,
            "y_axis": y_axis,
            "z_axis": z_axis,
            "x_axis_unflipped": x_axis_raw,
            "y_axis_unflipped": y_axis_raw,
            "z_axis_unflipped": z_axis_raw,
            "normal_twist": normal_twist,
            "zero_twist_ori": zero_twist_ori,
            "zero_twist_ori_unflipped": zero_twist_ori_raw,
            "sensor_ori_offset": sensor_ori_offset,
            "sensor_ori_offset_unflipped": sensor_ori_offset_raw,
            "sensor_comp_offset": sensor_comp_offset,
        }

        return sensor_ori_offset, zero_twist_ori, ori_info

    def _compute_global_imu_state(
        self,
        pose: torch.Tensor,
        joint: torch.Tensor,
        trans: torch.Tensor,
        sensor_pos_offset: torch.Tensor,
        sensor_ori_offset: torch.Tensor,
        target_joint: torch.Tensor,
        global_pose=False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        根据 local pose、root-aligned joint position 和 trans 计算 IMU global state。

        Args:
            pose: [B, T, J, 3, 3], local joint rotations / global joint rotations
            joint: [B, T, J, 3], root-aligned joint positions
            trans: [B, T, 3], global root translation
            sensor_pos_offset: [B, N, 3], local offset in target joint frame
            sensor_ori_offset: [B, N, 3, 3], local orientation offset in target joint frame
            target_joint: [N]

        Returns:
            imu_position: [B, T, N, 3]
            imu_orientation: [B, T, N, 3, 3]
        """
        if not global_pose:
            ori = self.body_model.forward_kinematics(R=pose, calc_joint=False)
        else:
            ori = pose

        ori_joint = ori.index_select(dim=2, index=target_joint)        # [B, T, N, 3, 3]
        p_joint = joint.index_select(dim=2, index=target_joint)        # [B, T, N, 3]
        wa_p_joint = p_joint + trans.unsqueeze(-2)                     # [B, T, N, 3]

        pos_offset = sensor_pos_offset[:, None, :, :]                  # [B, 1, N, 3]
        ori_offset = sensor_ori_offset[:, None, :, :, :]               # [B, 1, N, 3, 3]

        imu_position = wa_p_joint + torch.matmul(
            ori_joint,
            pos_offset.unsqueeze(-1),
        ).squeeze(-1)

        imu_orientation = torch.matmul(ori_joint, ori_offset)

        return imu_position, imu_orientation

    def forward(
        self,
        pose: torch.Tensor,
        joint: torch.Tensor,
        trans: torch.Tensor,
        attach_config: AttachConfig,
        imu_normal_axis: str = "Z",
        global_pose=False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Deterministic rigid IMU attachment simulation.

        Args:
            pose: [B, T, J, 3, 3]
            joint: [B, T, J, 3]
            trans: [B, T, 3]
            attach_config:
                dict-style attachment configuration.
            imu_normal_axis:


        Returns:
            sensor_pos_offset: [B, T, N, 3]
                IMU position offset in the target joint local frame.

            sensor_ori_offset: [B, T, N, 3, 3]
                IMU orientation offset in the target joint local frame.

            attach_info:
                Intermediate information for visualization, debugging, and extension.
        """
        imu_normal_axis = imu_normal_axis.upper()
        assert imu_normal_axis == "Z", "Current version only supports imu_normal_axis='Z'."
        # import pdb; pdb.set_trace()
        assert pose.shape[-1] == 3 and pose.shape[-2] == 3 and len(pose.shape) == 5
        assert joint.shape[-1] == 3 and len(joint.shape) == 4
        assert trans.shape[-1] == 3 and len(trans.shape) == 3

        T = pose.shape[1]

        # 当前刚体 attachment 只需要第一帧 skeleton offset。
        # 对同一段 motion，刚体穿戴参数在 local bone frame 下保持不变。
        if not global_pose:
            pose = self.body_model.forward_kinematics(R=pose, calc_joint=False)
        joint_offset = self.body_model.get_skeleton_offsets(
            pose[:, 0],
            joint[:, 0],
            global_pose=True,
        )

        sensor_pos_offset, attach_info, cfg = self._compute_rigid_attachment(
            joint_offset=joint_offset,
            attach_config=attach_config,
        )

        normal_twist = cfg["normal_twist"].expand(
            sensor_pos_offset.shape[0],
            sensor_pos_offset.shape[1],
            1,
        )

        normal_flip = cfg["normal_flip"].expand(
            sensor_pos_offset.shape[0],
            sensor_pos_offset.shape[1],
            1,
        )

        sensor_ori_offset, zero_twist_ori, ori_info = (
            self._construct_imu_orientation_from_normal(
                axis_dir=attach_info["axis_dir"],
                wearing_normal=attach_info["wearing_normal"],
                normal_twist=normal_twist,
                normal_flip=normal_flip,
            )
        )

        imu_position, imu_orientation = self._compute_global_imu_state(
            pose=pose,
            joint=joint,
            trans=trans,
            sensor_pos_offset=sensor_pos_offset,
            sensor_ori_offset=sensor_ori_offset,
            target_joint=attach_info["target_joint"],
            global_pose=True,
        )

        attach_info.update(ori_info)
        attach_info["imu_normal_axis"] = imu_normal_axis

        state = {}
        state["pos_offset"] = sensor_pos_offset.unsqueeze(1).repeat(1, T, 1, 1)
        state["ori_offset"] = sensor_ori_offset.unsqueeze(1).repeat(1, T, 1, 1, 1)
        state["imu_position"] = imu_position
        state["imu_orientation"] = imu_orientation

        return state

    @staticmethod
    def calc_signal(state, fps, acc_noise_std=0.0, smooth_n=2):
        """
        模拟理想 IMU 信号（无漂移、含重力）。

        Args:
            ori:  [B, T, N, 3, 3]  IMU 全局朝向
            pos:  [B, T, N, 3]     IMU 全局位置
            fps:  帧率
            smooth_n: 中心差分在当前帧前后各跨的帧数，1 表示不平滑。

        Returns:
            dict: ori_signal [B, T, N, 3, 3], acc_signal [B, T, N, 3]
        """
        ori, pos = state["imu_orientation"], state["imu_position"]
        if type(smooth_n) is not int or smooth_n < 1:
            raise ValueError("smooth_n must be a positive integer")

        # 首尾帧补零。内部默认相邻帧差分，两侧帧数充足时改用跨帧二阶差分。
        def difference(h):
            return (pos[:, :-2*h] + pos[:, 2*h:] - 2 * pos[:, h:-h]) * (fps / h) ** 2

        acc = torch.zeros_like(pos)
        acc[:, 1:-1] = difference(1)
        if smooth_n > 1 and pos.shape[1] > 2 * smooth_n:
            acc[:, smooth_n:-smooth_n] = difference(smooth_n)

        if acc_noise_std > 0.0:
            acc[:, 1:-1] += torch.randn_like(acc[:, 1:-1]) * acc_noise_std

        # 模拟加速度计自带的重力加速度测量 默认加速度是世界坐标系下的加速度测量值
        acc += G[None, None, None, :].to(acc.device)

        state['ori_signal'] = ori
        state['acc_signal'] = acc
        state['fps'] = fps

        return state
    @staticmethod
    def get_calibration_result(state, drift=None, ori_offset=None, remove_gravity=True):
        """
        根据 drift 和 ori_offset 校准参数，获取校准后的 IMU 信号（不修改原始 state）。

        Args:
            state: dict, 包含 'ori_signal' [B, T, N, 3, 3], 'acc_signal' [B, T, N, 3],
                'drift' [B, T, N, 3, 3], 'ori_offset' [B, N, 3, 3]
            drift: [B, T, N, 3, 3] or None, 已知漂移，用其逆（转置）修正信号
            ori_offset: [B, N, 3, 3] or None, 传感器到骨骼的标定偏移

        Returns:
            result: dict, 校准后的信号 ori_signal / acc_signal / drift / ori_offset
        """
        result = {}
        ori = state['ori_signal'].clone()
        acc = state['acc_signal'].clone()
        drift_res = state['drift'].clone()
        ori_offset_res = state['ori_offset'].clone()

        # 漂移修正：用 drift 的逆（转置）消除漂移
        if drift is not None:
            drift_inv = drift.transpose(-2, -1)              # [B, T, N, 3, 3]
            ori = drift_inv.matmul(ori)
            acc = drift_inv.matmul(acc.unsqueeze(-1)).squeeze(-1)
            drift_res = drift_inv.matmul(drift_res)

        # 传感器到骨骼标定：将信号从传感器坐标系转换到骨骼坐标系
        if ori_offset is not None:
            offset_inv = ori_offset.transpose(-2, -1)       # [B, N, 3, 3]       # [B, 1, N, 3, 3] 时间维广播

            # 标定朝向: ori_bone = ori_sensor @ offset^T
            ori = ori.matmul(offset_inv)
            # 更新累积偏移（剩余偏移 = 真实偏移 @ 估计偏移^T）
            ori_offset_res = ori_offset_res.matmul(offset_inv)

        if remove_gravity:
            acc = acc - G[None, None, None, :].to(acc.device)

        result['ori_signal'] = ori
        result['acc_signal'] = acc
        result['drift_res'] = drift_res
        result['ori_offset_res'] = ori_offset_res

        return result
    @staticmethod
    def apply_random_static_drift(state, yaw_drift_range=60, horizen_drift_range=10, yaw_except_idx=None):
        """
        对 IMU 信号施加随机漂移（旋转扰动）。

        Args:
            signal: dict, 包含 'ori_signal' [B, T, N, 3, 3] 和 'acc_signal' [B, T, N, 3]
            yaw_drift_range:     Y 轴漂移范围（度）。float 或 Tensor：
                                 - float  -> 所有 IMU 共用（旧行为，默认 60）
                                 - Tensor[N] / Tensor[B, N] -> **逐 IMU** 范围，用于
                                   「已校准 / 未校准 IMU 用不同漂移强度」
            horizen_drift_range: X/Z 轴漂移范围（度），同样支持逐 IMU 张量
            yaw_except_idx:      不参与 yaw 漂移的 IMU 索引。
                                 支持 int（单个索引）或 list/tuple of int（多个索引）；
                                 为 None 表示所有 IMU 都施加 yaw 漂移。

        Returns:
            signal: dict, 漂移后的信号（原地更新 ori_signal / acc_signal, 新增 'drift'）
        """
        ori = state['ori_signal']
        acc = state['acc_signal']
        B, T, n_imu = ori.shape[:3]
        dev = ori.device

        # 时间缩放因子直接与角度范围相乘
        t_scaler = torch.empty(1, device=dev).uniform_(0, 1).item()
        # t_scaler = 1.0

        drift = torch.zeros(B, n_imu, 3).to(ori.device)

        yaw_drift_range = deg2rad(yaw_drift_range) * t_scaler
        horizen_drift_range = deg2rad(horizen_drift_range) * t_scaler

        
        # random drift
        drift[:, :, 1] = drift[:, :, 1].uniform_(-yaw_drift_range, yaw_drift_range)
        drift[:, :, [0, 2]] = drift[:, :, [0, 2]].uniform_(-horizen_drift_range, horizen_drift_range)
        drift[:, yaw_except_idx] *= 0

        drift = euler_angle_to_rotation_matrix(drift, seq='XYZ').to(ori.device)
        drift = drift.reshape(B, 1, n_imu, 3, 3).repeat(1, T, 1, 1, 1)

        acc = drift.matmul(acc.unsqueeze(-1)).squeeze(-1)
        ori = drift.matmul(ori)


        state['ori_signal'] = ori
        state['acc_signal'] = acc
        state['drift'] = drift
        return state

    @staticmethod
    def get_random_static_ori_offset(state, offset_range=20):
        """
        采样随机静态旋转偏移（旋转扰动）。

        采用与 apply_random_static_drift 一致的**欧拉角空间（XYZ 轴独立均匀）**采样方法，
        替代原先的轴角（随机单位轴 + 随机角 [0, range]）采样。

        基本逻辑（对齐 apply_random_static_drift）：
            1. 在欧拉角空间 XYZ 三轴各自独立均匀采样角度
               [-offset_range, offset_range]（度），再乘逐 batch 的 t_scaler 缩放；
            2. 转弧度后用 euler_angle_to_rotation_matrix(seq='XYZ') 得到旋转矩阵；
            3. 每个 IMU 静态、不随时间变化（沿时间维度重复）。

        Args:
            state: dict, 包含 'ori_signal' [B, T, N, 3, 3]
            offset_range: 各轴最大旋转角度范围（度，对称区间 [-range, range]）

        Returns:
            offset: [B, T, N, 3, 3] 旋转矩阵（静态，沿 T 重复）
        """
        ori = state['ori_signal']
        B, T, n_imu = ori.shape[:3]
        device = ori.device

        # 时间缩放因子直接与角度范围相乘（与 apply_random_static_drift 一致）
        t_scaler = torch.empty(1, device=device).uniform_(0, 1).item()
        # t_scaler = 1

        offset = torch.zeros(B, n_imu, 3).to(device)
        # random offset
        offset_range = deg2rad(offset_range) * t_scaler
        offset = offset.uniform_(-offset_range, offset_range)

        offset = euler_angle_to_rotation_matrix(offset, seq='XYZ').to(device)
        offset = offset.reshape(B, 1, n_imu, 3, 3).repeat(1, T, 1, 1, 1)
        return offset

class AttachmentConfigGenerator:
    """
    Random attachment config generator.

    它只负责随机生成 attach_config。
    ParaAttach.forward() 本身不包含任何随机性。

    Example:
        generator = AttachmentConfigGenerator(
            joint_ids=[18, 19, 4, 5],
            axial_pos_range=(0.25, 0.75),
            radius_range=(0.05, 0.12),
            axis_twist_range=(-math.pi, math.pi),
            normal_twist_range=(-math.pi, math.pi),
            normal_flip_prob=0.5,
        )

        attach_config = generator.sample()
    """

    def __init__(
        self,
        joint_ids: List[int],
        radius_range: Union[Tuple[float, float], Dict[JointKey, Tuple[float, float]]],
        axial_pos_range: Union[
            Tuple[float, float],
            Dict[JointKey, Tuple[float, float]],
        ] = (0.2, 0.8),
        axis_twist_range: Union[
            Tuple[float, float],
            Dict[JointKey, Tuple[float, float]],
        ] = (-math.pi, math.pi),
        normal_twist_range: Union[
            Tuple[float, float],
            Dict[JointKey, Tuple[float, float]],
        ] = (-math.pi, math.pi),
        normal_flip_prob: Union[float, Dict[JointKey, float]] = 0.0,
        num_per_joint: Union[int, Dict[JointKey, int]] = 1,
    ):
        self.joint_ids = [int(j) for j in joint_ids]
        self.axial_pos_range = axial_pos_range
        self.radius_range = radius_range
        self.axis_twist_range = axis_twist_range
        self.normal_twist_range = normal_twist_range
        self.normal_flip_prob = normal_flip_prob
        self.num_per_joint = num_per_joint

    @staticmethod
    def _get_joint_value(
        value: Union[Any, Dict[JointKey, Any]],
        joint_id: int,
    ) -> Any:
        if isinstance(value, dict):
            if joint_id in value:
                return value[joint_id]
            if str(joint_id) in value:
                return value[str(joint_id)]
            raise KeyError(f"Missing range/value for joint_id={joint_id}.")
        return value

    @staticmethod
    def _uniform(value_range: Tuple[float, float]) -> float:
        low, high = value_range
        low = float(low)
        high = float(high)

        if low > high:
            raise ValueError(f"Invalid range: ({low}, {high}). low should <= high.")

        if low == high:
            return low

        return float(torch.empty(1).uniform_(low, high).item())

    @staticmethod
    def _bernoulli(prob: float) -> bool:
        prob = float(prob)

        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"normal_flip_prob should be in [0, 1], got {prob}.")

        return bool(torch.rand(1).item() < prob)

    def sample(self) -> AttachConfig:
        """
        Sample one random attachment configuration.

        Returns:
            attach_config:
                {
                    joint_id: {
                        "axial_pos": float,
                        "radius": float,
                        "axis_twist": float,
                        "normal_twist": float,
                        "normal_flip": bool,
                    }
                }
        """
        attach_config: AttachConfig = {}

        for joint_id in self.joint_ids:
            n = self._get_joint_value(self.num_per_joint, joint_id)
            n = int(n)

            if n <= 0:
                raise ValueError(f"num_per_joint should be positive, got {n}.")

            params_list = []

            for _ in range(n):
                axial_range = self._get_joint_value(self.axial_pos_range, joint_id)
                radius_range = self._get_joint_value(self.radius_range, joint_id)
                axis_twist_range = self._get_joint_value(
                    self.axis_twist_range,
                    joint_id,
                )
                normal_twist_range = self._get_joint_value(
                    self.normal_twist_range,
                    joint_id,
                )
                flip_prob = self._get_joint_value(self.normal_flip_prob, joint_id)

                params = {
                    "axial_pos": self._uniform(axial_range),
                    "radius": self._uniform(radius_range),
                    "axis_twist": self._uniform(axis_twist_range),
                    "normal_twist": self._uniform(normal_twist_range),
                    "normal_flip": self._bernoulli(flip_prob),
                }
                params_list.append(params)

            if n == 1:
                attach_config[int(joint_id)] = params_list[0]
            else:
                attach_config[int(joint_id)] = params_list

        return attach_config