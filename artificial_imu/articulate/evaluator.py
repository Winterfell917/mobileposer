r"""
    Basic evaluators, and evaluators that measure differences between poses/trans of MANO/SMPL/SMPLH model.
"""


__all__ = ['BinaryConfusionMatrixEvaluator', 'BinaryClassificationErrorEvaluator', 'PositionErrorEvaluator',
           'RotationErrorEvaluator', 'PerJointErrorEvaluator', 'MeanPerJointErrorEvaluator', 'MeshErrorEvaluator',
           'FullMotionEvaluator']


from .model import ParametricModel
from .math import *
import torch

def mean_vector_length(tensor):
    # 计算每个向量的模长
    vector_lengths = torch.norm(tensor, dim=1)
    # 返回模长的平均值
    return torch.mean(vector_lengths)

class BasePoseEvaluator:
    r"""
    Base class for evaluators that evaluate motions.
    """
    def __init__(self, official_model_file: str, rep=RotationRepresentation.ROTATION_MATRIX, use_pose_blendshape=False,
                 device=torch.device('cpu')):
        self.model = ParametricModel(official_model_file, use_pose_blendshape=use_pose_blendshape, device=device)
        self.rep = rep
        self.device = device

    def _preprocess(self, pose, shape=None, tran=None):
        pose = to_rotation_matrix(pose.to(self.device), self.rep).view(pose.shape[0], -1)
        shape = shape.to(self.device) if shape is not None else shape
        tran = tran.to(self.device) if tran is not None else tran
        return pose, shape, tran


class BinaryConfusionMatrixEvaluator:
    r"""
    Confusion matrix for binary classification tasks.

    The (i, j) entry stands for the number of instance i that is classified as j.
    """
    def __init__(self, is_after_sigmoid=False):
        r"""
        Init a binary confusion matrix evaluator.

        :param is_after_sigmoid: Whether a sigmoid function has been applied on the predicted values or not.
        """
        self.is_after_sigmoid = is_after_sigmoid

    def __call__(self, p: torch.Tensor, t: torch.Tensor):
        r"""
        Get the confusion matrix.

        :param p: Predicted values (0 ~ 1 if is_after_sigmoid is True) in shape [*].
        :param t: True values (0 or 1) in shape [*].
        :return: Confusion matrix in shape [2, 2].
        """
        positive, negative = 0, 1
        p = (p > 0.5).float() if self.is_after_sigmoid else (p > 0).float()
        tp = ((p == positive) & (t == positive)).sum()
        fn = ((p == negative) & (t == positive)).sum()
        fp = ((p == positive) & (t == negative)).sum()
        tn = ((p == negative) & (t == negative)).sum()
        return torch.tensor([[tp, fn], [fp, tn]])


class BinaryClassificationErrorEvaluator(BinaryConfusionMatrixEvaluator):
    r"""
    Precision, recall, and f1 score for both positive and negative samples for binary classification tasks.
    """
    def __init__(self, is_after_sigmoid=False):
        r"""
        Init a binary classification error evaluator.

        :param is_after_sigmoid: Whether a sigmoid function has been applied on the predicted values or not.
        """
        super(BinaryClassificationErrorEvaluator, self).__init__(is_after_sigmoid)

    def __call__(self, p: torch.Tensor, t: torch.Tensor):
        r"""
        Get the precision, recall, and f1 score for both positive and negative samples.

        :param p: Predicted values (0 ~ 1 if is_after_sigmoid is True) in shape [*].
        :param t: True values (0 or 1) in shape [*].
        :return: Tensor in shape [3, 2] where column 0 and 1 are the precision, recall, and f1 score
                 for positive(0) and negative(1) samples respectively.
        """
        tp, fn, fp, tn = super(BinaryClassificationErrorEvaluator, self).__call__(p, t).view(-1)

        precision_positive = tp.float() / (tp + fp)
        recall_positive = tp.float() / (tp + fn)
        f1_positive = 2 / (1 / precision_positive + 1 / recall_positive)

        precision_negative = tn.float() / (tn + fn)
        recall_negative = tn.float() / (tn + fp)
        f1_negative = 2 / (1 / precision_negative + 1 / recall_negative)

        return torch.tensor([[precision_positive, precision_negative],
                             [recall_positive, recall_negative],
                             [f1_positive, f1_negative]])


class PositionErrorEvaluator:
    r"""
    Mean distance between two sets of points. Distances are defined as vector p-norm.
    """
    def __init__(self, dimension=3, p=2):
        r"""
        Init a distance error evaluator.

        Notes
        -----
        The two tensors being evaluated will be reshape to [n, dimension] and be regarded as n points.
        Then the average of p-norms of the difference of all corresponding points will be returned.

        Args
        -----
        :param dimension: Dimension of the vector space. By default 3.
        :param p: Distance will be evaluated by vector p-norm. By default 2.
        """
        self.dimension = dimension
        self.p = p

    def __call__(self, p: torch.Tensor, t: torch.Tensor):
        r"""
        Get the mean p-norm distance between two sets of points.

        :param p: Tensor that can reshape to [n, dimension] that stands for n points.
        :param t: Tensor that can reshape to [n, dimension] that stands for n points.
        :return: Mean p-norm distance between all corresponding points.
        """
        return (p.view(-1, self.dimension) - t.view(-1, self.dimension)).norm(p=self.p, dim=1).mean()


class RotationErrorEvaluator:
    r"""
    Mean angle between two sets of rotations. Angles are in degrees.
    """
    def __init__(self, rep=RotationRepresentation.ROTATION_MATRIX):
        r"""
        Init a rotation error evaluator.

        :param rep: The rotation representation used in the input.
        """
        self.rep = rep

    def __call__(self, p: torch.Tensor, t: torch.Tensor):
        r"""
        Get the mean angle between to sets of rotations.

        :param p: Tensor that can reshape to [n, rep_dim] that stands for n rotations.
        :param t: Tensor that can reshape to [n, rep_dim] that stands for n rotations.
        :return: Mean angle in degrees between all corresponding rotations.
        """
        return radian_to_degree(angle_between(p, t, self.rep).mean())

class PerJointRotationErrorEvaluator:
    def __init__(self, rep=RotationRepresentation.ROTATION_MATRIX):
        r"""
        Init a rotation error evaluator.

        :param rep: The rotation representation used in the input.
        """
        self.rep = rep

    def __call__(self, p: torch.Tensor, t: torch.Tensor, joint_num, return_each=False):
        r"""
        Get the mean angle between to sets of rotations.

        :param p: Tensor that can reshape to [n, rep_dim] that stands for n rotations.
        :param t: Tensor that can reshape to [n, rep_dim] that stands for n rotations.
        :return: Mean angle in degrees between all corresponding rotations.
        """
        p = p.reshape(p.shape[0], joint_num, -1)
        t = t.reshape(t.shape[0], joint_num, -1)
        if return_each:
            return torch.cat(
                [radian_to_degree(angle_between(p[:, i, :], t[:, i, :], self.rep)).unsqueeze(0) for i in
                 range(joint_num)], dim=0)
        return torch.cat([radian_to_degree(angle_between(p[:,i,:], t[:,i,:], self.rep).mean().unsqueeze(0)) for i in range(joint_num)], dim=0)

class PerJointAccErrorEvaluator:
    def __init__(self):
        r"""
        Init a rotation error evaluator.

        :param rep: The rotation representation used in the input.
        """

    def __call__(self, p: torch.Tensor, t: torch.Tensor, joint_num, return_each=False):
        r"""
        Get the mean angle between to sets of rotations.

        :param p: Tensor that can reshape to [n, rep_dim] that stands for n rotations.
        :param t: Tensor that can reshape to [n, rep_dim] that stands for n rotations.
        :return: Mean angle in degrees between all corresponding rotations.
        """
        p = p.reshape(p.shape[0], joint_num, -1)
        t = t.reshape(t.shape[0], joint_num, -1)

        # print(mean_vector_length((p[:, 0, :] - t[:, 0, :])))
        if return_each:
            return torch.cat([torch.norm(p[:, i, :] - t[:, i, :], dim=-1).unsqueeze(0) for i in range(joint_num)],
                             dim=0)
        return torch.cat([mean_vector_length(p[:,i,:] - t[:,i,:]).unsqueeze(0) for i in range(joint_num)], dim=0)


class PerJointErrorEvaluator(BasePoseEvaluator):
    r"""
    Position and local/global rotation error of each joint.
    """
    def __init__(self, official_model_file: str, align_joint=None, rep=RotationRepresentation.ROTATION_MATRIX,
                 device=torch.device('cpu')):
        r"""
        Init a PJE Evaluator.

        :param official_model_file: Path to the official SMPL/MANO/SMPLH model to be loaded.
        :param align_joint: Which joint to align. (e.g. SMPLJoint.ROOT). By default the root.
        :param rep: The rotation representation used in the input poses.
        :param device: torch.device, cpu or cuda.
        """
        super().__init__(official_model_file, rep, device=device)
        self.align_joint = 0 if align_joint is None else align_joint.value

    def __call__(self, pose_p: torch.Tensor, pose_t: torch.Tensor):
        r"""
        Get position and local/global rotation errors of all joints.

        :param pose_p: Predicted pose or the first pose in shape [batch_size, *] that can
                       reshape to [batch_size, num_joint, rep_dim].
        :param pose_t: True pose or the second pose in shape [batch_size, *] that can
                       reshape to [batch_size, num_joint, rep_dim].
        :return: Tensor in shape [3, num_joint] where the ith column is the position error,
                 local rotation error, and global rotation error (in degrees) of the ith joint.
        """
        batch_size = pose_p.shape[0]
        pose_local_p, _, _ = self._preprocess(pose_p)
        pose_local_t, _, _ = self._preprocess(pose_t)
        pose_global_p, joint_p = self.model.forward_kinematics(pose_local_p)
        pose_global_t, joint_t = self.model.forward_kinematics(pose_local_t)
        offset_from_p_to_t = (joint_t[:, self.align_joint] - joint_p[:, self.align_joint]).unsqueeze(1)
        joint_p = joint_p + offset_from_p_to_t
        position_error_array = (joint_p - joint_t).norm(dim=2).mean(dim=0)
        local_rotation_error_array = angle_between(pose_local_p, pose_local_t).view(batch_size, -1).mean(dim=0)
        global_rotation_error_array = angle_between(pose_global_p, pose_global_t).view(batch_size, -1).mean(dim=0)
        return torch.stack((position_error_array,
                            radian_to_degree(local_rotation_error_array),
                            radian_to_degree(global_rotation_error_array)))


class MeanPerJointErrorEvaluator(PerJointErrorEvaluator):
    r"""
    Mean position and local/global rotation error of all joints.
    """
    def __init__(self, official_model_file: str, align_joint=None, rep=RotationRepresentation.ROTATION_MATRIX,
                 device=torch.device('cpu')):
        r"""
        Init a MPJE Evaluator.

        :param official_model_file: Path to the official SMPL/MANO/SMPLH model to be loaded.
        :param align_joint: Which joint to align. (e.g. SMPLJoint.ROOT). By default the root.
        :param rep: The rotation representation used in the input poses.
        :param device: torch.device, cpu or cuda.
        """
        super().__init__(official_model_file, align_joint, rep, device)

    def __call__(self, pose_p: torch.Tensor, pose_t: torch.Tensor):
        r"""
        Get mean position and local/global rotation errors of all joints.

        :param pose_p: Predicted pose or the first pose in shape [batch_size, *] that can
                       reshape to [batch_size, num_joint, rep_dim].
        :param pose_t: True pose or the second pose in shape [batch_size, *] that can
                       reshape to [batch_size, num_joint, rep_dim].
        :return: Tensor in shape [3] containing the mean position error,
                 local rotation error, and global rotation error (in degrees) of all joints.
        """
        error_array = super(MeanPerJointErrorEvaluator, self).__call__(pose_p, pose_t)
        return error_array.mean(dim=1)


class MeshErrorEvaluator(BasePoseEvaluator):
    r"""
    Mean mesh vertex position error.
    """
    def __init__(self, official_model_file: str, align_joint=None, rep=RotationRepresentation.ROTATION_MATRIX,
                 use_pose_blendshape=False, device=torch.device('cpu')):
        r"""
        Init a mesh error evaluator.

        :param official_model_file: Path to the official SMPL/MANO/SMPLH model to be loaded.
        :param align_joint: Which joint to align. (e.g. SMPLJoint.ROOT). By default the root.
        :param rep: The rotation representation used in the input poses.
        :param use_pose_blendshape: Whether to use pose blendshape or not.
        :param device: torch.device, cpu or cuda.
        """
        super().__init__(official_model_file, rep, use_pose_blendshape, device=device)
        self.align_joint = 0 if align_joint is None else align_joint.value

    def __call__(self, pose_p: torch.Tensor, pose_t: torch.Tensor,
                 shape_p: torch.Tensor = None, shape_t: torch.Tensor = None):
        r"""
        Get mesh vertex position error.

        :param pose_p: Predicted pose or the first pose in shape [batch_size, *] that can
                       reshape to [batch_size, num_joint, rep_dim].
        :param pose_t: True pose or the second pose in shape [batch_size, *] that can
                       reshape to [batch_size, num_joint, rep_dim].
        :param shape_p: Predicted shape that can expand to [batch_size, 10]. Use None for the mean(zero) shape.
        :param shape_t: True shape that can expand [batch_size, 10]. Use None for the mean(zero) shape.
        :return: Mean mesh vertex position error.
        """
        pose_p, shape_p, _ = self._preprocess(pose_p, shape_p)
        pose_t, shape_t, _ = self._preprocess(pose_t, shape_t)
        _, joint_p, mesh_p = self.model.forward_kinematics(pose_p, shape_p, calc_mesh=True)
        _, joint_t, mesh_t = self.model.forward_kinematics(pose_t, shape_t, calc_mesh=True)
        offset_from_p_to_t = (joint_t[:, self.align_joint] - joint_p[:, self.align_joint]).unsqueeze(1)
        mesh_error = (mesh_p + offset_from_p_to_t - mesh_t).norm(dim=2).mean()
        return mesh_error


class FullMotionEvaluator(BasePoseEvaluator):
    r"""
    Evaluator for full motions (pose sequences with global translations). Plenty of metrics.
    """
    def __init__(self, official_model_file: str, rep=RotationRepresentation.ROTATION_MATRIX,
                 fps=60, align_joint=None, device=torch.device('cpu')):
        r"""
        Init a full motion evaluator.

        :param official_model_file: Path to the official SMPL/MANO/SMPLH model to be loaded.
        :param align_joint: Which joint to align. (e.g. SMPLJoint.ROOT). By default the root.
        :param rep: The rotation representation used in the input poses.
        :param use_pose_blendshape: Whether to use pose blendshape or not.
        :param joint_mask: If not None, local angle error, global angle error, and joint position error
                           for these joints will be calculated additionally.
        :param fps: Motion fps, by default 60.
        :param device: torch.device, cpu or cuda.
        """
        super(FullMotionEvaluator, self).__init__(official_model_file, rep, use_pose_blendshape=False, device=device)
        self.align_joint = 0 if align_joint is None else align_joint.value
        self.fps = fps
        self.sip_mask = torch.tensor([1,2,16,17])
        

    def __call__(self, pose_p, pose_t, shape_p=None, shape_t=None, trans_p=None, trans_t=None):

        pose_local_p, shape_p, trans_p = self._preprocess(pose_p, shape_p, trans_p)
        pose_local_t, shape_t, trans_t = self._preprocess(pose_t, shape_t, trans_t)

        if trans_p is None:
            trans_p = torch.zeros(len(pose_p), 3)
        if trans_t is None:
            trans_t = torch.zeros(len(pose_p), 3)

        trans_p = trans_p - trans_p[0:1]
        trans_t = trans_t - trans_t[0:1]

        pose_global_p, joint_p, vertex_p = self.model.forward_kinematics(pose_local_p, shape_p, None, calc_mesh=True)
        pose_global_t, joint_t, vertex_t = self.model.forward_kinematics(pose_local_t, shape_t, None, calc_mesh=True)

        wa_joint_p = joint_p + trans_p.unsqueeze(1)
        wa_joint_t = joint_t + trans_t.unsqueeze(1)

        err_dict = {}

        # 动作相关
        mesh_err = (vertex_p - vertex_t).norm(dim=2)   # N, J
        mpjpe = (joint_p - joint_t).norm(dim=2)     # N, J
        wa_mpjpe = (wa_joint_p - wa_joint_t).norm(dim=2)   # N, J
        wa_mpjae = radian_to_degree(angle_between(pose_global_p, pose_global_t).view(pose_p.shape[0], -1))         # N, J
        jitter = ((wa_joint_p[3:] - 3 * wa_joint_p[2:-1] + 3 * wa_joint_p[1:-2] - wa_joint_p[:-3]) * (self.fps ** 3)).norm(dim=2)   # N, J
        sip = wa_mpjae[:, self.sip_mask] if self.sip_mask is not None else torch.zeros(wa_mpjae.shape[0], 1)  # N, mJ

        err_dict['WA_MPJAE_deg'] = {'mean': wa_mpjae.mean(dim=1), 'std': wa_mpjae.std(dim=1)}
        err_dict['MPJPE_cm'] = {'mean': mpjpe.mean(dim=1) * 100, 'std': mpjpe.std(dim=1) * 100}
        err_dict['WA_MPJPE_cm'] = {'mean': wa_mpjpe.mean(dim=1) * 100, 'std': wa_mpjpe.std(dim=1) * 100}
        err_dict['SIP_deg'] = {'mean': sip.mean(dim=1), 'std': sip.std(dim=1)}
        err_dict['Mesh_err_cm'] = {'mean': mesh_err.mean(dim=1) * 100, 'std': mesh_err.std(dim=1) * 100}
        err_dict['Jitter_mm_s^3'] = {'mean': jitter.mean(dim=1), 'std': jitter.std(dim=1)}

        # 位移相关
        for tw in [1, 2, 3, 4, 5, 10]:
            f = self.fps * tw
            te = ((trans_p[f:, 0] - trans_p[:-f, 0]) - (trans_t[f:, 0] - trans_t[:-f, 0])).norm(dim=-1)
            err_dict[f'Trans_err_{tw}'] = {'mean': te.mean(dim=0), 'std': te.std(dim=0)}
        err_dict['RTE'] = {'mean': (trans_p - trans_t).norm(dim=1).mean(dim=0),
                           'std': (trans_p - trans_t).norm(dim=1).std(dim=0)}

        return err_dict


def get_ego_yaw(R, root_idx=-1):
    root_ori = R[:, root_idx]
    root_euler = rotation_matrix_to_euler_angle(r=root_ori, seq='YZX')
    root_euler[:, [1, 2]] *= 0
    yaw_euler = root_euler
    yaw_rot = euler_angle_to_rotation_matrix(q=yaw_euler, seq='YZX').unsqueeze(1)
    return yaw_rot
