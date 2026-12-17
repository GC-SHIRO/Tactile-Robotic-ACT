"""UMI right-hand episodes and robot joint episodes -> the shared 10-D TCP vector."""

from __future__ import annotations

import numpy as np

from .config import RetargetConfig
from .frames import UMI_RIGHT, estimate_board_frame, invert, make_pose, pose_to_vec9, umi_tcp_pose
from .gripper import robotiq_width, umi_width
from .kinematics import ArmKinematics


def umi_to_board(state29: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right TCP poses of one episode in its own board frame.

    Returns (T_board_tcp (T,4,4), T_world_board (4,4)).
    """
    right = np.asarray(state29, dtype=float)[:, UMI_RIGHT]
    t_world_board = estimate_board_frame(right)
    t_world_tcp = umi_tcp_pose(right, "right")
    return invert(t_world_board) @ t_world_tcp, t_world_board


def compress_approach(x_board: np.ndarray, limit: float, scale: float) -> np.ndarray:
    """Board-frame x (negative = in front of the board): keep |x| <= limit, scale the excess."""
    x = np.asarray(x_board, dtype=float).copy()
    far = x < -limit
    x[far] = -limit + (x[far] + limit) * scale
    return x


def umi_episode_to_robot(state29: np.ndarray, action29: np.ndarray, t_base_board: np.ndarray,
                         cfg: RetargetConfig) -> tuple[np.ndarray, np.ndarray]:
    """(T,29) UMI state/action -> (T,10) robot state/action in base_link.

    The board frame is estimated from the *state* trajectory and reused for the
    action so both stay consistent.
    """
    state29 = np.asarray(state29, dtype=float)
    action29 = np.asarray(action29, dtype=float)
    right_s, right_a = state29[:, UMI_RIGHT], action29[:, UMI_RIGHT]
    t_world_board = estimate_board_frame(right_s)
    shift = make_pose(np.eye(3), np.asarray(cfg.board_offset, dtype=float))
    to_board = shift @ invert(t_world_board)
    out = []
    for right in (right_s, right_a):
        pose = to_board @ umi_tcp_pose(right, "right")
        pose[:, 0, 3] = compress_approach(pose[:, 0, 3], cfg.approach_limit, cfg.approach_scale)
        pose = t_base_board @ pose
        width = umi_width(right[:, 9], cfg.umi_finger_length)
        out.append(np.concatenate((pose_to_vec9(pose), width[:, None]), axis=1).astype(np.float32))
    return out[0], out[1]


def robot_joints_to_vec(kin: ArmKinematics, joints: np.ndarray, knuckle: np.ndarray) -> np.ndarray:
    """(T,7) joints + (T,) Robotiq knuckle rad -> (T,10)."""
    pose = kin.fk(np.asarray(joints, dtype=float))
    width = robotiq_width(knuckle)
    return np.concatenate((pose_to_vec9(pose), np.asarray(width)[:, None]), axis=1).astype(np.float32)
