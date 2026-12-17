"""Expert wiping trajectories for the robot, built from cropped UMI segments.

UMI right TCP (wiping segment only) -> per-episode board frame -> the robot's
board pose (config/board_pose.yaml) -> base_link targets, with two contact
rules a rigid gripper needs (see sim_experiment in the parent project):

  * face_board: close to the board the tool axis is turned onto the board
    normal (a hand lets the eraser pivot, the Robotiq does not),
  * press clamp: the eraser centre stops ``press`` m inside the felt contact.

The ink to wipe is a grid of dots over the band the human wiped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kinova_umi.config import RetargetConfig
from kinova_umi.frames import make_pose, pose_to_vec9
from kinova_umi.gripper import umi_width
from kinova_umi.frames import UMI_RIGHT

from .segment import ERASER_CENTER_TO_FELT, WipeSegment, board_frame_tcp

FELT_HALF_Y, FELT_HALF_Z = 0.025, 0.059


@dataclass
class ExpertEpisode:
    source_episode: int
    segment: WipeSegment
    target_bf: np.ndarray    # (T, 4, 4) TCP targets in the board frame (after the contact rules)
    human_bf: np.ndarray     # (T, 4, 4) raw human TCP in the board frame
    width: np.ndarray        # (T,) recorded gripper width (m)
    ink: np.ndarray          # (N, 2) ink dots, board-frame (y, z)
    time_scale: float = 1.0  # > 1 after retimed()

    def targets(self, t_base_board: np.ndarray) -> np.ndarray:
        return t_base_board @ self.target_bf

    def actions(self, t_base_board: np.ndarray) -> np.ndarray:
        """(T, 10) base_link TCP target + width: the action the policy learns."""
        return np.concatenate((pose_to_vec9(self.targets(t_base_board)), self.width[:, None]), 1).astype(np.float32)

    def retimed(self, t_base_board: np.ndarray, kin, qdot_max: float = 1.0, v_max: float = 0.35) -> "ExpertEpisode":
        """Slow the motion down where the arm cannot follow the human.

        The human wipes at up to ~1 m/s; the Gen3 joints are limited to
        1.2-1.4 rad/s (URDF) and its Cartesian speed to ~0.5 m/s. The IK joint
        path is computed at the recorded rate, every frame gets a local slow-down
        factor max(1, qdot / qdot_max, v / v_max) (smoothed), and the trajectory
        is resampled at 30 Hz on the stretched time axis (positions linear,
        rotations slerp). Only the timing changes, not the path.
        """
        from scipy.ndimage import maximum_filter1d, uniform_filter1d
        from scipy.spatial.transform import Rotation, Slerp

        from kinova_umi.kinematics import HOME_Q

        targets = self.targets(t_base_board)
        q = kin.ik(targets[0], HOME_Q, posture=HOME_Q, max_iter=400).q
        qs = []
        for t in targets:
            q = kin.ik(t, q, posture=HOME_Q, max_iter=60).q
            qs.append(q)
        qdot = np.abs(np.diff(qs, axis=0)).max(1) * 30
        v = np.linalg.norm(np.diff(targets[:, :3, 3], axis=0), axis=1) * 30
        f = np.maximum(1.0, np.maximum(qdot / qdot_max, v / v_max))
        f = uniform_filter1d(maximum_filter1d(f, 5), 5)
        tau = np.concatenate([[0.0], np.cumsum(f)])          # stretched time in recorded frames
        new = np.arange(0.0, tau[-1] + 1e-9, 1.0)
        src = np.interp(new, tau, np.arange(len(tau)))       # fractional source frame
        out = []
        for poses in (self.target_bf, self.human_bf):
            p = np.stack([np.interp(src, np.arange(len(poses)), poses[:, i, 3]) for i in range(3)], 1)
            r = Slerp(np.arange(len(poses)), Rotation.from_matrix(poses[:, :3, :3]))(src).as_matrix()
            res = np.repeat(np.eye(4)[None], len(src), 0)
            res[:, :3, :3], res[:, :3, 3] = r, p
            out.append(res)
        width = np.interp(src, np.arange(len(self.width)), self.width)
        ep = ExpertEpisode(self.source_episode, self.segment, out[0], out[1], width, self.ink.copy())
        ep.time_scale = len(src) / len(self.width)
        return ep

    def shifted(self, dy: float, dz: float) -> "ExpertEpisode":
        """Same motion and ink moved along the board (data augmentation)."""
        shift = make_pose(np.eye(3), [0.0, dy, dz])
        return ExpertEpisode(self.source_episode, self.segment, shift @ self.target_bf, shift @ self.human_bf,
                             self.width.copy(), self.ink + [dy, dz], self.time_scale)


def face_board(t_bf: np.ndarray, near: float = 0.06, blend: float = 0.05) -> np.ndarray:
    """Blend the tool axis (+Z) onto board +X when the felt is within ``near`` of the board."""
    from scipy.spatial.transform import Rotation, Slerp

    out = t_bf.copy()
    for k in range(len(t_bf)):
        r = t_bf[k, :3, :3]
        dist = -ERASER_CENTER_TO_FELT - t_bf[k, 0, 3]
        w = float(np.clip((near - dist) / blend, 0.0, 1.0))
        if w <= 0:
            continue
        z = np.array([1.0, 0.0, 0.0])
        y = r[:, 1] - r[0, 1] * z
        y /= np.linalg.norm(y)
        flat = np.stack([np.cross(y, z), y, z], axis=1)
        out[k, :3, :3] = Slerp([0, 1], Rotation.from_matrix(np.stack([r, flat])))(w).as_matrix()
    return out


def eraser_from_tcp(t_tcp: np.ndarray) -> np.ndarray:
    """Eraser between the fingers: felt (+X) along the tool axis, width along the opening (+Y)."""
    r = t_tcp[:3, :3]
    return make_pose(np.stack([r[:, 2], r[:, 1], np.cross(r[:, 2], r[:, 1])], axis=1), t_tcp[:3, 3])


def ink_grid(human_bf: np.ndarray, spacing: float = 0.02) -> np.ndarray:
    p = human_bf[:, :3, 3]
    near = (p[:, 0] > -ERASER_CENTER_TO_FELT - 0.012) & (p[:, 2] > 0.2)
    y0, y1 = np.quantile(p[near, 1], [0.04, 0.96])
    zc = np.median(p[near, 2])
    ys = np.arange(y0 - spacing, y1 + spacing * 1.01, spacing)
    zs = np.arange(zc - 3 * spacing, zc + 3 * spacing * 1.01, spacing)
    return np.array([(y, z) for z in zs for y in ys])


def erase(ink: np.ndarray, alive: np.ndarray, t_board_eraser: np.ndarray) -> None:
    """Clear the dots under the felt; ``ink`` is (N, 2) board (y, z)."""
    if not alive.any():
        return
    pts = np.column_stack([np.zeros(alive.sum()), ink[alive]])
    rel = (pts - t_board_eraser[:3, 3]) @ t_board_eraser[:3, :3]
    hit = (np.abs(rel[:, 1]) <= FELT_HALF_Y) & (np.abs(rel[:, 2]) <= FELT_HALF_Z)
    alive[np.flatnonzero(alive)[hit]] = False


def human_coverage(ep: ExpertEpisode, touch: float = 0.003) -> float:
    alive = np.ones(len(ep.ink), bool)
    for t in ep.human_bf:
        if t[0, 3] + ERASER_CENTER_TO_FELT > -touch:
            erase(ep.ink, alive, eraser_from_tcp(t))
    return float(1 - alive.mean())


def build_expert(index: int, state29: np.ndarray, segment: WipeSegment, cfg: RetargetConfig,
                 press: float = 0.003) -> ExpertEpisode:
    sl = slice(segment.start, segment.stop + 1)
    human = board_frame_tcp(state29)[sl]
    human[:, :3, 3] += np.asarray(cfg.board_offset, dtype=float)
    target = face_board(human)
    target[:, 0, 3] = np.minimum(target[:, 0, 3], -ERASER_CENTER_TO_FELT + press)
    width = umi_width(np.asarray(state29)[sl, UMI_RIGHT][:, 9], cfg.umi_finger_length)
    return ExpertEpisode(index, segment, target, human, width, ink_grid(human))
