"""Forward / inverse kinematics of the Mobman Kinova Gen3 (7 DoF), rooted at base_link.

The arm model is ``mobman_teleop/config/gen3_7dof_arm.xml`` from the Mobman
SDK (copied to ``kinova_umi/assets``).  The robot TCP frame is the
``teleop_tcp`` site moved to ``tcp_offset`` along the flange +Z and rotated by
``tcp_yaw`` about that axis, so that it has the XTac convention:
+Z toward the fingertips, +Y along the finger opening direction.

IK is damped least squares with joint-limit clipping and a weak null-space
pull toward a posture, iterated until convergence. It only needs ``mujoco``
and ``numpy`` (no QP solver), so it runs on the inference PC as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from .frames import make_pose, rot_z

ASSETS = Path(__file__).resolve().parent / "assets"
DEFAULT_XML = ASSETS / "gen3_7dof_arm.xml"
CONFIG = Path(__file__).resolve().parents[1] / "config"
JOINT_NAMES = tuple(f"joint_{i}" for i in range(1, 8))

HOME_Q = np.array([1.6266468096, 0.8080799735, -0.0591855594, -1.7147913164,
                   -3.1001205775, 0.7092141128, -1.6318429032])


def load_joint_limits(path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path) if path else CONFIG / "joint_limits.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return np.asarray(data["joint_lower"], float), np.asarray(data["joint_upper"], float)


def lift_into_limits(q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Encoder readings of continuous joints are one turn; lift them into the cable window."""
    q = np.asarray(q, dtype=float).copy()
    for shift in (2 * np.pi, -2 * np.pi):
        cand = q + shift
        take = ((q < lower) | (q > upper)) & (cand >= lower) & (cand <= upper)
        q = np.where(take, cand, q)
    return q


@dataclass
class IkResult:
    q: np.ndarray
    pos_err: float
    rot_err: float
    iterations: int

    @property
    def ok(self) -> bool:
        return self.pos_err < 0.005 and self.rot_err < 0.05


class ArmKinematics:
    def __init__(self, xml_path: Path | str = DEFAULT_XML, tcp_offset: float = 0.23,
                 tcp_yaw: float = -np.pi / 2, limits_path: Path | None = None):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "teleop_tcp")
        if self.site < 0:
            raise RuntimeError("teleop_tcp site missing from arm model")
        self.model.site_pos[self.site] = [0.0, 0.0, float(tcp_offset)]
        self.r_offset = rot_z(tcp_yaw)
        self.qadr = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                              for n in JOINT_NAMES])
        self.dofadr = np.array([self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                                for n in JOINT_NAMES])
        self.lower, self.upper = load_joint_limits(limits_path)
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))

    # -- forward ----------------------------------------------------------
    def _set(self, q: np.ndarray) -> None:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)  # cdof, needed by mj_jacSite

    def fk(self, q: np.ndarray) -> np.ndarray:
        """Joint angles (7,) or (N, 7) -> T_base_tcp (4, 4) or (N, 4, 4)."""
        q = np.asarray(q, dtype=float)
        if q.ndim == 2:
            return np.stack([self.fk(row) for row in q])
        self._set(q)
        rot = self.data.site_xmat[self.site].reshape(3, 3) @ self.r_offset
        return make_pose(rot, self.data.site_xpos[self.site].copy())

    # -- inverse ----------------------------------------------------------
    def ik(self, target: np.ndarray, q_seed: np.ndarray, posture: np.ndarray | None = None,
           max_iter: int = 100, damping: float = 1e-2, rot_weight: float = 0.3,
           posture_gain: float = 0.02, max_step: float = 0.2,
           tol_pos: float = 5e-4, tol_rot: float = 5e-3) -> IkResult:
        """Solve T_base_tcp = target starting from ``q_seed`` (usually the measured joints)."""
        target = np.asarray(target, dtype=float)
        r_site_target = target[:3, :3] @ self.r_offset.T
        p_target = target[:3, 3]
        q = lift_into_limits(np.asarray(q_seed, dtype=float), self.lower, self.upper)
        q = np.clip(q, self.lower, self.upper)
        posture = q.copy() if posture is None else np.asarray(posture, dtype=float)
        weights = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])
        it = 0
        for it in range(1, max_iter + 1):
            self._set(q)
            p = self.data.site_xpos[self.site]
            r = self.data.site_xmat[self.site].reshape(3, 3)
            e_pos = p_target - p
            r_err = r_site_target @ r.T
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, r_err.ravel())
            e_rot = np.zeros(3)
            mujoco.mju_quat2Vel(e_rot, quat, 1.0)
            if np.linalg.norm(e_pos) < tol_pos and np.linalg.norm(e_rot) < tol_rot:
                break
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site)
            jac = np.vstack((self._jacp[:, self.dofadr], self._jacr[:, self.dofadr])) * weights[:, None]
            err = np.concatenate((e_pos, e_rot)) * weights
            jjt = jac @ jac.T + damping ** 2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            null = np.eye(7) - jac.T @ np.linalg.solve(jjt, jac)
            dq += null @ (posture_gain * (posture - q))
            n = np.max(np.abs(dq))
            if n > max_step:
                dq *= max_step / n
            q = np.clip(q + dq, self.lower, self.upper)
        self._set(q)
        p = self.data.site_xpos[self.site]
        r = self.data.site_xmat[self.site].reshape(3, 3) @ self.r_offset
        pos_err = float(np.linalg.norm(p_target - p))
        cos = (np.trace(r.T @ target[:3, :3]) - 1.0) / 2.0
        rot_err = float(np.arccos(np.clip(cos, -1.0, 1.0)))
        return IkResult(q, pos_err, rot_err, it)
