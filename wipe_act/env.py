"""MuJoCo wiping environment: Mobman Kinova Gen3 + Robotiq 2F-85 (SDK URDF), base fixed.

The episode starts with the eraser already between the fingers, a few cm in
front of the board (the grasp / put-back phases are cut away). Each step takes
the same 10-D action the real LeRobot plugin takes:

    [tcp_x, tcp_y, tcp_z, r1..r6, gripper_width]   (base_link, metres)

and runs it the same way: per-step TCP limits -> DLS IK seeded by the last
command -> joint position servo at 30 Hz (interpolated at 600 Hz) -> Robotiq
knuckle from robotiq_command(). Observations: the measured 10-D TCP state,
the wrist camera (D435i mount) and a fixed front camera that sees the ink.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np

from kinova_umi.frames import invert, make_pose, pose_to_vec9, rotation_angle, vec9_to_pose
from kinova_umi.gripper import robotiq_command, robotiq_width
from kinova_umi.kinematics import HOME_Q, ArmKinematics

from .expert import erase
from .segment import ERASER_CENTER_TO_FELT
from .sim.scene import KNUCKLE, Handles, SceneConfig, build

FPS = 30
GRIP_SPEED = 1.5        # rad/s
HOLD_KNUCKLE = 0.33     # fingers resting on the 50 mm eraser
TCP_OFFSET = 0.1815     # end_effector_link -> eraser centre, with the FT300 (sim_experiment)
FT300 = 0.0375


@dataclass
class EnvConfig:
    t_base_board: np.ndarray
    tcp_offset: float = TCP_OFFSET
    tcp_yaw: float = -np.pi / 2
    ft300: float = FT300
    image_hw: tuple[int, int] = (240, 320)
    press: float = 0.003          # workspace limit: felt at most this far into the board
    max_tcp_step: float = 0.04    # same defaults as lerobot_robot_mobman_umi
    max_rot_step: float = 0.25


class WipeEnv:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.kin = ArmKinematics(tcp_offset=cfg.tcp_offset, tcp_yaw=cfg.tcp_yaw)
        self.board = cfg.t_base_board
        self.to_board = invert(cfg.t_base_board)
        self.m = self.d = self.h = None
        self.renderers: dict = {}

    # ------------------------------------------------------------------ setup
    def reset(self, init_tcp: np.ndarray, ink: np.ndarray, width: float = 0.044) -> dict:
        """init_tcp: (4, 4) base_link TCP pose; ink: (N, 2) board-frame (y, z) dots."""
        cfg = self.cfg
        self.m = build(SceneConfig(self.board, ft300=cfg.ft300, tcp_offset=cfg.tcp_offset, tcp_yaw=cfg.tcp_yaw,
                                   ink_points=ink))
        self.d = mujoco.MjData(self.m)
        self.h = Handles(self.m)
        self.ink = np.asarray(ink, dtype=float)
        self.alive = np.ones(len(self.ink), bool)
        self._close_renderers()

        q = self._seed(init_tcp)
        self.q_cmd = q
        self.h.set_arm(self.d, q)
        self.h.set_grip(self.d, HOLD_KNUCKLE)
        # eraser between the pads (felt along the tool axis)
        from .expert import eraser_from_tcp
        mujoco.mj_kinematics(self.m, self.d)
        self.h.set_eraser(self.d, eraser_from_tcp(self._tcp_pose()))
        self.grip = float(np.clip(robotiq_command(width, 0.01, 0.06), 0, 0.8))
        self.d.ctrl[:7] = q
        self.d.ctrl[7] = HOLD_KNUCKLE
        mujoco.mj_forward(self.m, self.d)
        for i in range(int(0.4 / self.m.opt.timestep)):  # close on the eraser and settle
            self.d.ctrl[7] = HOLD_KNUCKLE + (self.grip - HOLD_KNUCKLE) * min(1.0, i / 120)
            mujoco.mj_step(self.m, self.d)
        self.t = 0
        self.stats = {"felt_contact": 0, "robot_board": 0, "robot_board_max_n": 0.0, "felt_force": []}
        return self.observe()

    def _seed(self, target: np.ndarray) -> np.ndarray:
        best = None
        for posture in (HOME_Q, HOME_Q + np.array([0, -0.3, 0, 0.3, 0, 0, 0])):
            res = self.kin.ik(target, posture, posture=posture, max_iter=400)
            if best is None or res.pos_err + 0.1 * res.rot_err < best.pos_err + 0.1 * best.rot_err:
                best = res
        return best.q

    # ------------------------------------------------------------------- step
    def step(self, action: np.ndarray) -> tuple[dict, dict]:
        cfg, m, d, h = self.cfg, self.m, self.d, self.h
        action = np.asarray(action, dtype=float)
        target = self._limit(vec9_to_pose(action[:9]))
        res = self.kin.ik(target, self.q_cmd, posture=HOME_Q, max_iter=60)
        q_new = res.q if res.pos_err < 0.02 else self.q_cmd  # hold the arm on a bad IK, like the plugin
        knuckle = float(np.clip(robotiq_command(action[9], 0.01, 0.06), 0, 0.8))

        sub = int(round(1 / FPS / m.opt.timestep))
        q_old = self.q_cmd
        touching = robot_board = False
        force = np.zeros(6)
        for s in range(sub):
            d.ctrl[:7] = q_old + (q_new - q_old) * (s + 1) / sub
            self.grip += np.clip(knuckle - self.grip, -GRIP_SPEED * m.opt.timestep, GRIP_SPEED * m.opt.timestep)
            d.ctrl[7] = self.grip
            mujoco.mj_step(m, d)
            if s % 4:
                continue
            for c in range(d.ncon):
                con = d.contact[c]
                pair = {con.geom1, con.geom2}
                if pair == {h.felt, h.board_face}:
                    touching = True
                    mujoco.mj_contactForce(m, d, c, force)
                    self.stats["felt_force"].append(abs(force[0]))
                elif pair & h.robot_geoms and pair & h.board_geoms:
                    robot_board = True
                    mujoco.mj_contactForce(m, d, c, force)
                    self.stats["robot_board_max_n"] = max(self.stats["robot_board_max_n"], abs(force[0]))
            if touching:
                erase(self.ink, self.alive, self.to_board @ self._eraser_pose())
        self.q_cmd = q_new
        self.t += 1
        self.stats["felt_contact"] += touching
        self.stats["robot_board"] += robot_board
        info = {"ik_pos_err": res.pos_err, "touching": touching, "coverage": self.coverage(),
                "eraser_in_hand": self.eraser_in_hand()}
        return self.observe(), info

    def _limit(self, target: np.ndarray) -> np.ndarray:
        """Per-step TCP limits (plugin defaults) and the board workspace limit."""
        cur = self._tcp_pose()
        out = target.copy()
        delta = target[:3, 3] - cur[:3, 3]
        n = np.linalg.norm(delta)
        if n > self.cfg.max_tcp_step:
            out[:3, 3] = cur[:3, 3] + delta * self.cfg.max_tcp_step / n
        ang = float(rotation_angle(cur[:3, :3], target[:3, :3]))
        if ang > self.cfg.max_rot_step:
            from scipy.spatial.transform import Rotation, Slerp
            pair = Rotation.from_matrix(np.stack([cur[:3, :3], target[:3, :3]]))
            out[:3, :3] = Slerp([0, 1], pair)(self.cfg.max_rot_step / ang).as_matrix()
        bf = self.to_board @ out
        bf[0, 3] = min(bf[0, 3], -ERASER_CENTER_TO_FELT + self.cfg.press)
        return self.board @ bf

    # ------------------------------------------------------------ observation
    def _tcp_pose(self) -> np.ndarray:
        return make_pose(self.d.site_xmat[self.h.tcp].reshape(3, 3), self.d.site_xpos[self.h.tcp])

    def _eraser_pose(self) -> np.ndarray:
        return make_pose(self.d.xmat[self.h.eraser].reshape(3, 3), self.d.xpos[self.h.eraser])

    def state(self) -> np.ndarray:
        width = float(robotiq_width(self.d.qpos[self.h.grip_qadr[KNUCKLE]]))
        return np.concatenate([pose_to_vec9(self._tcp_pose()), [width]]).astype(np.float32)

    def coverage(self) -> float:
        return float(1 - self.alive.mean()) if len(self.alive) else 0.0

    def eraser_in_hand(self) -> bool:
        return bool(np.linalg.norm(self._eraser_pose()[:3, 3] - self._tcp_pose()[:3, 3]) < 0.04)

    def observe(self) -> dict:
        for sid, a in zip(self.h.ink, self.alive):
            self.m.site_rgba[sid, 3] = 1.0 if a else 0.0
        return {"state": self.state(), "wrist": self.render("wrist"), "front": self.render("front")}

    def front_camera(self) -> mujoco.MjvCamera:
        """Fixed camera beside and above the robot, looking at the wiping area (not occluded by the arm)."""
        cam = mujoco.MjvCamera()
        center = self.board @ np.array([0.0, 0.0, 0.62, 1.0])
        cam.lookat[:] = center[:3]
        normal = self.board[:3, 0]
        cam.azimuth = float(np.degrees(np.arctan2(normal[1], normal[0]))) + 40.0
        cam.elevation, cam.distance = -22.0, 1.35
        return cam

    def render(self, which: str, hw: tuple[int, int] | None = None) -> np.ndarray:
        hw = hw or self.cfg.image_hw
        key = (which, hw)
        if key not in self.renderers:
            self.renderers[key] = mujoco.Renderer(self.m, *hw)
        r = self.renderers[key]
        if which == "wrist":
            r.update_scene(self.d, "wrist")
        elif which == "front":
            r.update_scene(self.d, self.front_camera())
        else:  # "overview": wide view for videos
            cam = mujoco.MjvCamera()
            cam.lookat[:] = self.board[:3, 3] * 0.55 + np.array([0, 0, 0.35])
            cam.distance, cam.elevation = 2.0, -15
            cam.azimuth = float(np.degrees(np.arctan2(self.board[1, 0], self.board[0, 0]))) - 45
            r.update_scene(self.d, cam)
        return r.render().copy()

    def _close_renderers(self) -> None:
        for r in self.renderers.values():
            r.close()
        self.renderers = {}

    def close(self) -> None:
        self._close_renderers()


def default_gl() -> None:
    """Headless Linux needs EGL for offscreen rendering."""
    if os.name == "posix" and not os.environ.get("DISPLAY") and os.uname().sysname == "Linux":
        os.environ.setdefault("MUJOCO_GL", "egl")
