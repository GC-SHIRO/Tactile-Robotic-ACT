"""MuJoCo scene for offline checks: Mobman arm + Robotiq-like fingers + whiteboard."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .frames import rot_z
from .kinematics import DEFAULT_XML, JOINT_NAMES


def _quat(rot: np.ndarray) -> str:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=float).ravel())
    return " ".join(f"{v:.6f}" for v in q)


def build_scene(t_base_board: np.ndarray, tcp_offset: float, tcp_yaw: float) -> mujoco.MjModel:
    root = ET.parse(DEFAULT_XML).getroot()
    root.find("option").set("gravity", "0 0 0")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="720")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", rgb1=".55 .58 .62",
                  rgb2=".5 .53 .57", width="256", height="256")
    ET.SubElement(asset, "material", name="grid", texture="grid", texrepeat="8 8")
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0.5 -1 2", dir="-0.2 0.5 -1", diffuse=".8 .8 .8")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 .01", pos="0 0 -0.75", material="grid",
                  contype="0", conaffinity="0")
    # chassis placeholder below the arm base
    ET.SubElement(world, "geom", type="box", size=".3 .25 .37", pos="-.12 0 -.38", rgba=".25 .27 .3 1",
                  contype="0", conaffinity="0")

    # visual links so the arm is visible (the SDK model has no geoms)
    for body in root.iter("body"):
        name = body.get("name")
        if name in ("base_link", "end_effector_link"):
            continue
        ET.SubElement(body, "geom", type="sphere", size=".045", rgba=".75 .77 .8 1", contype="0", conaffinity="0")
    for body in root.iter("body"):
        child = body.find("body")
        if child is not None and body.get("name") != "end_effector_link":
            p = np.array([float(v) for v in child.get("pos", "0 0 0").split()])
            if np.linalg.norm(p) > 1e-3:
                ET.SubElement(body, "geom", type="capsule", fromto=f"0 0 0 {p[0]} {p[1]} {p[2]}", size=".035",
                              rgba=".7 .72 .76 1", contype="0", conaffinity="0")

    ee = next(b for b in root.iter("body") if b.get("name") == "end_effector_link")
    tool = ET.SubElement(ee, "body", name="tool", quat=_quat(rot_z(tcp_yaw)))
    L = float(tcp_offset)
    ET.SubElement(tool, "geom", type="cylinder", size=".04 %.4f" % (0.35 * L / 2), pos=f"0 0 {0.35 * L / 2}",
                  rgba=".15 .15 .15 1", contype="0", conaffinity="0")
    ET.SubElement(tool, "geom", type="box", size=".045 .055 .03", pos=f"0 0 {0.55 * L}", rgba=".2 .2 .22 1",
                  contype="0", conaffinity="0")
    # D435i on the -X side of the TCP frame (= end_effector_link +Y for tcp_yaw=-pi/2)
    ET.SubElement(tool, "geom", type="box", size=".012 .045 .013", pos=f"-.075 0 {0.45 * L}",
                  rgba=".1 .1 .1 1", contype="0", conaffinity="0")
    for side, sign in (("left", 1), ("right", -1)):
        ET.SubElement(tool, "geom", name=f"finger_{side}", type="box", size=".011 .006 .03",
                      pos=f"0 {sign * 0.04} {L - 0.03}", rgba=".1 .1 .1 1", contype="0", conaffinity="0")
    ET.SubElement(tool, "site", name="tcp", pos=f"0 0 {L}", size=".006", rgba="1 .3 .1 1")

    board_rot = t_base_board[:3, :3]
    o = t_base_board[:3, 3]
    board = ET.SubElement(world, "body", name="board", pos=" ".join(map(str, o)), quat=_quat(board_rot))
    ET.SubElement(board, "geom", type="box", size=".012 .64 .46", pos=".012 0 .46", rgba=".88 .9 .92 1",
                  contype="0", conaffinity="0")
    ET.SubElement(board, "geom", type="box", size=".06 .59 .007", pos="-.048 0 -.007", rgba=".27 .32 .37 1",
                  contype="0", conaffinity="0")
    for sign in (-1, 1):
        ET.SubElement(board, "geom", type="box", size=".012 .015 .4", pos=f".012 {sign * .55} -.4",
                      rgba=".1 .1 .1 1", contype="0", conaffinity="0")

    # UMI target marker (mocap) to compare with the IK result
    target = ET.SubElement(world, "body", name="umi_target", mocap="true")
    ET.SubElement(target, "geom", type="sphere", size=".012", rgba=".1 .6 1 .6", contype="0", conaffinity="0")
    ET.SubElement(target, "geom", type="capsule", fromto="0 0 0 0 0 .06", size=".004", rgba=".1 .4 1 .8",
                  contype="0", conaffinity="0")
    ET.SubElement(target, "geom", type="capsule", fromto="0 0 0 0 .04 0", size=".004", rgba=".1 .9 .2 .8",
                  contype="0", conaffinity="0")

    eraser = ET.SubElement(world, "body", name="eraser", mocap="true")
    ET.SubElement(eraser, "geom", type="box", size=".018 .02 .055", rgba=".1 .23 .33 1", contype="0", conaffinity="0")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class SceneState:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.qadr = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                              for n in JOINT_NAMES])
        self.fingers = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"finger_{s}") for s in ("left", "right")]
        self.target = model.body("umi_target").mocapid[0]
        self.eraser = model.body("eraser").mocapid[0]
        self.tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")

    def set(self, q: np.ndarray, width: float, target: np.ndarray | None = None, eraser: np.ndarray | None = None):
        self.data.qpos[self.qadr] = q
        for gid, sign in zip(self.fingers, (1, -1)):
            self.model.geom_pos[gid][1] = sign * (width / 2 + 0.006)
        for mocap, pose in ((self.target, target), (self.eraser, eraser)):
            if pose is None:
                self.data.mocap_pos[mocap] = [0, 0, -5]
                continue
            self.data.mocap_pos[mocap] = pose[:3, 3]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, pose[:3, :3].ravel())
            self.data.mocap_quat[mocap] = quat
        mujoco.mj_forward(self.model, self.data)
