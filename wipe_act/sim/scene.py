"""Physics scene for the standalone experiment, built from the SDK URDF models.

World = Kinova base_link frame (same frame as config/board_pose.yaml and the
retargeted 10-D TCP vectors). The Wheeltec chassis is visual only and does not
move. Collision groups: robot geoms never collide with each other, everything
collides with the board, tray and eraser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
ARM_JOINTS = [f"joint_{i}" for i in range(1, 8)]
KNUCKLE = "robotiq_85_left_knuckle_joint"
# URDF <mimic> tags: joint = multiplier * left_knuckle
MIMIC = {
    "robotiq_85_right_knuckle_joint": -1.0,
    "robotiq_85_left_inner_knuckle_joint": 1.0,
    "robotiq_85_right_inner_knuckle_joint": -1.0,
    "robotiq_85_left_finger_tip_joint": -1.0,
    "robotiq_85_right_finger_tip_joint": 1.0,
}
TIPS = ("robotiq_85_left_finger_tip_link", "robotiq_85_right_finger_tip_link")
# Kinova Gen3 continuous joint torque (Nm), from the URDF <limit effort>
EFFORT = [39, 39, 39, 39, 9, 9, 9]

# Eraser (TactilRobotics replay_objects.py): body + felt on +X (towards the board)
ERASER_HALF = np.array([0.013, 0.0245, 0.058])
FELT_HALF = np.array([0.003, 0.025, 0.059])
FELT_X = 0.016
ERASER_CENTER_TO_FELT = FELT_X + FELT_HALF[0]  # 0.019 m
TRAY_HALF = np.array([0.06, 0.59, 0.007])

ROBOT_TYPE, ROBOT_AFF = 2, 0
WORLD_TYPE, WORLD_AFF = 1, 3


def _quat(rot: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=float).ravel())
    return q


@dataclass
class SceneConfig:
    t_base_board: np.ndarray
    ft300: float = 0.0375        # FT300-S between flange and gripper; the SDK URDF omits it
    tcp_offset: float = 0.17     # end_effector_link -> TCP along +Z (incl. FT300)
    tcp_yaw: float = -np.pi / 2
    chassis_drop: float = 0.352  # chassis top right under the arm base (mount not in the SDK)
    ink_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # board-frame (y, z)
    arm_kp: float = 20000.0     # stiff joint servo: Kinova ServoJ tracks within a few mm
    grip_kp: float = 20.0
    grip_force: float = 8.0      # knuckle torque limit (Nm), ~140 N at the pads (2F-85: 20-235 N)
    timestep: float = 1 / 600


def _style_robot(spec: mujoco.MjSpec) -> None:
    for g in spec.geoms:
        if g.contype:  # collision copy from the URDF
            g.contype, g.conaffinity, g.group = ROBOT_TYPE, ROBOT_AFF, 3
            g.rgba = [0, 0, 0, 0]
        else:
            g.rgba = [0.78, 0.8, 0.83, 1] if "robotiq" not in g.meshname else [0.12, 0.12, 0.13, 1]
    for b in spec.bodies:
        b.gravcomp = 1.0  # the Kinova controller compensates gravity
    for name in TIPS:
        for g in spec.body(name).geoms:
            g.friction = [1.5, 0.05, 0.002]
            g.condim = 6
            g.solref = [0.004, 1]


def build(cfg: SceneConfig) -> mujoco.MjModel:
    # arm + Robotiq from mobman_init/urdf/robot.urdf.xacro is the root spec
    spec = mujoco.MjSpec.from_file(str(ASSETS / "mobman_arm.xml"))
    _style_robot(spec)
    spec.modelname = "mobman_whiteboard"
    spec.option.timestep = cfg.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.quality.shadowsize = 4096

    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=512, height=512,
                           rgb1=[0.56, 0.58, 0.6], rgb2=[0.5, 0.52, 0.55])
    mat = spec.add_material(name="grid", texrepeat=[10, 10])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=256, height=256,
                     rgb1=[0.85, 0.88, 0.92], rgb2=[0.35, 0.4, 0.48])

    world = spec.worldbody
    floor_z = -cfg.chassis_drop - 0.038
    world.add_light(pos=[0.6, -1.2, 2.2], dir=[-0.25, 0.5, -1], diffuse=[0.75] * 3, castshadow=True)
    world.add_light(pos=[-1, 1, 2], dir=[0.4, -0.3, -1], diffuse=[0.35] * 3, castshadow=False)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.05], pos=[0, 0, floor_z],
                   material="grid", contype=WORLD_TYPE, conaffinity=WORLD_AFF)

    # chassis (visual only, fixed)
    chassis = mujoco.MjSpec.from_file(str(ASSETS / "wheeltec_chassis.xml"))
    for j in list(chassis.joints):
        chassis.delete(j)
    for g in chassis.geoms:
        g.contype = g.conaffinity = 0
        g.group = 1 if g.group == 1 else 3
        g.rgba = [0.22, 0.24, 0.27, 1]
    frame = world.add_frame(pos=[0, 0, -cfg.chassis_drop])
    frame.attach_body(chassis.worldbody.first_body(), "chassis/", "")

    gripper = spec.body("robotiq_85_base_link")
    gripper.pos = [gripper.pos[0], gripper.pos[1], gripper.pos[2] + cfg.ft300]
    ee = spec.body("end_effector_link")
    if cfg.ft300 > 0:
        ee.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0375, cfg.ft300 / 2, 0],
                    pos=[0, 0, cfg.ft300 / 2], rgba=[0.2, 0.22, 0.25, 1], contype=ROBOT_TYPE,
                    conaffinity=ROBOT_AFF, group=1)
    c, s = np.cos(cfg.tcp_yaw / 2), np.sin(cfg.tcp_yaw / 2)
    ee.add_site(name="tcp", pos=[0, 0, cfg.tcp_offset], quat=[c, 0, 0, s], size=[0.005, 0, 0],
                rgba=[1, 0.35, 0.1, 1], group=4)
    # D435i on end_effector_link +Y (config/handeye.yaml); look along the tool axis
    ee.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.013, 0.012], pos=[0, 0.103, 0.03],
                rgba=[0.08, 0.08, 0.09, 1], contype=0, conaffinity=0, group=1)
    ee.add_camera(name="wrist", pos=[0, 0.103, 0.03], quat=[0, 1, 0, 0], fovy=58)

    for i, name in enumerate(ARM_JOINTS):
        j = spec.joint(name)
        j.armature, j.damping = 0.1, [1.0, 0, 0]
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=cfg.arm_kp, kv=2 * np.sqrt(cfg.arm_kp * 1.0))
        a.forcelimited = True
        a.forcerange = [-3 * EFFORT[i], 3 * EFFORT[i]]  # peak torque ~ 3x continuous
    for name in (KNUCKLE, *MIMIC):
        j = spec.joint(name)
        j.armature, j.damping = 0.002, [0.05, 0, 0]
        j.limited = False  # mimic equalities keep them in range
    g = spec.add_actuator(name="gripper", target=KNUCKLE, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    g.set_to_position(kp=cfg.grip_kp, kv=0.5)
    g.ctrlrange = [0, 0.8]
    g.forcelimited, g.forcerange = True, [-cfg.grip_force, cfg.grip_force]
    # MuJoCo's URDF importer already turned the <mimic> tags into joint equalities
    assert len(spec.equalities) == len(MIMIC), "expected the URDF mimic equalities"
    for e in spec.equalities:
        e.solref = [0.005, 1]

    _board(spec, cfg, floor_z)
    _eraser(spec)

    spec.add_key(name="home")  # filled in by the experiment
    world.add_camera(name="overview", mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="board",
                     pos=[1.3, -0.6, 0.6])
    return spec.compile()


def _board(spec: mujoco.MjSpec, cfg: SceneConfig, floor_z: float) -> None:
    t = cfg.t_base_board
    board = spec.worldbody.add_body(name="board", pos=t[:3, 3], quat=_quat(t[:3, :3]))
    kw = dict(contype=WORLD_TYPE, conaffinity=WORLD_AFF)
    board.add_geom(name="board_face", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.64, 0.46],
                   pos=[0.012, 0, 0.46], rgba=[0.9, 0.92, 0.93, 1], friction=[0.35, 0.005, 0.0001],
                   priority=1, **kw)  # priority: the slippery board friction wins over the finger pads
    for sgn in (-1, 1):
        board.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.019, 0.011, 0.48], pos=[0.004, sgn * 0.65, 0.46],
                       rgba=[0.08, 0.1, 0.13, 1], **kw)
        board.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.019, 0.65, 0.01], pos=[0.004, 0, 0.46 + sgn * 0.47],
                       rgba=[0.08, 0.1, 0.13, 1], **kw)
    # legs down to the floor
    height = t[2, 3] - floor_z
    for sgn in (-1, 1):
        board.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.018, 0.015, height / 2],
                       pos=[0.03, sgn * 0.55, -height / 2], rgba=[0.08, 0.1, 0.13, 1], contype=0, conaffinity=0)
    board.add_geom(name="tray", type=mujoco.mjtGeom.mjGEOM_BOX, size=TRAY_HALF, pos=[-0.048, 0, -TRAY_HALF[2]],
                   rgba=[0.27, 0.32, 0.37, 1], **kw)
    board.add_geom(name="tray_lip", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.003, 0.59, 0.008],
                   pos=[-0.105, 0, 0.008], rgba=[0.27, 0.32, 0.37, 1], **kw)
    for k, (y, z) in enumerate(cfg.ink_points):
        board.add_site(name=f"ink{k}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.006, 0.0005, 0],
                       pos=[-0.0005, y, z], quat=[np.sqrt(0.5), 0, np.sqrt(0.5), 0], rgba=[0.05, 0.1, 0.35, 1],
                       group=2)


def _eraser(spec: mujoco.MjSpec) -> None:
    e = spec.worldbody.add_body(name="eraser", pos=[0, 0, -2])
    e.add_freejoint(name="eraser")
    kw = dict(contype=WORLD_TYPE, conaffinity=WORLD_AFF, condim=4)
    e.add_geom(name="eraser_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=ERASER_HALF, mass=0.045,
               rgba=[0.065, 0.09, 0.13, 1], friction=[1.0, 0.02, 0.001], **kw)
    e.add_geom(name="eraser_felt", type=mujoco.mjtGeom.mjGEOM_BOX, size=FELT_HALF, pos=[FELT_X, 0, 0], mass=0.005,
               rgba=[0.26, 0.3, 0.35, 1], friction=[0.4, 0.005, 0.0001], **kw)


class Handles:
    """Index lookups into a compiled scene."""

    def __init__(self, m: mujoco.MjModel):
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        self.arm_qadr = np.array([m.jnt_qposadr[jid(n)] for n in ARM_JOINTS])
        self.arm_vadr = np.array([m.jnt_dofadr[jid(n)] for n in ARM_JOINTS])
        self.grip_qadr = {n: m.jnt_qposadr[jid(n)] for n in (KNUCKLE, *MIMIC)}
        self.eraser_qadr = m.jnt_qposadr[jid("eraser")]
        self.eraser = m.body("eraser").id
        self.board = m.body("board").id
        self.tcp = m.site("tcp").id
        self.felt = m.geom("eraser_felt").id
        self.eraser_geoms = {m.geom("eraser_body").id, self.felt}
        self.board_face = m.geom("board_face").id
        self.board_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.board}
        self.robot_geoms = {g for g in range(m.ngeom) if m.geom_contype[g] == ROBOT_TYPE}
        tips = {m.body(n).id for n in TIPS}
        self.tip_geoms = {g for g in self.robot_geoms if m.geom_bodyid[g] in tips}
        self.ink = [m.site(f"ink{k}").id for k in range(m.nsite) if mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_SITE, f"ink{k}") >= 0]

    def set_arm(self, d: mujoco.MjData, q: np.ndarray) -> None:
        d.qpos[self.arm_qadr] = q

    def set_grip(self, d: mujoco.MjData, knuckle: float) -> None:
        d.qpos[self.grip_qadr[KNUCKLE]] = knuckle
        for n, mult in MIMIC.items():
            d.qpos[self.grip_qadr[n]] = mult * knuckle

    def set_eraser(self, d: mujoco.MjData, pose: np.ndarray) -> None:
        a = self.eraser_qadr
        d.qpos[a : a + 3] = pose[:3, 3]
        d.qpos[a + 3 : a + 7] = _quat(pose[:3, :3])


def tip_gap(m: mujoco.MjModel, knuckles) -> np.ndarray:
    """Inner gap between the Robotiq finger-tip collision meshes for each knuckle angle."""
    d = mujoco.MjData(m)
    h = Handles(m)
    left = [g for g in h.tip_geoms if "left" in m.body(m.geom_bodyid[g]).name]
    right = [g for g in h.tip_geoms if "right" in m.body(m.geom_bodyid[g]).name]
    out = []
    for q in knuckles:
        h.set_grip(d, q)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        out.append(min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for a in left for b in right))
    return np.asarray(out)


def tip_reach(m: mujoco.MjModel, knuckle: float) -> tuple[float, float]:
    """(pad centre, fingertip end) along end_effector_link +Z at a knuckle angle."""
    d = mujoco.MjData(m)
    h = Handles(m)
    h.set_grip(d, knuckle)
    mujoco.mj_kinematics(m, d)
    ee = m.body("end_effector_link").id
    r, p = d.xmat[ee].reshape(3, 3), d.xpos[ee]
    zs = []
    for g in h.tip_geoms:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        zs.append(((w - p) @ r)[:, 2])
    z = np.concatenate(zs)
    return float((z.min() + z.max()) / 2), float(z.max())
