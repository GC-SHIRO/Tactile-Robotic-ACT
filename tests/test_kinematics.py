import numpy as np

from kinova_umi.frames import make_pose, rotation_angle
from kinova_umi.kinematics import HOME_Q, ArmKinematics


def test_fk_home_is_reasonable():
    kin = ArmKinematics()
    pose = kin.fk(HOME_Q)
    assert np.isclose(np.linalg.det(pose[:3, :3]), 1.0)
    assert 0.2 < np.linalg.norm(pose[:3, 3]) < 1.3


def test_tcp_yaw_only_rotates_about_tool_axis():
    a = ArmKinematics(tcp_yaw=0.0).fk(HOME_Q)
    b = ArmKinematics(tcp_yaw=-np.pi / 2).fk(HOME_Q)
    assert np.allclose(a[:3, 3], b[:3, 3])
    assert np.allclose(a[:3, 2], b[:3, 2])
    assert np.allclose(b[:3, 1], a[:3, 0], atol=1e-9) or np.allclose(b[:3, 1], -a[:3, 0], atol=1e-9)


def test_ik_recovers_fk_targets():
    kin = ArmKinematics()
    rng = np.random.default_rng(0)
    for _ in range(20):
        q_true = np.clip(HOME_Q + rng.normal(scale=0.25, size=7), kin.lower, kin.upper)
        target = kin.fk(q_true)
        seed = q_true + rng.normal(scale=0.08, size=7)
        res = kin.ik(target, seed, posture=HOME_Q, max_iter=200)
        got = kin.fk(res.q)
        assert np.linalg.norm(got[:3, 3] - target[:3, 3]) < 2e-3
        assert rotation_angle(got[:3, :3], target[:3, :3]) < 0.02


def test_ik_unreachable_reports_error():
    kin = ArmKinematics()
    target = make_pose(np.eye(3), [3.0, 0.0, 0.0])
    res = kin.ik(target, HOME_Q)
    assert not res.ok and res.pos_err > 1.0
