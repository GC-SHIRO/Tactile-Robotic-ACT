import numpy as np

from kinova_umi.frames import (board_from_points, invert, make_pose, matrix_to_rot6d, pose_to_vec9, rot6d_to_matrix,
                               rot_z, rotation_angle, umi_tcp_pose, vec9_to_pose)
from kinova_umi.gripper import robotiq_command, robotiq_width, umi_width


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_rot6d_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = random_rotation(rng)
        assert np.allclose(rot6d_to_matrix(matrix_to_rot6d(r)), r, atol=1e-9)


def test_pose_vec_and_inverse():
    rng = np.random.default_rng(1)
    pose = make_pose(random_rotation(rng), rng.normal(size=3))
    assert np.allclose(vec9_to_pose(pose_to_vec9(pose)), pose)
    assert np.allclose(invert(pose) @ pose, np.eye(4), atol=1e-12)


def test_umi_mirrored_v1_axes():
    # tip axis (r1..r3) becomes +Z, second basis (r4..r6) becomes +Y, right-handed
    hand = np.array([0.1, 0.2, 0.3, 1, 0, 0, 0, 1, 0, 0.5])
    pose = umi_tcp_pose(hand, "right")
    assert np.allclose(pose[:3, 2], [1, 0, 0])
    assert np.allclose(pose[:3, 1], [0, 1, 0])
    assert np.isclose(np.linalg.det(pose[:3, :3]), 1.0)
    assert np.allclose(pose[:3, 3], [0.1, 0.2, 0.3])


def test_board_from_points_axes():
    left, right, up = np.array([0.6, 0.3, -0.4]), np.array([0.6, -0.3, -0.4]), np.array([0.62, 0.0, 0.0])
    pose = board_from_points(left, right, up)
    assert np.allclose(pose[:3, 3], [0.6, 0.0, -0.4])
    assert pose[0, 0] > 0.99          # +X into the board (robot forward)
    assert np.allclose(pose[:3, 2], [0, 0, 1])
    assert pose[1, 1] > 0.99          # +Y robot left


def test_rotation_angle():
    assert np.isclose(rotation_angle(np.eye(3), rot_z(0.3)), 0.3)


def test_gripper_maps():
    assert np.isclose(umi_width(0.0), 0.0)
    w = umi_width(np.linspace(0, 1, 11))
    assert np.all(np.diff(w) > 0) and 0.1 < w[-1] < 0.15
    assert np.isclose(robotiq_width(0.0), 0.085) and np.isclose(robotiq_width(0.8), 0.0)
    q = robotiq_command(np.array([0.085, 0.07, 0.04, 0.0]), squeeze=0.0)
    assert np.allclose(robotiq_width(q), [0.085, 0.07, 0.04, 0.0])
    # squeeze closes further below the threshold only
    assert robotiq_command(0.04, squeeze=0.01) > robotiq_command(0.04, squeeze=0.0)
    assert np.isclose(robotiq_command(0.07, squeeze=0.01), robotiq_command(0.07, squeeze=0.0))
