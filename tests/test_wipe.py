import numpy as np
import pytest

from kinova_umi.config import RetargetConfig, load_board_pose
from kinova_umi.frames import make_pose
from kinova_umi.kinematics import ArmKinematics
from wipe_act.env import TCP_OFFSET, EnvConfig, WipeEnv
from wipe_act.expert import ExpertEpisode, erase, face_board
from wipe_act.segment import WipeSegment


def synthetic_expert(n=60):
    """Tool pointing into the board, sweeping 20 cm along it with the felt on the board."""
    rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)  # tool +Z = board +X
    poses = np.stack([make_pose(rot, [-0.016, -0.1 + 0.2 * k / (n - 1), 0.6]) for k in range(n)])
    seg = WipeSegment(0, 0, n - 1, (0, n - 1), n, n)
    ink = np.array([(y, 0.6) for y in np.arange(-0.08, 0.081, 0.02)])
    return ExpertEpisode(0, seg, poses, poses.copy(), np.full(n, 0.044), ink)


def test_face_board_turns_tool_onto_normal():
    tilted = make_pose(np.array([[0.87, 0, 0.5], [0, 1, 0], [-0.5, 0, 0.87]]) @ np.array(
        [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float), [-0.02, 0, 0.6])
    out = face_board(tilted[None])[0]
    assert np.allclose(out[:3, 2], [1, 0, 0], atol=1e-6)


def test_erase_footprint():
    ink = np.array([[0.0, 0.6], [0.03, 0.6], [0.0, 0.7]])
    alive = np.ones(3, bool)
    erase(ink, alive, make_pose(np.eye(3), [-0.019, 0.0, 0.6]))
    assert alive.tolist() == [False, True, True]


def test_retime_keeps_path_and_slows_down():
    board = load_board_pose()
    ex = synthetic_expert()
    rt = ex.retimed(board, ArmKinematics(tcp_offset=TCP_OFFSET), v_max=0.05)
    assert rt.time_scale > 1.5
    assert np.allclose(rt.target_bf[0], ex.target_bf[0]) and np.allclose(rt.target_bf[-1], ex.target_bf[-1], atol=1e-6)


@pytest.mark.slow
def test_env_wipes_synthetic_stroke():
    board = load_board_pose()
    ex = synthetic_expert()
    env = WipeEnv(EnvConfig(board, image_hw=(48, 64)))
    obs = env.reset(ex.targets(board)[0], ex.ink)
    assert obs["state"].shape == (10,) and obs["front"].shape == (48, 64, 3)
    for a in ex.actions(board):
        obs, info = env.step(a)
    assert info["eraser_in_hand"]
    assert env.coverage() > 0.8
