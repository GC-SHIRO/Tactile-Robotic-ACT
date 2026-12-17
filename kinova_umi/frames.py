"""Rotation helpers, the UMI ``mirrored-v1`` TCP convention and the whiteboard frame.

All poses are 4x4 homogeneous matrices.  The 10-D vector shared by both
datasets is ``[x, y, z, r1..r6, gripper_width]`` where ``r1..r6`` are the
first two *columns* of the rotation matrix (Zhou et al. 6-D representation).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# generic rotation helpers
# ---------------------------------------------------------------------------


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3). Columns a, b are re-orthonormalised (Gram-Schmidt)."""
    r6 = np.asarray(r6, dtype=float)
    a = unit(r6[..., 0:3])
    b = r6[..., 3:6]
    b = unit(b - (a * b).sum(-1, keepdims=True) * a)
    c = np.cross(a, b)
    return np.stack((a, b, c), axis=-1)


def matrix_to_rot6d(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=float)
    return np.concatenate((rot[..., :, 0], rot[..., :, 1]), axis=-1)


def rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_pose(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=float)
    pos = np.asarray(pos, dtype=float)
    shape = rot.shape[:-2]
    pose = np.zeros(shape + (4, 4))
    pose[..., :3, :3] = rot
    pose[..., :3, 3] = pos
    pose[..., 3, 3] = 1.0
    return pose


def invert(pose: np.ndarray) -> np.ndarray:
    rot = np.swapaxes(pose[..., :3, :3], -1, -2)
    pos = -(rot @ pose[..., :3, 3:4])[..., 0]
    return make_pose(rot, pos)


def pose_to_vec9(pose: np.ndarray) -> np.ndarray:
    return np.concatenate((pose[..., :3, 3], matrix_to_rot6d(pose[..., :3, :3])), axis=-1)


def vec9_to_pose(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    return make_pose(rot6d_to_matrix(vec[..., 3:9]), vec[..., 0:3])


def rotation_angle(r_a: np.ndarray, r_b: np.ndarray) -> np.ndarray:
    """Geodesic angle between rotations (rad)."""
    rel = np.swapaxes(r_a, -1, -2) @ r_b
    cos = (np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.arccos(np.clip(cos, -1.0, 1.0))


# ---------------------------------------------------------------------------
# UMI mirrored-v1
# ---------------------------------------------------------------------------

# Index layout of the 29-D state/action of ma2435/xtac-umi-whiteboard.
UMI_RIGHT = slice(10, 20)  # right_tcp.{x,y,z,r1..r6}, right_gripper.pos
UMI_LEFT = slice(0, 10)


def umi_tcp_pose(hand10: np.ndarray, side: str = "right") -> np.ndarray:
    """mirrored-v1 (x toward the tip, y second basis) -> XTac master frame (+Z to tip, +Y left finger).

    Same as ``rotations()`` in TactilRobotics ``sim/xtac_model.py``; only the
    *left* hand has its opening axis mirrored.
    """
    hand10 = np.asarray(hand10, dtype=float)
    z = unit(hand10[..., 3:6])
    y = hand10[..., 6:9]
    y = unit(y - (y * z).sum(-1, keepdims=True) * z)
    if side == "left":
        y = y.copy()
        y[..., 0] *= -1.0
    x = np.cross(y, z)
    return make_pose(np.stack((x, y, z), axis=-1), hand10[..., 0:3])


# ---------------------------------------------------------------------------
# whiteboard frame (ported from TactilRobotics sim/replay_objects.py)
# ---------------------------------------------------------------------------


def _basis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = unit(x)
    z = unit(np.cross(x, y))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def holding_span(right10: np.ndarray, closed=(0.26, 0.38)) -> tuple[int, int]:
    """First lift to final set-down of the eraser (frame indices, inclusive)."""
    z = right10[:, 2]
    gap = right10[:, 9]
    low = np.flatnonzero(z < z.min() + 0.075)
    grip = low[(gap[low] > closed[0]) & (gap[low] < closed[1])]
    a, b = (grip if len(grip) >= 2 else low)[[0, -1]]
    if a >= b or z[a : b + 1].max() < z.min() + 0.12:
        raise ValueError("no plausible transport phase")
    return int(a), int(b)


def estimate_board_frame(right10: np.ndarray) -> np.ndarray:
    """T_world_board for one UMI episode.

    Board frame: origin on the board face, horizontally in the middle of the
    wiped band, vertically at the eraser tray (grasp height - 58 mm).
    +X points *into* the board (board normal), +Y along the board, +Z up.
    """
    p = np.asarray(right10, dtype=float)[:, :3]
    a, b = holding_span(right10)
    t = np.arange(len(p))
    height = p[:, 2] - p[:, 2].min()
    high = (t >= a) & (t <= b) & (height > min(0.46, 0.67 * height[a : b + 1].max()))
    wiping = p[high]
    if len(wiping) < 5:
        raise ValueError("no wiping motion found")
    # The source assumes world +X points roughly toward the board; check it.
    sign = 1.0 if np.median(wiping[:, 0]) >= np.median(p[:, 0]) else -1.0
    slope, intercept = np.polyfit(wiping[:, 1], wiping[:, 0], 1)
    on_board = sign * (wiping[:, 0] - (slope * wiping[:, 1] + intercept)) > -0.014
    slope = np.polyfit(wiping[on_board, 1], wiping[on_board, 0], 1)[0]
    frame = _basis(sign * np.array([1.0, -slope, 0.0]), sign * np.array([slope, 1.0, 0.0]))
    local = p @ frame
    band = local[high][on_board]
    face = np.median(band[:, 0]) + 0.009
    mid = np.quantile(band[:, 1], [0.04, 0.96]).mean()
    tray = min(p[a, 2], p[b, 2]) - 0.058
    origin = np.array([face, mid, tray]) @ frame.T
    return make_pose(frame, origin)


def board_from_points(p_left: np.ndarray, p_right: np.ndarray, p_up: np.ndarray, tray_drop: float = 0.0) -> np.ndarray:
    """T_base_board from three TCP touch points on the real board (robot base frame).

    ``p_left`` and ``p_right``: two points on the board face at eraser-tray
    height, left and right end of the area to wipe (seen from the robot).
    ``p_up``: any point higher on the board face.  The origin is the midpoint of
    the first two, moved down by ``tray_drop``.  Axes follow
    ``estimate_board_frame``: +X into the board, +Z up (gravity-aligned).
    """
    p_left, p_right, p_up = (np.asarray(v, dtype=float) for v in (p_left, p_right, p_up))
    # The board normal must point away from the robot base; if left/right were
    # swapped by the operator, swap them back.
    mid = 0.5 * (p_left + p_right)
    if np.dot(np.cross(p_left - p_right, p_up - mid)[:2], mid[:2]) < 0:
        p_left, p_right = p_right, p_left
    y = unit(p_left - p_right)          # robot-left along the board
    up = unit(p_up - 0.5 * (p_left + p_right))
    normal = unit(np.cross(y, up))      # into the board when y is left and up is up
    # keep Z gravity aligned as in the UMI board frame
    x = unit(normal - normal[2] * np.array([0.0, 0.0, 1.0]))
    z = np.array([0.0, 0.0, 1.0])
    y = np.cross(z, x)
    origin = 0.5 * (p_left + p_right) - np.array([0.0, 0.0, tray_drop])
    return make_pose(np.stack((x, y, z), axis=-1), origin)
