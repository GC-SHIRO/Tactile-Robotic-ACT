"""Gripper width (m) is the shared unit between the XTac UMI and the Robotiq 2F-85."""

from __future__ import annotations

import numpy as np

# XTac master: each finger hinges 0 .. 0.5047 rad (config/master.json, opening_range_rad).
UMI_OPENING_LIMIT_RAD = 0.5047492196767601
# Hinge (z = 56.85 mm) to closed fingertip face (z = 189.4 mm) in <side>_base_link.
UMI_FINGER_LENGTH_M = 0.1326

# Robotiq 2F-85: robotiq_85_left_knuckle_joint 0 rad = 85 mm open, ~0.8 rad = closed.
ROBOTIQ_MAX_WIDTH_M = 0.085
ROBOTIQ_CLOSED_RAD = 0.8
# Bridge accepts 0 .. 0.9 (mobman_bridge.contract.GRIPPER_RANGE).
ROBOTIQ_COMMAND_RANGE = (0.0, 0.9)


def umi_width(opening: np.ndarray, finger_length: float = UMI_FINGER_LENGTH_M) -> np.ndarray:
    """Normalised UMI opening [0, 1] -> distance between fingertips (m)."""
    angle = np.clip(np.asarray(opening, dtype=float), 0.0, 1.0) * UMI_OPENING_LIMIT_RAD
    return 2.0 * finger_length * np.sin(angle)


def robotiq_width(knuckle_rad: np.ndarray) -> np.ndarray:
    """Robotiq knuckle angle (rad) -> fingertip distance (m), linear approximation."""
    q = np.clip(np.asarray(knuckle_rad, dtype=float), 0.0, ROBOTIQ_CLOSED_RAD)
    return ROBOTIQ_MAX_WIDTH_M * (1.0 - q / ROBOTIQ_CLOSED_RAD)


def robotiq_command(width: np.ndarray, squeeze: float = 0.0, close_below: float = 0.06) -> np.ndarray:
    """Fingertip distance (m) -> knuckle command (rad).

    The UMI records the width at which the fingers *touch* the eraser. A
    position-controlled Robotiq needs a target slightly inside the object to
    build grip force, so widths below ``close_below`` are reduced by ``squeeze``.
    """
    w = np.asarray(width, dtype=float)
    w = np.where(w < close_below, w - squeeze, w)
    w = np.clip(w, 0.0, ROBOTIQ_MAX_WIDTH_M)
    q = ROBOTIQ_CLOSED_RAD * (1.0 - w / ROBOTIQ_MAX_WIDTH_M)
    return np.clip(q, *ROBOTIQ_COMMAND_RANGE)
