"""Load ``config/retarget.yaml`` and ``config/board_pose.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .frames import make_pose

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"

# Names end in ".pos": LeRobot rollout only flattens scalar robot features with
# that suffix (see mobman_bridge/contract.py), and the dataset names must equal
# the robot's observation/action keys.
STATE_NAMES = ["tcp_x.pos", "tcp_y.pos", "tcp_z.pos", "tcp_r1.pos", "tcp_r2.pos", "tcp_r3.pos",
               "tcp_r4.pos", "tcp_r5.pos", "tcp_r6.pos", "gripper_width.pos"]
IMAGE_KEY = "observation.images.wrist"
IMAGE_SHAPE = (480, 640, 3)
# Xense pads: +Y finger ("left") and -Y finger ("right") of the TCP frame.
TACTILE_KEYS = ("observation.images.tactile_left", "observation.images.tactile_right")
TACTILE_SHAPE = (240, 420, 3)
FPS = 30
ROBOT_TYPE = "mobman_umi"


def dataset_features(tactile: bool = True) -> dict:
    """Identical schema for the retargeted UMI dataset and the robot teleop dataset."""
    image = {"dtype": "video", "names": ["height", "width", "channels"]}
    features = {
        "observation.state": {"dtype": "float32", "shape": (10,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (10,), "names": STATE_NAMES},
        IMAGE_KEY: {**image, "shape": IMAGE_SHAPE},
    }
    if tactile:
        for key in TACTILE_KEYS:
            features[key] = {**image, "shape": TACTILE_SHAPE}
    return features
TASK = "Pick up the eraser, wipe the writing off the whiteboard and put the eraser back."


@dataclass
class RetargetConfig:
    tcp_offset: float = 0.23
    tcp_yaw: float = -np.pi / 2
    umi_finger_length: float = 0.1326
    grip_squeeze: float = 0.010
    grip_close_below: float = 0.06
    # Optional extra offset (board frame) applied to all UMI poses, e.g. to
    # compensate a different eraser/tray height on the real setup.
    board_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # The human rests the hand ~0.5 m in front of the board before/after the
    # task, which folds the fixed-base arm onto itself. Distances from the board
    # beyond approach_limit (m) are scaled by approach_scale.
    approach_limit: float = 0.30
    approach_scale: float = 0.3

    @classmethod
    def load(cls, path: Path | None = None) -> "RetargetConfig":
        path = Path(path) if path else CONFIG_DIR / "retarget.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls(**data)


def load_board_pose(path: Path | None = None) -> np.ndarray:
    """T_base_board (4x4) from ``config/board_pose.yaml``."""
    path = Path(path) if path else CONFIG_DIR / "board_pose.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    rot = np.asarray(data["rotation"], dtype=float).reshape(3, 3)
    return make_pose(rot, np.asarray(data["translation"], dtype=float))


def save_board_pose(pose: np.ndarray, path: Path | None = None, source: str = "") -> Path:
    path = Path(path) if path else CONFIG_DIR / "board_pose.yaml"
    text = (
        "# T_base_board: whiteboard frame in the Kinova base_link frame.\n"
        "# +X into the board, +Y along the board (robot left), +Z up, origin on the\n"
        "# board face at eraser-tray height, middle of the area to wipe.\n"
        f"# source: {source}\n"
        + yaml.safe_dump({
            "translation": [round(float(v), 5) for v in pose[:3, 3]],
            "rotation": [[round(float(v), 6) for v in row] for row in pose[:3, :3]],
        }, sort_keys=False)
    )
    path.write_text(text, encoding="utf-8")
    return path
