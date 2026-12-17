"""Run one wiping episode in WipeEnv with any action source; optional video and frame recording."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .env import WipeEnv


@dataclass
class EpisodeStats:
    name: str
    steps: int
    coverage: float
    coverage_human: float
    eraser_kept: bool
    felt_contact_steps: int
    felt_force_median_n: float
    robot_board_steps: int
    robot_board_max_n: float
    tcp_err_p95_mm: float

    def as_dict(self) -> dict:
        return asdict(self)


def compose(env: WipeEnv, obs: dict, info: dict, label: str) -> np.ndarray:
    """960x540 overview with the policy's two camera inputs and a status line."""
    import cv2

    img = env.render("overview", (540, 960))
    h, w = obs["wrist"].shape[:2]
    small = (int(w * 0.75), int(h * 0.75))
    for j, key in enumerate(("front", "wrist")):
        tile = cv2.resize(obs[key], small)
        y0 = 8 + j * (small[1] + 8)
        img[y0 : y0 + small[1], -small[0] - 8 : -8] = tile
        cv2.putText(img, key, (img.shape[1] - small[0] - 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    text = f"{label}  t={env.t / 30:4.1f}s  ink wiped {100 * info.get('coverage', 0):3.0f}%"
    cv2.putText(img, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def run_episode(env: WipeEnv, init_tcp: np.ndarray, ink: np.ndarray, act: Callable[[dict, int], np.ndarray],
                steps: int, name: str = "", coverage_human: float = float("nan"),
                targets: np.ndarray | None = None, video: Path | None = None, label: str = "",
                record: Callable[[dict, np.ndarray], None] | None = None,
                width0: float = 0.044) -> EpisodeStats:
    """act(obs, t) -> 10-D action. record(obs, action) is called before every step (dataset writing)."""
    obs = env.reset(init_tcp, ink, width0)
    frames, err, info = [], [], {"coverage": 0.0}
    for t in range(steps):
        action = np.asarray(act(obs, t), dtype=np.float32)
        if record is not None:
            record(obs, action)
        if video is not None:
            frames.append(compose(env, obs, info, label))
        obs, info = env.step(action)
        ref = targets[t] if targets is not None else None
        if ref is not None:
            err.append(np.linalg.norm(obs["state"][:3] - ref[:3, 3]))
    if video is not None:
        import imageio.v2 as imageio

        frames.append(compose(env, obs, info, label))
        video.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(video, fps=30, macro_block_size=1) as w:
            for f in frames:
                w.append_data(f)
    s = env.stats
    return EpisodeStats(
        name=name, steps=steps, coverage=env.coverage(), coverage_human=coverage_human,
        eraser_kept=env.eraser_in_hand(), felt_contact_steps=int(s["felt_contact"]),
        felt_force_median_n=float(np.median(s["felt_force"])) if s["felt_force"] else 0.0,
        robot_board_steps=int(s["robot_board"]), robot_board_max_n=float(s["robot_board_max_n"]),
        tcp_err_p95_mm=float(np.quantile(err, 0.95) * 1000) if err else float("nan"))
