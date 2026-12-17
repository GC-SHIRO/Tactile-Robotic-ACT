"""Cut the wiping phase out of a UMI whiteboard episode.

A full episode is: reach -> grasp the eraser on the tray -> lift -> wipe ->
lower -> put it back -> retract. Here only the wiping phase is kept:

  * holding span [a, b]: first lift / final set-down of the eraser
    (kinova_umi.frames.holding_span, same as the board-frame estimate),
  * contact frames: inside [a, b], the felt (eraser centre + 19 mm along the
    board normal) is within ``touch`` of the board face and the eraser is well
    above the tray (z > ``min_height``), so tray contacts do not count,
  * segment = [first contact - pre, last contact + post], clipped to [a, b].

All quantities are in the per-episode board frame (+X into the board, +Z up,
origin on the face at tray height).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kinova_umi.frames import UMI_RIGHT, holding_span, invert, umi_tcp_pose, estimate_board_frame

ERASER_CENTER_TO_FELT = 0.019


@dataclass
class WipeSegment:
    episode: int
    start: int          # first kept frame (inclusive, original episode index)
    stop: int           # last kept frame (inclusive)
    hold: tuple[int, int]
    contact_frames: int
    episode_length: int

    @property
    def length(self) -> int:
        return self.stop - self.start + 1


def board_frame_tcp(state29: np.ndarray) -> np.ndarray:
    """(T, 4, 4) right TCP in the episode's own board frame."""
    right = np.asarray(state29, dtype=float)[:, UMI_RIGHT]
    return invert(estimate_board_frame(right)) @ umi_tcp_pose(right, "right")


def find_wipe_segment(index: int, state29: np.ndarray, touch: float = 0.012, min_height: float = 0.2,
                      pre: int = 10, post: int = 5) -> WipeSegment:
    right = np.asarray(state29, dtype=float)[:, UMI_RIGHT]
    a, b = holding_span(right)
    t_bf = board_frame_tcp(state29)
    felt_gap = -ERASER_CENTER_TO_FELT - t_bf[:, 0, 3]  # felt -> board face (m), < 0 = pressed in
    t = np.arange(len(t_bf))
    contact = (t >= a) & (t <= b) & (felt_gap < touch) & (t_bf[:, 2, 3] > min_height)
    idx = np.flatnonzero(contact)
    if len(idx) < 10:
        raise ValueError(f"episode {index}: only {len(idx)} wiping frames")
    start, stop = max(a, idx[0] - pre), min(b, idx[-1] + post)
    return WipeSegment(index, int(start), int(stop), (int(a), int(b)), int(len(idx)), len(t_bf))
