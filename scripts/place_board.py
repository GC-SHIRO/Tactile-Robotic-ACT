#!/usr/bin/env python3
"""Choose where the whiteboard stands relative to the fixed-base arm, for wiping only.

The parent project placed the board so that the *whole* task (tray, approach)
was reachable, which put the wiping band at full arm extension, near a
singularity: the IK then needs 3-15 rad/s joint speed for human-speed wiping
(Gen3 limit ~1.2-1.4 rad/s). Without the tray phases the board can stand
closer. Grid over distance / height of the board origin along base +Y (the
arm's home direction) and score the wiping segments by reachability and by
the joint speed the IK needs.

    python scripts/place_board.py --save        # writes config/board_pose.yaml
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kinova_umi.config import RetargetConfig, save_board_pose  # noqa: E402
from kinova_umi.frames import make_pose  # noqa: E402
from kinova_umi.kinematics import HOME_Q, ArmKinematics  # noqa: E402
from kinova_umi.umi_source import DEFAULT_ROOT, load_episodes  # noqa: E402
from wipe_act.env import TCP_OFFSET  # noqa: E402
from wipe_act.expert import build_expert  # noqa: E402
from wipe_act.segment import find_wipe_segment  # noqa: E402

_EXPERTS = None


def board_pose(distance: float, height: float, lateral: float = 0.0) -> np.ndarray:
    """Board facing the robot along base +Y (board +X = base +Y)."""
    return make_pose(np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), [lateral, distance, height])


def joint_track(kin: ArmKinematics, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = kin.ik(targets[0], HOME_Q, posture=HOME_Q, max_iter=400).q
    qs, ok = [], []
    for t in targets:
        r = kin.ik(t, q, posture=HOME_Q, max_iter=60)
        q = r.q
        qs.append(q)
        ok.append(r.pos_err < 0.005 and r.rot_err < 0.05)
    return np.asarray(qs), np.asarray(ok)


def _init(experts):
    global _EXPERTS
    _EXPERTS = experts


def score(params):
    d, z = params
    kin = ArmKinematics(tcp_offset=TCP_OFFSET)
    board = board_pose(d, z)
    oks, speeds = [], []
    for ex in _EXPERTS:
        qs, ok = joint_track(kin, ex.targets(board))
        oks.append(ok.mean())
        speeds.append(np.quantile(np.abs(np.diff(qs, axis=0)).max(1) * 30, 0.95))
    return d, z, float(np.mean(oks)), float(np.median(speeds)), float(np.max(speeds))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--every", type=int, default=3, help="use every n-th episode")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()

    cfg = RetargetConfig.load()
    ids = [i for i in range(0, 44, args.every) if i != 30]
    experts = [build_expert(e.index, e.state, find_wipe_segment(e.index, e.state), cfg)
               for e in load_episodes(args.root, ids)]
    # the tray (board origin) must stay above the floor: arm base sits on the chassis, floor at z = -0.39
    grid = [(d, z) for d in np.arange(0.45, 0.91, 0.05) for z in np.arange(-0.3, 0.01, 0.05)]
    with ProcessPoolExecutor(initializer=_init, initargs=(experts,)) as pool:
        rows = list(pool.map(score, grid))
    print(f"{'dist':>5} {'z':>5} {'reach':>6} {'qdot p95 (median ep)':>21} {'worst ep':>9}")
    for d, z, ok, med, worst in rows:
        print(f"{d:5.2f} {z:5.2f} {ok:6.3f} {med:21.2f} {worst:9.2f}")
    good = [r for r in rows if r[2] >= 0.99] or rows
    fastest = min(r[3] for r in good)
    # within 10 % of the lowest joint speed, prefer the closer board: more margin to full extension
    best = min((r for r in good if r[3] <= 1.1 * fastest), key=lambda r: (r[0], r[3]))
    print(f"best: distance {best[0]:.2f} m, origin z {best[1]:.2f} m, reach {best[2]:.3f}, "
          f"joint speed p95 {best[3]:.2f} rad/s (worst episode {best[4]:.2f})")
    if args.save:
        path = save_board_pose(board_pose(best[0], best[1]), source=(
            f"place_board.py: wiping-only search, distance {best[0]:.2f} m along base +Y, "
            f"origin z {best[1]:.2f} m, reach {best[2]:.3f}, median p95 joint speed {best[3]:.2f} rad/s"))
        print(f"saved {path}")


if __name__ == "__main__":
    main()
