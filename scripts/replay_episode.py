#!/usr/bin/env python3
"""Replay one cropped (wiping-only) UMI episode on the simulated Kinova and save a video.

The expert actions are the retargeted, retimed UMI TCP targets (exactly the
10-D actions the sim dataset stores), executed open loop in WipeEnv.
--no-retime replays at the human speed instead, which the Gen3 cannot follow.

    python scripts/replay_episode.py --episode 9
    python scripts/replay_episode.py --episode 9 --no-retime
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wipe_act.env import default_gl  # noqa: E402

default_gl()

from kinova_umi.config import RetargetConfig, load_board_pose  # noqa: E402
from kinova_umi.umi_source import DEFAULT_ROOT, load_episodes  # noqa: E402
from wipe_act.env import EnvConfig, WipeEnv  # noqa: E402
from wipe_act.expert import build_expert, human_coverage  # noqa: E402
from wipe_act.runner import run_episode  # noqa: E402
from wipe_act.segment import find_wipe_segment  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--episode", type=int, default=9, help="source UMI episode index")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "replay")
    p.add_argument("--retime", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    cfg = RetargetConfig.load()
    board = load_board_pose()
    ep = load_episodes(args.root, [args.episode])[0]
    seg = find_wipe_segment(ep.index, ep.state)
    expert = build_expert(ep.index, ep.state, seg, cfg)
    if args.retime:
        from kinova_umi.kinematics import ArmKinematics
        from wipe_act.env import TCP_OFFSET
        expert = expert.retimed(board, ArmKinematics(tcp_offset=TCP_OFFSET))
    tag = "" if args.retime else "_human_speed"
    actions = expert.actions(board)
    targets = expert.targets(board)
    env = WipeEnv(EnvConfig(board))
    video = args.out / f"umi_ep{args.episode:02d}_expert_replay{tag}.mp4"
    stats = run_episode(env, targets[0], expert.ink, lambda obs, t: actions[t], len(actions),
                        name=f"umi_ep{args.episode:02d}", coverage_human=human_coverage(expert), targets=targets,
                        video=video, label=f"UMI ep{args.episode} expert replay" + ("" if args.retime else " (human speed)"), width0=float(expert.width[0]))
    print(f"segment: frames {seg.start}-{seg.stop} of {seg.episode_length} ({seg.length} kept), "
          f"retimed x{expert.time_scale:.2f} -> {len(actions)} steps")
    print(json.dumps(stats.as_dict(), indent=2))
    (args.out / f"umi_ep{args.episode:02d}_expert_replay{tag}.json").write_text(json.dumps(
        {"segment": seg.__dict__, "time_scale": expert.time_scale, "stats": stats.as_dict()}, indent=2, default=list))
    print(f"video: {video}")


if __name__ == "__main__":
    main()
