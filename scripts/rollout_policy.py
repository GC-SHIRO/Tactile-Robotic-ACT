#!/usr/bin/env python3
"""Closed-loop rollout of the trained ACT policy in the wiping simulator.

Each rollout starts like a dataset episode (eraser in hand, arm at the first
pose of that UMI wiping segment, the same ink pattern), then only the policy
acts: observation -> preprocessor -> ACT -> postprocessor -> 10-D TCP target
-> WipeEnv (IK + joint servo). The expert execution of the same episode is the
reference.

    python scripts/rollout_policy.py --policy outputs/train/act_wipe_sim/checkpoints/last/pretrained_model
    python scripts/rollout_policy.py --policy ... --episodes 34-43 --video-episodes 34,38
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wipe_act.env import default_gl  # noqa: E402

default_gl()

import torch  # noqa: E402

from kinova_umi.config import RetargetConfig, load_board_pose  # noqa: E402
from kinova_umi.kinematics import ArmKinematics  # noqa: E402
from kinova_umi.umi_source import DEFAULT_ROOT, load_episodes, parse_episode_range  # noqa: E402
from wipe_act.env import TCP_OFFSET, EnvConfig, WipeEnv  # noqa: E402
from wipe_act.expert import build_expert, human_coverage  # noqa: E402
from wipe_act.runner import run_episode  # noqa: E402
from wipe_act.segment import find_wipe_segment  # noqa: E402

TASK = "Wipe the ink off the whiteboard with the eraser held in the gripper."


class ActAgent:
    def __init__(self, path: Path, device: str):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.device = torch.device(device)
        self.policy = ACTPolicy.from_pretrained(str(path)).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=str(path),
                                                       preprocessor_overrides={"device_processor": {"device": device}})

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    @torch.no_grad()
    def __call__(self, obs: dict, t: int) -> np.ndarray:
        from lerobot.policies.utils import prepare_observation_for_inference

        frame = {"observation.state": obs["state"].copy(), "observation.images.wrist": obs["wrist"],
                 "observation.images.front": obs["front"]}
        batch = prepare_observation_for_inference(frame, self.device, TASK, "mobman_umi")
        action = self.post(self.policy.select_action(self.pre(batch)))
        return action.squeeze(0).float().cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", type=Path, required=True, help="…/checkpoints/<step>/pretrained_model")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--episodes", default="34-43", help="source UMI episodes (34-43 = held out)")
    p.add_argument("--video-episodes", default="34,38,41")
    p.add_argument("--extra-steps", type=int, default=60, help="steps beyond the expert length")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "rollout")
    p.add_argument("--ink-shifts", default="",
                   help="e.g. '0.1,-0.1': extra rollouts with only the ink moved along the board (m), "
                        "start pose unchanged -> tests whether the policy follows what it sees")
    p.add_argument("--expert", action=argparse.BooleanOptionalAction, default=True,
                   help="also execute the expert of each episode as reference")
    args = p.parse_args()

    cfg = RetargetConfig.load()
    board = load_board_pose()
    kin = ArmKinematics(tcp_offset=TCP_OFFSET)
    agent = ActAgent(args.policy, args.device)
    videos = set(parse_episode_range(args.video_episodes)) if args.video_episodes else set()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for ep in load_episodes(args.root, parse_episode_range(args.episodes)):
        seg = find_wipe_segment(ep.index, ep.state)
        expert = build_expert(ep.index, ep.state, seg, cfg).retimed(board, kin)
        targets, actions = expert.targets(board), expert.actions(board)
        env = WipeEnv(EnvConfig(board))
        row = {"episode": ep.index, "coverage_human": human_coverage(expert), "expert_steps": len(actions)}
        if args.expert:
            ref = run_episode(env, targets[0], expert.ink, lambda obs, t: actions[t], len(actions),
                              name=f"umi{ep.index:02d}_expert", targets=targets, width0=float(expert.width[0]))
            row["expert"] = ref.as_dict()
        agent.reset()
        video = args.out / f"umi{ep.index:02d}_act.mp4" if ep.index in videos else None
        stats = run_episode(env, targets[0], expert.ink, agent, len(actions) + args.extra_steps,
                            name=f"umi{ep.index:02d}_act", video=video, label=f"ACT policy, held-out UMI ep{ep.index}",
                            width0=float(expert.width[0]))
        row["act"] = stats.as_dict()
        for dy in [float(v) for v in args.ink_shifts.split(",") if v.strip()]:
            agent.reset()
            moved = expert.ink + [dy, 0.0]
            vid = args.out / f"umi{ep.index:02d}_act_ink{dy:+.2f}.mp4" if ep.index in videos else None
            st = run_episode(env, targets[0], moved, agent, len(actions) + args.extra_steps,
                             name=f"umi{ep.index:02d}_act_ink{dy:+.2f}", video=vid,
                             label=f"ACT, held-out ep{ep.index}, ink moved {dy * 100:+.0f} cm", width0=float(expert.width[0]))
            row.setdefault("ink_shift", {})[f"{dy:+.2f}"] = st.as_dict()
            print(f"        ink moved {dy * 100:+.0f} cm: ACT wiped {st.coverage:.2f}", flush=True)
        env.close()
        rows.append(row)
        e = row.get("expert", {})
        print(f"ep {ep.index:2d}: ACT wiped {stats.coverage:.2f} (expert {e.get('coverage', float('nan')):.2f}, "
              f"human {row['coverage_human']:.2f})  eraser kept {stats.eraser_kept}  "
              f"robot-board contact steps {stats.robot_board_steps}" + (f"  video {video}" if video else ""),
              flush=True)

    act = np.array([r["act"]["coverage"] for r in rows])
    summary = {
        "policy": str(args.policy), "episodes": [r["episode"] for r in rows],
        "act_coverage_mean": float(act.mean()), "act_coverage_min": float(act.min()),
        "act_success_rate_80": float((act >= 0.8).mean()),
        "act_eraser_kept_rate": float(np.mean([r["act"]["eraser_kept"] for r in rows])),
        "expert_coverage_mean": float(np.mean([r["expert"]["coverage"] for r in rows])) if args.expert else None,
        "human_coverage_mean": float(np.mean([r["coverage_human"] for r in rows])),
    }
    if rows and "ink_shift" in rows[0]:
        summary["ink_shift_coverage_mean"] = {k: float(np.mean([r["ink_shift"][k]["coverage"] for r in rows]))
                                              for k in rows[0]["ink_shift"]}
    (args.out / "rollout_results.json").write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    plot(rows, args.out / "rollout_coverage.png")


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eps = [r["episode"] for r in rows]
    x = np.arange(len(eps))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.38
    if "expert" in rows[0]:
        ax.bar(x - w / 2, [r["expert"]["coverage"] * 100 for r in rows], w, color="#9ca3af", label="expert replay")
    ax.bar(x + w / 2, [r["act"]["coverage"] * 100 for r in rows], w, color="#2563eb", label="ACT (closed loop)")
    ax.set_xticks(x, [f"ep{e}" for e in eps])
    ax.set_ylabel("ink wiped (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Held-out UMI episodes in simulation")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"figure: {path}")


if __name__ == "__main__":
    main()
