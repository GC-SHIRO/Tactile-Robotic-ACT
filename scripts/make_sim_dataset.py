#!/usr/bin/env python3
"""Build the simulated LeRobot training set for the wiping-only ACT policy.

For every cropped UMI wiping segment (wipe_act/segment.py):
  retarget to the robot's board pose -> contact rules -> retime to the Gen3
  speed limits -> execute in WipeEnv -> record per 30 Hz step:
    observation.state         10-D measured TCP (base_link) + gripper width
    observation.images.wrist  240x320 wrist camera (D435i mount)
    observation.images.front  240x320 fixed camera on the board
    action                    10-D commanded TCP target + width (plugin format)
Train episodes (UMI 0-33, without 30) are also replayed shifted along the
board (``--aug`` random offsets per episode, ink moved with them).
Executions that drop the eraser or wipe < 80 % of what the human wiped are
not saved (listed in meta/sim_episodes.json).

    python scripts/make_sim_dataset.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wipe_act.env import default_gl  # noqa: E402

default_gl()

from kinova_umi.config import STATE_NAMES, RetargetConfig, load_board_pose  # noqa: E402
from kinova_umi.umi_source import DEFAULT_ROOT, load_episodes  # noqa: E402

FPS = 30
TASK = "Wipe the ink off the whiteboard with the eraser held in the gripper."
DEFAULT_OUT = Path.home() / "data" / "kinova_umi" / "lerobot" / "sim_wipe_kinova"
IMAGE_HW = (240, 320)
EXCLUDE = {30}


def features() -> dict:
    img = {"dtype": "video", "shape": (*IMAGE_HW, 3), "names": ["height", "width", "channels"]}
    return {"observation.state": {"dtype": "float32", "shape": (10,), "names": STATE_NAMES},
            "action": {"dtype": "float32", "shape": (10,), "names": STATE_NAMES},
            "observation.images.wrist": img, "observation.images.front": img}


def make_jobs(root: Path, aug: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    jobs = []
    for i in range(44):
        if i in EXCLUDE:
            continue
        split = "train" if i < 34 else "validation"
        jobs.append({"source": i, "split": split, "dy": 0.0, "dz": 0.0})
        if split == "train":
            for _ in range(aug):
                jobs.append({"source": i, "split": split, "dy": float(rng.uniform(-0.08, 0.08)),
                             "dz": float(rng.uniform(-0.05, 0.05))})
    return jobs


def simulate(job: dict) -> dict:
    """Run one expert execution; returns frames + stats (in a worker process)."""
    from kinova_umi.kinematics import ArmKinematics
    from wipe_act.env import TCP_OFFSET, EnvConfig, WipeEnv
    from wipe_act.expert import build_expert, human_coverage
    from wipe_act.runner import run_episode
    from wipe_act.segment import find_wipe_segment

    cfg = RetargetConfig.load()
    board = load_board_pose()
    ep = load_episodes(Path(job["root"]), [job["source"]])[0]
    seg = find_wipe_segment(ep.index, ep.state)
    expert = build_expert(ep.index, ep.state, seg, cfg).shifted(job["dy"], job["dz"])
    expert = expert.retimed(board, ArmKinematics(tcp_offset=TCP_OFFSET))
    actions, targets = expert.actions(board), expert.targets(board)
    env = WipeEnv(EnvConfig(board, image_hw=IMAGE_HW))
    frames = []

    def record(obs, action):
        frames.append((obs["state"], action, obs["wrist"], obs["front"]))

    name = f"umi{job['source']:02d}" + ("" if job["dy"] == job["dz"] == 0 else f"_dy{job['dy']:+.3f}_dz{job['dz']:+.3f}")
    stats = run_episode(env, targets[0], expert.ink, lambda obs, t: actions[t], len(actions), name=name,
                        coverage_human=human_coverage(expert), targets=targets, record=record,
                        width0=float(expert.width[0]))
    env.close()
    ok = stats.eraser_kept and stats.coverage >= 0.8 * stats.coverage_human
    return {**job, "name": name, "ok": bool(ok), "stats": stats.as_dict(), "time_scale": expert.time_scale,
            "segment": [seg.start, seg.stop], "ink": expert.ink.tolist(), "frames": frames if ok else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--aug", type=int, default=2, help="shifted replays per train episode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--limit", type=int, default=0, help="only the first n jobs (debug)")
    args = p.parse_args()

    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    jobs = make_jobs(args.root, args.aug, args.seed)
    # validation first in the job list would interleave splits; keep train then validation
    jobs.sort(key=lambda j: (j["split"] != "train", j["source"], j["dy"] != 0))
    if args.limit:
        jobs = jobs[: args.limit]
    for j in jobs:
        j["root"] = str(args.root)

    if args.out.exists():
        shutil.rmtree(args.out)
    ds = LeRobotDataset.create("local/sim_wipe_kinova", FPS, features(), root=args.out, robot_type="mobman_umi",
                               image_writer_threads=8, rgb_encoder=RGBEncoderConfig(vcodec="h264", g=2, crf=20))
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for res in pool.map(simulate, jobs):
            s = res["stats"]
            meta = {k: v for k, v in res.items() if k not in ("frames", "root")}
            if res["ok"]:
                for state, action, wrist, front in res["frames"]:
                    ds.add_frame({"observation.state": state, "action": action, "observation.images.wrist": wrist,
                                  "observation.images.front": front, "task": TASK})
                ds.save_episode()
                meta["episode_index"] = sum(r.get("episode_index") is not None for r in records)
            records.append(meta)
            print(f"{res['name']:28s} {res['split']:10s} steps {s['steps']:4d} x{res['time_scale']:.2f}  "
                  f"wiped {s['coverage']:.2f}/{s['coverage_human']:.2f}  kept {s['eraser_kept']}  "
                  f"{'saved' if res['ok'] else 'DROPPED'}", flush=True)
    ds.finalize()

    saved = [r for r in records if r.get("episode_index") is not None]
    n_train = sum(r["split"] == "train" for r in saved)
    info_path = args.out / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["splits"] = {"train": f"0:{n_train}", "validation": f"{n_train}:{len(saved)}"}
    info["source_dataset"] = "ma2435/xtac-umi-whiteboard, wiping phase, retargeted and executed in MuJoCo"
    info_path.write_text(json.dumps(info, indent=4))
    (args.out / "meta" / "sim_episodes.json").write_text(json.dumps(records, indent=2))
    print(f"saved {len(saved)}/{len(records)} episodes ({n_train} train), "
          f"{sum(r['stats']['steps'] for r in saved)} frames -> {args.out}")


if __name__ == "__main__":
    main()
