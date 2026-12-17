#!/usr/bin/env python3
"""Offline L1 of every saved checkpoint on train vs held-out episodes, both with the CVAE latent z = 0.

The training loss uses z from the CVAE encoder, which sees the ground-truth
action chunk, so it is not comparable to the held-out loss lerobot-train
reports (z = 0, as at inference). This script evaluates both splits the same
way (inference mode) so the generalisation gap is measured fairly.

    python scripts/eval_checkpoints.py outputs/train/act_wipe_sim --out docs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

DATA = Path.home() / "data" / "kinova_umi" / "lerobot" / "sim_wipe_kinova"


@torch.no_grad()
def l1(policy, pre, ds, batch_size=64) -> float:
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    total, n = 0.0, 0
    for batch in loader:
        batch = pre(batch)
        loss, _ = policy.forward(batch)
        total += loss.item() * len(batch["action"])
        n += len(batch["action"])
    return total / n


def main() -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    info = json.loads((args.data / "meta" / "info.json").read_text())
    records = json.loads((args.data / "meta" / "sim_episodes.json").read_text())
    lo, hi = map(int, info["splits"]["validation"].split(":"))
    train_eps = [r["episode_index"] for r in records
                 if r.get("episode_index") is not None and r["split"] == "train" and r["dy"] == 0 and r["dz"] == 0]
    val_eps = list(range(lo, hi))

    ckpts = sorted(d for d in (args.run / "checkpoints").iterdir() if d.name.isdigit())
    chunk = ACTPolicy.from_pretrained(str(ckpts[0] / "pretrained_model")).config.chunk_size
    delta = {"action": [i / info["fps"] for i in range(chunk)]}
    sets = {name: LeRobotDataset("local/sim_wipe_kinova", root=args.data, episodes=eps, delta_timestamps=delta)
            for name, eps in (("train", train_eps), ("held_out", val_eps))}

    rows = []
    for c in ckpts:
        path = c / "pretrained_model"
        policy = ACTPolicy.from_pretrained(str(path)).to(args.device).eval()
        pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(path),
                                          preprocessor_overrides={"device_processor": {"device": args.device}})
        row = {"step": int(c.name), **{k: l1(policy, pre, ds) for k, ds in sets.items()}}
        rows.append(row)
        print(row, flush=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    s = [r["step"] for r in rows]
    ax.plot(s, [r["train"] for r in rows], "o-", color="#2563eb", lw=2,
            label=f"train episodes ({len(train_eps)}, un-shifted)")
    ax.plot(s, [r["held_out"] for r in rows], "o-", color="#ea580c", lw=2,
            label=f"held-out UMI 34-43 ({len(val_eps)})")
    ax.set_xlabel("checkpoint step")
    ax.set_ylabel("L1, normalised action chunk (z = 0)")
    ax.set_title("Offline L1 per checkpoint, inference mode")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "checkpoint_l1.png", dpi=150)
    (args.out / "checkpoint_l1.json").write_text(json.dumps(rows, indent=2))
    print(f"figure: {args.out / 'checkpoint_l1.png'}")


if __name__ == "__main__":
    main()
