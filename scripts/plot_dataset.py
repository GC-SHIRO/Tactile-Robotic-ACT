#!/usr/bin/env python3
"""Figures for the README: how much of each UMI episode the crop keeps, and the sim dataset.

    python scripts/plot_dataset.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "data" / "kinova_umi" / "lerobot"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser()
    p.add_argument("--crop", type=Path, default=DATA / "umi_wipe_only")
    p.add_argument("--sim", type=Path, default=DATA / "sim_wipe_kinova")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    segs = json.loads((args.crop / "meta" / "wipe_segments.json").read_text())
    sim = json.loads((args.sim / "meta" / "sim_episodes.json").read_text())
    base = {r["source"]: r for r in sim if r["dy"] == 0 and r["dz"] == 0}

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True)
    x = np.arange(len(segs))
    src = [s["source_episode"] for s in segs]
    total = np.array([s["source_length"] for s in segs]) / 30
    start = np.array([s["source_frames"][0] for s in segs]) / 30
    kept = np.array([s["length"] for s in segs]) / 30
    ax.bar(x, total, color="#e5e7eb", label="full UMI episode: reach, grasp, wipe, put back")
    ax.bar(x, kept, bottom=start, color="#2563eb", label="kept: wiping segment")
    ax.set_ylabel("time in episode (s)")
    ax.set_title(f"Crop: {kept.sum():.0f} s of {total.sum():.0f} s kept ({len(segs)} episodes)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    sim_len = np.array([base[e]["stats"]["steps"] / 30 if e in base else np.nan for e in src])
    w = 0.4
    ax2.bar(x - w / 2, kept, w, color="#2563eb", label="human (UMI) duration")
    ax2.bar(x + w / 2, sim_len, w, color="#ea580c", label="robot duration after retiming to Gen3 speed limits")
    for i, e in enumerate(src):
        if e in base and not base[e]["ok"]:
            ax2.annotate("dropped", (i + w / 2, sim_len[i]), textcoords="offset points", xytext=(0, 3),
                         ha="center", fontsize=7, color="#b91c1c")
    ax2.set_ylabel("seconds")
    ax2.set_xticks(x, [str(e) for e in src], fontsize=7)
    ax2.set_xlabel("UMI episode (30 excluded: board estimate fails; right of the dashed line = held out)")
    ax2.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    for a in (ax, ax2):
        a.axvline(sum(s["split"] == "train" for s in segs) - 0.5, color="#6b7280", lw=1, ls="--")
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / "dataset_crop.png", dpi=150)
    print(args.out / "dataset_crop.png")

    # sample observations of the sim dataset (policy inputs)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/sim_wipe_kinova", root=args.sim, episodes=[0])
    idx = np.linspace(0, len(ds) - 1, 4).astype(int)
    rows = []
    for k in ("observation.images.front", "observation.images.wrist"):
        rows.append(np.hstack([(ds[int(i)][k].numpy().transpose(1, 2, 0) * 255).astype(np.uint8) for i in idx]))
    imageio.imwrite(args.out / "sim_observations.png", np.vstack(rows))
    print(args.out / "sim_observations.png")


if __name__ == "__main__":
    main()
