#!/usr/bin/env python3
"""Plot the lerobot-train log: train loss, held-out eval loss, learning rate, grad norm.

    python scripts/plot_training.py outputs/train/act_wipe_sim/train.log --out docs/figures
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

TRAIN = re.compile(r"step:(\S+) .*?loss:([\d.]+) grdn:([\d.]+) lr:([\d.e+-]+).*?l1_loss:([\d.]+) kld_loss:([\d.]+)")
EVAL = re.compile(r"step (\d+): eval_loss=([\d.]+)")
LOG_FREQ = re.compile(r"'log_freq': (\d+)")


def parse(path: Path) -> dict:
    text = path.read_text(errors="ignore")
    m = LOG_FREQ.search(text)
    log_freq = int(m.group(1)) if m else 200
    rows = TRAIN.findall(text)
    # the printed step is rounded ("12K"); lines come every log_freq steps
    steps = np.arange(1, len(rows) + 1) * log_freq
    loss = np.array([float(r[1]) for r in rows])
    grad = np.array([float(r[2]) for r in rows])
    lr = np.array([float(r[3]) for r in rows])
    l1 = np.array([float(r[4]) for r in rows])
    kld = np.array([float(r[5]) for r in rows])
    ev = np.array([(int(s), float(v)) for s, v in EVAL.findall(text)]).reshape(-1, 2)
    return {"step": steps, "loss": loss, "grad_norm": grad, "lr": lr, "l1": l1, "kld": kld,
            "eval_step": ev[:, 0], "eval_loss": ev[:, 1]}


def smooth(x: np.ndarray, k: int = 20) -> np.ndarray:
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="valid")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = parse(args.log)
    args.out.mkdir(parents=True, exist_ok=True)
    blue, orange, grey = "#2563eb", "#ea580c", "#9ca3af"

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    k = 20
    a = ax[0]
    a.plot(d["step"], d["loss"], color=grey, lw=0.8, alpha=0.6, label="train total (per log)")
    a.plot(d["step"][k - 1:], smooth(d["loss"], k), color=blue, lw=2, label=f"train total ({k}-pt mean)")
    a.set_yscale("log")
    a.set_xlabel("step")
    a.set_title("train loss = L1 + 10 x KLD")
    a.legend(frameon=False)
    a.grid(alpha=0.25)

    a = ax[1]
    a.plot(d["step"][k - 1:], smooth(d["l1"], k), color=blue, lw=2, label="train L1 (z from CVAE encoder)")
    a.plot(d["step"][k - 1:], smooth(d["kld"], k), color="#16a34a", lw=1.5, label="train KLD")
    if len(d["eval_step"]):
        a.plot(d["eval_step"], d["eval_loss"], "o-", color=orange, lw=2, ms=3,
               label="held-out L1 (UMI 34-43, z = 0)")
    a.set_yscale("log")
    a.set_xlabel("step")
    a.set_title("L1 on normalised action chunks")
    a.legend(frameon=False, fontsize=8)
    a.grid(alpha=0.25)
    ax = [ax[0], ax[2], ax[3], ax[1]]

    ax[1].plot(d["step"], d["lr"], color=blue, lw=2)
    ax[1].set_xlabel("step")
    ax[1].set_title("learning rate")
    ax[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax[1].grid(alpha=0.25)

    ax[2].plot(d["step"], d["grad_norm"], color=grey, lw=0.8, alpha=0.6)
    ax[2].plot(d["step"][k - 1:], smooth(d["grad_norm"], k), color=blue, lw=2)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("step")
    ax[2].set_title("gradient norm (before clipping)")
    ax[2].grid(alpha=0.25)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / "training_curves.png", dpi=150)

    summary = {
        "steps": int(d["step"][-1]) if len(d["step"]) else 0,
        "final_train_loss_mean_last_20": float(d["loss"][-20:].mean()) if len(d["loss"]) else None,
        "final_train_l1_mean_last_20": float(d["l1"][-20:].mean()) if len(d["l1"]) else None,
        "eval_loss": dict(zip(map(int, d["eval_step"]), map(float, d["eval_loss"]))),
        "best_eval": (int(d["eval_step"][d["eval_loss"].argmin()]), float(d["eval_loss"].min()))
        if len(d["eval_loss"]) else None,
        "lr": float(d["lr"][-1]) if len(d["lr"]) else None,
    }
    (args.out / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"figure: {args.out / 'training_curves.png'}")


if __name__ == "__main__":
    main()
