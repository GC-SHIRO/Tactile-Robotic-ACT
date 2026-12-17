#!/usr/bin/env python3
"""Play back one episode of the cropped UMI dataset (wrist fisheye + both tactile pads) as a video.

    python scripts/view_cropped.py --source-episode 9
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path.home() / "data" / "kinova_umi" / "lerobot" / "umi_wipe_only"


def main() -> None:
    import cv2
    import imageio.v2 as imageio
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--source-episode", type=int, default=9)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "replay")
    args = p.parse_args()

    segs = json.loads((args.root / "meta" / "wipe_segments.json").read_text())
    seg = next(s for s in segs if s["source_episode"] == args.source_episode)
    ds = LeRobotDataset("local/umi_wipe_only", root=args.root, episodes=[seg["episode_index"]])
    path = args.out / f"umi_ep{args.source_episode:02d}_cropped_umi_view.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)

    def img(x, key, size):
        return cv2.resize((x[key].numpy().transpose(1, 2, 0) * 255).astype(np.uint8), size)

    with imageio.get_writer(path, fps=30, macro_block_size=1) as w:
        for i in range(len(ds)):
            x = ds[i]
            wrist = img(x, "observation.images.right_wrist", (640, 360))
            tl = img(x, "observation.images.right_tactile_left", (320, 180))
            tr = img(x, "observation.images.right_tactile_right", (320, 180))
            frame = np.vstack([wrist, np.hstack([tl, tr])[:180]])
            src = seg["source_frames"][0] + i
            cv2.putText(frame, f"UMI ep{args.source_episode} frame {src} (crop {i}/{len(ds)})", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            w.append_data(frame)
    print(f"{len(ds)} frames (source frames {seg['source_frames']}) -> {path}")


if __name__ == "__main__":
    main()
