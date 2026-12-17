#!/usr/bin/env python3
"""Download only what the Kinova retargeting needs from ma2435/xtac-umi-whiteboard.

meta/, data/ and the right wrist camera (~0.6 GB instead of 2.4 GB). Keep it outside the
Google-Drive project folder (default ~/data/kinova_umi). The
dataset grants no redistribution licence: keep it local, never push it.

    python scripts/download_umi.py --out ~/data/kinova_umi/xtac-umi-whiteboard
    python scripts/download_umi.py --out ~/data/kinova_umi/xtac-umi-whiteboard --no-video   # poses only
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "ma2435/xtac-umi-whiteboard"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("~/data/kinova_umi/xtac-umi-whiteboard").expanduser())
    parser.add_argument("--no-video", action="store_true", help="skip the wrist video")
    parser.add_argument("--tactile", action="store_true", help="also fetch the right-hand tactile videos")
    args = parser.parse_args()
    patterns = ["README.md", "meta/**", "data/**"]
    if not args.no_video:
        patterns.append("videos/observation.images.right_wrist/**")
    if args.tactile:
        patterns += ["videos/observation.images.right_tactile_left/**",
                     "videos/observation.images.right_tactile_right/**"]
    path = snapshot_download(REPO, repo_type="dataset", local_dir=args.out, allow_patterns=patterns)
    print(path)


if __name__ == "__main__":
    main()
