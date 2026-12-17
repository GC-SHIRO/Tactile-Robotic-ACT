#!/usr/bin/env python3
"""Cut every UMI whiteboard episode down to its wiping phase (LeRobot v3 dataset).

Keeps the original UMI features unchanged (29-D state/action in the UMI world
frame, tracker confidence, right wrist fisheye and the two right tactile
streams at full resolution); only the frames outside the wiping segment are
dropped (see wipe_act/segment.py). meta/wipe_segments.json records, per new
episode, the source episode and the kept frame range.

    python scripts/crop_umi.py                       # all episodes except 30
    python scripts/crop_umi.py --episodes 0-3 --out /tmp/x
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kinova_umi.umi_source import DEFAULT_ROOT, load_episodes, load_info, parse_episode_range  # noqa: E402
from kinova_umi.video import decode_range  # noqa: E402
from wipe_act.segment import find_wipe_segment  # noqa: E402

FPS = 30
VIDEO_KEYS = ["observation.images.right_wrist", "observation.images.right_tactile_left",
              "observation.images.right_tactile_right"]
TASK = "Wipe the whiteboard with the eraser held in the right gripper."
DEFAULT_OUT = Path.home() / "data" / "kinova_umi" / "lerobot" / "umi_wipe_only"
EXCLUDE = [30]  # board estimate fails (see sim_check)


def video_path(root: Path, info: dict, key: str, meta: dict) -> tuple[Path, float]:
    rel = info["video_path"].format(video_key=key, chunk_index=meta[f"videos/{key}/chunk_index"],
                                    file_index=meta[f"videos/{key}/file_index"])
    return root / rel, float(meta[f"videos/{key}/from_timestamp"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--episodes", default="0-43")
    p.add_argument("--exclude", default=",".join(map(str, EXCLUDE)))
    args = p.parse_args()

    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    info = load_info(args.root)
    src = info["features"]
    keys = [k for k in VIDEO_KEYS if (args.root / "videos" / k).exists()]
    features = {k: src[k] for k in ("observation.state", "action", "observation.tracker_confidence")}
    for k in keys:
        features[k] = {"dtype": "video", "shape": src[k]["shape"], "names": src[k]["names"]}
    confidence = {}
    for f in sorted((args.root / "data").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "observation.tracker_confidence"]).to_pydict()
        for e, c in zip(t["episode_index"], t["observation.tracker_confidence"]):
            confidence.setdefault(e, []).append(c)

    if args.out.exists():
        shutil.rmtree(args.out)
    ds = LeRobotDataset.create("local/umi_wipe_only", FPS, features, root=args.out, robot_type=info["robot_type"],
                               image_writer_threads=8,
                               rgb_encoder=RGBEncoderConfig(vcodec="h264", g=2, crf=23))
    ids = [i for i in parse_episode_range(args.episodes) if i not in parse_episode_range(args.exclude or "999")]
    segments = []
    for ep in load_episodes(args.root, ids):
        seg = find_wipe_segment(ep.index, ep.state)
        n = seg.length
        streams = {}
        for k in keys:
            path, t0 = video_path(args.root, info, k, ep.meta)
            start = t0 + seg.start / FPS
            streams[k] = decode_range(path, start, start + n / FPS, FPS, n)
        conf = np.asarray(confidence[ep.index], dtype=np.float32)
        for j in range(n):
            f = seg.start + j
            frame = {"observation.state": ep.state[f].astype(np.float32), "action": ep.action[f].astype(np.float32),
                     "observation.tracker_confidence": conf[f], "task": TASK}
            for k in keys:
                frame[k] = next(streams[k])
            ds.add_frame(frame)
        ds.save_episode()
        split = "train" if ep.index < 34 else "validation"
        segments.append({"episode_index": len(segments), "source_episode": ep.index, "split": split,
                         "source_frames": [seg.start, seg.stop], "length": n, "hold_span": list(seg.hold),
                         "contact_frames": seg.contact_frames, "source_length": seg.episode_length})
        print(f"ep {ep.index:2d} -> {len(segments) - 1:2d}: frames {seg.start}-{seg.stop} ({n} of "
              f"{seg.episode_length})", flush=True)
    ds.finalize()

    meta = args.out / "meta"
    (meta / "wipe_segments.json").write_text(json.dumps(segments, indent=2))
    info_out = json.loads((meta / "info.json").read_text())
    n_train = sum(s["split"] == "train" for s in segments)
    info_out["splits"] = {"train": f"0:{n_train}", "validation": f"{n_train}:{len(segments)}"}
    info_out["tcp_frame_convention"] = info["tcp_frame_convention"]
    info_out["source_dataset"] = "ma2435/xtac-umi-whiteboard (wiping phase only)"
    (meta / "info.json").write_text(json.dumps(info_out, indent=4))
    print(f"{len(segments)} episodes, {sum(s['length'] for s in segments)} frames -> {args.out}")


if __name__ == "__main__":
    main()
