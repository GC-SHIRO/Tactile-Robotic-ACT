"""Read the numeric part of a local copy of ma2435/xtac-umi-whiteboard (LeRobot v3.0)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DEFAULT_ROOT = Path("~/data/kinova_umi/xtac-umi-whiteboard").expanduser()


@dataclass
class UmiEpisode:
    index: int
    state: np.ndarray       # (T, 29)
    action: np.ndarray      # (T, 29)
    timestamp: np.ndarray   # (T,)
    meta: dict              # row of meta/episodes (video file indices, timestamps ...)


def load_info(root: Path) -> dict:
    info = json.loads((Path(root) / "meta" / "info.json").read_text())
    if (info.get("robot_type"), info.get("tcp_frame_convention")) != ("xtac_umi_g1", "mirrored-v1"):
        raise ValueError("expected an XTac UMI G1 export with the mirrored-v1 TCP convention")
    return info


def load_episodes(root: Path = DEFAULT_ROOT, episodes: list[int] | None = None) -> list[UmiEpisode]:
    root = Path(root)
    load_info(root)
    meta_rows = []
    for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        meta_rows += pq.read_table(f).to_pylist()
    meta_rows.sort(key=lambda r: r["episode_index"])
    tables = [pq.read_table(f, columns=["episode_index", "frame_index", "timestamp", "observation.state", "action"])
              for f in sorted((root / "data").rglob("*.parquet"))]
    rows = {k: np.concatenate([np.asarray(t.column(k).to_pylist()) for t in tables])
            for k in ("episode_index", "frame_index", "timestamp", "observation.state", "action")}
    wanted = set(range(len(meta_rows))) if episodes is None else set(episodes)
    out = []
    for meta in meta_rows:
        n = meta["episode_index"]
        if n not in wanted:
            continue
        sel = rows["episode_index"] == n
        order = np.argsort(rows["frame_index"][sel])
        out.append(UmiEpisode(
            index=n,
            state=rows["observation.state"][sel][order].astype(float),
            action=rows["action"][sel][order].astype(float),
            timestamp=rows["timestamp"][sel][order].astype(float),
            meta=meta,
        ))
    return out


def parse_episode_range(spec: str) -> list[int]:
    """'0-33,40' -> [0..33, 40]"""
    result: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            result += list(range(int(a), int(b) + 1))
        else:
            result.append(int(part))
    return result
