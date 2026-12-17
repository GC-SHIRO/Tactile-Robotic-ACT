"""Wiping-only ACT on the simulated Mobman Kinova Gen3 + Robotiq 2F-85."""

import os

# Headless Linux: MuJoCo offscreen rendering needs EGL. Must be set before mujoco is imported.
if os.uname().sysname == "Linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
