"""Turn the SDK's own URDFs into MuJoCo models for the standalone experiment.

Sources (all from the Mobman SDK fork and its submodules):
  * arm + gripper: mobman_init/urdf/robot.urdf.xacro, expanded with the same
    arguments the real launch uses (name:=mobman arm:=gen3 dof:=7). It pulls
    kortex_description (kiramint/kortex_ros2) and robotiq_description
    (xwh1103/ros2_robotiq_gripper).
  * chassis: wheeltec_robot_urdf/urdf/flagship_mec_dl_robot.urdf (visual only).

MuJoCo cannot read .dae, so every Kinova .dae is swapped for the .STL that sits
next to it and every Robotiq visual .dae for its collision .stl. Meshes are
copied into sim_experiment/assets/meshes so the result runs without the SDK.

  python scripts/build_model.py \
      --sdk /path/Mobman_ROS2_SDK --kortex /path/kortex_ros2 --robotiq /path/ros2_robotiq_gripper
"""
from __future__ import annotations

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

HERE = Path(__file__).resolve().parents[1] / "wipe_act" / "sim"
ASSETS = HERE / "assets"
WHEELTEC = "wheeltec_ros2/src/wheeltec_robot_urdf/wheeltec_robot_urdf"


def expand_xacro(sdk: Path, packages: dict[str, Path]) -> str:
    import xacro
    from xacro import substitution_args

    substitution_args._eval_find = lambda name: str(packages[name])
    doc = xacro.process_file(str(sdk / "mobman_init/urdf/robot.urdf.xacro"),
                             mappings={"name": "mobman", "arm": "gen3", "dof": "7"})
    return doc.toxml()


def localize_meshes(urdf: str, packages: dict[str, Path], subdir: str) -> str:
    """Point every mesh at a local STL copy under assets/meshes/<subdir>."""
    out = ASSETS / "meshes" / subdir
    out.mkdir(parents=True, exist_ok=True)

    def swap(match: re.Match) -> str:
        package, rel = match.group(1), match.group(2)
        src = packages[package] / rel
        if src.suffix.lower() == ".dae":
            candidates = [src.with_suffix(".STL"), src.with_suffix(".stl"),
                          Path(str(src).replace("/visual/", "/collision/")).with_suffix(".stl")]
            src = next((c for c in candidates if c.exists()), None)
            if src is None:
                raise FileNotFoundError(f"no STL for {package}/{rel}")
        shutil.copy2(src, out / src.name)
        return f'filename="{subdir}/{src.name}"'

    return re.sub(r'filename="package://([^/]+)/([^"]+)"', swap, urdf)


def strip_ros(urdf: str) -> ET.Element:
    root = ET.fromstring(urdf)
    for tag in ("ros2_control", "gazebo", "transmission"):
        for el in root.findall(tag):
            root.remove(el)
    return root


def compile_urdf(root: ET.Element, name: str) -> Path:
    """Compile URDF with MuJoCo and save the MJCF next to the meshes."""
    hint = ET.SubElement(root, "mujoco")
    ET.SubElement(hint, "compiler", meshdir="meshes", balanceinertia="true",
                  discardvisual="false", fusestatic="false", strippath="false")
    urdf_path = ASSETS / f"{name}.urdf"
    ET.ElementTree(root).write(urdf_path, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(urdf_path))
    xml_path = ASSETS / f"{name}.xml"
    mujoco.mj_saveLastXML(str(xml_path), model)
    print(f"{name}: {model.nbody} bodies, {model.njnt} joints, {model.ngeom} geoms -> {xml_path}")
    return xml_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sdk", type=Path, required=True)
    p.add_argument("--kortex", type=Path, required=True, help="kortex_ros2 checkout (submodule)")
    p.add_argument("--robotiq", type=Path, required=True, help="ros2_robotiq_gripper checkout (submodule)")
    a = p.parse_args()

    packages = {
        "kortex_description": a.kortex.resolve() / "kortex_description",
        "robotiq_description": a.robotiq.resolve() / "robotiq_description",
        "mobman_init": a.sdk.resolve() / "mobman_init",
        "wheeltec_robot_urdf": a.sdk.resolve() / WHEELTEC,
    }
    ASSETS.mkdir(parents=True, exist_ok=True)

    arm = localize_meshes(expand_xacro(a.sdk, packages), packages, "arm")
    compile_urdf(strip_ros(arm), "mobman_arm")

    chassis = (packages["wheeltec_robot_urdf"] / "urdf/flagship_mec_dl_robot.urdf").read_text()
    chassis = localize_meshes(chassis, packages, "chassis")
    compile_urdf(strip_ros(chassis), "wheeltec_chassis")


if __name__ == "__main__":
    main()
