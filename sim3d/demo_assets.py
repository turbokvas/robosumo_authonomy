"""Geometry of the demo robot, generated from robot_spec.yaml: a plain box on two wheels with a two-step wedge.

The policies in results/ were trained on the CAD of a real robot, which is not published. This script builds a
stand-in of the same class, so the 3D simulator works out of the box. For your own robot either change
robot_spec.yaml and rerun this, or feed a STEP file to sim3d.build_assets.

    uv run python -m sim3d.demo_assets
"""

from __future__ import annotations

import math

import numpy as np
import trimesh
import yaml

from sumo.config import ASSETS_DIR, get, load_spec

UNDERBODY = 0.003      # m, only the wheels and the blade touch the ring
FACE_X = 0.55          # vertical front face, as a share of the half length
KNOTS = ((0.75, 0.006), (FACE_X, 0.016))  # wedge profile behind the tip: (share of the half length, height in m)
PLATE = 0.0008         # m, thickness of the wedge plates; must stay below sim.sim3d.blade_edge_radius


def prism(profile: list[tuple[float, float]], y0: float, y1: float) -> trimesh.Trimesh:
    """Convex (x, z) profile extruded from y0 to y1."""
    return trimesh.convex.convex_hull(np.array([(x, y, z) for y in (y0, y1) for x, z in profile]))


def main() -> None:
    spec = load_spec()
    L, W = get(spec, "robot.footprint")
    H = get(spec, "robot.height")
    drive = get(spec, "robot.drive")
    r, w, track, axle_x = drive["wheel_diameter"] / 2, drive["wheel_width"], drive["track_width"], drive["axle_x"]
    edge_r = get(spec, "sim.sim3d.blade_edge_radius")
    tip, half_w, face = get(spec, "robot.front.contact_x"), W / 2, FACE_X * L / 2
    assert PLATE < edge_r and track / 2 + w / 2 <= half_w, "wheels stick out of the footprint or plates are too thick"

    # --- visual mesh: a deck over the wheels, a core between them, side skirts and the wedge in front of them
    deck_z, core_y, skirt_x = 2 * r + 0.005, track / 2 - w / 2 - 0.004, axle_x + r + 0.005
    wedge = [(tip, 0.0), *((k * L / 2, z) for k, z in KNOTS), (face, UNDERBODY)]
    parts = [
        prism([(-L / 2, deck_z), (face, deck_z), (face, H), (-L / 2, H)], -half_w, half_w),
        prism([(-L / 2, UNDERBODY), (skirt_x, UNDERBODY), (skirt_x, deck_z), (-L / 2, deck_z)], -core_y, core_y),
        prism([(skirt_x, UNDERBODY), (face, UNDERBODY), (face, deck_z), (skirt_x, deck_z)], -half_w, half_w),
        prism(wedge, -half_w, half_w),
    ]
    body = trimesh.util.concatenate(parts)
    wheel = trimesh.creation.cylinder(radius=r, height=w, sections=48)
    wheel.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))  # axle along y

    # --- contacts: boxes only (analytic in MuJoCo), see sim3d/model.py
    boxes = [{"name": "main", "pos": [(face - L / 2) / 2, 0.0, (UNDERBODY + H) / 2],
              "size": [(face + L / 2) / 2, half_w, (H - UNDERBODY) / 2], "pitch_deg": 0.0}]
    knots = [(tip - edge_r, edge_r), *((k * L / 2, z) for k, z in KNOTS)]
    for i, (a, b) in enumerate(zip(knots[:-1], knots[1:])):
        dx, dz = a[0] - b[0], b[1] - a[1]
        th = math.atan2(dz, dx)
        cx, cz = (a[0] + b[0]) / 2 - math.sin(th) * PLATE / 2, (a[1] + b[1]) / 2 - math.cos(th) * PLATE / 2
        boxes.append({"name": f"scoop{i}", "pos": [cx, 0.0, cz], "size": [math.hypot(dx, dz) / 2, half_w, PLATE / 2],
                      "pitch_deg": math.degrees(th)})

    axle_z = r - 0.0005  # soft contacts: the wheels sink a little
    geom = {
        "source": "sim3d/demo_assets.py (demo robot, not real hardware)",
        "body_length": L, "body_width": W, "body_height": H,
        "body_volume_m3": float(sum(abs(p.volume) for p in parts)),
        "wedge_tip_x": tip, "wheel_radius": r, "wheel_volume_m3": math.pi * r**2 * w, "wheel_width": w,
        "track_width": track, "axle_x": axle_x, "axle_z": axle_z, "wheel_bottom_z": axle_z - r,
        "collision_boxes": boxes,
        "blade_edge": {"x": tip - edge_r, "z": edge_r, "radius": edge_r},
    }
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for old in ASSETS_DIR.glob("body_col_*.stl"):  # left over from build_assets
        old.unlink()
    body.export(ASSETS_DIR / "body.stl")
    wheel.export(ASSETS_DIR / "wheel.stl")
    (ASSETS_DIR / "geometry.yaml").write_text(yaml.safe_dump(geom, sort_keys=False), encoding="utf-8")
    print(f"demo robot {L * 1000:.0f}x{W * 1000:.0f}x{H * 1000:.0f} mm → {ASSETS_DIR}")


if __name__ == "__main__":
    main()
