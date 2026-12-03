"""Write a synthetic room in the exact S3DIS Aligned-Version layout, for testing.

<root>/Area_T/testRoom_1/Annotations/<class>_<n>.txt   lines: "x y z r g b"

The room has: one open doorway (with points seen through it), one closed door
(door leaf ~2 cm in front of the wall), a window (sparse glass points), a board
and a bookcase against a wall (which hide the wall behind them), a table and
chairs, plus scanner noise. It is placed away from the origin, like S3DIS.
"""
import sys, os
import numpy as np

rng = np.random.default_rng(7)
DENS = 2500          # points per m^2  (~2 cm spacing)
NOISE = 0.004        # 4 mm
X0, Y0 = -15.6, 3.2  # room corner, like S3DIS coordinates
LX, LY, H = 6.2, 4.8, 3.1


def rect(origin, e1, e2, holes=()):
    """Sample a planar rectangle origin + s*e1 + t*e2, s,t in [0,1], minus holes given in (s0,s1,t0,t1) metres."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    L1, L2 = np.linalg.norm(e1), np.linalg.norm(e2)
    n = int(DENS * L1 * L2)
    s = rng.random(n) * L1
    t = rng.random(n) * L2
    keep = np.ones(n, bool)
    for s0, s1, t0, t1 in holes:
        keep &= ~((s >= s0) & (s <= s1) & (t >= t0) & (t <= t1))
    s, t = s[keep], t[keep]
    p = np.asarray(origin, float) + np.outer(s / L1, e1) + np.outer(t / L2, e2)
    return p


def box(xmin, ymin, zmin, xmax, ymax, zmax, faces=("top", "x0", "x1", "y0", "y1")):
    pts = []
    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
    if "top" in faces: pts.append(rect([xmin, ymin, zmax], [dx, 0, 0], [0, dy, 0]))
    if "x0" in faces: pts.append(rect([xmin, ymin, zmin], [0, dy, 0], [0, 0, dz]))
    if "x1" in faces: pts.append(rect([xmax, ymin, zmin], [0, dy, 0], [0, 0, dz]))
    if "y0" in faces: pts.append(rect([xmin, ymin, zmin], [dx, 0, 0], [0, 0, dz]))
    if "y1" in faces: pts.append(rect([xmin, ymax, zmin], [dx, 0, 0], [0, 0, dz]))
    return np.vstack(pts)


def main(root, area="Area_T", room="testRoom_1", seed=7, lx=None, ly=None, h=None, rot_deg=0.0):
    global rng, LX, LY, H
    rng = np.random.default_rng(seed)
    LX, LY, H = lx or LX, ly or LY, h or H
    x0, y0, x1, y1 = X0, Y0, X0 + LX, Y0 + LY
    objs = {}
    # floor: hidden under the bookcase footprint
    objs["floor_1"] = rect([x0, y0, 0], [LX, 0, 0], [0, LY, 0], holes=[(0, 0.4, 1.5, 2.7)])
    objs["ceiling_1"] = rect([x0, y0, H], [LX, 0, 0], [0, LY, 0])
    # wall_1 at y=y0 (s along +x): open doorway 0.95 x 2.1 at s=1.0
    objs["wall_1"] = rect([x0, y0, 0], [LX, 0, 0], [0, 0, H], holes=[(1.0, 1.95, 0, 2.1)])
    # wall_2 at x=x1 (s along +y): window 1.4 x 1.2, sill 0.9, at s=1.6
    objs["wall_2"] = rect([x1, y0, 0], [0, LY, 0], [0, 0, H], holes=[(1.6, 3.0, 0.9, 2.1)])
    # wall_3 at y=y1: closed door 0.9 x 2.1 at s=4.2 (wall hidden behind the leaf)
    objs["wall_3"] = rect([x0, y1, 0], [LX, 0, 0], [0, 0, H], holes=[(4.2, 5.1, 0, 2.1)])
    # wall_4 at x=x0 (s along +y): board 2.4x1.2 at s=0.3 (z 0.9-2.1), bookcase 1.2 wide at s=1.5 (z 0-2.0)
    objs["wall_4"] = rect([x0, y0, 0], [0, LY, 0], [0, 0, H], holes=[(0.3, 2.7, 0.9, 2.1), (1.5, 2.7, 0, 2.0)])
    # objects
    objs["door_1"] = rect([x0 + 4.2, y1 - 0.02, 0], [0.9, 0, 0], [0, 0, 2.1])               # closed leaf
    g = rect([x1, y0 + 1.6, 0.9], [0, 1.4, 0], [0, 0, 1.2]); objs["window_1"] = g[rng.random(len(g)) < 0.04]  # sparse glass
    objs["board_1"] = rect([x0 + 0.01, y0 + 0.3, 0.9], [0, 2.4, 0], [0, 0, 1.2])
    objs["bookcase_1"] = box(x0, y0 + 1.5, 0, x0 + 0.4, y0 + 2.7, 2.0, faces=("top", "x1", "y0", "y1"))
    objs["table_1"] = box(x0 + 2.0, y0 + 1.6, 0.72, x0 + 4.4, y0 + 3.2, 0.75)
    for i, (cx, cy) in enumerate([(2.3, 1.2), (3.3, 1.2), (2.3, 3.6), (3.3, 3.6)]):
        objs[f"chair_{i+1}"] = box(x0 + cx, y0 + cy, 0.0, x0 + cx + 0.45, y0 + cy + 0.45, 0.85)
    # points seen through the open doorway (corridor floor + far wall) -> labelled clutter, outside the room
    objs["clutter_1"] = np.vstack([rect([x0 + 0.8, y0 - 1.5, 0], [1.4, 0, 0], [0, 1.4, 0]),
                                   rect([x0 + 0.8, y0 - 1.6, 0], [1.4, 0, 0], [0, 0, 2.4])[::3]])

    if rot_deg:
        th = np.radians(rot_deg); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        objs = {k: np.c_[v[:, :2] @ R.T, v[:, 2]] for k, v in objs.items()}
    d = os.path.join(root, area, room, "Annotations")
    os.makedirs(d, exist_ok=True)
    cols = {"floor": (90, 90, 90), "ceiling": (200, 200, 200), "wall": (180, 170, 150), "door": (120, 70, 40),
            "window": (150, 200, 230), "board": (240, 240, 240), "bookcase": (110, 80, 50), "table": (140, 100, 60),
            "chair": (40, 40, 40), "clutter": (100, 120, 100)}
    total = 0
    for name, p in objs.items():
        p = p + rng.normal(0, NOISE, p.shape)
        c = np.tile(cols[name.split("_")[0]], (len(p), 1))
        with open(os.path.join(d, f"{name}.txt"), "w") as fh:
            for (x, y, z), (r, g_, b) in zip(p, c):
                fh.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g_} {b}\n")
        total += len(p)
    # one corrupt line, like Area_5/hallway_6 in the real S3DIS
    with open(os.path.join(d, "ceiling_1.txt"), "a") as fh:
        fh.write("-12.3\x10 4.5 3.1 200 200 200\n")
    print("wrote", total, "points to", d)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/scan2bim/tests/data")
