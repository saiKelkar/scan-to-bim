"""Stage-1 geometry, evaluation and IFC export, as an importable module.

GENERATED from scan_to_bim.py by tools/make_core.py. Do not edit by hand: edit scan_to_bim.py and regenerate.
"""
import os, json, time, glob, warnings
import numpy as np
import pandas as pd
import open3d as o3d
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import ndimage
from scipy.spatial import ConvexHull

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)


P = {
    # cleaning
    "voxel": 0.03,               # keep one point per 3 cm cube
    "outlier_nn": 20, "outlier_std": 2.5,
    "normal_radius": 0.10,
    # floor / ceiling
    "horiz_nz": 0.90,            # |normal_z| above this = horizontal surface
    "z_bin": 0.02,
    "surf_tol": 0.06,            # a point within 6 cm of the floor/ceiling height belongs to it
    "ml_below": 0.02,            # >2% of horizontal points below the floor = stairs down (normal rooms have ~0%)
    "ml_upper": 0.50,            # >50% of high horizontal points not at the ceiling = stepped ceiling (loose backstop)
    # walls
    "wall_nz": 0.30,             # |normal_z| below this = vertical surface (wall candidate)
    "plane_dist": 0.03,          # RANSAC inlier distance
    "ransac_iters": 2000,
    "max_planes": 40,
    "min_wall_pts": 300,
    "wall_plane_nz": 0.08,       # fitted plane must be this close to vertical
    "seg_eps": 0.20,             # split a plane into connected pieces (DBSCAN radius)
    "min_wall_len": 0.80,
    "min_wall_height_frac": 0.60,  # a wall must cover 60% of floor-to-ceiling height...
    "ceiling_touch": 0.30,       # ...OR reach within 30 cm of the ceiling (wall visible only above furniture)
    "min_strip_h": 0.25,         #    and be at least 25 cm tall
    "behind_min": 0.15, "behind_max": 1.00,  # vertical points this far *behind* a candidate = it is furniture
    "max_behind_ratio": 0.15,
    "merge_angle_deg": 5.0, "merge_offset": 0.08, "merge_gap": 0.50,
    "rescue_gap": 1.20,          # a piece rejected for size joins a confirmed wall in the same plane if within 1.2 m (a doorway)
    "snap_dist": 0.40,           # snap wall ends to corners closer than this
    "wall_thickness": 0.20,      # unknown from an interior scan; assumed
    # openings
    "grid": 0.05,                # wall elevation grid cell
    "band": 0.06,                # points within 6 cm of the wall plane are 'on the wall'
    "occ_frac": 0.15,            # a cell is occupied if it has >= 15% of the typical cell count
    "min_open_w": 0.50, "min_open_h": 0.50, "min_fill": 0.60,
    "occl_depth": 1.50,          # look this far in front of a gap for furniture that could hide the wall
    "occl_cov": 0.30,            # if furniture covers >30% of the gap, call it UNCERTAIN
    "door_h": (1.80, 2.60),
    "sill_min": 0.30,
    # evaluation
    "match_dist": 0.60,          # predicted opening matches a GT door/window if centres are within 60 cm
}


CLASSES = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
           "table", "chair", "sofa", "bookcase", "board", "clutter"]


CLS2ID = {c: i for i, c in enumerate(CLASSES)}


def read_s3dis_txt(path):
    try:
        arr = pd.read_csv(path, sep=r"\s+", header=None, usecols=range(6), dtype=np.float64).to_numpy()
    except (ValueError, pd.errors.ParserError):
        df = pd.read_csv(path, sep=r"\s+", header=None, usecols=range(6), dtype=str, on_bad_lines="skip")
        arr = df.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(np.float64)
    return arr


def load_room(room_dir):
    files = sorted(glob.glob(os.path.join(room_dir, "Annotations", "*.txt")))
    if not files:
        raise FileNotFoundError(f"No annotation files in {room_dir}/Annotations")
    pts, rgb, lab, inst, names = [], [], [], [], []
    for k, f in enumerate(files):
        name = os.path.splitext(os.path.basename(f))[0]
        cls = name.split("_")[0]
        a = read_s3dis_txt(f)
        if len(a) == 0:
            continue
        pts.append(a[:, :3]); rgb.append(a[:, 3:6] / 255.0)
        lab.append(np.full(len(a), CLS2ID.get(cls, CLS2ID["clutter"])))  # e.g. 'stairs' -> clutter
        inst.append(np.full(len(a), len(names))); names.append(name)
    return {"pts": np.vstack(pts), "rgb": np.vstack(rgb), "label": np.concatenate(lab),
            "inst": np.concatenate(inst), "inst_names": names}


def voxel_indices(pts, voxel):
    keys = np.floor((pts - pts.min(0)) / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return np.sort(idx)


def clean_room(room, P):
    idx = voxel_indices(room["pts"], P["voxel"])
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(room["pts"][idx]))
    _, keep = pcd.remove_statistical_outlier(P["outlier_nn"], P["outlier_std"])
    idx = idx[np.asarray(keep)]
    pts = room["pts"][idx]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=P["normal_radius"], max_nn=30))
    return {"pts": pts, "normals": np.asarray(pcd.normals), "rgb": room["rgb"][idx],
            "label": room["label"][idx], "inst": room["inst"][idx], "inst_names": room["inst_names"]}


def find_floor_ceiling(C, P):
    horiz = np.abs(C["normals"][:, 2]) > P["horiz_nz"]
    z = C["pts"][horiz, 2]
    bins = np.arange(z.min(), z.max() + P["z_bin"], P["z_bin"])
    hist, edges = np.histogram(z, bins)
    centers = (edges[:-1] + edges[1:]) / 2
    mid = (z.min() + z.max()) / 2
    lo = centers < mid
    zf = centers[lo][np.argmax(hist[lo])]
    zc = centers[~lo][np.argmax(hist[~lo])]
    zf = float(np.median(z[np.abs(z - zf) < P["surf_tol"]]))
    zc = float(np.median(z[np.abs(z - zc) < P["surf_tol"]]))
    return zf, zc, horiz


def multilevel_check(C, zf, zc, horiz, P):
    """Flag rooms that break the one-floor/one-ceiling assumption (stairwells, stepped ceilings)."""
    z = C["pts"][horiz, 2]
    below = float(np.mean(z < zf - 0.20))
    high = z > zf + 0.75 * (zc - zf)
    upper = float(np.mean(np.abs(z[high] - zc) > 0.15)) if high.any() else 0.0
    return (below > P["ml_below"] or upper > P["ml_upper"]), round(below, 3), round(upper, 3)


def make_wall(ids, C, n_xy, zf, zc):
    p = C["pts"][ids]
    n = np.array([n_xy[0], n_xy[1], 0.0]); n /= np.linalg.norm(n)
    d = -float(np.median(p[:, :2] @ n[:2]))
    u = np.array([-n[1], n[0], 0.0])
    s = p @ u
    return {"ids": ids, "n": n, "d": d, "u": u,
            "s0": float(np.percentile(s, 1)), "s1": float(np.percentile(s, 99)),
            "z0": float(np.percentile(p[:, 2], 2)), "z1": float(np.percentile(p[:, 2], 98))}


def signed_dist(w, pts):
    return pts[:, :2] @ w["n"][:2] + w["d"]


def orient_inward(w, C, sample):
    """Flip the wall normal so that it points into the room (the side with most points)."""
    q = C["pts"][sample]
    s = q @ w["u"]; dist = signed_dist(w, q)
    m = (s > w["s0"]) & (s < w["s1"]) & (np.abs(dist) > 0.2) & (np.abs(dist) < 4.0)
    if m.sum() and (dist[m] < 0).mean() > 0.5:
        w["n"] = -w["n"]; w["d"] = -w["d"]; w["u"] = -w["u"]
        w["s0"], w["s1"] = -w["s1"], -w["s0"]
    return w


def behind_ratio(w, C, P):
    """Vertical points just behind the candidate, within its extent, relative to its own size."""
    dist = signed_dist(w, C["pts"])
    s = C["pts"] @ w["u"]; z = C["pts"][:, 2]
    vert = np.abs(C["normals"][:, 2]) < P["wall_nz"]
    m = (dist < -P["behind_min"]) & (dist > -P["behind_max"]) & (s > w["s0"]) & (s < w["s1"]) \
        & (z > w["z0"]) & (z < w["z1"] + 1.5) & vert
    return m.sum() / max(len(w["ids"]), 1)


def merge_walls(walls, C, P, zf, zc):
    changed = True
    while changed:
        changed = False
        for i in range(len(walls)):
            for j in range(i + 1, len(walls)):
                a, b = walls[i], walls[j]
                cosang = abs(a["n"][:2] @ b["n"][:2])
                if cosang < np.cos(np.radians(P["merge_angle_deg"])):
                    continue
                if np.median(np.abs(signed_dist(a, C["pts"][b["ids"]]))) > P["merge_offset"]:
                    continue
                sb = C["pts"][b["ids"]] @ a["u"]
                gap = max(sb.min() - a["s1"], a["s0"] - sb.max(), 0)
                if gap > P["merge_gap"]:
                    continue
                ids = np.concatenate([a["ids"], b["ids"]])
                walls[i] = make_wall(ids, C, a["n"][:2], zf, zc)
                walls[i]["n"], walls[i]["d"], walls[i]["u"] = a["n"], a["d"], a["u"]
                s = C["pts"][ids] @ a["u"]
                walls[i]["s0"], walls[i]["s1"] = float(np.percentile(s, 1)), float(np.percentile(s, 99))
                del walls[j]; changed = True
                break
            if changed:
                break
    return walls


def snap_corners(walls, P):
    """Extend or trim wall ends to meet neighbouring walls at a clean corner."""
    for i, a in enumerate(walls):
        for j, b in enumerate(walls):
            if i == j or abs(a["n"][:2] @ b["n"][:2]) > 0.5:
                continue
            A = np.array([a["n"][:2], b["n"][:2]]); rhs = -np.array([a["d"], b["d"]])
            x = np.linalg.solve(A, rhs)               # corner point in plan
            s_corner = float(np.r_[x, 0] @ a["u"])
            s_b = float(np.r_[x, 0] @ b["u"])
            near_b = (b["s0"] - P["snap_dist"]) <= s_b <= (b["s1"] + P["snap_dist"])
            if not near_b:
                continue
            if abs(s_corner - a["s0"]) < P["snap_dist"]:
                a["s0"] = s_corner; a["snap0"] = True
            elif abs(s_corner - a["s1"]) < P["snap_dist"]:
                a["s1"] = s_corner; a["snap1"] = True
    return walls


def find_walls(C, P, zf, zc):
    o3d.utility.random.seed(0)          # same result every run, whatever ran before
    H = zc - zf
    pts, nrm = C["pts"], C["normals"]
    pool = np.where((np.abs(nrm[:, 2]) < P["wall_nz"]) & (pts[:, 2] > zf + 0.1) & (pts[:, 2] < zc - 0.1))[0]
    sample = np.random.default_rng(0).choice(len(pts), min(len(pts), 60000), replace=False)
    walls, rejected = [], []
    for _ in range(P["max_planes"]):
        if len(pool) < P["min_wall_pts"]:
            break
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[pool]))
        (a, b, c, _), inl = pc.segment_plane(P["plane_dist"], 3, P["ransac_iters"])
        inl = np.asarray(inl)
        ids = pool[inl]
        pool = np.delete(pool, inl)
        if len(ids) < P["min_wall_pts"] or abs(c) > P["wall_plane_nz"]:
            continue
        lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[ids]))
                         .cluster_dbscan(eps=P["seg_eps"], min_points=10))
        for k in range(lab.max() + 1):
            part = ids[lab == k]
            if len(part) < P["min_wall_pts"]:
                continue
            w = orient_inward(make_wall(part, C, (a, b), zf, zc), C, sample)
            length, height = w["s1"] - w["s0"], w["z1"] - w["z0"]
            reason = None
            if length < P["min_wall_len"]:
                reason = f"too short ({length:.2f} m)"
            elif height < P["min_wall_height_frac"] * H and not (
                    w["z1"] >= zc - P["ceiling_touch"] and height >= P["min_strip_h"]):
                reason = f"too low ({height:.2f} m of {H:.2f}) and not reaching the ceiling"
            else:
                br = behind_ratio(w, C, P)
                if br > P["max_behind_ratio"]:
                    reason = f"surface behind it (ratio {br:.2f}) - furniture"
            (rejected if reason else walls).append({**w, "reason": reason})
    walls = merge_walls(walls, C, P, zf, zc)
    walls, rejected = rescue_pieces(walls, rejected, C, P)
    walls, outside = drop_outside(walls, C)
    rejected += outside
    walls = snap_corners(walls, P)
    return walls, rejected


def rescue_pieces(walls, rejected, C, P):
    """Join pieces rejected only for size (too short/too low) to a confirmed wall in the same plane,
    if they are within rescue_gap along it: e.g. the wall on the far side of a doorway."""
    still_rejected = []
    for r in rejected:
        if not r["reason"].startswith(("too short", "too low")):
            still_rejected.append(r); continue
        pr = C["pts"][r["ids"]]
        for a in walls:
            if abs(a["n"][:2] @ r["n"][:2]) < np.cos(np.radians(P["merge_angle_deg"])):
                continue
            if np.median(np.abs(signed_dist(a, pr))) > P["merge_offset"]:
                continue
            sr = pr @ a["u"]
            if max(sr.min() - a["s1"], a["s0"] - sr.max(), 0) > P["rescue_gap"]:
                continue
            a["ids"] = np.concatenate([a["ids"], r["ids"]])
            p = C["pts"][a["ids"]]; s = p @ a["u"]
            a["s0"], a["s1"] = float(np.percentile(s, 1)), float(np.percentile(s, 99))
            a["z0"], a["z1"] = float(np.percentile(p[:, 2], 2)), float(np.percentile(p[:, 2], 98))
            a["rescued"] = a.get("rescued", 0) + 1
            break
        else:
            still_rejected.append(r)
    return walls, still_rejected


def drop_outside(walls, C):
    """Reject surfaces seen *through* a doorway: they lie behind another, longer wall."""
    keep, out = [], []
    for a in walls:
        pa = C["pts"][a["ids"]]
        outside = False
        for b in walls:
            if b is a or (b["s1"] - b["s0"]) <= (a["s1"] - a["s0"]):
                continue
            sb = pa @ b["u"]
            frac = np.mean((signed_dist(b, pa) < -0.15) & (sb > b["s0"]) & (sb < b["s1"]))
            if frac > 0.5:
                outside = True
                break
        (out if outside else keep).append({**a, "reason": "behind another wall (seen through an opening)"} if outside else a)
    return keep, out


def wall_grid(w, C, P, zf, zc):
    g = P["grid"]
    dist = signed_dist(w, C["pts"])
    s = C["pts"] @ w["u"]; z = C["pts"][:, 2]
    on = (np.abs(dist) < P["band"]) & (s >= w["s0"]) & (s <= w["s1"]) & (z >= zf) & (z <= zc)
    ns, nz = max(int(np.ceil((w["s1"] - w["s0"]) / g)), 1), max(int(np.ceil((zc - zf) / g)), 1)
    cnt = np.zeros((nz, ns), int)
    si = np.clip(((s[on] - w["s0"]) / g).astype(int), 0, ns - 1)
    zi = np.clip(((z[on] - zf) / g).astype(int), 0, nz - 1)
    np.add.at(cnt, (zi, si), 1)
    return cnt, dist, s, z, on


def find_openings(w, C, P, zf, zc):
    g = P["grid"]
    cnt, dist, s, z, on = wall_grid(w, C, P, zf, zc)
    nz_, ns_ = cnt.shape
    thr = max(1, P["occ_frac"] * np.median(cnt[cnt > 0])) if (cnt > 0).any() else 1
    # close 1-cell holes caused by sparse sampling; pad first so the wall border is not eroded away
    occ = ndimage.binary_closing(np.pad(cnt >= thr, 1, constant_values=True), iterations=1)[1:-1, 1:-1]
    lab, n = ndimage.label(~occ)
    out = []
    for k in range(1, n + 1):
        rr, cc = np.where(lab == k)
        r0, r1, c0, c1 = rr.min(), rr.max(), cc.min(), cc.max()
        if r1 >= nz_ - 2 or c0 == 0 or c1 == ns_ - 1:
            continue                                     # touches ceiling or wall ends: not an opening
        wdt, hgt = (c1 - c0 + 1) * g, (r1 - r0 + 1) * g
        fill = len(rr) / ((r1 - r0 + 1) * (c1 - c0 + 1))
        if wdt < P["min_open_w"] or hgt < P["min_open_h"] or fill < P["min_fill"]:
            continue
        S0, S1 = w["s0"] + c0 * g, w["s0"] + (c1 + 1) * g
        Z0, Z1 = zf + r0 * g, zf + (r1 + 1) * g
        inbox = (s > S0) & (s < S1) & (z > Z0) & (z < Z1)
        front = inbox & (dist > P["band"]) & (dist < P["occl_depth"])
        behind = inbox & (dist < -0.10)
        fcells = set(zip(((z[front] - zf) / g).astype(int), ((s[front] - w["s0"]) / g).astype(int)))
        front_cov = len(fcells & set(zip(rr, cc))) / len(rr)
        if front_cov > P["occl_cov"]:
            kind = "UNCERTAIN"
        elif Z0 - zf < 0.15 and P["door_h"][0] <= hgt <= P["door_h"][1]:
            kind = "door"
        elif Z0 - zf >= P["sill_min"]:
            kind = "window"
        else:
            kind = "opening"
        out.append({"kind": kind, "s0": S0, "s1": S1, "z0": Z0, "z1": Z1, "w": wdt, "h": hgt,
                    "front_cov": round(front_cov, 2), "seen_through": int(behind.sum())})
    return out, cnt, thr


EVAL = ["floor", "ceiling", "wall", "door", "window", "other"]


def inside_room(pts, walls, tol=0.10):
    """False for points behind any wall (e.g. corridor floor seen through a doorway)."""
    ok = np.ones(len(pts), bool)
    for w in walls:
        s = pts @ w["u"]
        ok &= ~((signed_dist(w, pts) < -tol) & (s > w["s0"]) & (s < w["s1"]))
    return ok


def predict_points(C, walls, zf, zc, horiz, P):
    pts = C["pts"]
    pred = np.full(len(pts), EVAL.index("other"))
    inside = inside_room(pts, walls)
    pred[inside & horiz & (np.abs(pts[:, 2] - zf) < P["surf_tol"])] = EVAL.index("floor")
    pred[inside & horiz & (np.abs(pts[:, 2] - zc) < P["surf_tol"])] = EVAL.index("ceiling")
    for w in walls:
        dist = signed_dist(w, pts); s = pts @ w["u"]; z = pts[:, 2]
        on = (np.abs(dist) < P["band"]) & (s > w["s0"] - 0.05) & (s < w["s1"] + 0.05) & (z > zf + P["surf_tol"]) & (z < zc - P["surf_tol"])
        pred[on] = EVAL.index("wall")
        for o in w["openings"]:
            if o["kind"] in ("door", "window"):
                box = (np.abs(dist) < P["band"] + 0.05) & (s > o["s0"]) & (s < o["s1"]) & (z > o["z0"]) & (z < o["z1"])
                pred[box] = EVAL.index(o["kind"])
    return pred


def gt_eval_labels(C):
    m = {CLS2ID[c]: EVAL.index(c) for c in ["floor", "ceiling", "wall", "door", "window"]}
    return np.array([m.get(l, EVAL.index("other")) for l in C["label"]])


def scores(gt, pred):
    k = len(EVAL)
    cm = np.bincount(gt * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn); prec = tp / (tp + fp); rec = tp / (tp + fn)
    df = pd.DataFrame({"IoU": iou, "precision": prec, "recall": rec, "GT points": cm.sum(1)}, index=EVAL)
    return cm, df


def gt_openings(R):
    """True door/window boxes, from the raw room (before downsampling, so sparse glass still counts)."""
    out = []
    for k, name in enumerate(R["inst_names"]):
        cls = name.split("_")[0]
        if cls in ("door", "window"):
            p = R["pts"][R["inst"] == k]
            if len(p) >= 20:
                lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
                out.append({"name": name, "kind": cls, "center": (lo + hi) / 2, "lo": lo, "hi": hi})
    return out


def opening_center(w, o):
    sm = (o["s0"] + o["s1"]) / 2
    xy = -w["d"] * w["n"][:2] + sm * w["u"][:2]
    return np.array([xy[0], xy[1], (o["z0"] + o["z1"]) / 2])


def match_openings(walls, gts, P):
    preds = [(i, o, opening_center(w, o)) for i, w in enumerate(walls) for o in w["openings"] if o["kind"] != "UNCERTAIN"]
    used, rows = set(), []
    for g in gts:
        best, bd = None, P["match_dist"]
        for j, (_, o, c) in enumerate(preds):
            dd = np.linalg.norm(c - g["center"])
            if j not in used and dd < bd:
                best, bd = j, dd
        if best is not None:
            used.add(best)
        rows.append({"GT": g["name"], "found": best is not None,
                     "predicted kind": preds[best][1]["kind"] if best is not None else "-",
                     "centre error (m)": round(bd, 2) if best is not None else None})
    fp = [preds[j][1]["kind"] for j in range(len(preds)) if j not in used]
    return pd.DataFrame(rows), fp


PALETTE = {"floor": "#8c8c8c", "ceiling": "#c9c9c9", "wall": "#e3a33b", "door": "#b5462f", "window": "#3d8fd1", "other": "#5a9e6f"}


KIND_COL = {"door": "#b5462f", "window": "#3d8fd1", "opening": "#7b4fb8", "UNCERTAIN": "#999999"}


def plan_view(C, gt, pred, walls, path):
    rng = np.random.default_rng(0)
    keep = (C["pts"][:, 2] > zf + 0.2) & (C["pts"][:, 2] < zc - 0.2)
    sel = np.where(keep)[0]; sel = rng.choice(sel, min(len(sel), 40000), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, lab, title in [(axes[0], gt, "Ground truth (S3DIS labels)"), (axes[1], pred, "Predicted")]:
        cols = np.array([PALETTE[EVAL[l]] for l in lab[sel]])
        ax.scatter(C["pts"][sel, 0], C["pts"][sel, 1], c=cols, s=0.6, linewidths=0)
        ax.set_aspect("equal"); ax.set_title(title); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    for i, w in enumerate(walls):
        p0 = -w["d"] * w["n"][:2] + w["s0"] * w["u"][:2]; p1 = -w["d"] * w["n"][:2] + w["s1"] * w["u"][:2]
        axes[1].plot([p0[0], p1[0]], [p0[1], p1[1]], "k-", lw=2.5)
        m = (p0 + p1) / 2
        axes[1].annotate(f"W{i}", m, fontsize=9, ha="center", va="center",
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        for o in w["openings"]:
            a = -w["d"] * w["n"][:2] + o["s0"] * w["u"][:2]; b = -w["d"] * w["n"][:2] + o["s1"] * w["u"][:2]
            axes[1].plot([a[0], b[0]], [a[1], b[1]], "-", color=KIND_COL[o["kind"]], lw=6, solid_capstyle="butt")
    handles = [plt.Line2D([], [], marker="o", ls="", color=v, label=k) for k, v in PALETTE.items()]
    axes[0].legend(handles=handles, loc="upper right", fontsize=8, markerscale=1.2)
    fig.suptitle("Plan view (points between floor+0.2 m and ceiling-0.2 m)")
    fig.tight_layout(); fig.savefig(path, dpi=150); return fig


def elevations(walls, gts, zf, zc, path):
    n = len(walls); cols = min(n, 2); rows = int(np.ceil(n / cols)) if n else 1
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 2.8 * rows), squeeze=False)
    for ax, (i, w) in zip(axes.flat, enumerate(walls)):
        ax.imshow(np.log1p(w["grid"]), origin="lower", cmap="Greys", aspect="equal",
                  extent=[w["s0"] - w["s0"], w["s1"] - w["s0"], 0, zc - zf])
        for o in w["openings"]:
            ax.add_patch(Rectangle((o["s0"] - w["s0"], o["z0"] - zf), o["w"], o["h"], fill=False,
                                   ec=KIND_COL[o["kind"]], lw=2.2))
            ax.text(o["s0"] - w["s0"], o["z1"] - zf + 0.05, o["kind"], color=KIND_COL[o["kind"]], fontsize=8)
        for g in gts:
            corners = np.array([[g["lo"][0], g["lo"][1]], [g["hi"][0], g["hi"][1]]])
            if np.abs(corners @ w["n"][:2] + w["d"]).min() > 0.3:
                continue
            ss = corners @ w["u"][:2]
            ax.add_patch(Rectangle((ss.min() - w["s0"], g["lo"][2] - zf), np.ptp(ss), g["hi"][2] - g["lo"][2],
                                   fill=False, ec=KIND_COL[g["kind"]], lw=1.2, ls="--"))
        ax.set_title(f"W{i}  ({w['s1']-w['s0']:.2f} m), seen from inside the room", fontsize=10); ax.set_xlabel("along wall (m)"); ax.set_ylabel("height (m)")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Wall elevations: detected openings (solid) vs ground-truth doors/windows (dashed)")
    fig.tight_layout(); fig.savefig(path, dpi=150); return fig


def confusion_plot(cm, path):
    with np.errstate(invalid="ignore"):
        norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(np.nan_to_num(norm), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(EVAL)), EVAL, rotation=45, ha="right"); ax.set_yticks(range(len(EVAL)), EVAL)
    ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
    for r in range(len(EVAL)):
        for c in range(len(EVAL)):
            if cm[r].sum():
                ax.text(c, r, f"{norm[r, c]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[r, c] > 0.5 else "black")
    ax.set_title("Confusion matrix (rows sum to 1)"); fig.tight_layout(); fig.savefig(path, dpi=150); return fig


import ifcopenshell


import ifcopenshell.api.root, ifcopenshell.api.unit, ifcopenshell.api.context, ifcopenshell.api.aggregate


import ifcopenshell.api.spatial, ifcopenshell.api.geometry, ifcopenshell.api.feature, ifcopenshell.api.project


def wall_matrix(w, s, z, y_off=0.0):
    """Local axes: x along the wall, y outwards (away from the room), z up."""
    origin = -w["d"] * w["n"] + s * w["u"] - y_off * w["n"]
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = w["u"], -w["n"], [0, 0, 1]
    M[:3, 3] = [origin[0], origin[1], z]
    return M


def export_ifc(walls, zf, zc, C, pred, path, name):
    api = ifcopenshell.api
    f = api.project.create_file(version="IFC4")
    project = api.root.create_entity(f, ifc_class="IfcProject", name="Scan-to-BIM")
    api.unit.assign_unit(f, length={"is_metric": True, "raw": "METERS"})
    model = api.context.add_context(f, context_type="Model")
    body = api.context.add_context(f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=model)
    site = api.root.create_entity(f, ifc_class="IfcSite", name="Site")
    bldg = api.root.create_entity(f, ifc_class="IfcBuilding", name="Building")
    storey = api.root.create_entity(f, ifc_class="IfcBuildingStorey", name=name)
    api.aggregate.assign_object(f, products=[site], relating_object=project)
    api.aggregate.assign_object(f, products=[bldg], relating_object=site)
    api.aggregate.assign_object(f, products=[storey], relating_object=bldg)
    H, T = zc - zf, P["wall_thickness"]
    elements = []
    for i, w in enumerate(walls):
        wall = api.root.create_entity(f, ifc_class="IfcWall", name=f"W{i}")
        e0, e1 = T * w.get("snap0", False), T * w.get("snap1", False)   # extend into the corner so outer corners close
        api.geometry.edit_object_placement(f, product=wall, matrix=wall_matrix(w, w["s0"] - e0, zf))
        rep = api.geometry.add_wall_representation(f, context=body, length=w["s1"] - w["s0"] + e0 + e1, height=H, thickness=T)
        api.geometry.assign_representation(f, product=wall, representation=rep)
        api.spatial.assign_container(f, products=[wall], relating_structure=storey)
        elements.append(wall)
        for j, o in enumerate(w["openings"]):
            if o["kind"] not in ("door", "window", "opening"):
                continue
            op = api.root.create_entity(f, ifc_class="IfcOpeningElement", name=f"W{i}-O{j}")
            api.geometry.edit_object_placement(f, product=op, matrix=wall_matrix(w, o["s0"], o["z0"], y_off=-0.05))
            r = api.geometry.add_wall_representation(f, context=body, length=o["w"], height=o["h"], thickness=T + 0.1)
            api.geometry.assign_representation(f, product=op, representation=r)
            api.feature.add_feature(f, feature=op, element=wall)
            if o["kind"] in ("door", "window"):
                cls = "IfcDoor" if o["kind"] == "door" else "IfcWindow"
                fill = api.root.create_entity(f, ifc_class=cls, name=f"W{i}-{o['kind']}{j}")
                api.geometry.edit_object_placement(f, product=fill, matrix=wall_matrix(w, o["s0"], o["z0"], y_off=-T / 2 + 0.025))
                r = api.geometry.add_wall_representation(f, context=body, length=o["w"], height=o["h"], thickness=0.05)
                api.geometry.assign_representation(f, product=fill, representation=r)
                api.spatial.assign_container(f, products=[fill], relating_structure=storey)
                api.feature.add_filling(f, opening=op, element=fill)
    fl = C["pts"][pred == EVAL.index("floor"), :2]
    if len(fl) > 10:
        hull = fl[ConvexHull(fl).vertices]
        slab = api.root.create_entity(f, ifc_class="IfcSlab", name="Floor slab", predefined_type="FLOOR")
        M = np.eye(4); M[2, 3] = zf - 0.2
        api.geometry.edit_object_placement(f, product=slab, matrix=M)
        r = api.geometry.add_slab_representation(f, context=body, depth=0.2, polyline=[tuple(map(float, p)) for p in hull])
        api.geometry.assign_representation(f, product=slab, representation=r)
        api.spatial.assign_container(f, products=[slab], relating_structure=storey)
    f.write(path)
    return f


import ifcopenshell.geom


from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def render_ifc(model, path):
    s = ifcopenshell.geom.settings(); s.set("use-world-coords", True)
    col = {"IfcWall": "#e3a33b", "IfcSlab": "#8c8c8c", "IfcDoor": "#b5462f", "IfcWindow": "#3d8fd1"}
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(111, projection="3d")
    allv = []
    for el in model.by_type("IfcProduct"):
        if el.is_a() not in col or not el.Representation:
            continue
        sh = ifcopenshell.geom.create_shape(s, el)
        v = np.array(sh.geometry.verts).reshape(-1, 3); fa = np.array(sh.geometry.faces).reshape(-1, 3)
        ax.add_collection3d(Poly3DCollection(v[fa], facecolor=col[el.is_a()], edgecolor="k", linewidths=0.1, alpha=0.85))
        allv.append(v)
    allv = np.vstack(allv); lo, hi = allv.min(0), allv.max(0); c = (lo + hi) / 2; r = (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(lo[2], lo[2] + 2 * r)
    ax.view_init(elev=35, azim=-60); ax.set_title("Exported IFC model"); ax.set_axis_off()
    fig.tight_layout(); fig.savefig(path, dpi=150); return fig


def run_room(area, room_name, export=True):
    t = time.time()
    rm = load_room(os.path.join(DATA_ROOT, area, room_name))
    c = clean_room(rm, P)
    f_z, c_z, hz = find_floor_ceiling(c, P)
    ml, ml_b, ml_u = multilevel_check(c, f_z, c_z, hz, P)
    walls, _ = find_walls(c, P, f_z, c_z)
    for w in walls:
        w["openings"], w["grid"], w["thr"] = find_openings(w, c, P, f_z, c_z)
    pred = predict_points(c, walls, f_z, c_z, hz, P)
    _, sc = scores(gt_eval_labels(c), pred)
    ot, ofp = match_openings(walls, gt_openings(rm), P)
    lab = c["label"]
    gfl = np.median(c["pts"][lab == CLS2ID["floor"], 2]) if (lab == CLS2ID["floor"]).any() else np.nan
    gce = np.median(c["pts"][lab == CLS2ID["ceiling"], 2]) if (lab == CLS2ID["ceiling"]).any() else np.nan
    if export:
        d = os.path.join(OUT_DIR, room_name); os.makedirs(d, exist_ok=True)
        export_ifc(walls, f_z, c_z, c, pred, os.path.join(d, f"{area}_{room_name}.ifc"), f"{area} {room_name}")
    return {"room": room_name, "points": len(c["pts"]), "height_m": round(c_z - f_z, 3),
            "multilevel": ml, "ml_below": ml_b, "ml_upper": ml_u,
            "floor_err_mm": round(abs(f_z - gfl) * 1000, 1), "ceiling_err_mm": round(abs(c_z - gce) * 1000, 1),
            "walls_pred": len(walls), "walls_gt": sum(n.startswith("wall_") for n in c["inst_names"]),
            **{f"IoU_{k}": round(v, 3) for k, v in sc["IoU"].items() if k != "other"},
            "openings_gt": len(ot), "openings_found": int(ot["found"].sum()) if len(ot) else 0,
            "openings_false": len(ofp),
            "uncertain_gaps": sum(o["kind"] == "UNCERTAIN" for w in walls for o in w["openings"]),
            "seconds": round(time.time() - t, 1)}
