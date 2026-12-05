# %% [markdown]
# ## 13. Door and window fix, tested on the validation rooms (never Area 5)
#
# Run diag_openings.py once first in the same session: this reuses its functions and its saved predictions.
#
# What the diagnostic showed, and the three changes tested here:
# 1. **Walls were cut at every door.** Walls were fitted only to points the network calls *wall*, so a closed door
#    (which sits in the wall plane but is correctly called *door*) left a gap and the door had no wall to sit in.
#    Fix: walls are fitted to wall + door + window points. Several rules for telling a lone door leaf from a wall
#    are compared below.
# 2. **Openings were only searched within 35 cm of the wall plane.** Fix: door/window points are searched from
#    60 cm behind the plane (recessed windows) to 1 m in front of it (doors left ajar).
# 3. **Only points within ~11 cm of the wall plane were labelled.** Fix: inside a cut door/window opening, points the
#    network calls door/window are labelled as such within that same depth range.

# %%
if "run_hybrid" not in globals() or "val_probs" not in globals():
    raise RuntimeError("Run diag_openings.py first in this session (it defines the helpers and saves predictions).")

OPEN_BACK, OPEN_FRONT, MIN_WALL_SHARE = 0.60, 1.00, 0.30
WALL_ID, DOOR_ID, WIN_ID = core.CLS2ID["wall"], core.CLS2ID["door"], core.CLS2ID["window"]


WALL_RULE = ("share", MIN_WALL_SHARE)   # which rule decides that a found plane is a door leaf, not a wall


def find_walls_hybrid_v2(C, zf, zc, lab):
    walls, _ = find_walls_hybrid(C, zf, zc, np.isin(lab, [WALL_ID, DOOR_ID, WIN_ID]))
    pts, keep = C["pts"], []
    for w in walls:
        d, s = core.signed_dist(w, pts), pts @ w["u"]
        on = (np.abs(d) < P["band"]) & (s > w["s0"]) & (s < w["s1"])
        share = (lab[on] == WALL_ID).mean() if on.sum() else 1.0
        rule = WALL_RULE[0]
        if rule == "share" and share < WALL_RULE[1]:
            continue
        if rule == "leaf" and share < 0.30 and (w["s1"] - w["s0"]) < 1.5:
            continue                       # door-sized and mostly door/window: a door leaf, not a wall
        keep.append(w)
    return keep


def network_openings_v2(w, C, lab, zf, zc):
    pts = C["pts"]; dist = core.signed_dist(w, pts); s = pts @ w["u"]; z = pts[:, 2]
    near = (dist > -OPEN_BACK) & (dist < OPEN_FRONT) & (s > w["s0"] - 0.1) & (s < w["s1"] + 0.1)
    out = []
    for kind in ("door", "window"):
        m = near & (lab == core.CLS2ID[kind])
        if m.sum() < 30:
            continue
        q = np.c_[s[m], z[m], np.zeros(m.sum())]
        cl = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)).cluster_dbscan(eps=0.15, min_points=10))
        for c in range(cl.max() + 1):
            sc, zcl = s[m][cl == c], z[m][cl == c]
            if len(sc) < 30:
                continue
            S0, S1 = np.percentile(sc, [2, 98]); Z0, Z1 = np.percentile(zcl, [2, 98])
            if kind == "door" and Z0 - zf < 0.30:
                Z0 = zf
            wd, ht = S1 - S0, Z1 - Z0
            if wd < 0.4 or ht < 0.4 or (kind == "door" and ht < 1.2):
                continue
            out.append({"kind": kind, "s0": float(S0), "s1": float(S1), "z0": float(Z0), "z1": float(Z1),
                        "w": float(wd), "h": float(ht), "front_cov": 0.0, "seen_through": 0, "source": "network"})
    return out


def run_hybrid_v2(C, lab, pr):
    zf, zc, hz = core.find_floor_ceiling(C, P)
    fl = hz & (lab == core.CLS2ID["floor"]); ce = hz & (lab == core.CLS2ID["ceiling"])
    zf_h = float(np.median(C["pts"][fl, 2])) if fl.sum() > 100 else zf
    zc_h = float(np.median(C["pts"][ce, 2])) if ce.sum() > 100 else zc
    walls = find_walls_hybrid_v2(C, zf_h, zc_h, lab)
    for w in walls:
        geo, _, _ = core.find_openings(w, C, P, zf_h, zc_h)
        net = network_openings_v2(w, C, lab, zf_h, zc_h)
        w["openings"] = net + [o for o in geo if not any(overlaps(o, n) for n in net)]
    pred = core.predict_points(C, walls, zf_h, zc_h, hz, P)
    pts = C["pts"]
    for w in walls:                       # fix 3: label door/window points inside a cut opening, at any depth
        d, s, z = core.signed_dist(w, pts), pts @ w["u"], pts[:, 2]
        for o in w["openings"]:
            if o["kind"] not in ("door", "window"):
                continue
            box = ((s > o["s0"] - 0.05) & (s < o["s1"] + 0.05) & (z > o["z0"] - 0.05) & (z < o["z1"] + 0.05)
                   & (d > -OPEN_BACK) & (d < OPEN_FRONT) & (lab == core.CLS2ID[o["kind"]]))
            pred[box] = E.index(o["kind"])
    furniture = pr[:, NON_STRUCT].sum(1) > 0.7
    pred[(pred == E.index("wall")) & furniture] = E.index("other")
    return walls, pred


def instance_stages(C, lab, walls, pred, found):
    out = []
    for i, name in enumerate(C["inst_names"]):
        kind = name.split("_")[0]; m = C["inst"] == i
        if kind not in KIND_ID or m.sum() < 20:
            continue
        p = C["pts"][m]
        r = {"kind": kind, "net_door_or_window": float(np.isin(lab[m], list(KIND_ID.values())).mean()),
             "hyb_recall": float((pred[m] == E.index(kind)).mean()), "matched": bool(found.get(name, False)),
             "depth": None, "in_label_band": None, "dw_opening": "none", "any_opening": "none"}
        best = None
        for w in walls:
            sm = float(np.median(p @ w["u"]))
            if w["s0"] - 0.2 < sm < w["s1"] + 0.2:
                dm = float(np.median(core.signed_dist(w, p)))
                if abs(dm) < 0.6 and (best is None or abs(dm) < abs(best[1])):
                    best = (w, dm)
        if best is not None:
            w, dm = best
            s, z = p @ w["u"], p[:, 2]
            S0, S1 = np.percentile(s, [5, 95]); Z0, Z1 = np.percentile(z, [5, 95])
            ov = [o for o in w["openings"] if min(o["s1"], S1) - max(o["s0"], S0) > 0 and min(o["z1"], Z1) - max(o["z0"], Z0) > 0]
            dd = core.signed_dist(w, p)
            r.update(depth=dm, in_label_band=float(((dd > -OPEN_BACK) & (dd < OPEN_FRONT)).mean()),
                     any_opening="yes" if ov else "none",
                     dw_opening="yes" if any(o["kind"] in ("door", "window") for o in ov) else "none")
        r["stage"] = stage_of(r)
        out.append(r)
    return out


def compare(versions, stage_version=None):
    """versions: {name: (run function, wall rule or None)}. Prints IoU, found/false and, for stage_version, the stages."""
    global WALL_RULE
    cms = {v: np.zeros((len(E), len(E)), np.int64) for v in versions}
    walls_iou = {v: [] for v in versions}
    counts = {v: {"door/window GT": 0, "found": 0, "false detections": 0} for v in versions}
    stages = []
    t0 = time.time()
    for k, key in enumerate(val_keys):
        area, room = key
        try:
            R = core.load_room(os.path.join(DATA_ROOT, area, room)); C = core.clean_room(R, P)
            probs = val_probs(key)
            _, nn_ = cKDTree(ROOMS[key][:, :3]).query(C["pts"]); pr = probs[nn_]; lab = pr.argmax(1)
        except Exception as e:
            print(f"[{k+1}/{len(val_keys)}] {area}/{room}: error {type(e).__name__}: {e}"); continue
        gt = core.gt_eval_labels(C); gts = core.gt_openings(R)
        msg = []
        for v, (fn, rule) in versions.items():
            if rule is not None:
                WALL_RULE = rule
            walls, pred = fn(C, lab, pr)
            cm, sc = core.scores(gt, pred); cms[v] += cm; walls_iou[v].append(sc.loc["wall", "IoU"])
            ot, fp = core.match_openings(walls, gts, P)
            counts[v]["door/window GT"] += len(ot); counts[v]["found"] += int(ot["found"].sum()) if len(ot) else 0
            counts[v]["false detections"] += len(fp)
            if v == stage_version:
                found = dict(zip(ot["GT"], ot["found"])) if len(ot) else {}
                stages += [{**r, "room": f"{area}/{room}"} for r in instance_stages(C, lab, walls, pred, found)]
            msg.append(f"{sc.loc['wall', 'IoU']:.2f}")
        print(f"[{k+1}/{len(val_keys)}] {area}/{room}: wall IoU " + " | ".join(msg) + f" ({time.time()-t0:.0f}s)")
    print("\nValidation rooms, IoU pooled over all points:")
    print(pd.DataFrame({v: [iou(cms[v], c) for c in ["floor", "ceiling", "wall", "door", "window"]] for v in versions},
                       index=["floor", "ceiling", "wall", "door", "window"]).T.round(3).to_string())
    print("\nWall IoU, mean per room:")
    print(pd.Series({v: round(float(np.nanmean(x)), 3) for v, x in walls_iou.items()}).to_string())
    print("\nDoors and windows as model elements (centre within 60 cm):")
    print(pd.DataFrame(counts).T.to_string())
    S = pd.DataFrame(stages)
    if len(S):
        S.to_csv(os.path.join(OUT_DIR, "val_openings_stages.csv"), index=False)
        print(f"\n{stage_version}: where each true door/window is first lost:")
        print(pd.crosstab(S["stage"], S["kind"], margins=True).to_string())


compare({
    "hybrid (current)":        (run_hybrid, None),
    "v2, 30% wall share":      (run_hybrid_v2, ("share", 0.30)),
    "v2, 10% wall share":      (run_hybrid_v2, ("share", 0.10)),
    "v2, door-leaf rule":      (run_hybrid_v2, ("leaf",)),
    "v2, no rule":             (run_hybrid_v2, ("none",)),
}, stage_version="v2, door-leaf rule")
