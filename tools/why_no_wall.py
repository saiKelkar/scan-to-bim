# %% [markdown]
# ### Why do some doors/windows still have no wall in hybrid v2? (validation rooms only)
# Run diag_openings.py and tune_openings.py first in the same session.

# %%
if "find_walls_hybrid_v2" not in globals():
    raise RuntimeError("Run diag_openings.py and tune_openings.py first in this session.")


def wall_near(w, p, tol_s=0.2):
    """(median signed distance, how far the door's centre lies beyond the wall's ends; 0 = within)."""
    dm = float(np.median(core.signed_dist(w, p)))
    sm = float(np.median(p @ w["u"]))
    gap = max(w["s0"] - sm, sm - w["s1"], 0.0)
    return dm, gap


why_rows = []
for k, key in enumerate(val_keys):
    area, room = key
    try:
        R = core.load_room(os.path.join(DATA_ROOT, area, room)); C = core.clean_room(R, P)
        probs = val_probs(key)
        _, nn_ = cKDTree(ROOMS[key][:, :3]).query(C["pts"]); pr = probs[nn_]; lab = pr.argmax(1)
    except Exception as e:
        print(area, room, "error", e); continue
    zf, zc, hz = core.find_floor_ceiling(C, P)
    fl = hz & (lab == core.CLS2ID["floor"]); ce = hz & (lab == core.CLS2ID["ceiling"])
    zf_h = float(np.median(C["pts"][fl, 2])) if fl.sum() > 100 else zf
    zc_h = float(np.median(C["pts"][ce, 2])) if ce.sum() > 100 else zc
    found_all, rejected = find_walls_hybrid(C, zf_h, zc_h, np.isin(lab, [WALL_ID, DOOR_ID, WIN_ID]))
    kept = find_walls_hybrid_v2(C, zf_h, zc_h, lab)
    dropped = [w for w in found_all if not any(np.allclose(w["n"], q["n"]) and abs(w["d"] - q["d"]) < 1e-6 for q in kept)]
    for i, name in enumerate(C["inst_names"]):
        kind = name.split("_")[0]; m = C["inst"] == i
        if kind not in KIND_ID or m.sum() < 20:
            continue
        p = C["pts"][m]
        near_kept = [wall_near(w, p) for w in kept]
        if any(abs(dm) < 0.6 and gap < 0.2 for dm, gap in near_kept):
            continue                                       # has a wall: not one of the 'no wall' cases
        reason, extra = None, ""
        for w in dropped:
            dm, gap = wall_near(w, p)
            if abs(dm) < 0.6 and gap < 0.2:
                reason = "wall dropped by the 30% wall-share rule"; break
        if reason is None:
            for w in rejected:
                dm, gap = wall_near(w, p)
                if abs(dm) < 0.6 and gap < 0.2:
                    reason = "wall rejected: " + str(w.get("reason", "?")).split(" (")[0]; break
        if reason is None:
            close = [(abs(dm), gap) for dm, gap in near_kept if abs(dm) < 0.6]
            if close:
                reason = "wall plane close, but ends before it"
                extra = f"gap {min(g for _, g in close):.1f} m"
        if reason is None:
            dmin = min((abs(dm) for dm, _ in near_kept), default=np.inf)
            reason = "no wall plane within 60 cm"
            extra = "nearest plane " + ("none" if not np.isfinite(dmin) else f"{dmin:.1f} m away")
        z = p[:, 2]
        why_rows.append({"room": f"{area}/{room}", "instance": name, "kind": kind, "points": int(m.sum()),
                         "reason": reason, "height_m": round(float(np.percentile(z, 98) - np.percentile(z, 2)), 2), "detail": extra})
    print(f"[{k+1}/{len(val_keys)}] {area}/{room}: kept {len(kept)} walls, dropped {len(dropped)}, rejected {len(rejected)}")

W = pd.DataFrame(why_rows)
if len(W):
    print("\nWhy the remaining doors/windows have no wall:")
    print(pd.crosstab(W["reason"], W["kind"], margins=True).to_string())
    print("\nBy room:")
    print(W.groupby("room")["reason"].agg(lambda s: s.value_counts().to_dict()).to_string())
    print("\nExamples:")
    print(W.groupby("reason").head(4)[["room", "instance", "reason", "detail", "height_m"]].to_string(index=False))
