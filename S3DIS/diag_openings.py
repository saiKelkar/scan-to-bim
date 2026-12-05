# %% [markdown]
# ## 12. Diagnostic: where do doors and windows get lost? (validation rooms only, never Area 5)
#
# For every true door and window in the 21 validation rooms, this follows it through the hybrid step by step and
# records the first step where it is lost:
# 1. the network does not label it as door/window;
# 2. no wall is found near it;
# 3. no door/window opening is cut in that wall where it is;
# 4. an opening is cut, but its points sit too far from the wall plane to be labelled (e.g. recessed windows);
# 5. an opening is cut, but its box or kind is wrong;
# otherwise: ok.

# %%
# The validation rooms come from Areas 1-4 and 6, which are normally not unzipped (training reads the Drive cache).
# The geometry needs the full-resolution rooms, so unzip just those 21 rooms (a minute or two).
_missing = [k for k in val_keys if not os.path.isdir(os.path.join(DATA_ROOT, k[0], k[1]))]
if IN_COLAB and _missing:
    _z = get_local_zip()
    print(f"Unzipping {len(_missing)} validation rooms ...")
    _pats = [f"Stanford3dDataset_v1.2_Aligned_Version/{a}/{r}/*" for a, r in _missing]
    subprocess.run(["unzip", "-q", "-n", _z, *_pats, "-d", "/content/s3dis"], check=False)

VAL_PRED_DIR = os.path.join(OUT_DIR, "pred_val"); os.makedirs(VAL_PRED_DIR, exist_ok=True)
_ck = torch.load(BEST, map_location=DEVICE, weights_only=False)
model.load_state_dict(_ck["model"]); model.eval()
NON_STRUCT = [core.CLS2ID[c] for c in ["table", "chair", "sofa", "bookcase", "board", "clutter"]]
TO_EVAL = np.array([core.EVAL.index(c) if c in core.EVAL else core.EVAL.index("other") for c in core.CLASSES])
E = core.EVAL
KIND_ID = {"door": core.CLS2ID["door"], "window": core.CLS2ID["window"]}


def find_walls_hybrid(C, zf, zc, is_wall):
    C2 = dict(C); nrm = C["normals"].copy(); nrm[~is_wall] = [0.0, 0.0, 1.0]; C2["normals"] = nrm
    return core.find_walls(C2, P, zf, zc)


def network_openings(w, C, lab, zf, zc):
    pts = C["pts"]; dist = core.signed_dist(w, pts); s = pts @ w["u"]; z = pts[:, 2]
    near = (np.abs(dist) < 0.35) & (s > w["s0"] - 0.1) & (s < w["s1"] + 0.1)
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


def overlaps(a, b):
    ds = min(a["s1"], b["s1"]) - max(a["s0"], b["s0"]); dz = min(a["z1"], b["z1"]) - max(a["z0"], b["z0"])
    return ds > 0 and dz > 0 and ds * dz > 0.2 * min(a["w"] * a["h"], b["w"] * b["h"])


def run_hybrid(C, lab, pr):
    zf, zc, hz = core.find_floor_ceiling(C, P)
    fl = hz & (lab == core.CLS2ID["floor"]); ce = hz & (lab == core.CLS2ID["ceiling"])
    zf_h = float(np.median(C["pts"][fl, 2])) if fl.sum() > 100 else zf
    zc_h = float(np.median(C["pts"][ce, 2])) if ce.sum() > 100 else zc
    walls, _ = find_walls_hybrid(C, zf_h, zc_h, lab == core.CLS2ID["wall"])
    for w in walls:
        geo, _, _ = core.find_openings(w, C, P, zf_h, zc_h)
        net = network_openings(w, C, lab, zf_h, zc_h)
        w["openings"] = net + [o for o in geo if not any(overlaps(o, n) for n in net)]
    pred = core.predict_points(C, walls, zf_h, zc_h, hz, P)
    furniture = pr[:, NON_STRUCT].sum(1) > 0.7
    pred[(pred == E.index("wall")) & furniture] = E.index("other")
    return walls, pred


def val_probs(key):
    f = os.path.join(VAL_PRED_DIR, f"{key[0]}_{key[1]}.npz")
    if os.path.exists(f):
        return np.load(f)["probs"].astype(np.float32)
    import inspect                                   # older notebook versions take (model, a), newer (model, a, key)
    if len(inspect.signature(predict_fn).parameters) >= 3:
        p = predict_fn(model, ROOMS[key], key)
    else:
        p = predict_fn(model, ROOMS[key])
    np.savez_compressed(f, probs=p.astype(np.float16))
    return p


def stage_of(r):
    if r["net_door_or_window"] < 0.3:
        return "1 network missed it"
    if r["depth"] is None:
        return "2 no wall near it"
    if r["dw_opening"] == "none":
        return "3 no door/window opening cut" + (" (gap called 'opening')" if r["any_opening"] != "none" else "")
    if r["in_label_band"] < 0.5:
        return "4 opening cut, points off the wall plane"
    if r["hyb_recall"] < 0.5:
        return "5 opening cut, box or kind wrong"
    return "ok"


rows = []
cm_net = np.zeros((len(E), len(E)), np.int64); cm_hyb = np.zeros_like(cm_net)
t0 = time.time()
for k, key in enumerate(val_keys):
    area, room = key
    try:
        R = core.load_room(os.path.join(DATA_ROOT, area, room)); C = core.clean_room(R, P)
        probs = val_probs(key)
        _, nn_ = cKDTree(ROOMS[key][:, :3]).query(C["pts"]); pr = probs[nn_]; lab = pr.argmax(1)
        walls, pred = run_hybrid(C, lab, pr)
    except Exception as e:
        print(f"[{k+1}/{len(val_keys)}] {area}/{room}: error {type(e).__name__}: {e}"); continue
    gt = core.gt_eval_labels(C)
    cm_net += core.scores(gt, TO_EVAL[lab])[0]; cm_hyb += core.scores(gt, pred)[0]
    ot, _ = core.match_openings(walls, core.gt_openings(R), P)
    found = dict(zip(ot["GT"], ot["found"])) if len(ot) else {}
    pts = C["pts"]; n_inst = 0
    for i, name in enumerate(C["inst_names"]):
        kind = name.split("_")[0]
        m = C["inst"] == i
        if kind not in KIND_ID or m.sum() < 20:
            continue
        n_inst += 1
        p = pts[m]
        r = {"room": f"{area}/{room}", "instance": name, "kind": kind, "points": int(m.sum()),
             "net_recall": round(float((lab[m] == KIND_ID[kind]).mean()), 2),
             "net_door_or_window": round(float(np.isin(lab[m], list(KIND_ID.values())).mean()), 2),
             "hyb_recall": round(float((pred[m] == E.index(kind)).mean()), 2),
             "matched": bool(found.get(name, False)),
             "depth": None, "in_label_band": None, "dw_opening": "none", "any_opening": "none"}
        best = None
        for w in walls:                                  # nearest wall that spans this door/window
            sm = float(np.median(p @ w["u"]))
            if not (w["s0"] - 0.2 < sm < w["s1"] + 0.2):
                continue
            dm = float(np.median(core.signed_dist(w, p)))
            if abs(dm) < 0.6 and (best is None or abs(dm) < abs(best[1])):
                best = (w, dm)
        if best is not None:
            w, dm = best
            s, z = p @ w["u"], p[:, 2]
            S0, S1 = np.percentile(s, [5, 95]); Z0, Z1 = np.percentile(z, [5, 95])
            ov = [o for o in w["openings"]
                  if min(o["s1"], S1) - max(o["s0"], S0) > 0 and min(o["z1"], Z1) - max(o["z0"], Z0) > 0]
            tag = lambda os_: ",".join(sorted({o.get("source", "geometry") + ":" + o["kind"] for o in os_})) or "none"
            r.update(depth=round(dm, 2),
                     in_label_band=round(float((np.abs(core.signed_dist(w, p)) < P["band"] + 0.05).mean()), 2),
                     any_opening=tag(ov), dw_opening=tag([o for o in ov if o["kind"] in ("door", "window")]))
        r["stage"] = stage_of(r)
        rows.append(r)
    print(f"[{k+1}/{len(val_keys)}] {area}/{room}: {n_inst} doors/windows ({time.time()-t0:.0f}s)")

D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT_DIR, "val_openings_diagnostic.csv"), index=False)


def iou(cm, c):
    i = E.index(c); tp = cm[i, i]
    return tp / max(cm[i, :].sum() + cm[:, i].sum() - tp, 1)


print("\nValidation rooms, IoU pooled over all points:")
print(pd.DataFrame({"network": [iou(cm_net, c) for c in ("door", "window")],
                    "hybrid": [iou(cm_hyb, c) for c in ("door", "window")]}, index=["door", "window"]).round(3).to_string())
if len(D):
    print("\nWhere each true door/window is first lost:")
    print(pd.crosstab(D["stage"], D["kind"], margins=True).to_string())
    print("\nMatched as a model element (centre within 60 cm):")
    print(D.groupby("kind")["matched"].agg(["sum", "count"]).to_string())
    print("\nDepth behind the wall plane (m, negative = behind) for doors/windows near a wall:")
    print(D.dropna(subset=["depth"]).groupby("kind")["depth"].describe()[["count", "25%", "50%", "75%"]].round(2).to_string())
    print("\nExamples of each failure:")
    for st, g in D[D["stage"] != "ok"].groupby("stage"):
        print(f"\n{st}")
        print(g[["room", "instance", "points", "net_recall", "hyb_recall", "depth", "in_label_band",
                 "dw_opening", "any_opening"]].head(6).to_string(index=False))
