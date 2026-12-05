# %% [markdown]
# ## 14. Final run on Area 5: baseline vs network vs hybrid vs hybrid v2
#
# Hybrid v2 was chosen on the 21 validation rooms only (tune_openings.py): walls are fitted to points the network
# calls wall, door or window (no extra rule); door/window points are searched from 60 cm behind to 1 m in front of
# each wall; and inside a cut opening, network door/window points are labelled at any depth. Everything is now
# frozen. This runs once on Area 5, scored exactly as before (stage-1 points, rooms flagged multi-level excluded).
#
# Run diag_openings.py and tune_openings.py first in the same session (they define the functions used here).

# %%
if "run_hybrid_v2" not in globals():
    raise RuntimeError("Run diag_openings.py and tune_openings.py first in this session.")
WALL_RULE = ("none",)                                      # frozen choice from the validation rooms

V2_DIR = os.path.join(OUT_DIR, "final_v2"); os.makedirs(os.path.join(V2_DIR, "ifc"), exist_ok=True)
METHODS = ["base", "net", "hyb", "v2"]
LABELS = {"base": "Baseline (geometry)", "net": "Network only", "hyb": "Hybrid (first run)", "v2": "Hybrid v2"}
CLS5 = ["floor", "ceiling", "wall", "door", "window"]

rows = []
pooled = {m: np.zeros((len(E), len(E)), np.int64) for m in METHODS}
t0 = time.time()
for k, (area, room) in enumerate(test_keys):
    try:
        R = core.load_room(os.path.join(DATA_ROOT, area, room)); C = core.clean_room(R, P)
        probs = np.load(os.path.join(PRED_DIR, f"{room}.npz"))["probs"].astype(np.float32)
        _, nn_ = cKDTree(ROOMS[(area, room)][:, :3]).query(C["pts"]); pr = probs[nn_]; lab = pr.argmax(1)
        gt = core.gt_eval_labels(C); gts = core.gt_openings(R)

        zf, zc, hz = core.find_floor_ceiling(C, P)
        multi, _, _ = core.multilevel_check(C, zf, zc, hz, P)
        walls_b, _ = core.find_walls(C, P, zf, zc)
        for w in walls_b:
            w["openings"], _, _ = core.find_openings(w, C, P, zf, zc)
        preds = {"base": core.predict_points(C, walls_b, zf, zc, hz, P), "net": TO_EVAL[lab]}
        walls = {"base": walls_b}
        walls["hyb"], preds["hyb"] = run_hybrid(C, lab, pr)
        walls["v2"], preds["v2"] = run_hybrid_v2(C, lab, pr)

        row = {"room": room, "multilevel": multi, "openings_gt": len(gts)}
        for m in METHODS:
            cm, sc = core.scores(gt, preds[m])
            for c in CLS5:
                row[f"{m}_{c}"] = sc.loc[c, "IoU"]
            if not multi:
                pooled[m] += cm
            if m != "net":
                ot, fp = core.match_openings(walls[m], gts, P)
                row[f"found_{m}"] = int(ot["found"].sum()) if len(ot) else 0
                row[f"false_{m}"] = len(fp)
        zf2 = float(np.median(C["pts"][hz & (lab == core.CLS2ID["floor"]), 2])) if (hz & (lab == core.CLS2ID["floor"])).sum() > 100 else zf
        zc2 = float(np.median(C["pts"][hz & (lab == core.CLS2ID["ceiling"]), 2])) if (hz & (lab == core.CLS2ID["ceiling"])).sum() > 100 else zc
        core.export_ifc(walls["v2"], zf2, zc2, C, preds["v2"], os.path.join(V2_DIR, "ifc", f"{area}_{room}_v2.ifc"),
                        f"{area} {room} (hybrid v2)")
    except Exception as e:
        row = {"room": room, "error": f"{type(e).__name__}: {e}"}
    rows.append(row)
    r = row
    print(f"[{k+1}/{len(test_keys)}] {room}: " + (r.get("error") or
          f"wall {r['base_wall']:.2f} / {r['hyb_wall']:.2f} / v2 {r['v2_wall']:.2f}, "
          f"doors+windows found {r['found_base']} / {r['found_hyb']} / v2 {r['found_v2']} of {r['openings_gt']}")
          + f" ({time.time()-t0:.0f}s)")

FIN = pd.DataFrame(rows)
FIN.to_csv(os.path.join(V2_DIR, "area5_final_by_room.csv"), index=False)
ok = FIN[FIN["error"].isna()] if "error" in FIN else FIN
flagged = ok[ok["multilevel"] == True]["room"].tolist()
ok = ok[ok["multilevel"] == False]

mean_df = pd.DataFrame({LABELS[m]: [ok[f"{m}_{c}"].mean() for c in CLS5] for m in METHODS}, index=CLS5).T.round(3)
pool_df = pd.DataFrame({LABELS[m]: [iou(pooled[m], c) for c in CLS5] for m in METHODS}, index=CLS5).T.round(3)
open_df = pd.DataFrame({"doors+windows in GT": [int(ok["openings_gt"].sum())] * 3,
                        "found": [int(ok[f"found_{m}"].sum()) for m in ("base", "hyb", "v2")],
                        "false detections": [int(ok[f"false_{m}"].sum()) for m in ("base", "hyb", "v2")]},
                       index=[LABELS[m] for m in ("base", "hyb", "v2")])
print(f"\nArea 5: {len(ok)} rooms scored, flagged REVIEW (multi-level): {flagged or 'none'}")
print("\nMean IoU per room:\n" + mean_df.to_string())
print("\nIoU pooled over all points:\n" + pool_df.to_string())
print("\nDoors and windows as model elements:\n" + open_df.to_string())
mean_df.to_csv(os.path.join(V2_DIR, "area5_final_mean_per_room.csv"))
pool_df.to_csv(os.path.join(V2_DIR, "area5_final_pooled.csv"))
open_df.to_csv(os.path.join(V2_DIR, "area5_final_openings.csv"))

fig, ax = plt.subplots(figsize=(10, 4))
xx = np.arange(5); wbar = 0.2
for i, (label, col) in enumerate(zip(mean_df.index, ["#8c8c8c", "#3d8fd1", "#e3a33b", "#b5462f"])):
    ax.bar(xx + (i - 1.5) * wbar, mean_df.loc[label].values, wbar, label=label, color=col)
ax.set_xticks(xx, CLS5); ax.set_ylim(0, 1); ax.set_ylabel("IoU (mean per room)")
ax.set_title("S3DIS Area 5 (held-out): geometry vs network vs hybrid vs hybrid v2"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(V2_DIR, "area5_final_comparison.png"), dpi=150)
plt.show() if SHOW else plt.close("all")
print("Saved to", V2_DIR)
