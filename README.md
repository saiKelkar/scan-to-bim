# Scan-to-BIM: from an indoor point cloud to an IFC model

A pipeline that turns one scanned room into a simple BIM model (walls, floor slab, doors and windows as IFC), and measures how well it did against ground truth. **Stage 1** is purely geometric. **Stage 2** adds a deep-learning segmentation network and combines the two.

**Input:** one room from the [S3DIS dataset](http://buildingparser.stanford.edu/dataset.html) (Stanford Large-Scale 3D Indoor Spaces).
**Output:** an IFC4 file with the floor slab, walls, and door and window openings, plus evaluation figures and metrics.

![IFC model exported from S3DIS Area 5, office_39](S3DIS/outputs_Area_5/ifc_office_39.png)

**Headline results on S3DIS Area 5 (held out, 67 rooms):**

| Wall IoU | Mean per room | Pooled over all points |
|---|---|---|
| Stage 1: geometry only | 0.63 | 0.67 |
| Stage 2: PointNet++ only | 0.70 | 0.74 |
| Stage 2: PointNet++ + geometry (hybrid) | 0.73 | 0.78 |
| Stage 2: RandLA-Net only | 0.74 | 0.77 |
| Stage 2: RandLA-Net + geometry (hybrid, first run) | **0.75** | **0.78** |
| **Stage 2: RandLA-Net + geometry (hybrid v2)** | 0.74 | 0.77 |

| Doors and windows, mean IoU per room | Door | Window | Found as model elements (of 177) |
|---|---|---|---|
| Stage 1: geometry only | 0.04 | 0.03 | 108 |
| Stage 2: RandLA-Net only | 0.38 | 0.48 | (points only, no model) |
| Stage 2: hybrid, first run | 0.27 | 0.08 | 113 |
| **Stage 2: hybrid v2** | **0.43** | **0.57** | **147** |

With either network, the hybrid scores best on walls, and unlike a network on its own, it produces a clean IFC model. RandLA-Net is the stronger network on every class (13-class mIoU 0.60 against 0.54 for PointNet++). **Hybrid v2** fixes how doors and windows pass from the network into the model (see [Fixing doors and windows](#fixing-doors-and-windows-hybrid-v2)): it now beats the network alone on both (mean per room), and finds 83% of doors and windows as model elements, at the cost of more false detections.

## What it does (stage 1)

1. **Load and clean.** Voxel downsampling (3 cm), statistical outlier removal, surface normals.
2. **Floor and ceiling.** Height histogram of horizontal surfaces.
3. **Walls.** Iterative RANSAC on vertical points, then three checks that reject what is not a wall:
   - too short or too low to be a wall;
   - **vertical surface behind it**, which is how a bookcase front is told apart from a real wall;
   - **lies behind another wall**, which removes corridor walls seen through an open door.

   Pieces of the same wall are merged, and wall ends are snapped to clean corners.
4. **Openings.** Each wall is flattened to an elevation grid, and empty rectangular regions become candidate openings, classified as door, window or opening. A gap can also be wall the scanner never saw because furniture was in front. If furniture covers more than 30% of a gap, it is marked **UNCERTAIN** instead of being called an opening, and it is left out of the IFC. Points seen *through* a gap are recorded as evidence that it is a real opening.

   ![Window (blue) and door (red) cut into the walls, S3DIS Area 5, WC_1](S3DIS/outputs_Area_5/ifc_WC_1.png)
5. **Evaluation against S3DIS labels.** Per-class IoU, precision, recall and confusion matrix (floor, ceiling, wall, door, window, other), plus floor and ceiling height error, wall count, and door and window matching.
6. **IFC export.** IfcWall, IfcSlab, IfcOpeningElement (voiding the wall), IfcDoor and IfcWindow, via IfcOpenShell. The file passes IfcOpenShell's schema validation.

## Stage 1 results

**On S3DIS Area 5, which was never used for tuning: wall IoU 0.63 (mean), floor 0.93 and ceiling 0.86 (median 0.93), across 67 rooms.**

| Data | Role | Rooms | Floor IoU | Ceiling IoU | Wall IoU (mean / median) | Door IoU | Flagged REVIEW |
|---|---|---|---|---|---|---|---|
| **S3DIS Area 5** | **held-out test** | 67 of 68 | **0.93** | **0.86** (median 0.93) | **0.63 / 0.63** | 0.04 | storage_2 |
| S3DIS Area 1 | development (settings tuned here) | 43 of 44 | 0.91 | 0.91 | 0.60 / 0.63 | 0.01 | hallway_8 (stairwell) |
| Synthetic test room | unit test | 1 | 0.97 | 0.98 | 0.87 | — | — |

**Wall IoU by room type, Area 5:** hallways 0.81 (15 rooms), pantry 0.88, WC 0.71, lobby 0.72, conference rooms 0.59, offices 0.56 (42 rooms), storage rooms 0.52.

**How the settings were chosen.** All thresholds were set on Area 1 by looking at the worst rooms and fixing clear failures. Three changes were made: walls visible only above furniture are accepted if they reach the ceiling; pieces of a confirmed wall on the far side of a doorway are joined to it; and rooms with surfaces below the floor (stairwells) are flagged REVIEW instead of being scored. The settings were then frozen (`frozen_params.json`) and the pipeline was run once on Area 5. Area 5 scored slightly *higher* than Area 1, so the rules were not over-fitted to the rooms they were tuned on.

**What the numbers mean.** Hallways score well because they are long, uncluttered planes. Offices and storage rooms score lowest because furniture hides most of the wall, and because objects mounted on walls (whiteboards, pin boards) sit in the wall plane: the pipeline calls them wall, while S3DIS labels them *board* or *clutter*. For a BIM model that is arguably the right answer, but it lowers IoU. Doors are almost never found, because most S3DIS doors are closed or ajar and look like wall; that is the main motivation for stage 2.

The synthetic room (`tests/make_synthetic_room.py`) is written in the exact S3DIS file format, with an open doorway, a closed door, a window, a bookcase and board against a wall, furniture and scanner noise. It tests that every step works, and the same room rotated by 27° gives the same walls and openings (wall IoU 0.89).

## Stage 2: adding deep learning

Stage 2 trains a point-cloud segmentation network on S3DIS Areas 1, 2, 3, 4 and 6 and tests on Area 5, the standard split. Every 10th training room (21 rooms) was held back for validation and used to pick the best checkpoint, so Area 5 was not used to choose anything. Two networks were trained, both written out in plain PyTorch so they run on a free Colab GPU without compiled extensions. One setting, `MODEL`, chooses between them, and each keeps its own checkpoints and results.

| | PointNet++ (`scan_to_bim_stage2.ipynb`) | RandLA-Net (`scan_to_bim_stage2_randlanet.ipynb`) |
|---|---|---|
| Paper | Qi et al., NeurIPS 2017 | Hu et al., CVPR 2020 |
| Parameters | 1.0 M | 5.0 M |
| What it sees at once | 1.5 m × 1.5 m column, 4,096 points | the 40,960 points nearest a random centre (a 4–6 m patch) |
| Key ideas | farthest point sampling, ball grouping, max pooling | random sampling, local spatial encoding, attentive pooling |
| Training | 30 epochs × 500 steps × 16 blocks, Adam, cosine schedule | 30 epochs × 500 steps × 4 patches, Adam, ×0.95 per epoch, mixed precision |
| Best epoch (validation mIoU) | 30 (0.70) | 29 (0.75) |

For RandLA-Net, each point's 16 nearest neighbours are found once per room and looked up for every patch, instead of being recomputed at every step, and RandLA-Net uses mixed precision. These were meant to speed training up, but the training log shows no faster epochs (about 20.4 minutes per epoch before, 21.4 after), so the bottleneck is probably elsewhere, most likely building the 40,960-point patches on the CPU. Both use 4 cm sampling and the same 9 input features (position in the patch, colour, position in the room).

It then compares three approaches on exactly the same points of every Area 5 room:

1. **Baseline:** stage 1, geometry only, with the frozen settings.
2. **Network only:** the class the network predicts for each point.
3. **Hybrid:** the network's labels feed the stage-1 geometry. Walls are fitted only to points the network calls wall, floor and ceiling heights come from its floor and ceiling points, and doors and windows are taken from clusters of points the network calls door or window next to a wall. The output is still a clean IFC model.

### Networks alone: standard S3DIS scores (Area 5, 13 classes, pooled over all points)

| | OA | mIoU | ceiling | floor | wall | beam | column | window | door | table | chair | sofa | bookcase | board | clutter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ | 0.82 | 0.54 | 0.87 | 0.97 | 0.73 | 0.00 | 0.13 | 0.57 | 0.29 | 0.67 | 0.75 | 0.46 | 0.61 | 0.55 | 0.42 |
| RandLA-Net | **0.85** | **0.60** | **0.89** | **0.98** | **0.77** | 0.00 | **0.16** | **0.59** | **0.36** | **0.73** | **0.85** | **0.69** | **0.69** | **0.63** | **0.47** |

RandLA-Net is better on every class except beams, which neither network learns (beams are rare and look like ceiling). PointNet++ trained for 1.7 hours and RandLA-Net for about 10 hours (over several sessions) on a free GPU; the RandLA-Net paper trains for 100 epochs, so these are compact, briefly trained models and not meant to compete with state-of-the-art results.

![Combined comparison: geometry, PointNet++ and RandLA-Net, alone and as hybrids](S3DIS/outputs_compare/area5_all_methods.png)

### Geometry vs network vs hybrid (Area 5, 67 rooms, storage_2 flagged REVIEW)

Mean IoU per room (stage-1 classes, same points for every method):

| | Floor | Ceiling | Wall | Door | Window |
|---|---|---|---|---|---|
| Geometry only | 0.93 | 0.86 | 0.63 | 0.04 | 0.03 |
| PointNet++ only | 0.97 | 0.91 | 0.70 | 0.27 | 0.41 |
| PointNet++ + geometry (hybrid) | 0.93 | 0.86 | 0.73 | 0.19 | 0.07 |
| RandLA-Net only | **0.97** | **0.92** | 0.74 | **0.38** | **0.48** |
| RandLA-Net + geometry (hybrid) | 0.93 | 0.86 | **0.75** | 0.27 | 0.08 |

IoU pooled over all points:

| | Floor | Ceiling | Wall | Door | Window |
|---|---|---|---|---|---|
| Geometry only | 0.94 | 0.82 | 0.67 | 0.04 | 0.03 |
| PointNet++ only | 0.97 | 0.88 | 0.74 | 0.29 | 0.58 |
| PointNet++ + geometry (hybrid) | 0.94 | 0.83 | 0.78 | 0.23 | 0.07 |
| RandLA-Net only | **0.97** | **0.90** | 0.77 | **0.35** | **0.60** |
| RandLA-Net + geometry (hybrid) | 0.94 | 0.83 | **0.78** | 0.28 | 0.08 |

Doors and windows as model elements (a predicted opening counts as found if its centre is within 60 cm of a ground-truth door or window):

| | Ground truth | Found | False detections |
|---|---|---|---|
| Geometry only | 177 | 108 | 17 |
| PointNet++ hybrid | 177 | 108 | 29 |
| RandLA-Net hybrid | 177 | 113 | 33 |

**What this shows.**

- **A better network lifts everything.** RandLA-Net beats PointNet++ on every class, alone and inside the hybrid.
- **Walls: the hybrid is best with both networks,** but the margin shrinks as the network gets stronger: +0.03 mean IoU over PointNet++ alone, +0.01 over RandLA-Net alone. With a strong network, the hybrid's main value is no longer accuracy but the output: clean planar walls with cut openings that open in Revit, which raw labelled points are not.
- **The hybrid fails badly in a few rooms,** mostly storage rooms and cluttered offices (e.g. storage_1: network 0.46, hybrid 0.30), where the geometry rejects or misplaces walls that the network labelled correctly.
- **Doors and windows: the networks see them, the hybrid loses most of it** (first run; fixed in hybrid v2 below). RandLA-Net labels door points at 0.38 IoU and window points at 0.48, but the step that turns them into rectangular openings finds only 5 more openings than geometry alone (113 against 108 of 177), with more false detections. This is the clearest thing to improve.
- **Floor and ceiling:** the hybrid stays at the geometry's level while the networks are better; the hybrid should take these labels from the network.

These are first-run results for both networks, recorded before any change based on Area 5.

## Fixing doors and windows (hybrid v2)

Everything in this section was decided on the **21 validation rooms** (held-back training rooms). Area 5 was run once at the end, with every choice frozen. RandLA-Net only.

**1. Find where they get lost.** `tools/diag_openings.py` follows every true door and window in the validation rooms through the hybrid and records the first step where it disappears. The network was not the problem: it labelled about 98% of door points correctly. The losses were in the geometry that comes after it:

| First step where a door/window is lost (validation rooms) | Doors | Windows |
|---|---|---|
| network did not label it | 2 | 0 |
| **no wall found near it** | **37** | **7** |
| no opening cut in the wall | 1 | 1 |
| opening cut, but its points sit off the wall plane | 7 | 0 |
| opening cut, but box or kind wrong | 0 | 2 |
| ok | 8 | 1 |

**2. Why there was no wall.** The hybrid fitted walls only to points the network calls *wall*. A closed door sits in the wall plane but is, correctly, called *door*, so it left a hole, and the wall was split into pieces at every door. The door then sat in a gap with no wall to be cut into. Hallways with many doors were hit hardest. Two smaller problems: doors left ajar stick 20–40 cm into the room, and windows sit 10–50 cm *behind* the inner wall face (recessed in thick outer walls), but only points within about 11 cm of the wall plane were being labelled.

**3. The fix (three changes, `tools/tune_openings.py`):**
- walls are fitted to points the network calls wall, door *or* window;
- door and window points are searched from 60 cm behind to 1 m in front of each wall (was ±35 cm);
- inside a cut opening, points the network calls door or window are labelled as such at any depth.

A safety rule meant to stop a lone door leaf becoming a wall (keep a plane only if 30% of it is network-*wall*) turned out to cause most of the remaining losses: `tools/why_no_wall.py` traced 25 of the 33 still missing back to it. Four versions of that rule were compared, and the simplest, **no rule**, did best:

| Validation rooms, pooled IoU | Wall | Door | Window | Found (of 66) | False detections |
|---|---|---|---|---|---|
| Hybrid, first run | 0.63 | 0.12 | 0.18 | 20 | 13 |
| v2 with the 30% rule | 0.64 | 0.41 | 0.20 | 27 | 21 |
| v2 with a door-leaf rule | 0.66 | 0.54 | 0.71 | 42 | 26 |
| **v2, no rule (chosen)** | **0.67** | **0.66** | **0.73** | **51** | 34 |

The geometry is not perfectly repeatable from run to run (the first-run hybrid moved by up to 0.05 wall IoU in single rooms and about 0.006 pooled between two runs), so differences of about 0.01 overall are noise. The door and window gains are far larger than that.

**4. One final run on Area 5** (`tools/final_area5.py`, 67 rooms, storage_2 flagged REVIEW):

![Area 5: geometry vs network vs hybrid vs hybrid v2](S3DIS/outputs_stage2_randlanet/final_v2/area5_final_comparison.png)

Mean IoU per room:

| | Floor | Ceiling | Wall | Door | Window |
|---|---|---|---|---|---|
| Geometry only | 0.93 | 0.86 | 0.63 | 0.04 | 0.03 |
| RandLA-Net only | **0.97** | **0.92** | 0.74 | 0.38 | 0.48 |
| Hybrid, first run | 0.93 | 0.86 | **0.75** | 0.27 | 0.08 |
| **Hybrid v2** | 0.93 | 0.86 | 0.74 | **0.43** | **0.57** |

IoU pooled over all points:

| | Floor | Ceiling | Wall | Door | Window |
|---|---|---|---|---|---|
| Geometry only | 0.94 | 0.82 | 0.67 | 0.04 | 0.03 |
| RandLA-Net only | **0.97** | **0.90** | 0.77 | 0.35 | **0.60** |
| Hybrid, first run | 0.94 | 0.83 | **0.78** | 0.28 | 0.08 |
| **Hybrid v2** | 0.94 | 0.82 | 0.77 | **0.41** | 0.56 |

Doors and windows as model elements:

| | Ground truth | Found | False detections |
|---|---|---|---|
| Geometry only | 177 | 108 | 17 |
| Hybrid, first run | 177 | 113 | 33 |
| **Hybrid v2** | 177 | **147** | 63 |

**What changed, and what it cost.**

- **Doors and windows now pass through to the model.** Hybrid v2 finds 147 of 177 doors and windows (83%, up from 64%), and on door and window points it now beats the network on its own per room (mean IoU 0.43 vs 0.38, and 0.57 vs 0.48; pooled over all points, windows are still slightly behind, 0.56 vs 0.60), while still producing a clean IFC model.
- **Walls held level** (0.75 → 0.74 mean, within run-to-run noise), but some rooms lost wall accuracy, e.g. office_9 (0.89 → 0.73) and office_34 (0.47 → 0.31): fitting walls to door points as well can pull a plane slightly off.
- **False detections nearly doubled** (33 → 63): about 70% of detected openings are real, against 77% before. Recall went up much more than precision went down, but this is the next thing to improve.
- **Not done yet:** floor and ceiling still come from the geometry, where the network is better; and v2 has been run with RandLA-Net only, not PointNet++.

The diagnostic and tuning scripts for hybrid v2 are in `tools/` (`diag_openings.py`, `tune_openings.py`, `why_no_wall.py`, `final_area5.py`); run them in order with `%run -i` after the RandLA-Net notebook has run up to section 8. The stage-1 functions are imported from `s2b_core.py`, which is generated from `scan_to_bim.py` by `tools/make_core.py`, so both stages run exactly the same geometry code. `tests/make_synthetic_areas.py` builds six small synthetic Areas for testing the whole notebook on a CPU (`S2_QUICK=1`).

## Run it

**Stage 1:** open `scan_to_bim.ipynb` in Google Colab and run the cells top to bottom. The first run downloads S3DIS (Aligned Version, about 4 GB) from a mirror, keeps a copy in your Drive, and unzips only Area_1. Every threshold is in one settings cell, in metres.

**Stage 2:** open `scan_to_bim_stage2.ipynb` (PointNet++) or `scan_to_bim_stage2_randlanet.ipynb` (RandLA-Net) in Colab with a **T4 GPU** runtime and run all; the only difference between them is the `MODEL` setting. Once both have run, section 11 prints and plots the combined comparison. The first session unzips all six Areas and caches them at 4 cm in your Drive (about 30 minutes). Training saves a checkpoint to Drive after every epoch, so after a disconnect, running all again continues where it stopped.

To test without S3DIS:

```bash
python tests/make_synthetic_room.py tests/data
S3DIS_ROOT=tests/data S3DIS_AREA=Area_T S3DIS_ROOM=testRoom_1 OUT_DIR=tests/out python scan_to_bim.py

python tests/make_synthetic_areas.py tests/data_areas
S3DIS_ROOT=tests/data_areas S2_QUICK=1 S2_WORK=tests/s2_work python scan_to_bim_stage2.py
S3DIS_ROOT=tests/data_areas S2_QUICK=1 S2_MODEL=randlanet S2_WORK=tests/s2_work python scan_to_bim_stage2.py
```

## Known limitations

- **Closed doors are not detected by geometry alone.** The leaf sits almost in the wall plane, so it looks like wall. Hybrid v2 finds most of them through the network, but with more false detections (63 in Area 5).
- **Wall thickness is assumed (20 cm),** because an interior scan sees only one face.
- **One room at a time.** Shared walls between rooms are not joined.
- **Walls must be vertical planes, and floors and ceilings flat.**
- **Window detection by geometry relies on glass being sparse in the scan.**
- **Thresholds were set by hand** on Area 1, then frozen before testing on Area 5.
- **A room boundary with no wall** (an open side or a glass partition, e.g. Area 1 conferenceRoom_2) can produce false walls from surfaces beyond it.

## Roadmap

- ~~Improve the hybrid's door and window steps~~ (done: hybrid v2).
- **Reduce false door/window detections, take floor and ceiling from the network,** and find out why the hybrid fails in storage rooms; tuned on the validation rooms, then a final Area 5 run for both networks.
- **Train longer** (the RandLA-Net paper uses 100 epochs; this used 30).
- **Stage 3:** capture a real room with a phone (photogrammetry), run the pipeline, and check dimensions against tape measurements.

Earlier exploration notebooks (PointNet on a single room) are kept in `archive/`.

## Data citation

Armeni, I. et al. *3D Semantic Parsing of Large-Scale Indoor Spaces.* CVPR 2016.
