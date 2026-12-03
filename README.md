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
| **Stage 2: hybrid (network + geometry)** | **0.73** | **0.78** |

The hybrid beats both of its parts on walls, and unlike the network alone, it still produces a clean IFC model.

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

`scan_to_bim_stage2.ipynb` trains a **PointNet++** segmentation network (written out in plain PyTorch, about 1 million parameters) on S3DIS Areas 1, 2, 3, 4 and 6, and tests on Area 5, the standard split. Every 10th training room (21 rooms) was held back for validation and used to pick the best checkpoint, so Area 5 was not used to choose anything. Training: 30 epochs of 500 batches of 16 blocks (1.5 m × 1.5 m columns, 4,096 points each, 4 cm sampling), about 2 hours on a free Colab T4 GPU.

It then compares three approaches on exactly the same points of every Area 5 room:

1. **Baseline:** stage 1, geometry only, with the frozen settings.
2. **Network only:** the class the network predicts for each point.
3. **Hybrid:** the network's labels feed the stage-1 geometry. Walls are fitted only to points the network calls wall, floor and ceiling heights come from its floor and ceiling points, and doors and windows are taken from clusters of points the network calls door or window next to a wall. The output is still a clean IFC model.

### Network alone: standard S3DIS scores (Area 5, 13 classes, pooled over all points)

**Overall accuracy 0.82, mIoU 0.54.**

| ceiling | floor | wall | beam | column | window | door | table | chair | sofa | bookcase | board | clutter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.87 | 0.97 | 0.73 | 0.00 | 0.13 | 0.57 | 0.29 | 0.67 | 0.75 | 0.46 | 0.61 | 0.55 | 0.42 |

Best validation mIoU was 0.70, reached at the last epoch (30), so longer training would probably help. These numbers are for a compact model trained briefly on a free GPU and are not meant to compete with state-of-the-art architectures.

### Geometry vs network vs hybrid (Area 5, 67 rooms, storage_2 flagged REVIEW)

![IoU on Area 5: geometry vs network vs hybrid](S3DIS/outputs_stage2/area5_comparison.png)

Mean IoU per room:

| | Floor | Ceiling | Wall | Door | Window |
|---|---|---|---|---|---|
| Baseline (geometry) | 0.93 | 0.86 | 0.63 | 0.04 | 0.03 |
| Network only | **0.97** | **0.91** | 0.70 | **0.27** | **0.41** |
| Hybrid | 0.93 | 0.86 | **0.73** | 0.19 | 0.07 |

IoU pooled over all points:

| | Floor | Ceiling | Wall | Door | Window |
|---|---|---|---|---|---|
| Baseline (geometry) | 0.94 | 0.82 | 0.67 | 0.04 | 0.03 |
| Network only | **0.97** | **0.88** | 0.74 | **0.29** | **0.58** |
| Hybrid | 0.94 | 0.83 | **0.78** | 0.23 | 0.07 |

Doors and windows as model elements (a predicted opening counts as found if its centre is within 60 cm of a ground-truth door or window):

| | Ground truth | Found | False detections |
|---|---|---|---|
| Baseline (geometry) | 177 | 108 | 17 |
| Hybrid | 177 | 108 | 29 |

**What this shows.**

- **Walls: the hybrid is best.** The network decides which points belong to walls, and the geometry turns them into clean planes. Together they beat both the geometric baseline (+0.10 mean IoU) and the network alone (+0.03).
- **Doors and windows: the network sees them, but the hybrid loses most of it.** The network labels door points (0.27 IoU) and window points (0.41) far better than geometry, but the step that turns those points into rectangular openings in the walls does not yet use that information well: it finds the same number of openings as geometry alone, with more false detections. This is the main thing to improve.
- **Floor and ceiling:** the hybrid stays at the geometry's level, while the network alone is better (0.97 / 0.91). The hybrid should take these labels from the network directly.

These are first-run results, recorded before any change based on Area 5. Improvements to the door, window, floor and ceiling steps will be tuned on the 21 validation rooms, not on Area 5, and Area 5 will be run once more at the end.

The stage-1 functions are imported from `s2b_core.py`, which is generated from `scan_to_bim.py` by `tools/make_core.py`, so both stages run exactly the same geometry code. `tests/make_synthetic_areas.py` builds six small synthetic Areas for testing the whole notebook on a CPU (`S2_QUICK=1`).

## Run it

**Stage 1:** open `scan_to_bim.ipynb` in Google Colab and run the cells top to bottom. The first run downloads S3DIS (Aligned Version, about 4 GB) from a mirror, keeps a copy in your Drive, and unzips only Area_1. Every threshold is in one settings cell, in metres.

**Stage 2:** open `scan_to_bim_stage2.ipynb` in Colab with a **T4 GPU** runtime and run all. The first session unzips all six Areas and caches them at 4 cm in your Drive (about 30 minutes). Training saves a checkpoint to Drive after every epoch, so after a disconnect, running all again continues where it stopped.

To test without S3DIS:

```bash
python tests/make_synthetic_room.py tests/data
S3DIS_ROOT=tests/data S3DIS_AREA=Area_T S3DIS_ROOM=testRoom_1 OUT_DIR=tests/out python scan_to_bim.py

python tests/make_synthetic_areas.py tests/data_areas
S3DIS_ROOT=tests/data_areas S2_QUICK=1 S2_WORK=tests/s2_work python scan_to_bim_stage2.py
```

## Known limitations

- **Closed doors are not detected by geometry alone.** The leaf sits almost in the wall plane, so it looks like wall. Stage 2's network labels door points, but turning them into openings is not yet reliable.
- **Wall thickness is assumed (20 cm),** because an interior scan sees only one face.
- **One room at a time.** Shared walls between rooms are not joined.
- **Walls must be vertical planes, and floors and ceilings flat.**
- **Window detection by geometry relies on glass being sparse in the scan.**
- **Thresholds were set by hand** on Area 1, then frozen before testing on Area 5.
- **A room boundary with no wall** (an open side or a glass partition, e.g. Area 1 conferenceRoom_2) can produce false walls from surfaces beyond it.

## Roadmap

- **Improve the hybrid's door, window, floor and ceiling steps,** tuned on the validation rooms, then a final Area 5 run.
- **Add RandLA-Net** as a second network in the same hybrid, for a three-way comparison.
- **Stage 3:** capture a real room with a phone (photogrammetry), run the pipeline, and check dimensions against tape measurements.

Earlier exploration notebooks (PointNet on a single room) are kept in `archive/`.

## Data citation

Armeni, I. et al. *3D Semantic Parsing of Large-Scale Indoor Spaces.* CVPR 2016.
