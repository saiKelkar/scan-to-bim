# Scan-to-BIM: from an indoor point cloud to an IFC model

A classical (no deep learning) pipeline that turns one scanned room into a simple BIM model, and measures how well it did against ground truth.

**Input:** one room from the [S3DIS dataset](http://buildingparser.stanford.edu/dataset.html) (Stanford Large-Scale 3D Indoor Spaces).
**Output:** an IFC4 file with the floor slab, walls, and door and window openings, plus evaluation figures and metrics.

![IFC model exported from S3DIS Area 5, office_39](S3DIS/outputs_Area_5/ifc_office_39.png)

## What it does

1. **Load and clean.** Voxel downsampling (3 cm), statistical outlier removal, surface normals.
2. **Floor and ceiling.** Height histogram of horizontal surfaces.
3. **Walls.** Iterative RANSAC on vertical points, then three checks that reject what is not a wall:
   - too short or too low to be a wall;
   - **vertical surface behind it**, which is how a bookcase front is told apart from a real wall;
   - **lies behind another wall**, which removes corridor walls seen through an open door.

   Pieces of the same wall are merged, and wall ends are snapped to clean corners.
4. **Openings.** Each wall is flattened to an elevation grid, and empty rectangular regions become candidate openings, classified as door, window or opening.
![Window (blue) and door (red) cut into the walls, S3DIS Area 5, WC_1](S3DIS/outputs_Area_5/ifc_WC_1.png)
   A gap can also be wall the scanner never saw because furniture was in front. If furniture covers more than 30% of a gap, it is marked **UNCERTAIN** instead of being called an opening, and it is left out of the IFC. Points seen *through* a gap are recorded as evidence that it is a real opening.
5. **Evaluation against S3DIS labels.** Per-class IoU, precision, recall and confusion matrix (floor, ceiling, wall, door, window, other), plus floor and ceiling height error, wall count, and door and window matching.
6. **IFC export.** IfcWall, IfcSlab, IfcOpeningElement (voiding the wall), IfcDoor and IfcWindow, via IfcOpenShell. The file passes IfcOpenShell's schema validation.

## Results

**Headline: on S3DIS Area 5, which was never used for tuning, wall IoU is 0.63 (mean), floor 0.93 and ceiling 0.86 (median 0.93), across 67 rooms.**

| Data | Role | Rooms | Floor IoU | Ceiling IoU | Wall IoU (mean / median) | Door IoU | Flagged REVIEW |
|---|---|---|---|---|---|---|---|
| **S3DIS Area 5** | **held-out test** | 67 of 68 | **0.93** | **0.86** (median 0.93) | **0.63 / 0.63** | 0.04 | storage_2 |
| S3DIS Area 1 | development (settings tuned here) | 43 of 44 | 0.91 | 0.91 | 0.60 / 0.63 | 0.01 | hallway_8 (stairwell) |
| Synthetic test room | unit test | 1 | 0.97 | 0.98 | 0.87 | — | — |

**Wall IoU by room type, Area 5:** hallways 0.81 (15 rooms), pantry 0.88, WC 0.71, lobby 0.72, conference rooms 0.59, offices 0.56 (42 rooms), storage rooms 0.52.

**How the settings were chosen.** All thresholds were set on Area 1 by looking at the worst rooms and fixing clear failures. Three changes were made: walls visible only above furniture are accepted if they reach the ceiling; pieces of a confirmed wall on the far side of a doorway are joined to it; and rooms with surfaces below the floor (stairwells) are flagged REVIEW instead of being scored. The settings were then frozen (`frozen_params.json`) and the pipeline was run once on Area 5. Area 5 scored slightly *higher* than Area 1, so the rules were not over-fitted to the rooms they were tuned on.

**What the numbers mean.** Hallways score well because they are long, uncluttered planes. Offices and storage rooms score lowest because furniture hides most of the wall, and because objects mounted on walls (whiteboards, pin boards) sit in the wall plane: the pipeline calls them wall, while S3DIS labels them *board* or *clutter*. For a BIM model that is arguably the right answer, but it lowers IoU. Doors are almost never found, because most S3DIS doors are closed or ajar and look like wall; that is the main motivation for stage 2.

The synthetic room (`tests/make_synthetic_room.py`) is written in the exact S3DIS file format, with an open doorway, a closed door, a window, a bookcase and board against a wall, furniture and scanner noise. It tests that every step works, and the same room rotated by 27° gives the same walls and openings (wall IoU 0.89).

## Run it

Open `scan_to_bim.ipynb` in Google Colab. Run the cells top to bottom. The first run downloads S3DIS (Aligned Version, about 4 GB) from a mirror, keeps a copy in your Drive, and unzips only Area_1. Every threshold is in one settings cell, in metres.

To test without S3DIS:

```bash
python tests/make_synthetic_room.py tests/data
S3DIS_ROOT=tests/data S3DIS_AREA=Area_T S3DIS_ROOM=testRoom_1 OUT_DIR=tests/out python scan_to_bim.py
```

## Known limitations

- **Closed doors are not detected.** The leaf sits almost in the wall plane, so it looks like wall.
- **Wall thickness is assumed (20 cm),** because an interior scan sees only one face.
- **One room at a time.** Shared walls between rooms are not joined.
- **Walls must be vertical planes, and floors and ceilings flat.**
- **Window detection relies on glass being sparse in the scan.**
- **Thresholds were set by hand** on Area 1, then frozen before testing on Area 5.
- **A room boundary with no wall** (an open side or a glass partition, e.g. Area 1 conferenceRoom_2) can produce false walls from surfaces beyond it.

## Roadmap

- **Stage 2:** a learned segmentation model (RandLA-Net via Open3D-ML) as input to the same geometry and IFC steps, compared against this baseline.
- **Stage 3:** capture a real room with a phone (photogrammetry), run the pipeline, and check dimensions against tape measurements.

Earlier exploration notebooks (PointNet on a single room) are kept in `archive/`.

## Data citation

Armeni, I. et al. *3D Semantic Parsing of Large-Scale Indoor Spaces.* CVPR 2016.
