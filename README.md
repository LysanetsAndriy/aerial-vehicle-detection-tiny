# Aerial vehicle detection with a tiny model (< 500k parameters)

## 1. Data

Four Pexels clips were used for training and two for evaluation:

| Role | Pexels video | Scene | Resolution | Frames used |
|---|---|---|---|---|
| train A | 8968356 | highway interchange, top-down, high | 1920×1080 | 57 |
| train B | 5382494 | town road to the horizon, oblique | 3840×2160 | 93 |
| train C | 8457857 | forest highway, oblique | 3840×2160 | 51 |
| train D | 3405804 | urban intersection, top-down | 3840×2160 | 73 |
| eval (official) | 32179597 | city road, low flight, portrait | 2160×3840 | 152 |
| **eval (added)** | **12753259** | **busy highway, oblique** | 3840×2160 | 106 |

The official eval clip is filmed from low height, so all its vehicles are about 25 m away. A detector that
is only tested there would tell nothing about far vehicles, so a second eval clip was added: a busy highway
seen at an angle, with 4,546 vehicle boxes at 200–400 m. Both eval clips were kept out of every decision
about the model.

Frames were taken at 3 per second from the training clips and 5 per second from the eval clips. Neighbouring
frames at 30 fps are almost the same, so more frames would mostly add labelling time. Fewer frames do not work
either: below ~3 fps the cars move too far between frames for the tracking used in labelling (section 2).

**How far away is a vehicle?** An object looks smaller the farther away it is, so the distance can be
estimated from the box size:

**distance = focal length (px) × 1.8 m / box short side (px)**

- **1.8 m is the width of a typical car.** Width is used because in oblique views the car length looks
  shorter than it is. Other vehicles get a wrong distance: a truck (2.5 m wide) looks ~30% nearer, and a
  motorcycle looks ~2× farther.
- **The focal length is assumed**, because the videos carry no camera data. Most consumer drones have a
  24 mm-equivalent lens, which gives a horizontal field of view of about 74°. With 75°, the focal length
  is ≈ 2,500 px for a 3840 px wide frame.

Diagonal cars have wider boxes and look nearer, so the bands are approximate (about ±20%). The training
clips have 8,105 boxes at 0–200 m and 3,043 at 200–400 m.

## 2. Labels

The class `vehicle` covers cars, trucks, buses, vans and motorcycles with riders, moving or parked, also
when partly visible. A truck with its trailer is one box; bicycles are not included.

**Which model makes the first labels?** To choose fairly, 16 training frames were labelled by hand as a
reference (659 vehicles), and four models were compared on them with the same settings:

| Model | SAM 3 | OWLv2 | Grounding DINO | YOLO26x (COCO) |
|---|---|---|---|---|
| AP@0.5 on the reference | **0.946** | 0.827 | 0.804 | 0.640 |

SAM 3 was clearly best, so it labelled all frames, with the text prompts car, truck, bus, van and motorcycle
and a score threshold of 0.55. For this it was made 3.5× faster with identical output, by processing the
image once per tile instead of once per prompt.

**Cleaning with tracking.** Even a good model misses a car in one frame and finds it again in the next.
Linking the boxes over time (ByteTrack) fixes much of this. If a car is found before and after a gap, the
missing boxes are filled in between, which added about 5% of all boxes. A box that appears in only one frame
is often false, so it is flagged for a human check. On the reference frames, tracking raised the share of
small vehicles found from 0.86 to 0.88, at a small cost in precision (0.933 → 0.923).

**The human check.** The flagged boxes were then checked in CVAT:
- in the training clips, all flagged boxes, plus any other errors that were visible (64 frames, 40 min),
- in the eval clips, only the flagged boxes (45 frames, 12 min). Checking all ~19,000 eval boxes by hand
  was not possible.

A box that SAM 3 never found is never flagged, so this check cannot show what is still missing. To measure
that, 3 random frames per eval clip were corrected completely (6 frames, 15 min). In total:

| Corrections | Kept | Removed | Added | Fixed |
|---|---|---|---|---|
| training clips | 3,707 | 176 | 78 | 26 |
| eval clips | 9,083 | 93 | 11 | 10 |
| eval audit (6 frames) | 786 | 33 | 109 | 14 |
| **total** | | **≈ 300** | **≈ 200** | **≈ 50** |

The audit shows that the eval labels cover 88% of vehicles, and 96% of the boxes are correct. The missing
ones are mostly parked vehicles far in the background of the added clip. When the detector finds such a
vehicle, it is counted as a false alarm, so the measured precision is somewhat too low.

## 3. Training

**The model.** Starting point is YOLO26n (2.5 M parameters), which is 5× over the limit. YOLO looks at the
image at several scales: fine grids find small objects, coarse grids find large ones. Since most vehicles
here are small, the model was cut down where it matters least:
- the coarsest scale, meant for objects over ~100 px, was removed,
- a finer scale (4 px per grid cell) was added, so that a 10–15 px far car covers several cells,
- the deep layers were made narrower (at most 80 channels), and there is one class.

The result has **429,730 parameters**. Its first layers start from COCO-pretrained YOLO26n weights; the rest
(~90%) is trained from zero.

**Training images.** The model takes 640×640 images, but a frame is up to 3840×2160. Shrinking a frame to
640 px would turn a 15 px far car into 2–3 px. So every frame was cut into 640×640 tiles at full size, where
far cars keep all their pixels. Near vehicles, however, can be up to 800 px long and do not fit into a tile,
so each frame was also shrunk 3× and tiled again. When the detector runs, it works the same way: for a 4K
frame, the one model runs on 32 full-size and 6 shrunk tiles in one batch, and the boxes are merged.

**Validation and training.** The last 20% of each training clip, with 1 s left out before it, is the
validation set. A random split would put near-copies of training frames into validation. The model was
trained for 30 epochs (about 30 min on a T4 GPU), with flips, ±30% zoom, mosaic and colour changes.
On validation it reaches **mAP@0.5 0.813**, still rising slowly at the end. The confidence threshold was
set to **0.55**, the best F1 on validation (82% of vehicles found, 86% precision). A 4K frame takes 0.35 s
on a T4.

## 4. Eval setup

All numbers are on the two eval clips at 5 frames per second, with the threshold from validation.
- In each frame, detections and labels are paired (best score first). A detection that overlaps a label
  with IoU ≥ 0.5 is a **TP**; a detection with no such label is a **false alarm (FP)**; a label with no
  detection is a **miss (FN)**.
- A label belongs to the band of its estimated distance. A false alarm is placed by the size of its own
  box, as if it were a car.
- **Detection rate** = TP / (TP + FN) is the share of vehicles found; **precision** = TP / (TP + FP) is the
  share of detections that are real vehicles.
- **False alarms per minute** = FP × 60 × 5 / N_frames, where 5 is the number of frames per second.
- **Time to first detection:** each vehicle is followed as one track from the label tracking. The clock starts
  in the first frame where the vehicle appears in a band, and stops when the detector first finds it there.
  0 s means it was found in that very first frame.
- **mAP@0.5:** over both bands, using all detections.

## 5. Results

| Metric | official clip, 0–200 m | added clip, 0–200 m | added clip, 200–400 m |
|---|---|---|---|
| Vehicle boxes in labels | 435 | 14,262 | 4,546 |
| **Detection rate** | **0.81** | **0.36** | **0.18** |
| **Precision** | **0.27** | **0.67** | **0.73** |
| **False alarms / min** | **1,830** | **7,183** | **883** |
| **Time to first detection:** found within 1 s | **93%** | **36%** | **17%** |
| never found | 0% | 46% | 73% |
| mean time, vehicles found | 0.2 s | 1.6 s | 1.7 s |

**mAP@0.5:** 0.51 on the official clip, 0.41 on the added clip, 0.38 on both together.

On the official clip the detector finds most of the near cars, and finds them at once. But it also fires on
small road objects (road studs, signs, drain covers). With only a few cars per frame, that makes precision low.
The official clip has no vehicles at 200–400 m, yet 668 of these false alarms fall into that band, because
the size formula places a small box far away.

On the added clip the picture is very different, and it is clearer when the detection rate is plotted against distance:

![Detection rate by distance](results/detection_by_distance.png)

On held-out frames of the training clips, the detector finds 80–90% of vehicles up to ~250 m. On the added
clip it finds less than half even up close, so distance is not the main problem. The frame below shows
why: cars on the highway are found (green), but the parking lots full of trailers and rows of parked trucks
are mostly missed (red). Nothing like these scenes is in the four training clips. Long trucks also tend to be
split into parts: the detector puts a small box on one part (yellow), which counts as a false alarm plus a miss.

![Example frame from the added eval clip](results/frames/eval_far_t010.6.jpg)
*Green: found · red: missed · yellow: false alarm. More frames in `results/frames/`, demo videos in `results/`.*

For real use, the false-alarm rate is far too high, and half of the vehicles in the added clip are never found.

## 6. What next

The biggest gain would come from **more varied training clips**: parking lots, trucks and trailers, more
oblique views. Next, **filtering over time** (keeping a detection only if it appears in 2 of 3 frames)
should remove many of the flickering false alarms, at the cost of a slightly later first detection. The model
itself could gain from **longer training** and from **distillation** (a large model teaching the small one).
For a drone board, **38 tiles per 4K frame** is a lot. Tiling only the far part of the image, near the
horizon, would cut this. Finally, a **larger label audit** would make the label-quality numbers more precise.

---
**Code:** three Jupyter notebooks, which download the videos themselves. How to run them: `docs/how_to_run.md`.
- `colab_pipeline.ipynb` (Colab, T4): frames, model comparison, SAM 3 labels, dataset, training, predictions.
- `label_tracking.ipynb` (CPU): tracking, CVAT tasks, applying the corrections, audit.
- `evaluate.ipynb` (CPU): threshold, metrics, plots, example frames, demo videos.

**Data:** `data/labels/final/` holds the final labels. The other folders in `data/` are the in-between files
(raw SAM 3 boxes, tracked boxes, the CVAT corrections and the predictions), so each notebook can run without
repeating the GPU steps. **Weights:** `weights/best.pt`. **Side experiments:** `docs/experiments.md`.
**AI:** Claude (Claude Code) helped with planning, code and drafting this README. All decisions and all label
checking were done by the author.
