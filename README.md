# Aerial vehicle detection with a tiny model (< 500k parameters)

## 1. Data

| Role | Pexels video | Scene | Resolution | Frames used |
|---|---|---|---|---|
| train A | 8968356 | highway interchange, top-down, high | 1920×1080 | 57 |
| train B | 5382494 | town road to the horizon, oblique | 3840×2160 | 93 |
| train C | 8457857 | forest highway, oblique | 3840×2160 | 51 |
| train D | 3405804 | urban intersection, top-down | 3840×2160 | 73 |
| eval (official) | 32179597 | city road, low flight, portrait | 2160×3840 | 152 |
| **eval (added)** | **12753259** | **busy highway, oblique** | 3840×2160 | 106 |

**Second eval clip.** In the official eval clip the drone flies low and all vehicles are about 25 m away,
so the 200–400 m band would be empty. Pexels 12753259 was added as a second eval clip. It has 4,546
vehicle boxes at 200–400 m. Both eval clips were kept out of every decision about the model.

**Frames** were taken at 3 per second for training and 5 per second for eval. Neighbouring frames at 30 fps
are almost the same, so more frames add labelling time but little information. At lower rates the label
tracking (section 2) stops working, because cars move too far between frames.

**Distance from box size.** An object looks smaller the farther away it is, so
**distance = focal length (px) × 1.8 m / box short side (px)**.
- **1.8 m is the width of a typical car.** Width is used because in oblique views the length is shortened.
  Other vehicle types get a wrong distance: a truck (2.5 m wide) looks ~30% nearer, a motorcycle ~2× farther.
- **Focal length:** the videos have no camera data. Most consumer drones have a 24 mm-equivalent lens,
  which is ≈ 74° horizontal field of view. With 75°, the focal length is ≈ 2,500 px for a 3840 px wide frame.
- A diagonal car has a wider box than its real width, so it looks nearer. Overall, the bands are approximate (about ±20%).

Training clips have 8,105 boxes at 0–200 m and 3,043 at 200–400 m. Per-clip numbers: `docs/experiments.md`.

## 2. Labels

**Class `vehicle`:** car, truck, bus, van, motorcycle with rider; moving or parked; also partly visible.
A truck with its trailer is one box. Bicycles are not included.

**Choosing the labelling model.** 16 training frames were labelled as a reference: the boxes of all
candidate models were merged and corrected by hand (659 vehicles). All four models ran with the same
settings (1280 px tiles plus the whole frame), without tuning each one.

| Model | SAM 3 | OWLv2 | Grounding DINO | YOLO26x (COCO) |
|---|---|---|---|---|
| AP@0.5 on the reference | **0.946** | 0.827 | 0.804 | 0.640 |

SAM 3 was used with the text prompts car, truck, bus, van and motorcycle, and a score threshold of 0.55
(recall 0.91, precision 0.94). Once it was chosen, it was made 3.5× faster with identical output: the
image is encoded once per tile instead of once per prompt.

**Cleaning with tracking.** A model working frame by frame often misses a car in one frame and finds it
in the next. So the boxes were linked over time with ByteTrack:
- If a car is found before and after a gap, the missing boxes are filled in between. That added about 5%
  of all boxes.
- A box that appears in only one frame is often false, so it was flagged for a human check.

On the reference frames this raised recall for small vehicles from 0.859 to 0.884, with precision going
from 0.933 to 0.923.

**Human check in CVAT.**
- **Training clips:** all flagged boxes, and any other visible errors, were fixed (64 frames, 40 min).
- **Eval clips:** only the flagged boxes were checked (45 frames, 12 min). Checking all ~19,000 eval boxes was
  not possible in the time.
- **Audit:** to measure what is left, every box was corrected in 3 random frames per eval clip
  (6 frames, 15 min). Random frames give an estimate that does not depend on which frames were picked.

| Corrections | Kept | Removed | Added | Fixed |
|---|---|---|---|---|
| training clips | 3,707 | 176 | 78 | 26 |
| eval clips | 9,083 | 93 | 11 | 10 |
| eval audit (6 frames) | 786 | 33 | 109 | 14 |
| **total** | | **≈ 300** | **≈ 200** | **≈ 50** |

**Quality of the eval labels (audit, 909 vehicles):** 88% of vehicles have a box, and 96% of boxes are correct.
The unlabelled ones are mostly parked vehicles far in the background of the added clip. Detections of such
vehicles are counted as false alarms, so the measured precision is somewhat too low.

## 3. Training

**Model: 429,730 parameters**, cut down from YOLO26n (2.5 M). YOLO looks at the image at several scales:
fine grids find small objects, coarse grids find large ones. The changes:
- **The coarsest scale was removed.** It is for objects over ~100 px and holds many parameters.
- **A finer scale (4 px per cell) was added**, so that a 10–15 px far car covers several cells.
- **The deep layers were made narrower** (at most 80 channels), and the model has one class.

The first layers start from COCO-pretrained YOLO26n weights; the rest (~90%) is trained from zero.

**Training images.** The model takes 640×640 images, but a frame is up to 3840×2160. Shrinking a frame to
640 px would turn a 15 px far car into 2–3 px. So every frame was:
1. **Cut into 640×640 tiles at full size:** far cars keep all their pixels.
2. **Shrunk 3× and then cut into tiles:** near vehicles, up to 800 px long, become ~260 px and fit into a tile.

When the detector runs, each frame is split the same way. The one model runs on every tile: 32 full-size
tiles plus 6 shrunk ones for a 4K frame, all in one batch. The boxes from all tiles are then merged, and
duplicates are removed.

**Validation set:** the last 20% of each training clip, with 1 s left out before it. A random split would
put near-copies of training frames into validation. The checkpoint and the confidence threshold were
chosen on this set only.

**Augmentation:** horizontal and vertical flips, random zoom ±30%, mosaic, colour changes.

**Run:** 30 epochs, batch 32, about 30 min on a T4 GPU.
- **Validation mAP@0.5: 0.813.** It was still rising slowly at the last epoch.
- **Confidence threshold: 0.55**, the best F1 on validation (detection rate 0.82, precision 0.86).
- **Speed:** 0.35 s per 4K frame on a T4 (38 tiles).

## 4. Eval setup

All numbers are on the two eval clips at 5 frames per second, with the threshold 0.55 from validation.

- **TP, FP, FN:** in each frame, detections and labels are paired (best score first).
  - **TP:** a detection that overlaps a label with IoU ≥ 0.5.
  - **FP (false alarm):** a detection with no such label.
  - **FN (miss):** a label with no detection.
- **Band:** a label is placed in 0–200 m or 200–400 m by its estimated distance (section 1). A false alarm
  is placed by the size of its own box, as if it were a car.
- **Detection rate** = TP / (TP + FN): the share of vehicles that were found.
  **Precision** = TP / (TP + FP): the share of detections that are real vehicles.
- **False alarms per minute of video** = FP × 60 × 5 / N_frames. The factor 5 is there because the frames
  are 5 per second, not 1.
- **Time to first detection:** each vehicle is followed through the clip as one track from the label
  tracking. For each vehicle and band, it is the time from the first frame where the vehicle appears in that band
  to the first frame where the detector finds it there. A vehicle visible from the start of the clip starts
  at 0 s. Vehicles that are never found are counted separately.
- **mAP@0.5:** the area under the precision–recall curve over all scores, for both bands together.

## 5. Results

| Metric | official clip, 0–200 m | added clip, 0–200 m | added clip, 200–400 m |
|---|---|---|---|
| Vehicle boxes in labels | 435 | 14,262 | 4,546 |
| **Detection rate** | **0.81** | **0.36** | **0.18** |
| **Precision** | **0.27** | **0.67** | **0.73** |
| **False alarms / min** | **1,830** | **7,183** | **883** |
| **Time to first detection**, median / mean | **0.0 / 0.2 s** | **0.0 / 1.6 s** | **0.2 / 1.7 s** |
| Vehicles never detected | 0 of 15 | 219 of 471 | 235 of 323 |

**mAP@0.5:** 0.51 on the official clip, 0.41 on the added clip, 0.38 on both together.
The official clip has no vehicles at 200–400 m. Its 668 false alarms in that band are small boxes on road
objects, which the size formula places far away.

**Example frames:** `results/frames/`. **Demo videos:** `results/demo_eval_*.mp4`.
Colours: green = found, red = missed, yellow = false alarm.

**What goes wrong:**
1. **New scene, not box size.** On validation, 74–91% of vehicles are found at every size. On the added clip
   it is 24–37% at every size (table in `docs/experiments.md`). Highway cars are found well, but parking
   lots with trailers, rows of parked trucks and dense groups of cars are mostly missed. Nothing like this
   is in the four training clips.
2. **Big vehicles are split into parts.** A long truck or a near car is often found as one or two boxes on
   a part of it. That counts as false alarms plus a miss.
3. **Small false alarms on road objects** (road studs, signs, drain covers). In the official clip there are
   few cars per frame, so precision is low even though most cars are found.

For real use, the false-alarm rate is far too high, and about half of the vehicles in the added clip are never found.

## 6. What next
- **More varied training clips:** parking lots, trucks and trailers, oblique views. This is the biggest gap.
- **Filtering over time:** keep a detection only if it appears in 2 of 3 frames. This should cut the
  flickering false alarms, at the cost of a slightly later first detection.
- **Longer training**, and **distillation** (a big model teaching the small one).
- **Lighter layers** (depthwise-separable convolutions), to fit more channels under 500k parameters.
- **Fewer tiles per frame for the drone board:** 38 model runs per 4K frame is a lot. Options are tiling
  only the far part of the image (near the horizon) or a lower camera resolution.
- **Blur and compression noise in augmentation.**
- **A larger label audit.**

---
**Code** (Jupyter notebooks; they download the videos themselves). **How to run:** `docs/how_to_run.md`.
- `colab_pipeline.ipynb` (Colab, T4): frames, model comparison, SAM 3 labels, dataset, training, predictions.
- `label_tracking.ipynb` (CPU): tracking, CVAT tasks, applying the corrections, audit.
- `evaluate.ipynb` (CPU): threshold, metrics, example frames, demo videos.

**Data:** `data/labels/final/` holds the final labels. The other folders in `data/` are the in-between files
(raw SAM 3 boxes, tracked boxes, the CVAT exports with the corrections, and the predictions), so each
notebook can run without repeating the GPU steps.

**Weights:** `weights/best.pt`.
**Side experiments and extra tables:** `docs/experiments.md`.
**AI:** Claude (Claude Code) helped with planning, code and drafting this README. All decisions and all
label checking were done by the author.
