# Side experiments and extra tables

Details behind the short statements in the README.

## 1. Labelling-model comparison (16 reference frames, 659 vehicles)

The reference boxes were made by merging the boxes of all four models and correcting them by hand in CVAT
(≈ 37 min). All models used the same setup: 1280 px tiles with 256 px overlap, plus one pass over the whole frame.

| Model | AP@0.5 |
|---|---|
| SAM 3 (prompts: car, truck, bus, van, motorcycle) | 0.946 |
| OWLv2 | 0.827 |
| Grounding DINO | 0.804 |
| YOLO26x (COCO) | 0.640 |

- SAM 3 at score threshold 0.55: recall 0.91, precision 0.94.
- SAM 3 kept the best rank at IoU 0.3, 0.5 and 0.7.
- The 1280 px tiles are not ideal for YOLO26x, which works best at 640 px. It was not re-tested because it
  was far behind.

**SAM 3 tile size:**

| Tile | Recall, small vehicles | False boxes | AP@0.5 | Seconds per frame (T4) |
|---|---|---|---|---|
| **1280 px (kept)** | 0.875 | 40 | 0.946 | 5.6 |
| 960 px | 0.917 | 73 | 0.947 | 11.5 |
| 640 px | 0.917 | 50 | 0.954 | 23.5 |

**SAM 3 speed-up:** the image is encoded once per tile and reused for all five prompts, and the text
prompts are encoded once. On a test tile the boxes were identical (44 of 44), and it ran 3.5× faster.

## 2. Label tracking

Checked on 14 of the 16 reference frames. The other 2 come after the last frame sampled at 3 fps.

| Labels | Recall | Recall, small vehicles | Precision | False boxes |
|---|---|---|---|---|
| SAM 3 only (score ≥ 0.55) | 0.913 | 0.859 | 0.933 | 39 |
| SAM 3 + ByteTrack + gap filling | 0.923 | 0.884 | 0.923 | 46 |

- **ByteTrack settings:** box buffer 2.0. Boxes with a score of 0.3–0.55 are used only to continue a track.
  A track needs at least 2 confident boxes. Filled boxes that overlap a real box (IoU > 0.1) are dropped.
- **BoT-SORT with camera-motion correction:** no gain. The camera moved 0.5–78 px between sampled frames,
  depending on the clip, while the cars themselves moved much more.
- **Frame rate:** at 1.5 fps, recall fell to 0.898. At 1 fps, tracking broke, because cars move too far between frames.
- **Boxes added by gap filling:** 598 in the training clips, 973 in the eval clips.

## 3. Boxes per distance band (final labels)

| Clip | 0–200 m | 200–400 m | > 400 m |
|---|---|---|---|
| train A | 631 | 1,708 | 17 |
| train B | 734 | 387 | 250 |
| train C | 1,316 | 24 | 5 |
| train D | 5,424 | 924 | 1 |
| eval official | 435 | 0 | 1 |
| eval added | 14,262 | 4,546 | 66 |

## 4. Confidence threshold on the validation set

| Threshold | 0.30 | 0.40 | 0.50 | **0.55** | 0.60 | 0.70 |
|---|---|---|---|---|---|---|
| Detection rate | 0.876 | 0.862 | 0.837 | **0.820** | 0.795 | 0.681 |
| Precision | 0.710 | 0.779 | 0.839 | **0.863** | 0.887 | 0.930 |
| F1 | 0.784 | 0.818 | 0.838 | **0.841** | 0.838 | 0.786 |

## 5. Detection rate by box size (long side), threshold 0.55

| Box size | < 20 px | 20–40 | 40–80 | 80–160 | 160–320 | > 320 |
|---|---|---|---|---|---|---|
| validation (training clips) | 0.86 | 0.81 | 0.74 | 0.91 | 0.76 | – |
| added eval clip | 0.30 | 0.24 | 0.36 | 0.37 | 0.27 | 0.51 |
| official eval clip | – | – | – | 0.68 | 0.90 | 0.78 |

## 6. Model size options considered

All variants are YOLO26 with 1 class. Compute is per 640 px tile.

| Variant | Parameters | GFLOPs |
|---|---|---|
| YOLO26n (original) | 2,504,190 | 5.9 |
| P3+P4 heads, no P5, ≤ 96 channels | 478,764 | 3.8 |
| **P2+P3+P4 heads, no P5, ≤ 80 channels (used)** | **429,730** | **5.2** |
| P3+P4+P5 heads, ≤ 64 channels, no attention block | 498,446 | 3.0 |
