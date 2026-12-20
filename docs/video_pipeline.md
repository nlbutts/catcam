# Video cat-detection pipeline

Detects cats in recorded video clips, compares several ML approaches, and
emits a LabelMe dataset you can open to review/edit the labels.

```
data/*.mp4
  └─ video_extract_frames.py ──► data/video_pipeline/frames/*.jpg (+ manifest.json)
        ├─ video_detect.py --method yolo26n        ──► results/yolo26n.json
        ├─ video_detect.py --method yolo26m_catio  ──► results/yolo26m_catio.json
        ├─ video_detect.py --method grounding_dino ──► results/grounding_dino.json
        │        └─ video_postprocess.py (score/area/NMS) ──► results_post/
        ├─ LLM visual inspection ──► llm_labels.json (34 reference frames)
        ├─ video_compare.py        ──► comparison*.json + metric table
        └─ video_grounded_sam.py (boxes → SAM masks → polygons) ──► results_sam/grounded_sam.json
              └─ video_make_labelme.py ──► labelme/ (image + LabelMe polygon JSON sidecars)
                                           labels_seg/ (YOLO-seg polygon labels)
```

## Commands

```bash
# 1. extract 1 frame per second from the clips
python tools/video_extract_frames.py --videos "data/1797*.mp4" \
    --out data/video_pipeline/frames --fps 1

# 2. run the detectors (ROCm GPU venv; needs the rocm libs on LD_LIBRARY_PATH)
export LD_LIBRARY_PATH=$PWD/.venv-rocm/lib/python3.12/site-packages/_rocm_sdk_core/lib:$PWD/.venv-rocm/lib/python3.12/site-packages/torch/lib
.venv-rocm/bin/python tools/video_detect.py --method yolo26n        --device 0    --conf 0.25
.venv-rocm/bin/python tools/video_detect.py --method yolo26m_catio  --device 0    --conf 0.25
.venv-rocm/bin/python tools/video_detect.py --method grounding_dino --device cuda --conf 0.25

# 3. post-process Grounding DINO (score >= .25, box area <= 25% of frame, NMS IoU .5)
python tools/video_postprocess.py \
    --in data/video_pipeline/results/grounding_dino.json \
    --out data/video_pipeline/results_post/grounding_dino.json \
    --min-score 0.25 --max-area 0.25 --nms-iou 0.5

# 4. compare against LLM-labeled reference frames (IoU >= 0.5)
python tools/video_compare.py --llm data/video_pipeline/llm_labels.json \
    --results data/video_pipeline/results --out data/video_pipeline/comparison.json
python tools/video_compare.py --llm data/video_pipeline/llm_labels.json \
    --results data/video_pipeline/results_post --out data/video_pipeline/comparison_post.json

# 5. Grounded SAM: box prompts -> SAM masks -> polygons (LLM boxes on reference
#    frames, post-processed Grounding DINO boxes elsewhere); ~0.25 s/frame on R9700
.venv-rocm/bin/python tools/video_grounded_sam.py \
    --llm data/video_pipeline/llm_labels.json \
    --boxes data/video_pipeline/results_post/grounding_dino.json \
    --out data/video_pipeline/results_sam/grounded_sam.json --device cuda

# 6. build the LabelMe dataset (polygon segmentation-mask shapes) + YOLO-seg labels
python tools/video_make_labelme.py --polygons data/video_pipeline/results_sam/grounded_sam.json \
    --llm data/video_pipeline/llm_labels.json \
    --out data/video_pipeline/labelme --seg-out data/video_pipeline/labels_seg

# 7. view / edit the labels
.venv-labelme/bin/labelme data/video_pipeline/labelme
```

## Grounding DINO → segmentation masks (Grounded SAM)

Grounding DINO only outputs bounding boxes; segmentation masks come from
**Grounded SAM**: Grounding DINO boxes prompt SAM (`facebook/sam-vit-base`),
which returns pixel masks. Each box yields 3 candidate masks; the one with
the highest predicted IoU is kept and converted to a polygon
(`cv2.findContours` + `approxPolyDP`).

Result: **735 polygons over 503/610 frames** (mean SAM IoU score 0.944,
median mask area ~35.5k px). The LabelMe dataset
(`data/video_pipeline/labelme`) now has 610 polygon shapes (`cat`,
`description: "cat · grounded_sam · <source> · iou 0.95"`) — one per detected cat —
and `data/video_pipeline/labels_seg/` has the matching YOLO-seg polygon
labels (`0 x1 y1 ...` normalized). 107 frames have no polygon (no boxes /
SAM rejected tiny masks).

## Results (6 videos, 610 sampled frames, 34 LLM-labeled reference frames)

Reference frames: 34 spread across the 6 clips (20 night/IR frames, 14
daytime frames), 44 cat boxes (LLM visual inspection, `llm_labels.json`).
Boxes matched one-to-one at IoU >= 0.5, greedy by score.

| method | P | R | F1 | mean IoU | TP/FP/FN | frames w/ det | mean ms/frame |
|---|---|---|---|---|---|---|---|
| YOLO26n (COCO, zero-shot) | 0.00 | 0.00 | 0.00 | – | 0/0/44 | 1/610 | 18 |
| YOLO26m-catio (fine-tuned on daytime catio) | 0.50 | 0.11 | 0.19 | 0.58 | 5/5/39 | 296/610 | 17 |
| Grounding DINO tiny @0.25 (raw) | 0.25 | 0.55 | 0.34 | 0.65 | 24/71/20 | 610/610 | 359 |
| **Grounding DINO @0.25 + NMS + area≤25%** | **0.52** | **0.52** | **0.52** | 0.65 | 23/21/21 | 502/610 | 359 |

Breakdown notes:
* **night/IR frames** (videos 1, 2, 4): all models struggle — YOLO26n/26m
  essentially fail (recall 0); Grounding DINO gets the best recall (0.37 raw)
  but is noisy (precision 0.15). The cats are partly behind mesh / dark
  hammock holes and IR is grayscale.
* **daytime frames** (videos 3, 5, 6): Grounding DINO reaches
  **P 0.48 / R 0.82 / F1 0.61** raw; YOLO26m-catio gets P 0.83 / R 0.29
  (precision good, misses when the cat is behind mesh or small).
* **LLM (visual, grid-assisted)** is the reference: 44 boxes over 34 frames
  (30 with cats, 4 empty), used directly in the LabelMe output for those
  frames (`description: "cat · llm-reference"`).

The LabelMe dataset (`data/video_pipeline/labelme`, 610 frames, 735 shapes)
uses the LLM labels on the 34 reference frames and the post-processed
Grounding DINO boxes on the other 576 frames. Each shape's `description`
records the source and confidence, e.g. `cat · grounding_dino 0.32`.

## YOLO26x fine-tuned on 127 LabelMe images

After hand-reviewing the LabelMe set down to 127 images (245 `cat` polygons,
79 night + 48 day frames), a **YOLO26x** model (`models/yolo26x.pt`, 55.6M
params) was fine-tuned on the R9700:

```bash
# labels from LabelMe polygons -> YOLO bbox (+ YOLO-seg polygons)
python tools/labelme_to_yolo.py --labelme data/video_pipeline/labelme \
    --out data/video_pipeline/labels_yolo --seg-out data/video_pipeline/labels_yolo_seg
python tools/build_dataset.py --frames data/video_pipeline/labelme \
    --labels data/video_pipeline/labels_yolo --out data/video_pipeline/dataset --val-frac 0.15
# train (108 train / 19 val; 80 epochs ~8 min on R9700)
.venv-rocm/bin/python -c "from ultralytics import YOLO; \
    YOLO('models/yolo26x.pt').train(data='data/video_pipeline/dataset/data.yaml', \
    epochs=80, imgsz=640, batch=8, device=0, project='runs/yolo26x', name='video', plots=False)"
# run on the 610 video frames
.venv-rocm/bin/python tools/video_detect.py --method yolo26x_video --device 0 --conf 0.25
```

Validation (19 images): P 0.91, R 1.00, mAP50 0.988, mAP50-95 0.875.
Run on the 610 video frames (~31 ms/frame on R9700), vs the 34 LLM reference
frames (only 6 of which were in the training set):

| method | ref P | ref R | ref F1 | mean IoU |
|---|---|---|---|---|
| grounding_dino @0.25 + post | 0.52 | 0.52 | 0.52 | 0.65 |
| **yolo26x_video @0.25** | 0.57 | **0.80** | **0.67** | 0.66 |
| yolo26x_video @0.50 | **0.64** | **0.80** | **0.71** | – |

Day vs night for yolo26x_video @0.25: day P 0.62 / R 0.88 / F1 0.73;
night P 0.54 / R 0.74 / F1 0.62 — a big jump for IR/night frames from the
mixed day+night training set. Detection coverage over all 610 frames:
609/610 have ≥1 detection at conf 0.25 (383 frames with 2 at conf 0.45).

## Annotated videos

`tools/video_annotate.py` runs the fine-tuned YOLO26x over the raw clips at
full frame rate (15 fps, 9,144 frames total), draws boxes + confidence and
writes annotated H.264 MP4s (1280x720, faststart) plus per-frame detections
JSON (original 2560x1440 pixel boxes):

```bash
.venv-rocm/bin/python tools/video_annotate.py --videos "data/1797*.mp4" \
    --model runs/yolo26x/video/weights/best.pt \
    --out data/video_pipeline/output --conf 0.45 --out-height 720
```

Outputs: `data/video_pipeline/output/<video>_annotated.mp4` and
`<video>_detections.json` (fields: `fps`, `frames_processed`,
`frames_with_cat`, `frames: [{frame, t, boxes, scores}]`). Runtime ~27 ms/frame
on the R9700 (all 6 videos in ~4 min); annotated MP4s total ~75 MB.
