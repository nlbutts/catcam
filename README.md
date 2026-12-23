# 🐱 CatCam

Local cat-watching monitor for a Tapo RTSP camera. Grabs the camera stream,
runs [YOLO26](https://docs.ultralytics.com/models/yolo26/) cat detection on
every frame, and serves a web UI with a live annotated stream, a detection
history (snapshots + video clips) and runtime settings.

Inspired by [hangermon](../hangermon), but self-contained: one process, no
ZeroMQ sidecar, everything runs locally.

## Versioning rules

CatCam uses a `MAJOR.MINOR.REVISION` version (shown in the UI header and in
`/api/status`). **Every change must bump the version in the same commit:**

- **Revision** bump (`X.Y.Z` → `X.Y.(Z+1)`) — for **any change**: small
  fixes, docs, tooling, tweaks, new optional features.
- **Minor** bump (`X.Y.Z` → `X.(Y+1).0`, revision resets to 0) — for a
  **breaking change**: incompatible config keys, API shapes, or behavior.
- **Major** bump (`X.Y.Z` → `(X+1).0.0`, minor and revision reset to 0) —
  for **really big changes**: major rework or redesign.

Keep the version in sync in `catcam/__init__.py` (`__version__`),
`catcam/config.py`, `config.yaml.example`, and the local `config.yaml`.

## Features

- **Live stream** in the browser (MJPEG) with cat bounding boxes drawn on
- **Cat detection** with YOLO26n — CPU (~17 ms/frame) or Jetson GPU/TensorRT
- **Cat tracking**: Kalman constant-velocity tracker smooths detections,
  confirms tracks before counting (so single-frame false positives never
  fire), and coasts through missed detections before dropping a track.
  Tunable in the Settings tab.
- **Cat counting**: smoothed count of cats in view (sliding-window median +
  stability confirmation, so flicker never fires and real changes never are)
- **Notifications** when the count drops (any decrement, including "cat
  left the field of view") via a Home Assistant webhook — see
  [docs/homeassistant.md](docs/homeassistant.md)
- **Clip + snapshot on detection**: 5 s of pre-trigger footage plus a
  configurable recording length, encoded to H.264 MP4 via ffmpeg
- **Hold-off cooldown** so one cat visit doesn't spam the event log
- **Detection history** persisted in SQLite, pruned oldest-first only when
  free disk space drops below 5%
- **Settings tab**: confidence, clip length, hold-off, live resolution,
  stream rate and JPEG quality — persisted across restarts
- **Auto-reconnect** when the camera drops the RTSP connection

## Quick start

```bash
cd ~/projects/catcam

# one-time setup (already done if you received this folder pre-built)
cp config.yaml.example config.yaml   # then edit camera credentials
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
curl -L -o models/yolo26n.pt \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt

# run
./start.sh
```

Then open <http://localhost:8100>.

> The venv uses `--system-site-packages` so it reuses the already-installed
> `torch`, `ultralytics`, `opencv-python` and `numpy` from the user site.
> If those ever disappear, recreate the venv and `pip install` them too.

## Configuration

Everything lives in `config.yaml` (git-ignored — the tracked template is
`config.yaml.example`):

| Key | Meaning |
| --- | --- |
| `camera.host` / `port` / `username` / `password` | Tapo camera login (RTSP digest/basic auth) |
| `camera.stream_path` | `/stream1` is the Tapo main stream. Some models also expose `/stream0` (sub-stream); this camera does not. |
| `camera.pre_trigger_seconds` | footage kept in the ring buffer before a detection fires |
| `yolo.model_path` | YOLO26 weights (`models/yolo26n.pt`). If missing, ultralytics auto-downloads it. |
| `yolo.target_labels` | COCO labels to detect (default: `cat`) |
| `yolo.confidence_threshold` | seed value; runtime value is editable in the UI |
| `recording.clip_width/height/fps` | clip resolution and frame rate |
| `web.port` | web UI port (default **8100**) |

Credentials can be overridden without touching the file:

```bash
export CATCAM_RTSP_USER=someone
export CATCAM_RTSP_PASSWORD='some*pass'
# or the whole URL:
export CATCAM_RTSP_URL='rtsp://someone:pass@192.168.1.155:554/stream1'
```

Note: the password in `config.yaml` is stored in plain text — keep the folder
private (or use the env vars instead).

## Run as a service (systemd, user mode)

```bash
mkdir -p ~/.config/systemd/user
cp systemd/catcam.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now catcam.service

# logs
journalctl --user -u catcam.service -f
```

The unit restarts automatically on failure and waits for the network.

## Running on a Jetson Orin (GPU)

The recommended host is a Jetson Orin Nano (aarch64, JetPack 6): the system
Python already carries a working Jetson torch build (`cuda: True`), and
YOLO26n runs on the GPU — ~34 ms/frame fp32, less with a TensorRT engine.

One-time setup on the Orin (as user `orin`):

```bash
git clone git@github.com:nlbutts/catcam.git ~/projects/catcam
cd ~/projects/catcam
cp config.yaml.example config.yaml   # edit credentials; set device: 0

# venv reusing the system stack (torch nv24.8+CUDA, opencv, numpy, flask,
# pyyaml all live in ~/.local and are visible via --system-site-packages):
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip

# ultralytics WITHOUT dependency resolution: its torchvision requirement is
# metadata-only (all torchvision imports in ultralytics are lazy/scoped and
# the detect path never touches it; Jetson torchvision builds are fragile).
# Install the remaining deps manually:
.venv/bin/pip install ultralytics==8.4.123 --no-deps
.venv/bin/pip install matplotlib pillow psutil polars nvidia-ml-py \
    ultralytics-thop "filelock>=3.16.1" onnx onnxslim \
    "numpy<2" "sympy==1.13.1" "ml_dtypes<0.6"

# ultralytics reads torchvision's package metadata at import time; a stub
# dist-info satisfies it without installing the (broken) package:
mkdir -p .venv/lib/python3.10/site-packages/torchvision-0.20.0.dist-info
printf 'Metadata-Version: 2.1\nName: torchvision\nVersion: 0.20.0\n' \
  > .venv/lib/python3.10/site-packages/torchvision-0.20.0.dist-info/METADATA

# One-time TensorRT engine export (recommended; needs onnx + jetson libs):
LD_LIBRARY_PATH=/home/orin/jetson_libs/usr/lib/aarch64-linux-gnu \
PYTHONPATH=/home/orin/jetson_libs/usr/lib/python3.10/dist-packages \
.venv/bin/python -c "from ultralytics import YOLO; YOLO('models/yolo26n.pt').export(format='engine', imgsz=640, half=True, device=0)"
```

Install as a **system-level** service on the Orin — `systemd/catcam-orin.service`
is a system unit that runs as user `orin` and carries the two extra
`Environment` lines (mirroring cam-monitor.service) so torch finds
`libcusparseLt` and TensorRT's Python package:

```bash
sudo cp systemd/catcam-orin.service /etc/systemd/system/catcam.service
sudo systemctl daemon-reload
sudo systemctl enable --now catcam.service
sudo systemctl status catcam.service --no-pager   # logs: journalctl -u catcam.service -f
```

Because it's a system unit it starts at boot with no lingering or login
required. In `config.yaml` set `yolo.device: 0`, `yolo.model_path:
models/yolo26n.engine`, and point `notification.url` at the local Home
Assistant webhook (see [docs/homeassistant.md](docs/homeassistant.md)).

If the engine is ever missing, catcam automatically falls back to
`models/yolo26n.pt` on the GPU.

## Training a custom cat detector

When the stock COCO model struggles with an unusual view (e.g. cats seen
through catio netting from above), fine-tune YOLO26n on frames from your own
camera. Everything runs on a regular x86 CPU box (the Orin stays
inference-only).

```bash
# 1. Collect frames from the live stream (motion + heartbeat sampling).
#    Point the live encoder at full resolution first:
curl -s -X POST http://orin:8100/api/settings -H 'Content-Type: application/json' \
  -d '{"live_width": 2560, "live_height": 1440, "jpeg_quality": 90, "live_fps": 5}'
python tools/collect_training_frames.py --out data/training/frames \
    --duration-hours 6 --max 2000
# restore the live settings afterwards (960x540, q75, 12 fps)

# 2. Optional: pre-label with Grounding DINO ("cat." prompt, works on ROCm GPUs)
#    and clean the raw prelabels (only if you want suggested boxes)
python tools/prelabel_frames.py --frames data/training/frames \
    --out data/training/prelabels_raw.json --threshold 0.12 --device cuda
python tools/clean_prelabels.py --prelabels data/training/prelabels_raw.json \
    --out data/training/prelabels.json --frames data/training/frames

# 3. Hand-label segmentation masks in LabelMe (polygons; optional: convert to
#    mask shapes). LabelMe reads/writes <stem>.json sidecars next to the images.
#    (tools/labeler.py is an alternative lightweight browser labeler.)
pip install labelme   # e.g. in a dedicated venv
labelme data/training/labelme

# 4. Convert LabelMe masks to YOLO labels (bbox + optional YOLO-seg polygons),
#    build the dataset and fine-tune on CPU
python tools/labelme_to_yolo.py --labelme data/training/labelme \
    --out data/training/labels --seg-out data/training/labels-seg
python tools/build_dataset.py --frames data/training/frames --labels data/training/labels \
    --out data/training/dataset
python -c "from ultralytics import YOLO; YOLO('models/yolo26n.pt').train( \
    data='data/training/dataset/data.yaml', epochs=80, imgsz=640, batch=8, \
    device='cpu', project='data/training/runs', name='catcam', plots=False)"

# 5. Export the trained weights to a TensorRT engine on the Orin and point
#    yolo.model_path at it in config.yaml
```

## Video pipeline

See [docs/video_pipeline.md](docs/video_pipeline.md) for the video clip
cat-detection pipeline (frame extraction, YOLO26n / YOLO26m-catio /
Grounding DINO comparison, LLM reference labels, LabelMe output).

## How it works

```
Tapo camera ──RTSP/TCP──► RtspCamera thread
                            ├─ latest frame ──► monitor loop ──► YOLO26n detect
                            │                                      │
                            │                        annotated JPEG ──► /stream.mjpg
                            │                                      │
                            │                        cat confirmed ──► snapshot + hold-off
                            │                        count change ──► CatCounter ──► notifier
                            │                                                          │
                            └─ JPEG ring buffer (pre-trigger) ──► ffmpeg clip writer  ▼
                                                                   └─► data/clips/*.mp4   HA webhook
SQLite (data/catcam.db): detections + runtime settings
Flask (port 8100): UI, status/detections/settings APIs, MJPEG stream
```

## Troubleshooting

- **"could not open RTSP stream"** — check the camera IP and credentials
  (`ffprobe "rtsp://user:pass@192.168.1.155:554/stream1"`), and that nothing
  else is hammering the camera's connection limit.
- **No `cat` detections** — lower *Detection confidence* in the Settings tab;
  small/far-away cats score low. You can also raise `yolo.image_size`
  (e.g. 960) in `config.yaml` at the cost of CPU.
- **Clips won't play in the browser** — they are encoded with libx264
  `yuv420p` + `faststart`, which Chrome/Firefox/Safari play natively. If
  ffmpeg is missing, installs fail silently in the clip log — check
  `ffmpeg -version`.
- **Camera stream is 2560×1440@15** — the ring buffer downscales to the clip
  resolution (1280×720) to keep memory around ~15 MB for a 5 s pre-trigger.