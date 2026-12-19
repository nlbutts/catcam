# 🐱 CatCam

Local cat-watching monitor for a Tapo RTSP camera. Grabs the camera stream,
runs [YOLO26](https://docs.ultralytics.com/models/yolo26/) cat detection on
every frame, and serves a web UI with a live annotated stream, a detection
history (snapshots + video clips) and runtime settings.

Inspired by [hangermon](../hangermon), but self-contained: one process, no
ZeroMQ sidecar, everything runs locally.

## Features

- **Live stream** in the browser (MJPEG) with cat bounding boxes drawn on
- **Cat detection** with YOLO26n on CPU (~17 ms/frame at 640px — keeps up with
  the camera's 15 fps)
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

## How it works

```
Tapo camera ──RTSP/TCP──► RtspCamera thread
                            ├─ latest frame ──► monitor loop ──► YOLO26n detect
                            │                                      │
                            │                        annotated JPEG ──► /stream.mjpg
                            │                                      │
                            │                        cat confirmed ──► snapshot + hold-off
                            └─ JPEG ring buffer (pre-trigger) ──► ffmpeg clip writer
                                                                   └─► data/clips/*.mp4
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