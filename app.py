"""Flask entrypoint for CatCam."""
from __future__ import annotations

import logging
import os
import time
from typing import Generator

from flask import Flask, Response, abort, jsonify, render_template, request, send_file

from catcam.config import settings
from catcam.service import MonitorService

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s :: %(message)s"
)
logging.getLogger().setLevel(logging.INFO)
logging.getLogger("werkzeug").setLevel(logging.ERROR)
logging.getLogger("ultralytics").setLevel(logging.WARNING)

# Resolutions offered in the settings UI for the live stream.
LIVE_RESOLUTIONS = [(640, 360), (960, 540), (1280, 720), (1920, 1080)]

# Lazy singleton: only created once, on first access.
_monitor = None


def _get_monitor() -> MonitorService:
    global _monitor
    if _monitor is None:
        _monitor = MonitorService(settings)
    return _monitor


def create_app() -> Flask:
    app = Flask(__name__)

    # Only start the monitor in the actual worker process, not a reloader parent.
    if not app.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        _get_monitor().start()

    @app.route("/")
    def index() -> str:
        return render_template("index.html")

    @app.route("/healthz")
    def healthz():
        return jsonify({"ok": True})

    # ---- status ---------------------------------------------------------
    @app.route("/api/status")
    def api_status():
        return jsonify(_get_monitor().status_snapshot())

    # ---- detections -------------------------------------------------------
    @app.route("/api/detections")
    def api_detections():
        limit = request.args.get("limit", type=int, default=200)
        return jsonify({
            "detections": _get_monitor().detections.list_events(limit=limit),
            "total": _get_monitor().status_snapshot().get("detection_count", 0),
        })

    @app.route("/api/detections/<path:relative>")
    def api_detection_image(relative: str):
        root = settings.storage.detection_base
        target = (root / relative).resolve()
        # is_relative_to, not startswith: a sibling dir sharing the path
        # prefix (e.g. "<root>_backup") must not pass the check.
        if not target.is_relative_to(root) or not target.exists():
            abort(404)
        return send_file(target, mimetype="image/jpeg", conditional=True)

    @app.route("/api/clips/<path:relative>")
    def api_clip(relative: str):
        root = settings.recording.clip_base
        target = (root / relative).resolve()
        if not target.is_relative_to(root) or not target.exists():
            abort(404)
        return send_file(target, mimetype="video/mp4", as_attachment=True,
                         download_name=target.name)

    # ---- settings -----------------------------------------------------------
    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        store = _get_monitor().settings_store
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            try:
                store.update(data)
            except (KeyError, ValueError, TypeError) as exc:
                return jsonify({"error": str(exc)}), 400
        payload = store.snapshot()
        payload["live_resolutions"] = [
            {"width": w, "height": h} for w, h in LIVE_RESOLUTIONS
        ]
        return jsonify(payload)

    # ---- live stream ----------------------------------------------------------
    @app.route("/stream.mjpg")
    def stream() -> Response:
        return Response(
            _mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    return app


def _mjpeg_generator() -> Generator[bytes, None, None]:
    boundary = b"--frame"
    monitor = _get_monitor()
    live_fps = max(float(monitor.settings_store.get("live_fps", 12)), 1.0)
    min_interval = 1.0 / live_fps
    last: bytes | None = None
    while True:
        frame = monitor.latest_frame_bytes()
        if frame is not None and frame is not last:
            last = frame
            yield (
                boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
        time.sleep(min_interval)


if os.getenv("CATCAM_SKIP_FLASK_INIT"):
    app = Flask(__name__)
else:
    app = create_app()

if __name__ == "__main__":  # pragma: no cover
    app.run(
        host=settings.web.host,
        port=settings.web.port,
        debug=settings.web.debug,
        threaded=True,
        use_reloader=False,
    )