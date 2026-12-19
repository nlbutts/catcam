#!/usr/bin/env python3
"""Tiny browser-based bounding-box labeler for CatCam training frames.

Usage (from the project root)::

    python tools/labeler.py --frames data/training/frames \\
        --labels data/training/labels \\
        --list-file data/training/selected.txt --port 8200

Open http://localhost:8200 in a browser:

* drag on the image to draw a ``cat`` box
* click a box to remove it (or press u to undo the last box)
* Enter / s : save labels and go to the next frame (marks it reviewed)
* n / ->    : next frame without saving (skips, stays unreviewed)
* p / <-    : previous frame
* a          : toggle "all reviewed" view (show only unreviewed)

Labels are stored as YOLO txt files: ``0 cx cy w h`` (normalized to 0..1).
A frame with no boxes gets an empty txt file, i.e. "reviewed, no cats".
Optional pre-labels (``--prelabels data/training/prelabels.json``, a JSON
map ``filename -> [[x1,y1,x2,y2], ...]`` in original-image pixels) are
offered for frames that have no label file yet.
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_file

app = Flask(__name__)
CFG: dict = {}


def _frames_dir() -> Path:
    return Path(CFG["frames"])


def _labels_dir() -> Path:
    d = Path(CFG["labels"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _frame_names() -> list[str]:
    list_file = CFG.get("list_file")
    if list_file and Path(list_file).exists():
        names = [ln.strip() for ln in Path(list_file).read_text().splitlines() if ln.strip()]
    else:
        names = sorted(p.name for p in _frames_dir().glob("*.jpg"))
    return names


def _img_size(name: str) -> tuple[int, int]:
    import cv2

    img = cv2.imread(str(_frames_dir() / name))
    if img is None:
        return (0, 0)
    h, w = img.shape[:2]
    return (w, h)


def _read_label(name: str) -> list[list[float]]:
    """Return boxes as [x1,y1,x2,y2] in original image pixels."""
    path = _labels_dir() / (Path(name).stem + ".txt")
    if not path.exists():
        return []
    w, h = _img_size(name)
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = (float(v) for v in parts)
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        boxes.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
    return boxes


def _write_label(name: str, boxes: list[list[float]]) -> None:
    w, h = _img_size(name)
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
        y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cx, cy = ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    _labels_dir().joinpath(Path(name).stem + ".txt").write_text(
        "\n".join(lines) + ("\n" if lines else "")
    )


STATE_LOCK = threading.Lock()


def _reviewed_set() -> set[str]:
    p = _labels_dir() / ".reviewed.json"
    if p.exists():
        try:
            return set(json.loads(p.read_text()))
        except Exception:
            return set()
    return set()


def _save_reviewed(s: set[str]) -> None:
    (_labels_dir() / ".reviewed.json").write_text(json.dumps(sorted(s)))


@app.get("/")
def index():
    return PAGE


@app.get("/api/state")
def api_state():
    names = _frame_names()
    reviewed = _reviewed_set()
    return jsonify({
        "frames": names,
        "reviewed": sorted(reviewed.intersection(names)),
        "total": len(names),
    })


@app.get("/api/label/<path:name>")
def api_label_get(name: str):
    if name not in set(_frame_names()):
        return jsonify({"error": "unknown frame"}), 404
    reviewed = name in _reviewed_set()
    boxes = _read_label(name)
    if not reviewed and not boxes:
        pre = _prelabels().get(name)
        if pre:
            return jsonify({"boxes": pre, "reviewed": False, "prelabel": True})
    return jsonify({"boxes": boxes, "reviewed": reviewed, "prelabel": False})


@app.post("/api/label/<path:name>")
def api_label_post(name: str):
    if name not in set(_frame_names()):
        return jsonify({"error": "unknown frame"}), 404
    data = request.get_json(force=True) or {}
    boxes = data.get("boxes", [])
    reviewed = bool(data.get("reviewed", True))
    _write_label(name, boxes)
    with STATE_LOCK:
        r = _reviewed_set()
        if reviewed:
            r.add(name)
        else:
            r.discard(name)
        _save_reviewed(r)
    return jsonify({"ok": True})


@app.get("/frames/<path:name>")
def frames_get(name: str):
    p = _frames_dir() / name
    if not p.exists() or p.parent.resolve() != _frames_dir().resolve():
        return ("not found", 404)
    return send_file(p, mimetype="image/jpeg")


def _prelabels() -> dict:
    p = CFG.get("prelabels")
    if not p or not Path(p).exists():
        return {}
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return {}


PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>CatCam Labeler</title>
<style>
body { margin:0; background:#111; color:#ddd; font:14px system-ui, sans-serif; }
header { display:flex; gap:12px; align-items:center; padding:8px 14px; background:#1b1b1b; }
header b { color:#8f8; }
button { background:#2c2c2c; color:#eee; border:1px solid #444; padding:6px 12px; border-radius:4px; cursor:pointer; }
button:hover { background:#3a3a3a; }
#wrap { display:flex; justify-content:center; align-items:center; padding:10px; }
canvas { cursor:crosshair; max-width:96vw; max-height:calc(100vh - 120px); box-shadow:0 0 10px #000; }
#hint { padding:2px 14px; color:#999; font-size:12px; }
#status { margin-left:auto; }
</style></head><body>
<header>
  <b>CatCam labeler</b>
  <span id="file"></span>
  <button onclick="saveNext()">Save &amp; next (Enter)</button>
  <button onclick="go(-1)">&larr; Prev</button>
  <button onclick="go(1)">Next &rarr;</button>
  <button onclick="undo()">Undo last (u)</button>
  <span id="status"></span>
</header>
<div id="wrap"><canvas id="cv"></canvas></div>
<div id="hint">Drag = draw cat box · click box = remove · Enter/S = save &amp; next · n/→ = skip next · p/← = prev · u = undo · a = show unreviewed only</div>
<script>
let frames = [], idx = 0, reviewed = new Set(), boxes = [], prelabel=false;
let img = null, scale = 1, ox = 0, oy = 0, dragging = null, remainOnly = false;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
function $(id){return document.getElementById(id);}
async function init(){
  const s = await (await fetch('/api/state')).json();
  frames = s.frames; reviewed = new Set(s.reviewed);
  if (frames.length) { idx = 0; load(frames[0]); }
  updStatus();
}
function updStatus(){
  const rv = frames.filter(f => reviewed.has(f)).length;
  $('status').textContent = `reviewed ${rv}/${frames.length} · frame ${idx+1}/${frames.length}`;
  $('file').textContent = frames[idx] || '';
}
function load(name){
  const req = new Image();
  req.onload = async () => {
    img = req; const lab = await (await fetch('/api/label/' + encodeURIComponent(name))).json();
    boxes = lab.boxes || []; prelabel = !!lab.prelabel;
    fit();
    if (!lab.reviewed && prelabel) { /* keep suggested boxes, user adjusts */ }
    draw();
  };
  req.src = '/frames/' + encodeURIComponent(name) + '?t=' + Date.now();
}
function fit(){
  const maxW = window.innerWidth * 0.96, maxH = window.innerHeight - 130;
  scale = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight);
  cv.width = Math.round(img.naturalWidth * scale);
  cv.height = Math.round(img.naturalHeight * scale);
}
function draw(){
  if (!img) return;
  ctx.drawImage(img, 0, 0, cv.width, cv.height);
  const cur = dragging && dragging.box;
  for (const b of boxes.concat(cur ? [cur] : [])) {
    const [x1,y1,x2,y2] = b;
    const X = x1*scale, Y = y1*scale, W = (x2-x1)*scale, H = (y2-y1)*scale;
    ctx.strokeStyle = '#5f5'; ctx.lineWidth = 2; ctx.strokeRect(X, Y, W, H);
    ctx.fillStyle = '#5f5'; ctx.font = '13px sans-serif'; ctx.fillText('cat', X+3, Math.max(12, Y-4));
  }
}
function evPos(e){
  const r = cv.getBoundingClientRect();
  return [ (e.clientX - r.left) * (img.naturalWidth / r.width),
           (e.clientY - r.top) * (img.naturalHeight / r.height) ];
}
cv.addEventListener('mousedown', e => {
  if (!img) return;
  const [x,y] = evPos(e);
  for (let i = 0; i < boxes.length; i++) {
    const [x1,y1,x2,y2] = boxes[i];
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2) { boxes.splice(i,1); draw(); return; }
  }
  dragging = {sx:x, sy:y, box:[x,y,x,y]};
});
cv.addEventListener('mousemove', e => {
  if (!dragging) return;
  const [x,y] = evPos(e);
  dragging.box = [Math.min(dragging.sx,x), Math.min(dragging.sy,y), Math.max(dragging.sx,x), Math.max(dragging.sy,y)];
  draw();
});
window.addEventListener('mouseup', () => {
  if (!dragging) return;
  const b = dragging.box; dragging = null;
  if (b[2]-b[0] > 3 && b[3]-b[1] > 3) boxes.push(b);
  draw();
});
function undo(){ boxes.pop(); draw(); }
async function saveNext(){
  if (!frames.length) return;
  const name = frames[idx];
  await fetch('/api/label/' + encodeURIComponent(name), {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({boxes, reviewed:true})});
  reviewed.add(name);
  nextFrame();
}
function nextFrame(){
  let n = idx + 1;
  if (remainOnly) {
    while (n < frames.length && reviewed.has(frames[n])) n++;
  }
  if (n >= frames.length) { updStatus(); return; }
  idx = n; load(frames[idx]); updStatus();
}
function go(d){
  if (!frames.length) return;
  let n = idx + d;
  if (n < 0) n = 0;
  if (n >= frames.length) return;
  idx = n; load(frames[idx]); updStatus();
}
window.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === 's') { e.preventDefault(); saveNext(); }
  else if (e.key === 'n' || e.key === 'ArrowRight') { e.preventDefault(); nextFrame(); }
  else if (e.key === 'p' || e.key === 'ArrowLeft') { e.preventDefault(); go(-1); }
  else if (e.key === 'u') { undo(); }
  else if (e.key === 'a') { remainOnly = !remainOnly; if (remainOnly && reviewed.has(frames[idx])) nextFrame(); }
});
window.addEventListener('resize', () => { if (img) { fit(); draw(); } });
init();
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="data/training/frames")
    ap.add_argument("--labels", default="data/training/labels")
    ap.add_argument("--list-file", default="data/training/selected.txt")
    ap.add_argument("--prelabels", default="data/training/prelabels.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    args = ap.parse_args()
    CFG.update(vars(args))
    for key in ("frames", "labels", "list_file", "prelabels"):
        CFG[key] = str(Path(CFG[key]).resolve())
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
