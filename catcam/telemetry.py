"""Jetson telemetry via ``tegrastats``.

Spawns ``tegrastats --interval <ms>`` once and parses its periodic output
into a small snapshot dict (VDD_IN power in mW, GR3D GPU utilisation %,
average CPU utilisation %, cpu/gpu thermal zone temps) exposed through
``/api/status["telemetry"]`` and shown in the web UI.

On hosts without ``tegrastats`` (e.g. an x86 dev box) telemetry is simply
unavailable (``{"available": false}``).
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Optional

LOGGER = logging.getLogger(__name__)

_CPU_RE = re.compile(r"CPU \[([^\]]+)\]")
_GR3D_RE = re.compile(r"GR3D_FREQ\s+(\d+)%")
_VDD_IN_RE = re.compile(r"VDD_IN\s+(\d+)mW")
_TEMP_RE = re.compile(r"\b(cpu|gpu)@(-?[\d.]+)C")


def parse_tegrastats_line(line: str) -> Optional[dict[str, Any]]:
    """Parse one tegrastats line into telemetry fields (None if unrecognised)."""
    out: dict[str, Any] = {}

    m = _CPU_RE.search(line)
    if m:
        pcts = []
        for tok in m.group(1).split(","):
            tok = tok.strip()
            if "%" in tok:
                try:
                    pcts.append(float(tok.split("%")[0]))
                except ValueError:
                    pass
        if pcts:
            out["cpu_util"] = round(sum(pcts) / len(pcts), 1)

    m = _GR3D_RE.search(line)
    if m:
        out["gpu_util"] = int(m.group(1))

    m = _VDD_IN_RE.search(line)
    if m:
        out["power_mw"] = int(m.group(1))

    for name, val in _TEMP_RE.findall(line):
        try:
            out["cpu_temp_c" if name == "cpu" else "gpu_temp_c"] = float(val)
        except ValueError:
            pass

    return out or None


class Telemetry:
    """Background reader of ``tegrastats`` output."""

    def __init__(self, interval_ms: int = 1000) -> None:
        self._interval_ms = max(int(interval_ms), 250)
        self._lock = threading.Lock()
        self._data: Optional[dict[str, Any]] = None
        self._updated = 0.0
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._available = shutil.which("tegrastats") is not None

    @property
    def available(self) -> bool:
        return self._available

    def start(self) -> None:
        if not self._available:
            LOGGER.info("tegrastats not found; Jetson telemetry disabled")
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._proc = subprocess.Popen(
                    ["tegrastats", "--interval", str(self._interval_ms)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
            except Exception:  # noqa: BLE001
                LOGGER.error("failed to start tegrastats", exc_info=True)
                self._available = False
                return
            try:
                stdout = self._proc.stdout
                if stdout is not None:
                    for line in stdout:
                        if self._stop.is_set():
                            break
                        parsed = parse_tegrastats_line(line)
                        if parsed:
                            with self._lock:
                                self._data = parsed
                                self._updated = time.time()
            except Exception:  # noqa: BLE001
                LOGGER.error("tegrastats read failed", exc_info=True)
            finally:
                try:
                    if self._proc is not None:
                        self._proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
                self._proc = None
            if self._stop.is_set():
                break
            time.sleep(2.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            data = dict(self._data) if self._data else None
            updated = self._updated
        if not self._available or data is None:
            return {"available": False}
        data["available"] = True
        data["age_sec"] = round(max(0.0, time.time() - updated), 1)
        return data
