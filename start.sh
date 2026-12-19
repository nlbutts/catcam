#!/usr/bin/env bash
# Start CatCam manually (the systemd user service does this automatically).
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python app.py