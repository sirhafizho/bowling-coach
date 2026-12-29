#!/bin/bash
cd "$(dirname "$0")"
echo "Starting Bowling Coach 3D Form Simulator..."
(sleep 1 && open "http://localhost:8765/3d/") &
.venv/bin/python web_app.py
