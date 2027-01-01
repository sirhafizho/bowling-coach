#!/bin/bash
cd "$(dirname "$0")"

echo "================================================================"
echo "  BOWLING COACH AI — REMOTE ALLEY MODE (Tailscale + iCloud)"
echo "================================================================"
echo "  1. Keeping Mac awake while you're at the alley (caffeinate -dims)"
echo "  2. Auto-watching: inbox/, ~/Downloads, and iCloud Drive/Bowling-Inbox"
echo "  3. Serving Live Web UI on Tailscale 5G & LAN"
echo "================================================================"

# Ensure Tailscale.app is running if installed
if [ -d "/Applications/Tailscale.app" ]; then
  open -g -a /Applications/Tailscale.app 2>/dev/null || true
fi

export HOST="0.0.0.0"
export WATCH_ICLOUD="1"
export WATCH_DOWNLOADS="1"

caffeinate -dims .venv/bin/python web_app.py
