#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1
PYTHONPATH=src exec python3 -m vantyx.video render video/sample_ad.json "$@"
