#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1
PYTHONPATH=src exec python3 main.py diagnostics "$@"
