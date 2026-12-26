#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -e .venv ]; then
    "${PYTHON:-python3.12}" -m venv .venv
fi
if ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix)'; then
    echo 'Expected a Python 3.12 virtual environment at .venv. Use a fresh project directory.' >&2
    exit 1
fi
if .venv/bin/python -c 'import platform, sys; sys.exit((platform.system(), platform.machine()) != ("Darwin", "x86_64"))'; then
    requirements=requirements-intel-mac.txt
else
    requirements=requirements-graph.txt
fi
if [ "$requirements" = requirements-intel-mac.txt ]; then
    .venv/bin/python -m pip install -r "$requirements"
else
    .venv/bin/python -m pip install -r "$requirements" -r requirements-api.txt
fi
.venv/bin/python -m pip check
.venv/bin/python device_check.py --device CPU --out local-results/setup-cpu.json
echo 'CPU check passed. Launch with .venv/bin/python studio.py'
