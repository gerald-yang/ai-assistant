#!/bin/bash
# Sets up the Python environment the brainstorm server runs in.
set -e
venv=~/.local/share/brainstorm/venv
python3 -m venv "$venv"
"$venv/bin/pip" install -q -r "$(dirname "$0")/requirements.txt"
