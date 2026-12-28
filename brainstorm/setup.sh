#!/bin/bash
# Sets up the Python environment the brainstorm server runs in, and the command.
set -e
here=$(dirname "$(realpath "$0")")
venv=~/.local/share/brainstorm/venv
python3 -m venv "$venv"
"$venv/bin/pip" install -q -r "$here/requirements.txt"
mkdir -p ~/.local/bin
ln -sf "$here/bin/brainstorm" ~/.local/bin/brainstorm
