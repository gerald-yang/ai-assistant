"""The server and the board need packages; the commands models run don't."""

import os
import sys
from pathlib import Path

from .store import BoardError

PYTHON = Path("~/.local/share/brainstorm/venv/bin/python").expanduser()


def enter(error):
    """Start over in brainstorm's own environment after a failed import."""
    if PYTHON.exists() and Path(sys.prefix) != PYTHON.parents[1]:
        sys.stdout.flush()
        os.execv(PYTHON, [str(PYTHON), *sys.argv])
    raise BoardError(f"{error.name} is missing; run {Path(__file__).resolve().parents[1]}/setup.sh"
                     ) from error
