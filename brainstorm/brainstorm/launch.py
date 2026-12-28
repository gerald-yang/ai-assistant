"""How each CLI is started: its effort and model, and with full access.

Seats run unattended, so nothing may stop to ask. Every CLI has its own way to
skip its permission requests and the question whether to trust a folder.
"""

import functools
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .store import BoardError, write_atomic

TOOL = Path(__file__).resolve().parents[1]
CLAUDE = ("low", "medium", "high", "xhigh", "max")
AGY = ("none", *CLAUDE)
OMP = ("off", "minimal", *CLAUDE, "auto")


@dataclass
class Launch:
    argv: list
    cwd: Path
    env: dict = field(default_factory=dict)


@functools.cache
def search_path():
    """Where to look for the CLIs: the PATH of the person's own shell.

    The server may be started without it, and installers like nvm's only add
    to the PATH of interactive shells.
    """
    path = os.environ.get("PATH", os.defpath)
    try:
        # A session of its own: an interactive shell would fight over the terminal.
        out = subprocess.run([os.environ.get("SHELL", "/bin/sh"), "-ic", 'printf "\\n<<%s>>\\n" "$PATH"'],
                             stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             timeout=10, start_new_session=True).stdout
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        out = ""
    if found := re.search(r"^<<(.+)>>$", out, re.M):
        path = f"{found[1]}:{path}"
    return ":".join(dict.fromkeys([str(TOOL / "bin"), *filter(None, path.split(":"))]))


def cli(member):
    return os.path.basename(member.argv[0])


def effort(member):
    """The effort this seat will really run at, or None if it can't be set."""
    if member.effort_args or cli(member) in ("claude", "codex", "agy", "omp"):
        return member.effort
    if cli(member) in ("opencode", "opencode2") and member.model:
        return member.effort
    return None


def check(member):
    levels = {"claude": CLAUDE, "agy": AGY, "omp": OMP}.get(cli(member))
    if levels and not member.effort_args and member.effort not in levels:
        raise BoardError(f"{member.name}: {cli(member)} has no effort {member.effort!r}; "
                         f"it takes {', '.join(levels)}")


def prepare(member, session):
    """What to run for a seat. Writes the seat's config file if its CLI needs one."""
    check(member)
    name, argv = cli(member), list(member.argv)
    project, seat_dir = Path(session.info["folder"]), session.seat(member.name).path
    level = [a.replace("{effort}", member.effort) for a in member.effort_args]
    model = ["--model", member.model] if member.model else []

    if name == "claude":
        # It never remembers trust for the home folder, so it would ask there each time.
        cwd = seat_dir if project == Path.home() else project
        return Launch([*argv, *(level or ["--effort", member.effort]), *model,
                       "--dangerously-skip-permissions", "--setting-sources=", "--strict-mcp-config",
                       "--settings", '{"skipDangerousModePermissionPrompt": true}'], cwd)
    if name == "codex":
        # A path is a valid TOML string in the form JSON gives it.
        trusted = f'projects={{{json.dumps(str(project))}={{trust_level="trusted"}}}}'
        return Launch([*argv, *(level or ["-c", f'model_reasoning_effort="{member.effort}"']), *model,
                       "--no-daemon", "--dangerously-bypass-approvals-and-sandbox", "-c", trusted], project)
    if name == "agy":
        return Launch([*argv, *(level or ["--effort", member.effort]), *model, "--no-server",
                       "--dangerously-skip-permissions", "--settings",
                       json.dumps({"trustedWorkspaces": [str(project)]})], project)
    if name in ("opencode", "opencode2"):
        env = {}
        if member.model:
            chosen = member.model if level else f"{member.model}#{member.effort}"
            path = session.path / f"{member.name}.opencode.json"
            path.write_text(json.dumps({"model": chosen, "small_model": member.model}, indent=2) + "\n",
                            encoding="utf-8")
            env["OPENCODE_CONFIG"] = str(path)
        return Launch([*argv, *level, "--standalone", "--auto"], project, env)
    if name == "omp":
        return Launch([*argv, *(level or ["--thinking", member.effort]), *model, "--auto-approve"], project)
    return Launch([*argv, *level], project)


def trust(folder):
    """Have Claude trust a folder, as answering "Yes" to its question once would.

    No flag skips that question. Its settings file is what its own error
    message names for this.
    """
    path = Path(os.environ.get("CLAUDE_CONFIG_DIR") or "~").expanduser() / ".claude.json"
    path = path.resolve()
    lock = path.with_name(path.name + ".lock")  # the one Claude itself takes
    for _ in range(30):
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(0.1)
    else:
        raise BoardError(f"{path} is locked")
    try:
        # Never made up: a Claude that was never started has more to ask anyway.
        config = json.loads(path.read_text(encoding="utf-8"))
        project = config.setdefault("projects", {}).setdefault(str(folder), {})
        if project.get("hasTrustDialogAccepted") is not True:
            project["hasTrustDialogAccepted"] = True
            write_atomic(path, json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    finally:
        lock.rmdir()
