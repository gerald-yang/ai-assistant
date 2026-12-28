"""How each CLI is started: its effort and model, and what it may touch.

A seat may read the project and post to the board, and nothing else. Every CLI
has its own way to say that, so the limits live here and not in the config,
where leaving one out would be easy to miss.
"""

import functools
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .store import SEAT_COMMANDS, BoardError

TOOL = Path(__file__).resolve().parents[1]
CLAUDE = ("low", "medium", "high", "xhigh", "max")
AGY = ("none", *CLAUDE)
OMP = ("off", "minimal", *CLAUDE, "auto")

# opencode matches a command as text, redirects included. Its seat starts in its
# own folder, so only a redirect with a path in it can reach anything else.
REDIRECTS = [f"brainstorm *>{space}{target}*" for space in ("", " ")
             for target in ("/", "~", "$", "..", '"', "'", "|", "&", "\\")] + ["brainstorm *>  *"]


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
        # Without the person's settings: their allowed commands aren't for seats.
        return Launch([*argv, *(level or ["--effort", member.effort]), *model,
                       "--permission-mode=dontAsk", "--setting-sources=", "--strict-mcp-config",
                       "--tools=Bash,Read,Grep,Glob", "--allowedTools=" + ",".join(
                           f"Bash(brainstorm {c} *)" for c in SEAT_COMMANDS)], project)
    if name == "codex":
        # Its sandbox makes everything but the starting folder read-only.
        return Launch([*argv, *(level or ["-c", f'model_reasoning_effort="{member.effort}"']), *model,
                       "--no-daemon", "-s", "workspace-write", "-a", "never", "-C", str(seat_dir)],
                      seat_dir)
    if name == "agy":
        # read_file rules are what its sandbox mounts, read-only.
        settings = {
            "permissions": {"allow": [f"read_file({p})" for p in (project, session.path, TOOL)],
                            "deny": [f"write_file({project})"]},
            "trustedWorkspaces": [str(seat_dir)],
        }
        return Launch([*argv, *(level or ["--effort", member.effort]), *model, "--no-server",
                       "--mode", "auto", "--settings", json.dumps(settings)], seat_dir)
    if name in ("opencode", "opencode2"):
        def rule(action, effect, resource="*"):
            return {"action": action, "resource": resource, "effect": effect}
        # The last rule that matches wins.
        config = {"permissions": [
            rule("*", "deny"),
            *(rule(a, "allow") for a in ("read", "grep", "glob", "list")),
            rule("external_directory", "allow", f"{project}*"),
            *(rule("shell", "allow", f"brainstorm {c} *") for c in SEAT_COMMANDS),
            *(rule("shell", "deny", r) for r in REDIRECTS),
        ]}
        if member.model:
            chosen = member.model if level else f"{member.model}#{member.effort}"
            config |= {"model": chosen, "small_model": member.model}
        path = session.path / f"{member.name}.opencode.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        return Launch([*argv, *level, "--standalone"], seat_dir, {"OPENCODE_CONFIG": str(path)})
    if name == "omp":
        return Launch([*argv, *(level or ["--thinking", member.effort]), *model], project)
    return Launch([*argv, *level], project)
