"""The commands models run from their own shell."""

import argparse
import json
import os
import sys
from pathlib import Path

from .store import HUMAN, BoardError, Session, home


def find_session(session_id):
    if session_id := session_id or os.environ.get("BRAINSTORM_SESSION"):
        return Session.open(session_id)
    # Codex runs inside its seat folder, which says which session it is.
    try:
        inside = Path.cwd().resolve().relative_to((home() / "sessions").resolve())
    except (ValueError, FileNotFoundError):
        inside = None
    if inside and inside.parts:
        return Session.open(inside.parts[0])
    active = [s for s in Session.all() if not s.finished]
    if len(active) == 1:
        return active[0]
    if not active:
        raise BoardError("no brainstorm is running")
    raise BoardError("several brainstorms are running; add --session with one of: "
                     + ", ".join(s.id for s in active))


def render(entry, session):
    sender = entry["from"]
    if sender == HUMAN:
        sender = f"{session.info['human']} (the human)"
    text = entry["text"] or "(no comment)"
    if entry["kind"] == "pass":
        text = f"[passes] {text}"
    # Indented so that no message can fake another one's header.
    body = "\n".join(f"    {line}" for line in text.splitlines())
    return f"#{entry['seq']} {sender}:\n{body}\n"


def cmd_read(args):
    session = find_session(args.session)
    seat = session.seat(args.seat)
    entries, last = seat.history() if args.all else seat.unread()
    if args.json:
        print(json.dumps(entries, ensure_ascii=False, indent=2))
    elif not entries:
        print("Nothing new on the board.")
    else:
        if session.info["topic"]:
            print(f"Topic: {session.info['topic']}\n")
        for entry in entries:
            print(render(entry, session))
        print(f"You are {seat.name}. To reply:\n"
              f"brainstorm post --session {session.id} --as {seat.name} <<'EOF'\n"
              "your message\nEOF")
    # Only once it is out: a read that failed to print must not lose messages.
    sys.stdout.flush()
    seat.mark_read(last)


def cmd_post(args):
    seat = find_session(args.session).seat(args.seat)
    if args.text:
        text = " ".join(args.text)
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.kind == "pass":
        text = ""
    elif sys.stdin.isatty():
        raise BoardError("no message: give it as an argument, with --file, or on stdin")
    else:
        text = sys.stdin.read()
    seat.post(text, args.kind)
    print("Passed." if args.kind == "pass" else "Posted.")


def build_parser():
    parser = argparse.ArgumentParser(prog="brainstorm", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    seat = argparse.ArgumentParser(add_help=False)
    seat.add_argument("--as", dest="seat", required=True, metavar="SEAT", help="your seat's name")
    seat.add_argument("--session", metavar="ID", help="default: the one that is running")

    read = commands.add_parser("read", parents=[seat], help="show what's new on the board")
    read.add_argument("--all", action="store_true", help="the whole discussion, your posts too")
    read.add_argument("--json", action="store_true")
    read.set_defaults(run=cmd_read)

    post = commands.add_parser("post", parents=[seat], help="post to the board")
    post.add_argument("text", nargs="*", help="the message (default: stdin)")
    post.add_argument("--file", help="read the message from a file")
    post.add_argument("--pass", dest="kind", action="store_const", const="pass",
                      default="message", help="nothing to add this round")
    post.set_defaults(run=cmd_post)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (BoardError, OSError, UnicodeError) as e:
        print(f"brainstorm: {e}", file=sys.stderr)
        return 1
    return 0
