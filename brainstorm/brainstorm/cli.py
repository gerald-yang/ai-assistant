"""Brainstorm with several models. Without a command: open a board in this terminal."""

import argparse
import json
import os
import sys
import webbrowser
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
    active = [s for s in Session.all() if s.running]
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
    tag = {
        "pass": "passes",
        "vote": f"votes {entry.get('vote')} on P{entry.get('proposal')}",
        "propose": f"proposes P{entry.get('proposal')} as the conclusion",
        "continue": "next round",
        "ask": "asks the human",
        "summary": "summary",
    }.get(entry["kind"])
    text = " ".join(filter(None, [tag and f"[{tag}]", entry["text"]]))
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
        for entry in entries:
            print(render(entry, session))
    # Only once it is out: a read that failed to print must not lose messages.
    sys.stdout.flush()
    seat.mark_read(last)


def message(args):
    if args.text:
        return " ".join(args.text)
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    if args.kind == "pass":
        return ""
    if sys.stdin.isatty():
        raise BoardError("no text: give it as an argument, with --file, or on stdin")
    return sys.stdin.read()


def cmd_post(args):
    seat = find_session(args.session).seat(args.seat)
    if args.kind == "vote":
        seat.vote(args.choice, message(args))
    else:
        seat.post(message(args), args.kind)
    print("Posted. End your turn now; you'll be woken when there is more.")


def cmd_board(args):
    from .board import open_board
    open_board(args.open, args.seats and [s.strip() for s in args.seats.split(",")])


def cmd_server(args):
    from .server import serve
    serve(fake=args.fake)


def cmd_web(args):
    from .client import Client
    try:
        import segno
    except ImportError as e:
        from . import venv
        venv.enter(e)
    client = Client()
    client.connect()
    links = client.call("POST", "/links")
    minutes = links["expires_in"] // 60
    local = next((link["url"] for link in links["links"] if link["local"]), None)
    remote = next((link["url"] for link in links["links"] if not link["local"]), None)
    if remote:
        print("On your phone or another computer on Tailscale, open this:\n")
        print(f"  {remote}\n")
        if sys.stdout.isatty():
            segno.make(remote, error="l").terminal(compact=True, border=2)
    else:
        print("Only this computer can connect: the server isn't listening on Tailscale.")
    if local:
        opened = not args.no_open and webbrowser.open(local)
        print("Opened in this computer's browser." if opened else f"On this computer:\n\n  {local}\n")
    print(f"Each link signs in one browser, within {minutes} minutes. Don't share them.")


def build_parser():
    parser = argparse.ArgumentParser(prog="brainstorm", description=__doc__)
    parser.set_defaults(run=cmd_board)
    # Not `session`: the commands below have a --session too, and would reset it.
    parser.add_argument("--session", dest="open", metavar="ID", help="come back to this session")
    parser.add_argument("--seats", metavar="A,B", help="only these seats from the config")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    seat = argparse.ArgumentParser(add_help=False)
    seat.add_argument("--as", dest="seat", required=True, metavar="SEAT", help="your seat's name")
    seat.add_argument("--session", metavar="ID", help="default: the one that is running")

    text = argparse.ArgumentParser(add_help=False)
    text.add_argument("text", nargs="*", help="the text (default: stdin)")
    text.add_argument("--file", help="read the text from a file")

    read = commands.add_parser("read", parents=[seat], help="show what's new on the board")
    read.add_argument("--all", action="store_true", help="the whole discussion, your posts too")
    read.add_argument("--json", action="store_true")
    read.set_defaults(run=cmd_read)

    post = commands.add_parser("post", parents=[seat, text], help="post to the board")
    post.add_argument("--pass", dest="kind", action="store_const", const="pass",
                      default="message", help="nothing to add this round")
    post.set_defaults(run=cmd_post)

    vote = commands.add_parser("vote", parents=[seat], help="vote on the proposal, with a reason")
    vote.add_argument("choice", choices=["yes", "no"])
    vote.add_argument("text", nargs="*", help="the reason (default: stdin)")
    vote.add_argument("--file", help="read the reason from a file")
    vote.set_defaults(run=cmd_post, kind="vote")

    for name, kind, about in [
        ("continue", "continue", "chair: start another round, with what to focus on"),
        ("propose", "propose", "chair: put a conclusion to the vote"),
        ("ask-human", "ask", "chair: pause and ask the human"),
        ("summary", "summary", "chair: answer a request for a summary"),
    ]:
        command = commands.add_parser(name, parents=[seat, text], help=about)
        command.set_defaults(run=cmd_post, kind=kind)

    web = commands.add_parser("web", help="open the web board, here or on your phone")
    web.add_argument("--no-open", action="store_true", help="only show the links")
    web.set_defaults(run=cmd_web)

    server = commands.add_parser("server", help="run the board's server")
    server.add_argument("--fake", action="store_true",
                        help="scripted seats instead of models, to try the API")
    server.set_defaults(run=cmd_server)
    return parser


def main(argv=None):
    parser = build_parser()
    args, rest = parser.parse_known_args(argv)
    if rest:
        # argparse gives up on words that follow an option: vote yes --as codex "why"
        if "text" not in args or any(word.startswith("-") for word in rest):
            parser.error(f"unrecognized arguments: {' '.join(rest)}")
        args.text += rest
    try:
        args.run(args)
    except (BoardError, OSError, UnicodeError) as e:
        print(f"brainstorm: {e}", file=sys.stderr)
        return 1
    return 0
