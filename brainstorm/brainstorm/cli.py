"""Brainstorm with several models. Without a command: open a board in this terminal."""

import argparse
import json
import os
import shutil
import sys
import unicodedata
import webbrowser
from datetime import datetime
from pathlib import Path

from .store import HUMAN, SEAT_COMMANDS, BoardError, LogWriter, Session, home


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
        "report": "reports back",
    }.get(entry["kind"])
    if only := entry.get("only"):
        tag = f"for {only} alone"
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
    if args.action == "start":
        start(args.fake)
    elif args.action == "stop":
        stop()
    else:
        from .server import serve
        serve(fake=args.fake)


def start(fake):
    from .client import Client, server_info
    already = Client().connect(fake)
    info = server_info()
    where = " and ".join(info.get("urls", [info["url"]]))
    print(f"The server is {'already running' if already else 'running'} on {where}")


def stop():
    from .client import Client, stop_server
    try:
        running = sum(s["running"] for s in Client().sessions())
    except BoardError:
        running = 0  # it may be stuck, and still has to stop
    if not stop_server():
        print("The server isn't running.")
        return
    print("The server is stopped.")
    if running:
        print(f"{running} {'session was' if running == 1 else 'sessions were'} running. Their models' "
              "tabs stay open, and `brainstorm --session ID` resumes one (`brainstorm list --all` shows them).")


def fit(text, width):
    """Cut to a number of terminal columns; Chinese characters and such take two."""
    used = keep = 0
    for i, char in enumerate(text, 1):
        used += 2 if unicodedata.east_asian_width(char) in "WF" else 1
        if used < width:
            keep = i  # still room for the dots
        if used > width:
            return text[:keep] + "…"
    return text


def describe(s):
    if not s["running"]:
        return {"finished": "finished", "killed": "killed"}.get(s["state"], "stopped")
    if blocked := [seat["name"] for seat in s["seats"] if seat["state"] == "blocked"]:
        return f"{', '.join(blocked)} needs you"
    if s["state"] == "waiting":
        return "waiting for you"
    if s["phase"] == "task":
        return "the chair is working"
    return f"round {s['round']}" if s["state"] == "discussing" else s["state"]


def cmd_list(args):
    from .client import Client, Unreachable
    from .export import clean
    try:
        sessions = Client().sessions()
    except Unreachable:  # then nothing is running, whatever a crash left behind
        sessions = [{**s.info, "id": s.id, "running": False} for s in Session.all()]
    shown = [s for s in sessions if s["running"] or args.all]
    shown.sort(key=lambda s: (s["running"], s["created"]), reverse=True)
    rows = [(s["id"], describe(s), datetime.fromisoformat(s["created"]).astimezone().strftime("%b %d %H:%M"),
             Path(s["folder"]).name, " ".join(clean(s["topic"]).split()) or "(no topic yet)") for s in shown]
    if rows:
        rows.insert(0, ("SESSION", "STATE", "STARTED", "FOLDER", "TOPIC"))
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        room = shutil.get_terminal_size().columns if sys.stdout.isatty() else sys.maxsize
        for row in rows:
            line = "  ".join([*(cell.ljust(width) for cell, width in zip(row, widths)), row[4]])
            print(fit(line, room))
    else:
        print("No brainstorms yet." if args.all or not sessions else "No brainstorm is running.")
    stopped = sum(not s["running"] and s["state"] != "finished" for s in sessions)
    if stopped and not args.all:
        print(f"\n{stopped} stopped or killed; `brainstorm list --all` shows them, "
              "`brainstorm --session ID` resumes one, and `brainstorm kill ID` removes it.")


def cmd_kill(args):
    for session in [Session.open(i) for i in dict.fromkeys(args.ids)]:  # all of them exist
        kill(session, args.yes)


def kill(session, sure):
    """End a running session, or remove one that isn't running."""
    from .client import Client, Unreachable
    path = f"/sessions/{session.id}"
    try:
        client = Client()
        if client.session(session.id)["running"]:
            client.call("POST", f"{path}/kill")
            print(f"Killed {session.id}. The chat is kept: `brainstorm --session {session.id}` "
                  "resumes it, and killing it again removes it.")
            return
        saved = confirm_removal(session, sure)
        client.call("DELETE", path)
    except Unreachable:
        # The log's lock tells a server that is gone from one that is only slow.
        with LogWriter(session):
            from .herdr import kill_terminals
            saved = confirm_removal(session, sure)
            kill_terminals(session.id)  # the models' tabs can still be open
            session.delete()
    print(f"Removed {session.id}." + (f" Its file stays: {saved}" if saved else ""))


def confirm_removal(session, sure):
    """Ask before the only copy of a chat is lost. Returns the saved file, if there is one."""
    from .export import clean
    saved = session.info.get("file")
    if saved and Path(saved).is_file():
        return saved
    if sure or not session.entries():
        return None
    topic = fit(" ".join(clean(session.info["topic"]).split()), 60)
    if not sys.stdin.isatty():
        raise BoardError(f"{session.id} ({topic}) has a chat that isn't saved in a file; "
                         "add --yes to remove it for good")
    print(f"{session.id}: {topic}")
    try:
        answer = input("This chat isn't saved in a file. Remove it for good? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        raise BoardError("not removed")
    return None


def cmd_rename(args):
    from .client import Client, Unreachable
    session, title = Session.open(args.id), " ".join(args.text)
    try:
        title = Client().call("PATCH", f"/sessions/{session.id}", {"topic": title})["topic"]
    except Unreachable:
        with LogWriter(session):  # as in kill
            session.rename(title)
            title = session.info["topic"]
    print(f"{session.id} is now called: {title}")


def cmd_web(args):
    from .client import Client
    try:
        import segno
    except ImportError as e:
        from . import venv
        venv.enter(e)
    client = Client()
    client.connect()
    given = client.call("POST", "/links")
    free = given["sign_in"] != "always" and not args.link  # just the address will do
    links = [(link["url"].partition("#")[0] if free else link["url"], link["local"]) for link in given["links"]]
    remote = next((url for url, local in links if not local), None)
    here = next((url for url, local in links if local), None) or remote
    if remote:
        print("On your phone or another computer on Tailscale, open this:\n")
        print(f"  {remote}\n")
        if sys.stdout.isatty():
            segno.make(remote, error="l").terminal(compact=True, border=2)
    else:
        print("Only this computer can connect: the server isn't listening on Tailscale.")
    if not args.link or not remote:
        if here == remote and not free:
            # Each link works only once, so this computer's browser needs another.
            here = client.call("POST", "/links")["links"][0]["url"]
        opened = not args.no_open and webbrowser.open(here)
        if opened:
            print("Opened in this computer's browser.")
        elif here != remote:
            print(f"On this computer:\n\n  {here}\n")
    if not free:
        print(f"Each link signs in one browser, within {given['expires_in'] // 60} minutes. Don't share them.")
    elif given["sign_in"] == "others":
        print("Your own devices don't have to sign in. For someone else's: brainstorm web --link")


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
        ("report", "report", "chair: say what came of a request for it alone"),
    ]:
        command = commands.add_parser(name, parents=[seat, text], help=about)
        command.set_defaults(run=cmd_post, kind=kind)

    listing = commands.add_parser("list", help="show the running sessions")
    listing.add_argument("--all", action="store_true", help="stopped, killed and finished ones too")
    listing.set_defaults(run=cmd_list)

    ending = commands.add_parser("kill", help="end a running session, or remove one that isn't running")
    ending.add_argument("ids", nargs="+", metavar="ID", help="as `brainstorm list --all` shows it")
    ending.add_argument("-y", "--yes", action="store_true",
                        help="don't ask before removing a chat that isn't saved in a file")
    ending.set_defaults(run=cmd_kill)

    rename = commands.add_parser("rename", help="give a session another title")
    rename.add_argument("id", metavar="ID", help="as `brainstorm list --all` shows it")
    rename.add_argument("text", nargs="+", metavar="TITLE")
    rename.set_defaults(run=cmd_rename)

    web = commands.add_parser("web", help="open the web board, here or on your phone")
    web.add_argument("--no-open", action="store_true", help="only show the links")
    web.add_argument("--link", action="store_true",
                     help="show a link that signs in another device, and don't open the browser")
    web.set_defaults(run=cmd_web)

    server = commands.add_parser("server", help="start or stop the board's server",
                                 description="Without start or stop: run it in this terminal.")
    server.add_argument("action", nargs="?", choices=["start", "stop"],
                        help="start it in the background, or stop it")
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
        if "BRAINSTORM_SEAT" in os.environ and args.command not in SEAT_COMMANDS:
            raise BoardError("only the person can do this, not a seat")
        args.run(args)
    except (BoardError, OSError, UnicodeError) as e:
        print(f"brainstorm: {e}", file=sys.stderr)
        return 1
    return 0
