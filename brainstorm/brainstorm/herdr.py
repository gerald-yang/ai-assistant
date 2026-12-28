"""Models in Herdr tabs.

Each seat is a terminal that herdr-core (`hc`) runs and Herdr shows because of
its labels. The CLI is the terminal's own program, with no shell around it: if
it quits, there must be nothing left that would run a message as commands.
"""

import json
import os
import queue
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback

from . import launch
from .engine import Status
from .store import BoardError

LABEL = "brainstorm"
GRACE = 20  # seconds a message gets to start a turn
STARTING = 90  # seconds a CLI gets until it can take a message


def hc(*args, timeout=30):
    done = subprocess.run(["hc", *args], capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        try:
            why = json.loads(done.stderr)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            why = done.stderr.strip() or f"hc {args[0]} failed"
        raise BoardError(why)
    return done.stdout


def app(*args):
    done = subprocess.run(["herdr-app", *args], capture_output=True, text=True, timeout=10)
    if done.returncode:
        raise BoardError(done.stderr.strip() or f"herdr-app {args[0]} failed")
    return done.stdout


def kill_terminals(session_id):
    """End every model of a session, whichever server started it. Their tabs close."""
    if not shutil.which("hc"):
        return
    found = json.loads(hc("ls", "--json", "--label", f"{LABEL}={session_id}"))["terminals"]
    for terminal in found:
        try:
            hc("kill", terminal["address"])
        except BoardError:
            pass  # it's gone already


class Ask:
    """A message on its way to a seat, until the turn it starts is over."""

    def __init__(self, changes):
        self.changes = changes  # the seat's status changes so far
        self.turn = None  # its turn count when the message went in
        self.sent = None
        self.failed = None


class SeatTerminal:
    def __init__(self, member):
        self.member = member
        self.address = None
        self.status = None  # as hc reports it
        self.turn = 0
        self.changes = 0
        self.gone = None  # why, once it is
        self.attached = False  # still running from an earlier server
        self.ask = None
        self.jobs = queue.Queue()


class HerdrDriver:
    def __init__(self, session, members, space=None, resume=False):
        for command in ("hc", "herdr-app"):
            if not shutil.which(command):
                raise BoardError(f"{command} isn't installed")
        self.session = session
        self.space = space
        self.resume = resume
        self.seats = {m.name: SeatTerminal(m) for m in members}
        self.launches = {m.name: launch.prepare(m, session) for m in members}
        self.lock = threading.Lock()
        self.opening = queue.Queue()
        self.closed = threading.Event()
        self.events = None
        self.opener = self._thread(self._open_all)
        self._thread(self._follow)

    # What the engine calls. Nothing here waits.

    def open(self, name):
        self.opening.put(name)
        self._thread(self._work, self.seats[name])

    def state(self, name):
        seat = self.seats[name]
        with self.lock:
            return self._state(seat)

    def terminal(self, name):
        return self.seats[name].address

    def attached(self, name):
        return self.seats[name].attached

    def wake(self, name, text):
        seat = self.seats[name]
        with self.lock:
            seat.ask = ask = Ask(seat.changes)
        seat.jobs.put(lambda: self._send(seat, ask, text))

    def interrupt(self, name):
        seat = self.seats[name]
        # After a message still on its way, so that it can't slip through.
        seat.jobs.put(lambda: seat.address and hc("interrupt", seat.address))

    def close(self):
        """Stop watching. The tabs stay: they hold what each model did."""
        self.closed.set()
        self.opening.put(None)
        for seat in self.seats.values():
            seat.jobs.put(None)
        if self.events:
            self.events.terminate()

    def end(self):
        self.close()
        return self._thread(self._kill_all)

    def _kill_all(self):
        self.opener.join()  # or a tab that is just opening would stay
        try:
            kill_terminals(self.session.id)
        except (BoardError, OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            traceback.print_exc()

    @staticmethod
    def end_stopped(session_id):
        kill_terminals(session_id)

    # Status

    def _state(self, seat):
        if seat.gone is not None:
            return Status("gone", seat.gone)
        word = (seat.status or {}).get("state")
        # A background tab that finished says "done" until someone looks at it.
        state = {None: "starting", "idle": "ready", "done": "ready"}.get(word, word)
        now = Status(state, (seat.status or {}).get("msg", "") if state != "ready" else "")
        ask = seat.ask
        if not ask or state in ("blocked", "working"):
            return now
        if ask.failed:
            return Status("error", ask.failed)
        if ask.sent is not None:
            over = seat.turn > ask.turn if state == "ready" else seat.changes > ask.changes
            # Or it never started, or its CLI doesn't count turns.
            if over or time.monotonic() - ask.sent > GRACE:
                return now
        return Status("working")

    def _follow(self):
        """Keep the seats' status current from hc's event stream."""
        while not self.closed.is_set():
            self.events = subprocess.Popen(
                ["hc", "events", "--json", "--label", f"{LABEL}={self.session.id}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            if self.closed.is_set():
                self.events.terminate()
            for line in self.events.stdout:
                try:
                    self.on_event(json.loads(line))
                except Exception:
                    traceback.print_exc()  # one odd event must not end the watch
            self.events.wait()
            self.closed.wait(1)  # hc restarts on updates; its terminals live on

    def on_event(self, message):
        params = message.get("params") or message
        if "terminals" in params:  # the start of a stream, or after falling behind
            with self.lock:
                for terminal in params["terminals"]:
                    self._created(terminal)
            return
        kind, data = params.get("type"), params.get("data") or {}
        with self.lock:
            if kind == "created":
                self._created(data)
                return
            seat = next((s for s in self.seats.values()
                         if s.address and s.address == params.get("terminal")), None)
            if not seat:
                return
            if kind == "status":
                self._set_status(seat, data.get("status"))
            elif kind == "turn":
                seat.turn = data["turn"]
            elif kind == "removed":
                seat.gone = seat.gone or "its tab was closed"
        if kind == "finished":
            why = self._last_words(seat, data)
            with self.lock:
                seat.gone = why

    def _created(self, terminal):
        seat = self.seats.get((terminal.get("labels") or {}).get("seat"))
        if seat and terminal.get("state") == "finished" and terminal["address"] != seat.address:
            return  # one from before
        if seat:
            seat.address, seat.gone = terminal["address"], None
            seat.turn = terminal.get("turn", 0)
            self._set_status(seat, terminal.get("status"))
            if terminal.get("state") == "finished":
                seat.gone = seat.gone or "it exited"

    def _set_status(self, seat, status):
        if (status or {}).get("state") != (seat.status or {}).get("state"):
            seat.changes += 1
        seat.status = status

    def _last_words(self, seat, data):
        if data.get("reason") != "exited":
            return "its tab was closed"
        try:
            lines = [x.strip() for x in hc("read", seat.address).splitlines() if x.strip()]
        except (BoardError, OSError, subprocess.TimeoutExpired):
            lines = []
        return f"it exited: {lines[-1][:200]}" if lines else "it exited"

    # Slow work, on threads of its own

    def _thread(self, target, *args):
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()
        return thread

    def _open_all(self):
        """One at a time, so the tabs come in the config's order."""
        names = {}
        missing = [n for n in self.seats if not (self.resume and self._attach(self.seats[n]))]
        if self.space is None and missing:
            self.space = "sp" + secrets.token_hex(16)
            names[self.space] = self._space_name()
        self._thread(self._name, names)
        while (name := self.opening.get()) is not None:
            seat = self.seats[name]
            if self.closed.is_set():
                return
            if seat.attached:
                continue
            try:
                names[self._open(seat)] = name
            except (BoardError, OSError, subprocess.TimeoutExpired, ValueError) as e:
                with self.lock:
                    seat.gone = f"it didn't start: {e}"

    def _attach(self, seat):
        """Find a seat's terminal from an earlier server, with its model still in it."""
        try:
            found = json.loads(hc("ls", "--json", "--label", f"{LABEL}={self.session.id}",
                                  "--label", f"seat={seat.member.name}"))["terminals"]
            for terminal in found:
                if terminal.get("status"):
                    seat.attached = True
                else:  # after a crash hc leaves a shell in its place
                    hc("kill", terminal["address"])
        except (BoardError, OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            pass
        return seat.attached

    def _open(self, seat):
        what = self.launches[seat.member.name]
        path = launch.search_path()
        program = shutil.which(what.argv[0], path=path)
        if not program:
            raise BoardError(f"{what.argv[0]} isn't installed")
        if launch.cli(seat.member) == "claude":
            try:
                launch.trust(what.cwd)
            except (BoardError, OSError, ValueError, AttributeError) as e:
                print(f"claude may ask whether to trust {what.cwd}: {e}", file=sys.stderr, flush=True)
        env = {"PATH": path, "BRAINSTORM_SEAT": seat.member.name, **what.env}
        if "BRAINSTORM_HOME" in os.environ:
            env["BRAINSTORM_HOME"] = os.environ["BRAINSTORM_HOME"]
        tab = "tb" + secrets.token_hex(16)
        labels = {"herdr.space": self.space, "herdr.tab": tab,
                  LABEL: self.session.id, "seat": seat.member.name}
        hc("run", "--bg", "--no-parent", "--no-notify", "--json", "--cwd", str(what.cwd),
           *(x for k, v in labels.items() for x in ("--label", f"{k}={v}")),
           "--", "env", *(f"{k}={v}" for k, v in env.items()), program, *what.argv[1:])
        return tab

    def _name(self, wanted):
        """Name the new space and tabs, for as long as it takes Herdr to show them.

        A name given while Herdr is still adding tabs can get lost, so this
        looks at what came of it. Later names are the person's to give.
        """
        right = 0
        for _ in range(60):
            if self.closed.wait(0.25):
                return
            todo = dict(wanted)
            try:
                for space in json.loads(app("ls"))["spaces"]:
                    for kind, item in [("space", space), *(("tab", t) for t in space["tabs"])]:
                        name = todo.get(item["id"])
                        if name and item["name"] != name:
                            app("do", f"{kind}.rename", json.dumps({"id": item["id"], "name": name}))
                        elif name:
                            del todo[item["id"]]
            except (BoardError, OSError, ValueError, KeyError, subprocess.TimeoutExpired):
                continue  # no window open; the seats work all the same
            expected = sum(not s.attached for s in self.seats.values()) + (self.space in wanted)
            right = right + 1 if not todo and len(wanted) == expected else 0
            if right == 4:
                return

    def _space_name(self):
        topic = " ".join(self.session.info["topic"].split())
        return f"brainstorm: {topic[:30]}".rstrip(": ")

    def _work(self, seat):
        while (job := seat.jobs.get()) is not None:
            try:
                job()
            except (BoardError, OSError, subprocess.TimeoutExpired):
                pass  # the seat's status tells what became of it

    def _send(self, seat, ask, text):
        give_up = time.monotonic() + STARTING
        try:
            while True:
                try:
                    # hc holds a message back while the person is typing in that tab.
                    result = json.loads(hc("send", "--json", seat.address, text, timeout=90))
                    break
                except BoardError as e:
                    # Refused before anything was typed, so it can't arrive twice.
                    if "still starting" not in str(e) or time.monotonic() > give_up or self.closed.wait(1):
                        raise
        except (BoardError, OSError, ValueError, subprocess.TimeoutExpired) as e:
            with self.lock:
                ask.failed = f"couldn't reach it: {e}"
            return
        with self.lock:
            ask.turn, ask.sent = result["turn"], time.monotonic()
