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


def halves(seats):
    """Which seat to split off which, so that they end up in order and about as high."""
    if len(seats) > 1:
        middle = len(seats) // 2
        yield seats[middle], seats[0]
        yield from halves(seats[:middle])
        yield from halves(seats[middle:])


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
        self.place = {}  # the labels that say which space and tab it's in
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
        """The chair gets a tab, and the seats share one, one above the other."""
        for _ in self.seats:
            if self.opening.get() is None:
                return
        chair = self.seats[self.session.info["chair"]]
        for seat in self.seats.values():
            if self.resume:
                self._attach(seat)
        seats = [s for s in self.seats.values() if s is not chair]
        there = [s for s in seats if s.attached]
        missing = [s for s in seats if not s.attached]

        names = {}
        if self.space is None and (missing or not chair.attached):
            self.space = "sp" + secrets.token_hex(16)
            names[self.space] = self._space_name()
        if not chair.attached:
            chair.place = self._new_tab()
            names[chair.place["herdr.tab"]] = "chair"
        place = there[-1].place if there else self._new_tab()
        if missing and not there:
            names[place["herdr.tab"]] = "seats"
        for seat in missing:
            seat.place = place
        self._thread(self._name, names)

        if not chair.attached:
            self._start(chair)
        if there:
            order = zip(missing, [there[-1], *missing])
        else:
            order = [(seats[0], None), *halves(seats)]
        for seat, above in order:
            self._start(seat, above)
        # hc doesn't announce a terminal that got its labels later. It does list them
        # all, with their status, at the start of a stream.
        if missing and self.events:
            self.events.terminate()
        for seat in missing:
            try:
                app("do", "pane.rename", json.dumps({"pane": self._pane(seat), "name": seat.member.name}))
            except (BoardError, OSError, ValueError, KeyError, subprocess.TimeoutExpired):
                pass  # no window open; its title says what it is

    def _new_tab(self):
        return {"herdr.space": self.space, "herdr.tab": "tb" + secrets.token_hex(16)}

    def _start(self, seat, above=None):
        """Open a seat's terminal: in the lower half of another seat's pane, or in its tab."""
        if self.closed.is_set():
            return
        try:
            try:
                pane = above and self._pane(above)
            except (BoardError, ValueError, KeyError):
                pane = None  # no window open: Herdr will put it beside the others
            if self.closed.is_set():
                return
            if pane:
                self._split(seat, pane)
            else:
                self._open(seat)
        except (BoardError, OSError, subprocess.TimeoutExpired, ValueError, KeyError) as e:
            with self.lock:
                seat.gone = f"it didn't start: {e}"

    def _pane(self, seat):
        """The pane a seat is in. Herdr takes a moment to make one."""
        for _ in range(40):
            for space in json.loads(app("ls"))["spaces"]:
                for tab in space["tabs"]:
                    for terminal in tab["terminals"]:
                        if seat.address and terminal["terminal"] == seat.address:
                            return terminal["pane"]
            if not seat.address or self.closed.wait(0.25):
                break
        raise BoardError(f"{seat.member.name} has no pane")

    def _attach(self, seat):
        """Find a seat's terminal from an earlier server, with its model still in it."""
        try:
            found = json.loads(hc("ls", "--json", "--label", f"{LABEL}={self.session.id}",
                                  "--label", f"seat={seat.member.name}"))["terminals"]
            for terminal in found:
                if terminal.get("status"):
                    seat.attached, seat.address = True, terminal["address"]
                    labels = terminal.get("labels") or {}
                    seat.place = {k: labels[k] for k in ("herdr.space", "herdr.tab") if k in labels}
                else:  # after a crash hc leaves a shell in its place
                    hc("kill", terminal["address"])
        except (BoardError, OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            pass
        return seat.attached

    def _command(self, seat, *options):
        """What runs in a seat's terminal, with no shell around it."""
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
        return ["env", *options, *(f"{k}={v}" for k, v in env.items()), program, *what.argv[1:]]

    def _labels(self, seat):
        return [f"{LABEL}={self.session.id}", f"seat={seat.member.name}"]

    def _open(self, seat):
        labels = [*(f"{k}={v}" for k, v in seat.place.items()), *self._labels(seat)]
        made = json.loads(hc(
            "run", "--bg", "--no-parent", "--no-notify", "--json",
            "--cwd", str(self.launches[seat.member.name].cwd),
            *(x for label in labels for x in ("--label", label)), "--", *self._command(seat)))
        with self.lock:
            seat.address = seat.address or made.get("address")

    def _split(self, seat, pane):
        # A split starts in the other pane's folder.
        command = self._command(seat, "-C", str(self.launches[seat.member.name].cwd))
        made = json.loads(app("do", "pane.split", json.dumps(
            {"pane": pane, "direction": "down", "argv": command})))
        if "terminal" not in made:
            raise BoardError(made.get("error") or "Herdr didn't split the tab")
        with self.lock:
            seat.address = made["terminal"]
        try:
            hc("label", made["terminal"], *self._labels(seat))
        except (BoardError, OSError, subprocess.TimeoutExpired):
            hc("kill", made["terminal"])  # nothing would find it any more
            raise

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
            right = right + 1 if not todo else 0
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
