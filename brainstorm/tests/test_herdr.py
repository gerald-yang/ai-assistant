import json
import os
import sys
import tempfile
import tomllib
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainstorm import config, herdr, launch  # noqa: E402
from brainstorm.config import Member  # noqa: E402
from brainstorm.engine import Status  # noqa: E402
from brainstorm.store import BoardError, Session  # noqa: E402


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"BRAINSTORM_HOME": tmp.name, "BRAINSTORM_CONFIG": "/none"})
        env.start()
        self.addCleanup(env.stop)
        # opencode isn't seated by default, but it can be.
        self.members = [config.load().chair, *config.load().seats,
                        Member("opencode", ("opencode",), "high", "openrouter/qwen/qwen4-35b-a3b")]
        self.session = Session.create([m.name for m in self.members[1:]], tmp.name, "Cache X?")


class Launching(Case):
    def prepare(self, name, **changes):
        member = next(m for m in self.members if m.name == name)
        return launch.prepare(Member(**{**member.__dict__, **changes}), self.session)

    def test_effort_reaches_every_cli(self):
        self.assertIn("--effort high", " ".join(self.prepare("claude").argv))
        self.assertIn('-c model_reasoning_effort="high"', " ".join(self.prepare("codex").argv))
        self.assertIn("--effort high", " ".join(self.prepare("agy").argv))
        config = json.loads(Path(self.prepare("opencode").env["OPENCODE_CONFIG"]).read_text())
        self.assertEqual(config["model"], "openrouter/qwen/qwen4-35b-a3b#high")
        own = Member("x", ("mycli",), "high", effort_args=("--think", "{effort}"))
        self.session.info["seats"].append("x")
        self.assertEqual(launch.prepare(own, self.session).argv, ["mycli", "--think", "high"])

    def test_effort_that_cannot_be_set(self):
        self.assertIsNone(launch.effort(Member("x", ("opencode",), "high")))
        self.assertIsNone(launch.effort(Member("x", ("mycli",), "high")))
        with self.assertRaisesRegex(BoardError, "has no effort 'huge'"):
            self.prepare("claude", effort="huge")

    def test_nothing_stops_to_ask(self):
        folder = self.session.info["folder"]
        for name, flag in (("claude", "--dangerously-skip-permissions"),
                           ("codex", "--dangerously-bypass-approvals-and-sandbox"),
                           ("agy", "--dangerously-skip-permissions"), ("opencode", "--auto")):
            what = self.prepare(name)
            self.assertIn(flag, what.argv)
            self.assertEqual(str(what.cwd), folder)
        self.assertEqual(self.prepare("claude").argv, self.prepare("chair").argv)
        self.session.info["folder"] = folder = '/some/pro"ject 1.0'
        given = [a.partition("=")[2] for a in self.prepare("codex").argv if a.startswith("projects=")]
        self.assertEqual(tomllib.loads(f"projects = {given[0]}"),
                         {"projects": {folder: {"trust_level": "trusted"}}})
        argv = self.prepare("agy").argv
        self.assertEqual(json.loads(argv[argv.index("--settings") + 1]), {"trustedWorkspaces": [folder]})

    def test_claude_trusts_the_folder(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": tmp}):
            path = Path(tmp) / ".claude.json"
            with self.assertRaises(FileNotFoundError):
                launch.trust("/p")
            path.write_text(json.dumps({"theme": "dark", "projects": {"/q": {"x": "é"}, "/p": {"y": 1}}}))
            path.chmod(0o600)
            launch.trust("/p")
            launch.trust("/new")
            self.assertEqual(json.loads(path.read_text()), {"theme": "dark", "projects": {
                "/q": {"x": "é"}, "/p": {"y": 1, "hasTrustDialogAccepted": True},
                "/new": {"hasTrustDialogAccepted": True}}})
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            before = path.stat().st_mtime_ns
            launch.trust("/p")
            self.assertEqual(path.stat().st_mtime_ns, before)
            # Claude is writing it: wait, and leave its lock alone.
            (Path(tmp) / ".claude.json.lock").mkdir()
            with mock.patch.object(launch.time, "sleep"), self.assertRaisesRegex(BoardError, "locked"):
                launch.trust("/other")
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), [".claude.json", ".claude.json.lock"])


class SearchPath(unittest.TestCase):
    def test_comes_from_the_persons_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            shell = Path(tmp) / "shell"
            shell.write_text('#!/bin/sh\necho welcome\nPATH=/from/rc:$PATH\nshift\neval "$1"\n')
            shell.chmod(0o755)
            with mock.patch.dict(os.environ, {"SHELL": str(shell), "PATH": "/usr/bin:/bin"}):
                self.assertEqual(launch.search_path.__wrapped__().split(":")[1:],
                                 ["/from/rc", "/usr/bin", "/bin"])
            with mock.patch.dict(os.environ, {"SHELL": "/nope", "PATH": "/usr/bin"}):
                self.assertEqual(launch.search_path.__wrapped__().split(":")[1:], ["/usr/bin"])


class Seats(Case):
    """Status, from events shaped like hc's."""

    def setUp(self):
        super().setUp()
        self.sent = []
        self.turn = 0
        for target in ("_open_all", "_follow"):
            patch = mock.patch.object(herdr.HerdrDriver, target)
            patch.start()
            self.addCleanup(patch.stop)
        for name, value in (("hc", self.hc), ("app", self.app)):
            patch = mock.patch.object(herdr, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(herdr.shutil, "which", lambda c, path=None: f"/bin/{c}")
        patch.start()
        self.addCleanup(patch.stop)
        self.driver = herdr.HerdrDriver(self.session, self.members)
        self.addCleanup(self.driver.close)
        self.driver.open("codex")

    def hc(self, *args, timeout=0):
        self.sent.append(args)
        if args[0] == "send" and isinstance(self.turn, Exception):
            raise self.turn
        return {"send": json.dumps({"turn": self.turn, "started": True}),
                "read": "Error: bad setting\n\n"}.get(args[0], "{}")

    def app(self, *args):
        if args[0] == "ls":
            tabs = [{"id": i, "name": n} for i, n in self.tabs.items()]
            return json.dumps({"spaces": [{"id": "sp1", "name": "mine", "tabs": tabs}]})
        given = json.loads(args[2])
        self.renames += 1
        if self.renames > 1:  # Herdr loses the first
            self.tabs[given["id"]] = given["name"]
        return "{}"

    def test_names_are_given_until_they_stick(self):
        self.renames, self.tabs = 0, {"tb1": "3", "tb2": None, "other": "logs"}
        self.driver.space = "sp1"
        self.driver.seats = dict.fromkeys(["codex", "agy"], self.driver.seats["codex"])
        with mock.patch.object(self.driver.closed, "wait", return_value=False):
            self.driver._name({"tb1": "codex", "tb2": "agy"})
        self.assertEqual(self.tabs, {"tb1": "codex", "tb2": "agy", "other": "logs"})

    def event(self, kind, **data):
        self.driver.on_event({"method": "event",
                              "params": {"terminal": "t9", "type": kind, "data": data}})

    def report(self, state, **more):
        self.event("status", status={"app": "codex", "state": state, **more})

    def start(self):
        self.event("created", address="t9", labels={"seat": "codex"}, turn=0, status=None)
        self.report("idle")

    def state(self):
        return self.driver.state("codex").state

    def wait_for(self, count):
        for _ in range(200):
            if len(self.sent) >= count:
                time.sleep(0.02)
                return
            time.sleep(0.01)
        self.fail(f"only {self.sent}")

    def test_starting_then_ready(self):
        self.assertEqual(self.state(), "starting")
        self.event("created", address="t9", labels={"seat": "codex"}, turn=0, status=None)
        self.assertEqual(self.state(), "starting")
        self.report("blocked", msg="trust this folder")
        self.assertEqual(self.driver.state("codex"), Status("blocked", "trust this folder"))
        self.report("idle")
        self.assertEqual(self.state(), "ready")

    def test_a_turn_is_over_only_when_it_is_counted(self):
        self.start()
        self.driver.wake("codex", "hello")
        self.assertEqual(self.state(), "working")
        self.wait_for(1)
        self.assertEqual(self.state(), "working")  # sent, but not picked up yet
        self.report("working")
        self.report("done")
        self.assertEqual(self.state(), "working")
        self.event("turn", state="done", turn=1)
        self.assertEqual(self.state(), "ready")
        self.turn = 1
        self.driver.wake("codex", "again")
        self.wait_for(2)
        self.assertEqual(self.state(), "working")

    def test_a_message_that_starts_nothing_is_given_up_on(self):
        self.start()
        self.driver.wake("codex", "hello")
        self.wait_for(1)
        with mock.patch.object(herdr, "GRACE", -1):
            self.assertEqual(self.state(), "ready")

    def test_errors(self):
        self.start()
        self.report("error", msg="old")
        self.driver.wake("codex", "hello")
        self.wait_for(1)
        self.assertEqual(self.state(), "working")
        self.report("working")
        self.report("error", msg="rate limit")
        self.assertEqual(self.driver.state("codex"), Status("error", "rate limit"))
        self.turn = BoardError("t9 is blocked")
        self.driver.wake("codex", "hello")
        self.wait_for(2)
        self.assertEqual(self.driver.state("codex"),
                         Status("error", "couldn't reach it: t9 is blocked"))

    def test_interrupt_follows_a_message_still_on_its_way(self):
        self.start()
        self.driver.wake("codex", "hello")
        self.driver.interrupt("codex")
        self.wait_for(2)
        self.assertEqual([a[0] for a in self.sent], ["send", "interrupt"])

    def test_quitting(self):
        self.start()
        self.event("finished", reason="exited", exit_code=1)
        self.assertEqual(self.driver.state("codex"), Status("gone", "it exited: Error: bad setting"))

    def test_closed_tab_and_other_terminals(self):
        self.start()
        self.driver.on_event({"method": "heartbeat", "params": {"seq": 1}})
        self.driver.on_event({"params": {"terminal": "t1", "type": "finished", "data": {}}})
        self.assertEqual(self.state(), "ready")
        self.event("finished", reason="killed")
        self.assertEqual(self.driver.state("codex"), Status("gone", "its tab was closed"))

    def test_snapshot_after_a_reconnect(self):
        self.driver.on_event({"seq": 5, "terminals": [
            {"address": "t9", "labels": {"seat": "codex"}, "turn": 4, "state": "live",
             "status": {"state": "done"}}]})
        self.assertEqual(self.state(), "ready")
        self.assertEqual(self.driver.seats["codex"].turn, 4)

    def test_terminals_from_before_a_restart(self):
        seat = self.driver.seats["codex"]
        found = [{"address": "t9", "status": "done"}]
        with mock.patch.object(herdr, "hc", lambda *a: json.dumps({"terminals": found})):
            self.assertTrue(self.driver._attach(seat))
        self.assertTrue(self.driver.attached("codex"))
        # A shell that hc left where the model was: not to be written to.
        seat.attached, killed = False, []
        found = [{"address": "t9"}]
        with mock.patch.object(herdr, "hc", lambda *a: killed.append(a) or json.dumps(
                {"terminals": found})):
            self.assertFalse(self.driver._attach(seat))
        self.assertEqual(killed[-1], ("kill", "t9"))
        # Its replacement counts, and what still arrives about the old one doesn't.
        self.start()
        self.event("finished", reason="killed")
        self.driver.on_event({"params": {"type": "created", "terminal": "t10", "data": {
            "address": "t10", "labels": {"seat": "codex"}, "turn": 0, "status": {"state": "idle"}}}})
        self.driver.on_event({"terminals": [
            {"address": "t9", "labels": {"seat": "codex"}, "state": "finished"}]})
        self.assertEqual((self.state(), self.driver.terminal("codex")), ("ready", "t10"))

    def test_end_closes_the_tabs_of_this_session(self):
        self.start()
        calls = []

        def hc(*args):
            calls.append(args)
            if args == ("kill", "t1"):
                raise BoardError("it's gone")
            return json.dumps({"terminals": [{"address": "t1"}, {"address": "t2"}]})
        with mock.patch.object(herdr, "hc", hc):
            self.driver._kill_all()
        self.assertIn(f"brainstorm={self.session.id}", calls[0])
        self.assertEqual(calls[1:], [("kill", "t1"), ("kill", "t2")])

    def test_waits_for_a_slow_start(self):
        seat = self.driver.seats["codex"]
        seat.address, tries = "t9", []

        def hc(*args, timeout=0):
            tries.append(args)
            if len(tries) < 4:
                raise BoardError("t9 is still starting: its output has not settled")
            return json.dumps({"turn": 0})
        ask = herdr.Ask(0)
        with mock.patch.object(herdr, "hc", hc), mock.patch.object(self.driver.closed, "wait", return_value=False):
            self.driver._send(seat, ask, "hi")
            self.assertEqual((len(tries), ask.failed, ask.turn), (4, None, 0))
            # Anything else isn't tried again: the message may have arrived.
            tries.clear()
            with mock.patch.object(herdr, "hc", side_effect=BoardError("lost")) as lost:
                self.driver._send(seat, ask, "hi")
            self.assertEqual((lost.call_count, ask.failed), (1, "couldn't reach it: lost"))
            with mock.patch.object(herdr, "STARTING", -1):
                self.driver._send(seat, ask, "hi")
            self.assertIn("still starting", ask.failed)

    def test_no_shell_behind_a_seat(self):
        self.driver.space = "sp1"
        self.driver._open(self.driver.seats["codex"])
        run = next(a for a in self.sent if a[0] == "run")
        program = run[run.index("--") + 1:]
        self.assertEqual(program[0], "env")
        self.assertEqual([p for p in program[1:] if "=" not in p][0], "/bin/codex")
        self.assertIn(f"brainstorm={self.session.id}", run)


class StandIn:
    """Herdr, as far as the driver uses it: tabs of terminals, one above the other."""

    def __init__(self):
        self.tabs, self.labels, self.programs, self.names = {}, {}, {}, {}
        self.window = True
        self.slow = 2  # looks until a terminal with labels has its pane
        self.killed = []

    def add(self, labels, program=(), at=None):
        address = f"t{len(self.labels) + 1}"
        self.labels[address], self.programs[address] = labels, list(program)
        tab = self.tabs.setdefault(labels["herdr.tab"], [])
        tab.insert(len(tab) if at is None else at, address)
        return address

    def hc(self, *args, timeout=0):
        given = dict(a.split("=", 1) for flag, a in zip(args, args[1:]) if flag == "--label")
        if args[0] == "run":
            return json.dumps({"address": self.add(given, args[args.index("--") + 1:])})
        if args[0] == "label":
            self.labels[args[1]] |= dict(a.split("=", 1) for a in args[2:])
        elif args[0] == "kill":
            self.killed.append(args[1])
        elif args[0] == "ls":
            return json.dumps({"terminals": [
                {"address": a, "labels": labels, "status": {"state": "idle"}}
                for a, labels in self.labels.items() if given.items() <= labels.items()]})
        return "{}"

    def app(self, *args):
        if not self.window:
            raise BoardError("no window is open")
        if args[0] == "ls":
            self.slow -= 1
            return json.dumps({"spaces": [{"id": "sp1", "name": "mine", "tabs": [
                {"id": tab, "name": self.names.get(tab), "terminals": [
                    {"terminal": a, "pane": f"pane-{a}"} for a in found if self.slow < 0]}
                for tab, found in self.tabs.items()]}]})
        given = json.loads(args[2])
        if args[1] == "pane.split":
            assert given["direction"] == "down", given
            beside = given["pane"].removeprefix("pane-")
            tab = self.labels[beside]["herdr.tab"]
            new = self.add({"herdr.space": "sp1", "herdr.tab": tab}, given["argv"],
                           self.tabs[tab].index(beside) + 1)
            return json.dumps({"pane": f"pane-{new}", "terminal": new})
        self.names[given.get("id") or given["pane"]] = given["name"]
        return "{}"

    def seats(self, tab):
        return [self.labels[a].get("seat") for a in self.tabs[tab]]


class Tabs(Case):
    def setUp(self):
        super().setUp()
        self.herdr = StandIn()
        for target, name, value in ((herdr.HerdrDriver, "_follow", lambda driver: None),
                                    (herdr, "hc", self.herdr.hc), (herdr, "app", self.herdr.app),
                                    (herdr.launch, "trust", lambda folder: None),
                                    (herdr.shutil, "which", lambda c, path=None: f"/bin/{c}")):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def open(self, count=3, resume=False):
        members = self.members[:count + 1]
        self.driver = herdr.HerdrDriver(self.session, members, "sp1", resume)
        self.addCleanup(self.driver.close)
        self.driver.events = mock.Mock()
        for member in members:
            self.driver.open(member.name)
        self.driver.opener.join(10)
        self.assertFalse(self.driver.opener.is_alive())
        self.assertEqual({n: s.gone for n, s in self.driver.seats.items()}, dict.fromkeys(self.driver.seats))

    def named(self, wanted):
        for _ in range(200):
            if [self.herdr.names.get(t) for t in self.herdr.tabs] == wanted:
                return
            time.sleep(0.02)
        self.fail(f"the names are {self.herdr.names}")

    def test_the_chair_has_a_tab_and_the_seats_share_one(self):
        self.open()
        chair, seats = self.herdr.tabs
        self.assertEqual((self.herdr.seats(chair), self.herdr.seats(seats)),
                         (["chair"], ["claude", "codex", "agy"]))
        self.named(["chair", "seats"])
        self.assertEqual([self.herdr.names.get(f"pane-{a}") for a in self.herdr.tabs[seats]],
                         ["claude", "codex", "agy"])
        for address, labels in self.herdr.labels.items():
            self.assertEqual(labels["brainstorm"], self.session.id)
            program = self.herdr.programs[address]
            self.assertIn(f"BRAINSTORM_SEAT={labels['seat']}", program)
            self.assertEqual(program[0], "env")  # and no shell
        # The status of a pane that was split off only comes with a new look at them all.
        self.assertEqual(self.driver.terminal("codex"), self.herdr.tabs[seats][1])
        self.driver.events.terminate.assert_called_once()

    def test_they_start_in_their_folder(self):
        self.open()
        folder = self.session.info["folder"]
        for address in self.herdr.tabs[list(self.herdr.tabs)[1]][1:]:
            self.assertEqual(self.herdr.programs[address][1:3], ["-C", folder])

    def test_the_order_holds_for_more_seats(self):
        self.open(4)
        self.assertEqual(self.herdr.seats(list(self.herdr.tabs)[1]), ["claude", "codex", "agy", "opencode"])

    def test_one_seat(self):
        self.open(1)
        self.named(["chair", "seats"])
        self.assertEqual([self.herdr.seats(t) for t in self.herdr.tabs], [["chair"], ["claude"]])

    def test_without_a_window_they_still_share_a_tab(self):
        self.herdr.window = False
        self.open()
        self.assertEqual([self.herdr.seats(t) for t in self.herdr.tabs], [["chair"], ["claude", "codex", "agy"]])

    def test_a_seat_that_is_missing_after_a_restart_joins_the_others(self):
        self.open()
        chair, seats = self.herdr.tabs
        gone = self.herdr.tabs[seats].pop(1)
        del self.herdr.labels[gone]
        self.herdr.labels["t7"] = self.herdr.labels["t8"] = {"herdr.tab": "other"}  # so addresses stay unique
        self.driver.close()
        self.open(resume=True)
        self.assertEqual(list(self.herdr.tabs), [chair, seats])
        self.assertEqual(sorted(self.herdr.seats(seats)), ["agy", "claude", "codex"])
        self.assertTrue(self.driver.attached("claude"))
        self.assertFalse(self.driver.attached("codex"))


class RealHc(unittest.TestCase):
    def test_failure_is_explained(self):
        if not herdr.shutil.which("hc"):
            self.skipTest("no hc")
        with self.assertRaisesRegex(BoardError, "no-such-terminal"):
            herdr.hc("get", "no-such-terminal")


if __name__ == "__main__":
    unittest.main()
