"""The real server and the real seat commands, with scripted models."""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainstorm.client import Client, Unreachable  # noqa: E402
from brainstorm.store import BoardError  # noqa: E402

CLI = Path(__file__).resolve().parents[1] / "bin" / "brainstorm"
VENV = Path("~/.local/share/brainstorm/venv/bin/python").expanduser()


@unittest.skipUnless(VENV.exists(), "run brainstorm/setup.sh first")
class Server(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name) / "home"
        config = Path(tmp.name) / "config.toml"
        config.write_text(f'output_dir = "{tmp.name}/out"\n[api]\nlisten = "127.0.0.1:0"\n')
        self.env = {**os.environ, "BRAINSTORM_HOME": str(self.home),
                    "BRAINSTORM_CONFIG": str(config), "BRAINSTORM_FAKE_DELAY": "0.1"}
        self.start()
        self.addCleanup(lambda: self.server.poll() is None and self.stop())

    def start(self):
        self.server = subprocess.Popen([sys.executable, CLI, "server", "--fake"], env=self.env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        line = self.server.stdout.readline()
        self.assertIn("brainstorm server on", line)
        self.url = json.loads((self.home / "server.json").read_text())["url"]
        self.token = (self.home / "token").read_text()

    def stop(self, how=signal.SIGTERM):
        self.server.send_signal(how)
        output = self.server.communicate(timeout=10)[0]
        self.assertEqual(output, "")

    def request(self, method, path, body=None, token=None, headers=()):
        request = urllib.request.Request(
            f"{self.url}/api/v1{path}", method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token or self.token}",
                     "Content-Type": "application/json", **dict(headers)})
        return urllib.request.urlopen(request, timeout=20)

    def call(self, *args, **kwargs):
        with self.request(*args, **kwargs) as response:
            return json.load(response)

    def status_of(self, *args, **kwargs):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request(*args, **kwargs)
        caught.exception.close()
        return caught.exception.code

    def new(self, **fields):
        return self.call("POST", "/sessions", {"folder": str(self.home), **fields})

    def follow(self, path, until, headers=()):
        events, event = [], {}
        with self.request("GET", path, headers=headers) as stream:
            for raw in stream:
                line = raw.decode().rstrip("\n")
                if line.startswith(":"):
                    continue
                if line:
                    key, _, value = line.partition(": ")
                    event[key] = value
                    continue
                event["data"] = json.loads(event["data"])
                events.append(event)
                if until(event):
                    return events
                event = {}

    def test_discussion_to_a_conclusion(self):
        session = self.new(topic="How should we cache X?")
        path = f"/sessions/{session['id']}"
        self.assertEqual([(s["name"], s["effort"]) for s in session["seats"]],
                         [(n, "high") for n in ("chair", "claude", "codex", "agy")])
        events = self.follow(path + "/events", lambda e: e["event"] == "status"
                             and e["data"]["state"] == "waiting")
        self.assertEqual(events[-1]["data"]["reason"], "concluded")
        self.assertEqual(set(events[-1]["data"]["proposal"]["votes"].values()), {"yes"})
        entries = [e["data"] for e in events if e["event"] == "entry"]
        self.assertEqual([e["seq"] for e in entries], list(range(1, len(entries) + 1)))
        self.assertEqual(self.call("GET", path + "/messages"), entries)
        self.assertEqual(self.call("GET", path + "/messages?after=3"), entries[3:])
        # A dropped connection carries on from the last event it saw.
        again = self.follow(path + "/events", lambda e: e["event"] == "status",
                            headers={"Last-Event-ID": "3"})
        self.assertEqual([e["data"] for e in again[:-1]], entries[3:])

        self.assertTrue(self.call("POST", path + "/summarize")["summary_pending"])
        summary = self.follow(path + f"/events?after={len(entries)}",
                              lambda e: e["event"] == "entry")[-1]["data"]
        self.assertEqual((summary["kind"], summary["to"]), ("summary", "human"))

    def test_stop_post_and_next(self):
        path = f"/sessions/{self.new(seats=['codex', 'claude'])['id']}"
        self.assertEqual(self.status_of("POST", path + "/next"), 409)
        self.assertEqual(self.call("POST", path + "/messages", {"text": "hi"})["from"], "human")
        self.assertEqual(self.call("POST", path + "/stop")["reason"], "stopped")
        self.assertEqual(self.call("POST", path + "/next")["round"], 2)
        self.assertEqual(self.call("GET", path)["topic"], "hi")

    def test_roles(self):
        path = f"/sessions/{self.new(seats=['codex', 'agy'])['id']}"
        usual = self.call("GET", path)["roles"]
        self.assertIn("Say what you think", usual["codex"])
        self.assertEqual(self.call("POST", path + "/role", {"seat": "codex", "role": "Doubt it."})["roles"],
                         {**usual, "codex": "Doubt it."})
        self.assertEqual(self.call("GET", path)["reason"], "topic")
        self.assertEqual(self.status_of("POST", path + "/role", {"seat": "chair", "role": "x"}), 409)
        self.stop()
        self.start()
        self.assertEqual(self.call("POST", path + "/resume")["roles"]["codex"], "Doubt it.")
        self.assertEqual(self.call("POST", path + "/role", {"seat": "codex"})["roles"], usual)

    def test_start_with_roles(self):
        new = self.new(topic="Cache X?", seats=["codex", "agy"], roles={"codex": "Doubt it."})
        self.assertEqual(new["roles"]["codex"], "Doubt it.")
        self.assertIn("Say what you think", new["roles"]["agy"])
        entries = self.call("GET", f"/sessions/{new['id']}/messages")
        self.assertIn("Doubt it.", entries[0]["text"])  # before the topic, so the first round has it
        self.assertEqual(entries[1]["text"], "Cache X?")
        for roles in ({"claude": "x"}, {"chair": "x"}, {"codex": " "}):
            self.assertEqual(self.status_of("POST", "/sessions", {
                "folder": str(self.home), "topic": "x", "seats": ["codex"], "roles": roles}), 409, roles)
        self.assertEqual(len(self.call("GET", "/sessions")), 1)  # none was started

    def test_something_for_the_chair_alone(self):
        path = f"/sessions/{self.new(seats=['codex'])['id']}"
        self.assertEqual(self.status_of("POST", path + "/chair", {"text": "apply it"}), 409)
        self.call("POST", path + "/messages", {"text": "hi"})
        self.call("POST", path + "/stop")
        entry = self.call("POST", path + "/chair", {"text": "apply it"})
        self.assertEqual((entry["text"], entry["only"]), ("apply it", "chair"))
        events = self.follow(path + f"/events?after={entry['seq']}",
                             lambda e: e["event"] == "status" and e["data"]["reason"] == "reported")
        self.assertEqual([(e["data"]["from"], e["data"]["kind"]) for e in events if e["event"] == "entry"],
                         [("chair", "report"), ("system", "state")])

    def test_client(self):
        with mock.patch.dict(os.environ, {"BRAINSTORM_HOME": str(self.home)}):
            c = Client()
            c.connect()
            session = c.call("POST", "/sessions", {"folder": str(self.home), "topic": "hi",
                                                   "seats": ["codex"]})
            seen = []
            for event, data in c.follow(session["id"], 0):
                seen.append((event, data.get("seq")))
                if event == "status" and data["reason"] == "concluded":
                    break
            self.assertEqual([n for e, n in seen if e == "entry"], list(range(1, seen[-2][1] + 1)))
            with self.assertRaisesRegex(BoardError, "no session 'nope'"):
                c.session("nope")
            self.stop()
            with self.assertRaises(Unreachable):
                c.sessions()

    def test_refusals(self):
        self.assertEqual(self.status_of("GET", "/sessions", token="wrong"), 401)
        self.assertEqual(self.status_of("GET", "/sessions/nope"), 404)
        self.assertEqual(self.status_of("GET", "/sessions/..%2f..%2fetc"), 404)
        self.assertEqual(self.status_of("POST", "/sessions", {"folder": "/nope"}), 409)
        self.assertEqual(self.status_of(
            "POST", "/sessions", {"folder": "/tmp", "seats": ["gpt"]}), 409)
        self.assertEqual(self.status_of("POST", "/sessions", {}), 422)
        self.assertEqual((self.home / "token").stat().st_mode & 0o777, 0o600)
        second = subprocess.run([sys.executable, CLI, "server", "--fake"], env=self.env,
                                capture_output=True, text=True, timeout=20)
        self.assertIn("already running", second.stderr)

    def test_every_way_of_stopping_cleans_up(self):
        for how in (signal.SIGINT, signal.SIGTERM):
            self.stop(how)
            self.assertEqual(self.server.returncode, 0)
            self.assertFalse((self.home / "server.json").exists())
            self.start()

    def test_restart_keeps_the_chat(self):
        path = f"/sessions/{self.new(topic='hello')['id']}"
        with self.request("GET", path + "/events"):  # an open stream must not hold up the exit
            started = time.monotonic()
            self.stop(signal.SIGHUP)  # what closing its terminal sends
            self.assertLess(time.monotonic() - started, 5)
        self.assertFalse((self.home / "server.json").exists())
        [stored] = (self.home / "sessions").glob("*/session.json")
        self.assertEqual(json.loads(stored.read_text())["state"], "suspended")
        self.start()
        self.assertEqual(self.call("GET", path)["state"], "suspended")
        self.assertEqual(self.call("GET", path + "/messages")[0]["text"], "hello")
        self.assertEqual(self.status_of("POST", path + "/messages", {"text": "x"}), 409)
        self.assertEqual(self.call("POST", path + "/resume")["reason"], "resumed")
        self.assertEqual(self.call("POST", path + "/messages", {"text": "x"})["text"], "x")
        self.assertEqual(self.call("GET", path)["round"], 2)

    def test_resume_with_a_seat_that_left_the_config(self):
        config = Path(self.env["BRAINSTORM_CONFIG"])
        base = config.read_text()
        seat = '[[seat]]\nname = "{}"\nargv = {}\nmodel = "m/{}"\neffort = "low"\n'
        kept = base + seat.format("codex", '["codex"]', "a")
        config.write_text(kept + seat.format("opencode", '["opencode"]', "b")
                          + seat.format("mine", '["mycli", "--fast"]', "c")
                          + 'effort_args = ["--think", "{effort}"]\nrole = "Doubt it."\n')
        self.stop()
        self.start()
        path = f"/sessions/{self.new(topic='hello')['id']}"
        before = self.call("GET", path)["seats"]
        [stored] = (self.home / "sessions").glob("*/session.json")
        for old in (False, True):
            self.stop()
            config.write_text(kept)
            info = json.loads(stored.read_text())
            self.assertEqual(info["models"]["mine"], {"model": "m/c", "effort": "low", "argv": ["mycli", "--fast"],
                                                      "effort_args": ["--think", "{effort}"], "role": "Doubt it."})
            if old:  # sessions didn't always say how a seat is started
                info["models"] = {n: {"model": m["model"], "effort": m["effort"]} for n, m in info["models"].items()}
                stored.write_text(json.dumps(info))
            self.start()
            seats = self.call("POST", path + "/resume")["seats"]
            facts = [[(s["name"], s["model"], s["effort"]) for s in found if not (old and s["name"] == "mine")]
                     for found in (before, seats)]
            self.assertEqual(*facts)
        # A new one still only gets what the config has.
        self.assertEqual([s["name"] for s in self.new()["seats"]], ["chair", "codex"])

    def cli(self, *args):
        done = subprocess.run([sys.executable, CLI, *args], env=self.env, capture_output=True, text=True)
        return done.stdout + done.stderr

    def test_list_and_kill(self):
        ids = [self.new(topic=t, seats=["codex"])["id"] for t in ("Cache X?", "Tabs or spaces?")]
        out = self.cli("list")
        for session_id, topic in zip(ids, ("Cache X?", "Tabs or spaces?")):
            self.assertRegex(out, rf"(?m)^{session_id} +(round \d|waiting for you) .*  {re.escape(topic)}$")
        self.assertIn(f"Killed {ids[0]}", self.cli("kill", ids[0]))
        out = self.cli("list")
        self.assertNotIn(ids[0], out)
        self.assertIn(ids[1], out)
        self.assertRegex(self.cli("list", "--all"), rf"{ids[0]} +killed")
        path = f"/sessions/{ids[0]}"
        self.assertEqual(self.status_of("POST", path + "/messages", {"text": "x"}), 409)
        self.assertEqual(self.call("GET", path + "/messages")[0]["text"], "Cache X?")
        self.assertIn("add --yes", self.cli("kill", ids[0]))
        # A killed session can be resumed, and one that isn't running can be removed.
        self.assertTrue(self.call("POST", path + "/resume")["running"])
        self.assertEqual(self.status_of("DELETE", path), 409)
        self.stop()
        self.start()
        self.assertIn(f"Removed {ids[1]}", self.cli("kill", "--yes", ids[1]))
        self.assertNotIn(ids[1], self.cli("list", "--all"))
        self.assertEqual(self.status_of("GET", f"/sessions/{ids[1]}"), 404)
        self.assertIn("no session", self.cli("kill", "nope"))

    def test_server_stop(self):
        self.new(topic="Cache X?", seats=["codex"])
        out = self.cli("server", "stop")
        self.assertIn("The server is stopped.\n1 session was running", out)
        self.assertEqual(self.server.communicate(timeout=1)[0], "")  # it has ended already
        self.assertIn("isn't running", self.cli("server", "stop"))
        # A crashed server leaves its address behind; that pid may be anyone's by now.
        bystander = subprocess.Popen(["sleep", "30"])
        self.addCleanup(bystander.wait)
        self.addCleanup(bystander.kill)
        (self.home / "server.json").write_text(json.dumps({"url": "http://127.0.0.1:1", "pid": bystander.pid}))
        self.assertIn("isn't running", self.cli("server", "stop"))
        self.assertIsNone(bystander.poll())
        self.start()
        self.assertIn(f"already running on {self.url}", self.cli("server", "start"))

    def test_rename(self):
        session_id = self.new(topic="A very long\nfirst message " * 9, seats=["codex"])["id"]
        path = f"/sessions/{session_id}"
        out = self.cli("rename", session_id, "Cache", "X")
        self.assertEqual(out, f"{session_id} is now called: Cache X\n")
        self.assertEqual(self.call("GET", path)["topic"], "Cache X")
        self.assertIn("  Cache X\n", self.cli("list"))
        first = self.call("GET", path + "/messages")[0]["text"]
        self.assertTrue(first.startswith("A very long\nfirst message"))
        for bad in ("  \n ", "x" * 201):
            self.assertEqual(self.status_of("PATCH", path, {"topic": bad}), 409)
        with self.request("GET", path + "/export") as response:
            self.assertTrue(response.read().decode().startswith("# Cache X\n"))
        self.cli("kill", session_id)
        self.assertIn("called: Stopped one", self.cli("rename", session_id, "Stopped one"))
        self.stop()
        self.assertIn("called: No server", self.cli("rename", session_id, "No server"))
        self.start()
        self.assertEqual(self.call("GET", path)["topic"], "No server")
        self.assertEqual(self.call("POST", path + "/resume")["topic"], "No server")
        # Named before the first message: that message doesn't change it.
        path = f"/sessions/{self.new(seats=['codex'])['id']}"
        self.call("PATCH", path, {"topic": "Named first"})
        self.call("POST", path + "/messages", {"text": "hello"})
        self.assertEqual(self.call("GET", path)["topic"], "Named first")

    def test_finish(self):
        path = f"/sessions/{self.new(topic='Cache X?', seats=['codex'])['id']}"
        self.assertEqual(self.call("POST", path + "/finish")["state"], "finishing")
        events = self.follow(path + "/events", lambda e: e["event"] == "status"
                             and e["data"]["state"] == "finished")
        file = Path(events[-1]["data"]["file"])
        self.assertEqual(events[-2]["data"]["file"], str(file))
        self.assertIn("## Summary\n\n### Conclusion", file.read_text())
        for _ in range(50):
            if not self.call("GET", path)["running"]:
                break
            time.sleep(0.05)
        self.assertEqual(self.call("GET", path)["file"], str(file))
        with self.request("GET", path + "/export") as response:
            self.assertEqual(response.read().decode(), file.read_text())
        self.assertEqual(self.status_of("POST", path + "/resume"), 409)


if __name__ == "__main__":
    unittest.main()
