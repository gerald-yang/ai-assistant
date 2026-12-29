"""The web board: signing in, and the page itself in a real browser.

    BRAINSTORM_SHOTS=DIR python -m unittest test_web    # keep screenshots
"""

import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_server  # noqa: E402

from brainstorm import cli, config  # noqa: E402
from brainstorm.signin import (  # noqa: E402
    COOKIE_LASTS, LINK_LASTS, Devices, SignIn, needs_no_sign_in)
from brainstorm.store import BoardError, LogWriter, Session  # noqa: E402

CHROME = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
HOSTILE = """\
<script>window.hacked = 1</script><img src="http://example.invalid/a.png" onerror="window.hacked = 2">
![track me](http://example.invalid/b.png) [bad](javascript:window.hacked=3) [good](https://example.invalid/)
[data](data:text/html,x) <a href="javascript:window.hacked=4" onclick="window.hacked=5">raw</a>
<iframe src="http://example.invalid/"></iframe><svg onload="window.hacked=6"></svg>
<form action="http://example.invalid/"><input name=x></form><div style="position:fixed" id="log">over it</div>

A Vec<T> and `<b>code</b>`

""" + "| a | b |\n|---|---|\n| " + "wide " * 60 + "| " + "x" * 400 + " |\n\n```\n" + "y" * 400 + "\n```\n\nthe end of it"


class Cookies(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000.0
        self.signin = SignIn("token", clock=lambda: self.now)

    def test_a_code_works_once_and_not_for_long(self):
        code, late = self.signin.code(), self.signin.code()
        self.assertTrue(self.signin.valid(self.signin.redeem(code)))
        self.assertIsNone(self.signin.redeem(code))
        self.assertIsNone(self.signin.redeem("guess"))
        self.now += LINK_LASTS
        self.assertIsNone(self.signin.redeem(late))

    def test_cookies(self):
        cookie = self.signin.redeem(self.signin.code())
        self.assertTrue(SignIn("token", clock=lambda: self.now).valid(cookie))  # after a restart
        self.assertFalse(SignIn("another", clock=lambda: self.now).valid(cookie))
        end, signature = cookie.split(".")
        for forged in (None, "", ".", end, f"{end}.", f"{int(end) + 1}.{signature}", f"x.{signature}",
                       f"{end}.é", self.signin._sign("name")):
            self.assertFalse(self.signin.valid(forged), forged)
        self.now += COOKIE_LASTS
        self.assertFalse(self.signin.valid(cookie))


class WhoGetsIn(unittest.TestCase):
    def test_rules(self):
        mine, other, lan, here = "100.64.0.1", "100.64.0.2", "192.168.1.5", "127.0.0.1"
        for rule, let_in in (("always", []), ("others", [mine, here]), ("never", [mine, other, here])):
            self.assertEqual([a for a in (mine, other, lan, here) if needs_no_sign_in(rule, a, {mine, lan})],
                             [a for a in (mine, other, lan, here) if a in let_in], rule)

    def test_own_devices(self):
        status = {"Self": {"UserID": 1, "TailscaleIPs": ["100.64.0.1", "fd7a::1"]}, "Peer": {
            "a": {"UserID": 1, "TailscaleIPs": ["100.64.0.2"]}, "b": {"UserID": 2, "TailscaleIPs": ["100.64.0.3"]},
            "c": {"UserID": 1, "TailscaleIPs": ["100.64.0.4"], "Tags": ["tag:ci"]},
            "d": {"UserID": 1, "TailscaleIPs": None}}}
        now = [0]
        devices = Devices(clock=lambda: now[0])

        def answer(*args, **kwargs):
            return subprocess.CompletedProcess([], 0, json.dumps(status))
        with mock.patch("brainstorm.signin.subprocess.run", side_effect=answer) as run:
            self.assertEqual([f"100.64.0.{n}" in devices for n in range(1, 5)], [True, True, False, False])
            self.assertEqual(run.call_count, 1)
            del status["Peer"]["a"]  # taken off the network
            now[0] = devices.FRESH + 1
            self.assertNotIn("100.64.0.2", devices)
            run.side_effect = FileNotFoundError
            now[0] *= 3
            self.assertNotIn("100.64.0.1", devices)  # can't say: sign in

    def test_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.toml"
            with mock.patch.dict(os.environ, {"BRAINSTORM_CONFIG": str(path)}):
                self.assertIn(config.load().sign_in, config.SIGN_IN)  # the shipped one: up to the person
                for text, wanted in (("", "always"), ('sign_in = "never"', "never")):
                    path.write_text(f'[api]\nlisten = "127.0.0.1:1"\n{text}\n')
                    self.assertEqual(config.load().sign_in, wanted)
                path.write_text('[api]\nlisten = "127.0.0.1:1"\nsign_in = false\n')
                with self.assertRaisesRegex(BoardError, "sign_in must be one of"):
                    config.load()


class Listening(unittest.TestCase):
    def load(self, listen):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.toml"
            path.write_text(f"[api]\nlisten = {json.dumps(listen)}\n")
            with mock.patch.dict(os.environ, {"BRAINSTORM_CONFIG": str(path)}):
                return config.load().listen

    def test_addresses(self):
        self.assertEqual(self.load("127.0.0.1:1"), (("127.0.0.1", 1),))
        self.assertEqual(self.load(["[::1]:1", "tailscale:2", "100.64.0.9:3"]),
                         (("::1", 1), ("tailscale", 2), ("100.64.0.9", 3)))
        for bad in ("0.0.0.0:1", "[::]:1", "192.168.1.5:1", "100.128.0.1:1", "8.8.8.8:1", [], "tailscale"):
            with self.assertRaises(BoardError, msg=bad):
                self.load(bad)

    def test_tailscale(self):
        try:
            from brainstorm import server
        except BoardError as e:
            self.skipTest(str(e))
        with mock.patch.object(server, "tailscale_address", return_value="127.0.0.2"):
            sockets, urls = server.listen((("tailscale", 0), ("127.0.0.1", 0)))
        for sock in sockets:
            sock.close()
        self.assertEqual([urllib.parse.urlsplit(u["url"]).hostname for u in urls],
                         ["127.0.0.2", "127.0.0.1"])
        # Off: the server still starts, for this computer.
        with mock.patch.object(server, "tailscale_address", return_value=None), \
                mock.patch("sys.stderr"):
            sockets, urls = server.listen((("tailscale", 0), ("127.0.0.1", 0)))
            sockets[0].close()
            self.assertEqual([u["local"] for u in urls], [True])
            with self.assertRaisesRegex(BoardError, "Tailscale is off"):
                server.listen((("tailscale", 0),))


class Web(test_server.Server):
    def ask(self, method, path, body=None, **headers):
        connection = http.client.HTTPConnection(urllib.parse.urlsplit(self.url).netloc, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, None if body is None else json.dumps(body),
                           {"Content-Type": "application/json", **headers})
        response = connection.getresponse()
        response.body = response.read()
        return response

    def link(self):
        return self.call("POST", "/links")["links"][0]["url"]

    def cookie(self):
        code = self.link().split("#login=")[1]
        response = self.ask("POST", "/api/v1/login", {"code": code})
        self.assertEqual(response.status, 204)
        self.assertEqual(self.ask("POST", "/api/v1/login", {"code": code}).status, 401)
        given = response.getheader("Set-Cookie")
        for part in ("HttpOnly", "SameSite=strict", "Path=/"):
            self.assertIn(part, given)
        return given.split(";")[0]

    def test_cookie(self):
        cookie = self.cookie()
        self.assertEqual(self.ask("GET", "/api/v1/sessions").status, 401)
        self.assertEqual(self.ask("GET", "/api/v1/sessions", Cookie=cookie).status, 200)
        self.assertEqual(self.ask("GET", "/api/v1/sessions", Cookie=cookie + "0").status, 401)
        # Pages on other ports of this computer get the cookie sent along as well.
        new = {"folder": str(self.home), "seats": ["codex"]}
        for origin in ({}, {"Origin": "null"}, {"Origin": "http://127.0.0.1:1"},
                       {"Origin": "http://evil.example"}):
            self.assertEqual(self.ask("POST", "/api/v1/sessions", new, Cookie=cookie, **origin).status, 403)
        self.assertEqual(self.call("GET", "/sessions"), [])
        self.assertEqual(self.ask("POST", "/api/v1/sessions", new, Cookie=cookie, Origin=self.url).status, 201)
        # A browser can't let others in.
        self.assertEqual(self.ask("POST", "/api/v1/links", Cookie=cookie, Origin=self.url).status, 401)
        self.stop()
        self.start()
        self.assertEqual(self.ask("GET", "/api/v1/sessions", Cookie=cookie).status, 200)

    def test_each_browser_gets_its_own_link(self):
        out = subprocess.run([sys.executable, test_server.CLI, "web", "--no-open"], env=self.env,
                             capture_output=True, text=True).stdout
        self.assertIn(f"On this computer:\n\n  {self.url}/#login=", out)
        client = mock.Mock()
        client.call.side_effect = [{"expires_in": 300, "sign_in": "always", "links": [{"url": f"http://ts/#login={n}", "local": False}]}
                                   for n in (1, 2)]
        with mock.patch("brainstorm.client.Client", return_value=client), \
                mock.patch.object(cli.webbrowser, "open", return_value=True) as opened, \
                mock.patch("builtins.print") as printed:
            cli.cmd_web(mock.Mock(no_open=False, link=False))
        opened.assert_called_once_with("http://ts/#login=2")
        self.assertIn("http://ts/#login=1", str(printed.call_args_list))

    def test_without_signing_in(self):
        path = Path(self.env["BRAINSTORM_CONFIG"])
        path.write_text(path.read_text() + 'sign_in = "others"\n')
        self.stop()
        self.start()
        host = urllib.parse.urlsplit(self.url).netloc
        self.assertEqual(json.loads(self.ask("GET", "/api/v1/login").body), {"allowed": True, "signed_in": False})
        self.assertEqual(self.ask("GET", "/api/v1/sessions").status, 200)
        new = {"folder": str(self.home), "seats": ["codex"]}
        # Other sites still can't use this browser, not even with a name that points here.
        for headers in ({}, {"Origin": "http://evil.example"}, {"Origin": "null"}):
            self.assertEqual(self.ask("POST", "/api/v1/sessions", new, **headers).status, 403)
        evil = {"Host": "evil.example", "Origin": "http://evil.example"}
        self.assertEqual(self.ask("GET", "/api/v1/sessions", **evil).status, 401)
        self.assertEqual(self.ask("POST", "/api/v1/sessions", new, **evil).status, 401)
        self.assertEqual(self.ask("GET", "/api/v1/sessions", Host=host, **{"X-Forwarded-For": "8.8.8.8"}).status, 200)
        self.assertEqual(self.ask("POST", "/api/v1/sessions", new, Origin=self.url).status, 201)
        self.assertEqual(self.ask("POST", "/api/v1/links", Origin=self.url).status, 401)

        def web(*args):
            return subprocess.run([sys.executable, test_server.CLI, "web", "--no-open", *args], env=self.env,
                                  capture_output=True, text=True).stdout
        self.assertNotIn("#login=", web())
        self.assertIn("#login=", web("--link"))

    def test_options(self):
        self.assertEqual(self.call("GET", "/options")["folders"], [])
        self.new(seats=["codex"])
        options = self.call("GET", "/options")
        self.assertEqual(options["folders"], [str(self.home)])
        [agy] = [s for s in options["seats"] if s["name"] == "agy"]
        self.assertEqual((agy["model"], agy["effort"]), ("gemini-4-neon", "high"))
        self.assertIn("Say what you think", agy["role"])
        self.assertNotIn("chair", [s["name"] for s in options["seats"]])

    def test_page(self):
        for path in ("/", "/web/app.js", "/web/vendor/purify.js"):
            response = self.ask("GET", path)
            self.assertEqual(response.status, 200)
            self.assertIn("default-src 'none'", response.getheader("Content-Security-Policy"))
        for path in ("/web/../server.py", "/web/%2e%2e/server.py", "/web/..%2fserver.py"):
            self.assertEqual(self.ask("GET", path).status, 404)

    @unittest.skipUnless(CHROME and shutil.which("node"), "needs Chrome and Node")
    def test_in_a_browser(self):
        with mock.patch.dict(os.environ, {"BRAINSTORM_HOME": str(self.home)}):
            session = Session.create(["codex"], self.home, "Hostile <b>topic</b>", "gerald", "chair")
            log = LogWriter(session)
            log.append("human", "Hostile <b>topic</b>")
            log.append("codex", HOSTILE)
            # From before /summarize was removed.
            log.append("chair", "so far", kind="summary", to="human", upto=2, hidden=1)
            log.close()
            session.update(state="suspended")
            # People paste whole reviews as the topic.
            pasted = "A review of my patch:\n\n" + "1. This_is_a_long_finding(with, code) in it. " * 60
            long = Session.create(["codex"], self.home, pasted, "gerald", "chair")
            log = LogWriter(long)
            log.append("human", pasted)
            log.append("codex", "what I think of it")
            log.close()
            long.update(state="suspended")
        running = self.new(topic="How should we cache the results?", seats=["claude", "codex", "agy"])
        used = self.link()
        self.ask("POST", "/api/v1/login", {"code": used.split("#login=")[1]})
        given = {"link": self.link(), "used": used, "running": running["id"], "hostile": session.id, "long": long.id,
                 "server": self.server.pid, "shots": os.environ.get("BRAINSTORM_SHOTS")}
        done = subprocess.run(["node", str(Path(__file__).with_name("browser.mjs")), CHROME,
                               json.dumps(given)], capture_output=True, text=True, timeout=170)
        self.assertTrue(done.stdout, done.stderr)
        results = json.loads(done.stdout)
        self.assertGreater(len(results), 20)
        for name, result in results.items():
            with self.subTest(name):
                self.assertIs(result, True, result)
        self.server.communicate(timeout=10)


# Only what's defined here; the server's own tests run from their file.
for name in [n for n in dir(test_server.Server) if n.startswith("test_")]:
    setattr(Web, name, None)


if __name__ == "__main__":
    unittest.main()
