"""A client of the server's API. The board uses nothing else to reach a session."""

import hashlib
import http.client
import json
import os
import shutil
import subprocess
import time
import urllib.parse

from .launch import TOOL
from .store import BoardError, home

SILENCE = 40  # seconds; the server sends something every 15


class Unreachable(BoardError):
    pass


class Client:
    def __init__(self):
        self.url = self.token = None

    def connect(self):
        """Find the server, starting it if needed."""
        if self._try():
            return
        start_server()
        for _ in range(100):
            time.sleep(0.1)
            if self._try():
                return
        raise BoardError("the server didn't start; run `brainstorm server` to see why")

    def _try(self):
        try:
            self.find()
            self.sessions()
            return True
        except Unreachable:
            return False

    def find(self):
        # Read again each time: a restarted server may be somewhere else.
        try:
            self.url = json.loads((home() / "server.json").read_text())["url"]
            self.token = (home() / "token").read_text().strip()
        except (FileNotFoundError, ValueError, KeyError) as e:
            raise Unreachable("the server isn't running") from e

    def _open(self, method, path, body=None, timeout=15):
        if not self.url:
            self.find()
        connection = http.client.HTTPConnection(urllib.parse.urlsplit(self.url).netloc,
                                                timeout=timeout)
        try:
            connection.request(method, f"/api/v1{path}",
                               None if body is None else json.dumps(body),
                               {"Authorization": f"Bearer {self.token}",
                                "Content-Type": "application/json"})
            response = connection.getresponse()
        except (OSError, http.client.HTTPException) as e:
            connection.close()
            raise Unreachable("the server isn't answering") from e
        if response.status >= 400:
            text = response.read()
            connection.close()
            try:
                detail = json.loads(text)["detail"]
            except (ValueError, KeyError, TypeError):
                detail = f"the server answered {response.status}"
            raise BoardError(detail if isinstance(detail, str) else json.dumps(detail))
        return connection, response

    def call(self, method, path, body=None):
        connection, response = self._open(method, path, body)
        try:
            return None if response.status == 204 else json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise Unreachable("the server's answer was cut short") from e
        finally:
            connection.close()

    def sessions(self):
        return self.call("GET", "/sessions")

    def session(self, session_id):
        return self.call("GET", f"/sessions/{urllib.parse.quote(session_id, safe='')}")

    def follow(self, session_id, after):
        """Yield (event, data) until the connection ends."""
        connection, response = self._open("GET", f"/sessions/{session_id}/events?after={after}",
                                          timeout=SILENCE)
        event = data = None
        try:
            for raw in response:
                field, _, value = raw.decode().rstrip("\n").partition(": ")
                if field == "event":
                    event = value
                elif field == "data":
                    data = json.loads(value)
                elif not field and event:
                    yield event, data
                    event = None
        except (OSError, http.client.HTTPException, ValueError):
            pass
        finally:
            connection.close()


def server_name():
    """Its hc name. A server with its own BRAINSTORM_HOME can run beside the usual one."""
    if "BRAINSTORM_HOME" not in os.environ:
        return "brainstorm-server"
    return f"brainstorm-server-{hashlib.sha256(str(home()).encode()).hexdigest()[:6]}"


def start_server():
    """Run the server in an hc terminal that no tab shows, so it outlives this one."""
    if not shutil.which("hc"):
        raise BoardError("the server isn't running, and hc isn't installed to start it; "
                         "run `brainstorm server` in another terminal")
    env = [f"{k}={os.environ[k]}" for k in ("BRAINSTORM_HOME", "BRAINSTORM_CONFIG")
           if k in os.environ]
    done = subprocess.run(["hc", "run", "--bg", "--rm", "--no-parent", "--no-notify", "--json",
                           "--name", server_name(), "--cwd", str(home().parent), "--",
                           "env", *env, str(TOOL / "bin" / "brainstorm"), "server"],
                          capture_output=True, text=True, timeout=30)
    # name_taken: another board is starting it right now.
    if done.returncode and "name_taken" not in done.stderr:
        raise BoardError(f"couldn't start the server: {done.stderr.strip()}")
