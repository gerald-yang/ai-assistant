"""Scripted seats, to try the server and its clients without any model.

They run the real commands, so everything but the models' judgement is real.
"""

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from .engine import Status

CLI = Path(__file__).resolve().parents[1] / "bin" / "brainstorm"


class FakeDriver:
    def __init__(self, session, members, space=None, resume=False, think=None):
        self.think = float(os.environ.get("BRAINSTORM_FAKE_DELAY", 1)) if think is None else think
        self.session = session
        self.turns = {}  # name -> the event that cancels its turn
        self.states = {}
        self.lock = threading.Lock()

    def open(self, name):
        self.states[name] = Status("ready")

    def state(self, name):
        return self.states[name]

    def terminal(self, name):
        return None

    def attached(self, name):
        return False

    def wake(self, name, text):
        cancelled = threading.Event()
        self.turns[name] = cancelled
        self.states[name] = Status("working", "thinking")
        threading.Thread(target=self._turn, args=(name, text, cancelled), daemon=True).start()

    def interrupt(self, name):
        with self.lock:
            self.turns[name].set()
            self.states[name] = Status("ready")

    def close(self):
        for cancelled in self.turns.values():
            cancelled.set()

    def end(self):
        self.close()

    @staticmethod
    def end_stopped(session_id):
        pass

    def _turn(self, name, text, cancelled):
        status = Status("ready")
        try:
            self._run("read", name)
            if cancelled.wait(self.think):
                return
            number = int((re.search(r"Round (\d+)", text) or [0, 0])[1])
            if "final summary" in text:
                self._run("summary", name, "### Conclusion\nDo the simplest thing that works.")
            elif "brainstorm summary" in text:
                self._run("summary", name, "Agreed: nothing yet.\nDisputed: everything.")
            elif "brainstorm propose" in text:
                if number % 2:
                    self._run("continue", name, "Which of these ideas would you drop?")
                else:
                    self._run("propose", name, "Do the simplest thing that works.")
            elif "brainstorm report" in text:
                self._run("report", name, "Done as asked.")
            elif "brainstorm vote" in text:
                self._run("vote", name, "I can stand behind it.", "yes")
            else:
                self._run("post", name, f"This is what {name} thinks in round {number}.")
        except subprocess.CalledProcessError as e:
            status = Status("error", e.stderr.strip())
        finally:
            with self.lock:
                if not cancelled.is_set():
                    self.states[name] = status

    def _run(self, command, name, text="", *args):
        subprocess.run([sys.executable, CLI, command, *args, "--session", self.session.id,
                        "--as", name], input=text, text=True, capture_output=True, check=True)
