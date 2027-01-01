"""The board, with a stand-in for the server. Needs Textual:

    ~/.local/share/brainstorm/venv/bin/python -m unittest discover -s brainstorm/tests
"""

import contextlib
import fcntl
import importlib.util
import io
import json
import os
import pty
import queue
import re
import select
import struct
import subprocess
import sys
import tempfile
import termios
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if not importlib.util.find_spec("textual"):
    raise unittest.SkipTest("needs brainstorm's own Python; see the top of this file")

from textual.widgets import Markdown, Static  # noqa: E402

from brainstorm import board, client  # noqa: E402
from brainstorm.client import Unreachable  # noqa: E402
from brainstorm.store import BoardError  # noqa: E402


def snapshot(**changes):
    def seat(name, role="seat", **more):
        return {"name": name, "role": role, "state": "ready", "detail": "", "answer": None,
                "terminal": f"t-{name}", "effort": "high", "model": None, **more}
    return {"id": "s1", "topic": "", "human": "gerald", "running": True, "state": "waiting",
            "reason": "topic", "phase": None, "round": 0, "round_limit": 0, "proposal": None,
            "seats": [seat("chair", "chair"), seat("codex"), seat("agy", effort=None)], **changes}


def entry(seq, sender, text="", kind="message", to="all", **fields):
    return {"seq": seq, "from": sender, "text": text, "kind": kind, "to": to, **fields}


class StubClient:
    def __init__(self):
        self.events = queue.Queue()
        self.calls = []
        self.methods = []
        self.followed = []
        self.down = False
        self.refuse = self.answer = None
        self.stored = snapshot()
        self.entries = []

    def find(self):
        if self.down:
            raise Unreachable("down")

    def session(self, session_id):
        return self.stored

    def follow(self, session_id, after):
        self.followed.append(after)
        while (event := self.events.get()) is not None:
            yield event

    def call(self, method, path, body=None):
        if method == "GET":
            return self.entries
        self.calls.append((path.removeprefix("/sessions/s1"), body))
        self.methods.append(method)
        if self.refuse:
            raise BoardError(self.refuse)
        return self.answer


class BoardTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = StubClient()
        self.app = board.Board(self.client, snapshot())
        running = self.app.run_test(size=(80, 30))
        self.pilot = await running.__aenter__()
        self.addAsyncCleanup(running.__aexit__, None, None, None)
        self.addCleanup(self.client.events.put, None)
        patch = mock.patch.object(board.time, "sleep", lambda s: None)
        patch.start()
        self.addCleanup(patch.stop)

    async def until(self, check):
        for _ in range(200):
            await self.pilot.pause(0.01)
            if check():
                return
        self.fail(f"timed out; the screen says:\n{self.text()}")

    async def show(self, *entries, **changes):
        for e in entries:
            self.client.events.put(("entry", e))
        self.client.events.put(("status", snapshot(**changes, mark=len(self.client.calls))))
        await self.until(lambda: self.app.session.get("mark") is not None
                         and self.app.last == max([self.app.last, *(e["seq"] for e in entries)])
                         and self.client.events.empty())
        await self.pilot.pause(0.05)

    def text(self, of="*"):
        parts = []
        for widget in self.app.query(of):
            if type(widget) is Static:
                parts.append(str(widget.render()))
            elif isinstance(widget, Markdown):
                parts.append(widget.source)
        return "\n".join(parts)

    async def type(self, text, *keys):
        self.app.query_one(board.Prompt).insert(text)
        await self.pilot.press(*(keys or ("enter",)))
        await self.pilot.pause(0.05)

    async def test_what_is_typed(self):
        await self.type("first line")
        await self.type("two", "ctrl+j")
        await self.type("lines")
        await self.type(" /etc/hosts looks odd")
        await self.type("/etc/hosts looks odd")
        await self.type("/stop")
        await self.type("   ")
        await self.until(lambda: len(self.client.calls) == 5)
        self.assertCountEqual(self.client.calls, [
            ("/messages", {"text": "first line"}), ("/messages", {"text": "two\nlines"}),
            ("/messages", {"text": "/etc/hosts looks odd"}),
            ("/messages", {"text": "/etc/hosts looks odd"}),
            ("/stop", None)])

    async def test_mistyped_commands_are_not_sent(self):
        for text in ("/stopp", "/stop now", "/finish now", "/terminate now", "/summarize"):
            self.app.query_one(board.Prompt).clear()
            await self.type(text)
            self.assertEqual(self.app.query_one(board.Prompt).text, text)
        self.assertEqual(self.client.calls, [])

    def listed(self):
        """The commands on offer, and the one Enter would take."""
        menu = self.app.query_one(board.Commands)
        if not menu.display:
            return None
        return [o.id for o in menu.options], menu.highlighted_option.id

    def typed(self):
        return self.app.query_one(board.Prompt).text

    async def test_a_slash_lists_the_commands(self):
        self.assertIsNone(self.listed())
        await self.pilot.press("/")
        await self.until(self.listed)
        self.assertEqual(self.listed(), (list(board.COMMANDS), "/stop"))
        # All of them fit, each on a line, above the box.
        menu, prompt = self.app.query_one(board.Commands), self.app.query_one(board.Prompt)
        self.assertEqual(menu.region.height, len(board.COMMANDS))
        self.assertLessEqual(menu.region.bottom, prompt.region.y)
        await self.pilot.press("r")
        await self.until(lambda: self.listed() == (["/round", "/role", "/rename"], "/round"))
        await self.pilot.press("x")
        await self.until(lambda: self.listed() is None)
        await self.pilot.press("backspace", "backspace", "backspace")
        await self.pilot.pause(0.05)
        self.assertIsNone(self.listed())

    async def test_only_a_command_brings_up_the_list(self):
        for text in ("/etc/hosts", " /", "a /", "/\n", "/nope", "/chair do", "/stop "):
            self.app.query_one(board.Prompt).load_text(text)
            await self.pilot.pause(0.05)
            self.assertIsNone(self.listed(), text)

    async def test_pick_a_command_from_the_list(self):
        await self.pilot.press("/", "down", "enter")
        await self.until(lambda: self.client.calls == [("/next", None)])
        self.assertEqual((self.typed(), self.listed()), ("", None))
        await self.pilot.press("/", "up")  # round the end
        self.assertEqual(self.listed()[1], "/exit")
        await self.pilot.press("down", "f", "tab")
        self.assertEqual(self.typed(), "/finish ")
        self.assertEqual(self.listed(), (["/finish"], "/finish"))  # it still says how it's used
        await self.pilot.press(*"nosummary", "enter")
        await self.until(lambda: self.client.calls[1:] == [("/finish", {"summary": False})])

    async def test_a_command_that_can_take_more_is_only_filled_in(self):
        for keys, filled in (("/f", "/finish "), ("/c", "/chair "), ("/rou", "/round "), ("/rol", "/role "), ("/re", "/rename ")):
            await self.pilot.press(*(k if k != "/" else "slash" for k in keys), "enter")
            await self.pilot.pause(0.05)
            self.assertEqual(self.typed(), filled)
            self.app.query_one(board.Prompt).clear()
        self.assertEqual(self.client.calls, [])
        await self.pilot.press("/", "f", "enter", "enter")
        await self.until(lambda: self.client.calls == [("/finish", {"summary": True})])

    async def test_escape_closes_the_list_and_stops_nobody(self):
        await self.show(state="discussing", phase="seats")
        await self.pilot.press("/", "s", "escape")
        await self.pilot.pause(0.05)
        self.assertEqual((self.typed(), self.listed()), ("/s", None))
        await self.pilot.press("escape")
        await self.pilot.pause(0.05)
        self.assertEqual(self.client.calls, [])
        await self.pilot.press("enter")  # it's as typed now, and that's no command
        await self.pilot.pause(0.05)
        self.assertEqual((self.typed(), self.client.calls), ("/s", []))
        await self.pilot.press("t")
        await self.until(lambda: self.listed() == (["/stop"], "/stop"))

    async def test_click_a_command(self):
        await self.pilot.press("/")
        await self.until(self.listed)
        await self.pilot.click(board.Commands, offset=(5, 1))
        await self.until(lambda: self.client.calls == [("/next", None)])
        await self.pilot.press("h", "i")
        self.assertEqual(self.typed(), "hi")

    async def test_the_list_leaves_room_in_a_small_window(self):
        await self.pilot.resize_terminal(50, 14)
        await self.pilot.press("/", "up")
        await self.pilot.pause(0.05)
        menu, prompt = self.app.query_one(board.Commands), self.app.query_one(board.Prompt)
        self.assertLessEqual(prompt.region.bottom, 14)
        self.assertGreater(self.app.query_one("#log").region.height, 0)
        self.assertEqual(menu.scroll_offset.y, menu.max_scroll_y)  # the one picked is in view

    async def test_rename(self):
        await self.type("/rename")
        self.assertEqual(self.client.calls, [])
        await self.type("  A shorter   title")
        await self.until(lambda: self.client.calls == [("", {"topic": "A shorter title"})])
        self.assertEqual(self.client.methods, ["PATCH"])
        await self.show(entry(1, "human", "hi"), topic="A shorter title")
        self.assertIn("brainstorm · A shorter title", self.text("#title"))

    async def test_chair(self):
        await self.type("/chair")
        self.assertEqual(self.client.calls, [])
        await self.type(" apply P1,", "ctrl+j")
        await self.type("then run the tests")
        await self.until(lambda: self.client.calls == [
            ("/chair", {"text": "apply P1,\nthen run the tests"})])
        self.assertEqual(self.app.query_one(board.Prompt).text, "")
        await self.show(entry(1, "human", "apply P1", only="chair"), state="discussing", reason=None,
                        phase="task", round=2, round_limit=6)
        self.assertIn("gerald  asks chair  #1", self.text())
        self.assertIn("the chair is working", self.text("#title"))
        self.assertIn("Esc twice stops it", self.text("#hint"))
        await self.show(entry(2, "chair", "applied", kind="report"),
                        entry(3, "system", kind="state", to="human", state="waiting", reason="reported"),
                        reason="reported")
        self.assertIn("chair ♛  reports back  #2", self.text())
        self.assertIn("The chair has reported back", self.text("#hint"))

    async def test_role(self):
        await self.show(roles={"codex": "Say what you think.", "agy": "Dream.\nThen wake up."})
        await self.type("/role")
        self.assertIn("codex: Say what you think.\nagy: Dream.\nThen wake up.", self.text("#log Static"))
        await self.type("/role codex")
        self.assertEqual((self.client.calls, self.typed()), ([], "/role codex"))
        self.app.query_one(board.Prompt).clear()
        await self.type("/role codex Doubt it.\nAll  of it.")
        await self.type("/role codex default")
        await self.until(lambda: self.client.calls == [
            ("/role", {"seat": "codex", "role": "Doubt it.\nAll  of it."}), ("/role", {"seat": "codex", "role": None})])
        self.client.refuse = "no seat 'gpt'"
        await self.type("/role gpt Doubt it.")
        await self.until(lambda: self.typed() == "/role gpt Doubt it.")

    async def test_a_refused_request_for_the_chair_comes_back(self):
        self.client.refuse = "the models are still discussing"
        await self.type("/chair apply P1")
        await self.until(lambda: self.client.calls == [("/chair", {"text": "apply P1"})]
                         and self.app.query_one(board.Prompt).text == "/chair apply P1")

    async def test_round(self):
        await self.type("/round list")
        self.assertIn("No rounds yet", self.text())
        entries, votes = [entry(1, "human", "hi")], {3: 1}
        for n in range(1, 5):
            stamp = datetime(2026, 12, 29, 10, n).astimezone().isoformat()
            entries.append(entry(len(entries) + 1, "system", kind="round", to="human", round=n, ts=stamp))
            for _ in range(12):
                more = {"kind": "vote", "vote": "yes", "proposal": votes[n]} if n in votes else {}
                entries.append(entry(len(entries) + 1, "codex", f"said in round {n}", round=n, **more))
        await self.show(*entries)
        log = self.app.log_view
        await self.until(lambda: log.max_scroll_y and log.scroll_y == log.max_scroll_y)

        def top():
            """The first line of the chat that isn't blank."""
            shown = [w for w in log.children if w.region.bottom > log.region.y and w.region.height]
            return str(shown[0].render())
        await self.type("/round 2")
        await self.until(lambda: "Round 2" in top())
        self.assertEqual(self.app.query_one(board.Prompt).text, "")
        await self.show(entry(len(entries) + 1, "codex", "one more"))
        self.assertIn("Round 2", top())  # still there

        for text in ("/round 9", "/round two", "/round 1 2"):
            self.app.query_one(board.Prompt).clear()
            await self.type(text)
            self.assertEqual(self.app.query_one(board.Prompt).text, text)
        self.app.query_one(board.Prompt).clear()
        for text in ("/round list", "/round"):
            await self.type(text)
            await self.until(lambda: log.scroll_y == log.max_scroll_y)
            listed = str(log.children[-1].render())
            self.assertRegex(listed, r"Round 1 +10:01\nRound 2 +10:02\nRound 3 +10:03 · vote on P1\nRound 4 +10:04\n")

        # A round that begins on the last screen: the chat is at its end, and follows it.
        seq = self.app.last + 1
        await self.show(entry(seq, "system", kind="round", to="human", round=5, ts=stamp))
        await self.type("/round 5")
        before = log.max_scroll_y
        await self.show(entry(seq + 1, "codex", "said in round 5", round=5))
        await self.until(lambda: log.scroll_y == log.max_scroll_y > before)
        self.assertEqual(self.client.calls, [])

    async def test_keys_that_scroll(self):
        await self.show(*(entry(n, "codex", f"message {n}") for n in range(1, 40)))
        log = self.app.log_view
        await self.until(lambda: log.max_scroll_y and log.scroll_y == log.max_scroll_y)
        end = log.scroll_y
        third = round(log.size.height / 3)
        self.assertGreater(third, 5)
        self.app.query_one(board.Prompt).insert("a draft")
        await self.pilot.press("alt+shift+k", "alt+shift+k")
        await self.until(lambda: log.scroll_y == end - 2 * third)
        await self.show(entry(40, "codex", "one more"))
        self.assertEqual(log.scroll_y, end - 2 * third)  # still there
        await self.pilot.press("alt+shift+j")
        await self.until(lambda: log.scroll_y == end - third)
        await self.pilot.press(*["alt+shift+j"] * 5)
        await self.until(lambda: log.scroll_y == log.max_scroll_y)
        await self.show(entry(41, "codex", "and another"))
        await self.until(lambda: log.scroll_y == log.max_scroll_y > end + 3)  # it follows the end again
        self.assertEqual(self.app.query_one(board.Prompt).text, "a draft")
        self.assertEqual(self.client.calls, [])
        await self.pilot.resize_terminal(80, 60)  # a third of what's there now
        await self.until(lambda: log.size.height > 40 and log.scroll_y == log.max_scroll_y)
        end = log.scroll_y
        await self.pilot.press("alt+shift+k")
        await self.until(lambda: log.scroll_y == end - round(log.size.height / 3))

    async def test_exit(self):
        await self.type("/quit")  # its old name
        self.assertTrue(self.app.is_running)
        self.app.query_one(board.Prompt).clear()
        await self.type("/exit")
        await self.until(lambda: not self.app.is_running)
        self.assertEqual(self.client.calls, [])

    async def test_a_refused_message_comes_back(self):
        self.client.refuse = "session s1 isn't running"
        await self.type("a long thought")
        await self.until(lambda: self.app.query_one(board.Prompt).text == "a long thought")

    async def test_discussion(self):
        await self.show(
            entry(1, "human", "**as typed**"),
            entry(2, "system", kind="round", to="human", round=1),
            entry(3, "codex", "line one\nline two\x1b[2J\x07"),
            entry(4, "system", "took too long", kind="absent", to="human", seat="agy"),
            entry(5, "chair", "use X", kind="propose", proposal=1),
            entry(6, "codex", "", kind="pass"),
            entry(7, "codex", "fine", kind="vote", vote="yes", proposal=1),
            entry(8, "chair", "so far", kind="summary", to="human", upto=5, hidden=2),
            entry(9, "system", "without a vote from agy", kind="state", to="human",
                  state="waiting", reason="concluded"),
            topic="Cache X?", round=2, round_limit=6, reason="concluded")
        text = self.text()
        for part in ("gerald  #1", "**as typed**", "── Round 1 ──", "line one  \nline two[2J",
                     "agy is out of this round: took too long", "chair ♛  proposes P1",
                     "has nothing to add", "votes yes on P1", "2 answers still hidden, only you",
                     "Everyone who voted agrees", "(without a vote from agy)",
                     "round 2/6 · waiting for you", "Cache X?"):
            self.assertIn(part, text)
        self.assertNotIn("\x1b", text)

    async def test_everyone_has_a_color(self):
        names = ("human", "chair", "codex", "agy")
        self.assertEqual([self.app.color(n) for n in names], [board.HUMAN, board.CHAIR, "cyan", "magenta"])
        self.assertNotEqual(board.HUMAN, board.CHAIR)
        header = self.app.widgets(entry(1, "chair", "hi"))[0].content
        self.assertEqual([(header.plain[s.start:s.end], s.style) for s in header.spans][0], ("chair ♛", board.CHAIR))
        header = self.app.widgets(entry(2, "human", "hi"))[0].content
        self.assertEqual([(header.plain[s.start:s.end], s.style) for s in header.spans][0], ("gerald", board.HUMAN))

    async def test_seats_line(self):
        seats = snapshot()["seats"]
        seats[1] |= {"state": "working", "answer": "waiting"}
        seats[2] |= {"state": "ready", "answer": "in"}
        await self.show(state="discussing", phase="seats", round=2, round_limit=6, seats=seats,
                        proposal={"number": 1, "result": "open", "votes": {"agy": "no"}})
        line = self.text("#seats").replace("\u00a0", " ")
        self.assertIn("codex high ● working", line)
        self.assertIn("agy effort n/a ✓ answered", line)
        self.assertIn("voting on P1: 0 yes, 1 no", self.text("#title"))

    async def test_seats_line_has_the_colors_of_the_chat(self):
        seats = snapshot()["seats"]
        seats[1] |= {"state": "working", "answer": "waiting"}
        seats[2] |= {"answer": "in"}
        await self.show(state="discussing", phase="seats", seats=seats)
        line = self.app.query_one("#seats", Static).content
        styles = {line.plain[s.start:s.end].strip().replace("\u00a0", " "): s.style for s in line.spans}
        self.assertEqual(styles, {
            "chair": board.CHAIR, "codex": "bold cyan", "agy": "bold magenta", "high": "dim", "effort n/a": "dim",
            "○ ready": "dim", "● working": board.BUSY, "✓ answered": "green"})

    async def test_the_dot_of_a_working_model_blinks(self):
        # hc types into a terminal only after a pause of up to a second.
        self.assertGreater(board.LIT, 1)
        line = self.app.query_one("#seats", Static)
        seats = snapshot()["seats"]
        seats[1] |= {"state": "working", "answer": "waiting"}
        await self.show(state="discussing", phase="seats", seats=seats)
        lit = line.content.plain
        self.assertIn("●\u00a0working", lit)
        await self.until(lambda: line.content.plain != lit)
        self.assertEqual(line.content.plain, lit.replace("●", "\u00a0"))  # nothing else moves
        await self.until(lambda: line.content.plain == lit)
        await self.show()
        with mock.patch.object(line, "update") as update:  # nobody works: nothing is drawn
            await self.pilot.pause(board.LIT + 0.2)
        update.assert_not_called()

    async def test_escape_twice_stops(self):
        await self.pilot.press("escape", "escape")
        await self.pilot.pause(0.05)
        self.assertEqual(self.client.calls, [])  # nothing is going on
        await self.show(state="discussing", phase="seats")
        await self.pilot.press("escape")
        await self.pilot.pause(0.05)
        self.assertEqual(self.client.calls, [])
        await self.pilot.press("escape")
        await self.until(lambda: self.client.calls == [("/stop", None)])

    async def test_blocked_seat(self):
        seats = snapshot()["seats"]
        seats[1] |= {"state": "blocked"}
        await self.show(seats=seats)
        self.assertIn("codex needs you: Ctrl+G", self.text("#hint"))
        done = subprocess.CompletedProcess([], 0, "{}", "")
        with mock.patch.object(board.subprocess, "run", return_value=done) as run:
            await self.pilot.press("ctrl+g")
            await self.until(lambda: run.called)
        self.assertEqual(run.call_args[0][0][-1], "t-codex")

    async def test_lost_connection(self):
        await self.show(entry(1, "human", "hi"), topic="hi")
        self.client.down = True
        self.client.events.put(None)
        await self.until(lambda: "isn't answering" in self.text("#hint"))
        self.client.down = False
        await self.until(lambda: len(self.client.followed) > 1)
        self.assertEqual(self.client.followed[-1], 1)  # only what it hasn't seen
        await self.show(entry(1, "human", "hi"), entry(2, "codex", "welcome back"), topic="hi")
        self.assertEqual(self.text().count("gerald  #1"), 1)
        self.assertIn("welcome back", self.text())

    async def test_session_that_is_no_longer_running(self):
        await self.show(entry(1, "human", "hi"))
        self.client.stored = {"id": "s1", "topic": "hi", "human": "gerald", "running": False,
                              "state": "suspended"}
        self.client.entries = [entry(2, "codex", "last words")]
        self.client.events.put(None)
        await self.until(lambda: "last words" in self.text())
        self.assertIn("brainstorm --session s1", self.text("#hint"))

    async def test_done(self):
        await self.type("/finish")
        await self.type("/finish nosummary")
        await self.until(lambda: len(self.client.calls) == 2)
        self.assertCountEqual(self.client.calls, [("/finish", {"summary": True}),
                                                  ("/finish", {"summary": False})])
        await self.show(entry(1, "human", "hi"), state="finishing", reason=None)
        self.assertIn("final summary", self.text("#hint"))
        self.client.stored = {"id": "s1", "topic": "hi", "human": "gerald", "running": False,
                              "state": "finished", "file": "/x/hi.md", "seat_names": ["codex", "agy"]}
        self.client.entries = [
            entry(2, "chair", "### Done", kind="summary", to="human", final=True),
            entry(3, "system", kind="state", to="human", state="finished", file="/x/hi.md")]
        self.client.events.put(None)
        await self.until(lambda: "Saved to /x/hi.md" in self.text("#hint"))
        self.assertIn("chair ♛  final summary", self.text())
        self.assertEqual([self.app.color(n) for n in ("codex", "agy", "chair")], ["cyan", "magenta", board.CHAIR])

    async def test_terminate_closes_the_board(self):
        await self.show(entry(1, "human", "hi"), state="discussing", phase="seats")
        self.client.refuse = "session s1 is finished already"
        with mock.patch.object(self.app, "exit") as left:
            await self.type("/terminate")
            await self.until(lambda: any("finished already" in n.message for n in self.app._notifications))
            left.assert_not_called()
            self.client.refuse = None
            self.client.answer = {**snapshot(), "running": False, "state": "killed"}
            await self.type("/terminate")
            await self.until(lambda: left.called)
        left.assert_called_once_with(self.client.answer)
        self.assertEqual(self.client.calls, [("/kill", None)] * 2)

    async def test_follows_the_end_unless_scrolled_back(self):
        await self.show(*(entry(n, "codex", f"message {n}") for n in range(1, 40)))
        log = self.app.log_view
        await self.until(lambda: log.max_scroll_y and log.scroll_y == log.max_scroll_y)
        log.scroll_to(y=0, animate=False)
        await self.pilot.pause(0.05)
        await self.show(entry(40, "codex", "one more"))
        self.assertLess(log.scroll_y, 5)


class InATerminal(unittest.TestCase):
    def setUp(self):
        self.master, slave = pty.openpty()
        self.addCleanup(os.close, self.master)
        self.output = b""
        self.resize(24, 80)
        # As the command does it: the board is what imports Textual.
        code = ("import fcntl, sys, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); "
                "sys.path.insert(0, '..'); import brainstorm.board; import test_board as t; "
                "t.board.Board(t.StubClient(), t.snapshot()).run()")
        env = {k: v for k, v in os.environ.items() if k not in ("TEXTUAL_SMOOTH_SCROLL", "COLUMNS", "LINES")}
        child = subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).parent,
                                 env={**env, "TERM": "xterm-256color"},
                                 stdin=slave, stdout=slave, stderr=slave, start_new_session=True)
        os.close(slave)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.assertTrue(self.drawn(80))
        self.drawn(0, seconds=0.5)  # time to take in the terminal's answer

    def resize(self, rows, cols):
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def drawn(self, width, seconds=10):
        """Wait until the message box is this wide."""
        output, end = b"", time.monotonic() + seconds
        while time.monotonic() < end:
            if select.select([self.master], [], [], 0.1)[0]:
                new = os.read(self.master, 65536)
                output += new
                self.output += new
                if b"\x1b[?2048$p" in new:
                    os.write(self.master, b"\x1b[?2048;2$y")
            if width - 2 in map(len, re.findall("▔+", output.decode(errors="ignore"))):
                return True
        return False

    def test_fills_the_terminal_after_a_resize(self):
        """hc says it reports sizes in band (mode 2048), but only sends the signal."""
        for rows, cols in ((40, 120), (30, 100)):
            self.resize(rows, cols)
            self.assertTrue(self.drawn(cols), f"still not {cols} wide")

    def test_leaves_one_mouse_format_on(self):
        """hc turns the modes on again in its own order when a client attaches, and the
        last format wins. Textual only reads 1006."""
        on, last = set(), None
        for mode, change in re.findall(rb"\x1b\[\?(1005|1006|1015|1016)([hl])", self.output):
            (on.add if change == b"h" else on.discard)(mode)
            last = mode + change
        self.assertEqual(on, {b"1006"})
        self.assertEqual(last, b"1006h")  # turning another one off resets the format


class Starting(unittest.TestCase):
    def test_starts_a_server_only_when_there_is_none(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(client.os.environ, {"BRAINSTORM_HOME": tmp}):
            c = client.Client()
            # An address left behind by a server that is gone.
            (Path(tmp) / "server.json").write_text(json.dumps({"url": "http://127.0.0.1:1"}))
            (Path(tmp) / "token").write_text("x")
            with mock.patch.object(client.time, "sleep"), \
                    mock.patch.object(client, "start_server") as start:
                with self.assertRaisesRegex(BoardError, "didn't start"):
                    c.connect()
                self.assertEqual(start.call_count, 1)
                with mock.patch.object(client.Client, "sessions", return_value=[]):
                    c.connect()
                self.assertEqual(start.call_count, 1)

    def test_servers_with_other_homes_do_not_clash(self):
        with mock.patch.dict(client.os.environ):
            client.os.environ.pop("BRAINSTORM_HOME", None)
            names = [client.server_name()]
            for home in ("/a", "/b"):
                client.os.environ["BRAINSTORM_HOME"] = home
                names.append(client.server_name())
        self.assertEqual(names[0], "brainstorm-server")
        self.assertEqual(len(set(names)), 3)

    def test_what_is_left_after_the_board(self):
        for state, said in (("finished", "Saved to /x/hi.md"), ("waiting", "still open"),
                            ("killed", "Terminated, without a file.")):
            left = {"id": "s1", "topic": "hi", "running": False, "state": state, "file": "/x/hi.md"}
            ended = state == "killed"  # by /terminate, which says so as the board closes
            with mock.patch.object(board, "Client"), mock.patch.object(board, "name_tab"), \
                    mock.patch.object(board, "Board") as shown, \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                shown.return_value.session = {**left, "state": "waiting"} if ended else left
                shown.return_value.run.return_value = left if ended else None
                board.open_board()
            self.assertIn(said, out.getvalue())
            self.assertEqual("brainstorm --session" in out.getvalue(), state != "finished")

    def test_own_space(self):
        answer = subprocess.CompletedProcess([], 0, '{"labels": {"herdr.space": "sp1"}}', "")
        with mock.patch.dict(board.os.environ, {"HC_TERMINAL_ID": "t1"}), \
                mock.patch.object(board.shutil, "which", return_value="/bin/hc"), \
                mock.patch.object(board.subprocess, "run", return_value=answer):
            self.assertEqual(board.own_space(), "sp1")
        with mock.patch.dict(board.os.environ):
            board.os.environ.pop("HC_TERMINAL_ID", None)
            self.assertIsNone(board.own_space())

    def test_names_its_tab(self):
        answer = subprocess.CompletedProcess([], 0, '{"labels": {"herdr.tab": "tb1"}}', "")
        with mock.patch.dict(board.os.environ, {"HC_TERMINAL_ID": "t1"}), \
                mock.patch.object(board.shutil, "which", return_value="/bin/hc"), \
                mock.patch.object(board.subprocess, "run", return_value=answer) as run:
            board.name_tab()
            command = run.call_args[0][0]
            self.assertEqual(command[:3], ["herdr-app", "do", "tab.rename"])
            self.assertEqual(json.loads(command[3]), {"id": "tb1", "name": "chat board"})
            run.side_effect = [answer, OSError("no window")]
            board.name_tab()  # it's only a name
        with mock.patch.dict(board.os.environ), mock.patch.object(board.subprocess, "run") as run:
            board.os.environ.pop("HC_TERMINAL_ID", None)
            board.name_tab()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
