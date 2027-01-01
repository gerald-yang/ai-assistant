"""The board: the discussion in a terminal, and a line to join in."""

import contextlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime

from . import venv
from .client import Client, Unreachable
from .export import clean, label
from .store import BoardError

# With smooth scrolling, Textual relies on the terminal to report its size in band
# and ignores the usual signal. hc says it does that but doesn't, so after a resize
# the board stayed at its old size. Textual reads this when it's imported.
os.environ["TEXTUAL_SMOOTH_SCROLL"] = "0"

try:
    from rich.text import Text
    from textual import work
    from textual.app import App
    from textual.binding import Binding
    from textual.containers import VerticalScroll
    from textual.drivers.linux_driver import LinuxDriver
    from textual.message import Message
    from textual.widgets import Markdown, OptionList, Static, TextArea
    from textual.widgets.option_list import Option
except ImportError as e:
    venv.enter(e)

COMMANDS = {
    "/stop": "stop everyone; nobody goes on until you speak",
    "/next": "don't wait any longer: end this round, or start another",
    "/chair": "/chair Do this: only the chair is woken, for instance to make the changes you agreed on",
    "/finish": "end the brainstorm: the chair's summary and the whole chat go into a file; "
             "/finish nosummary skips the summary",
    "/terminate": "end the brainstorm without a summary or a file, and close the board; it can be resumed",
    "/round": "/round 3 goes to the start of round 3; /round list shows them all",
    "/role": "/role codex Doubt everything: codex's role from its next turn on; /role codex default undoes it; "
             "/role shows all roles",
    "/rename": "/rename New title: only the title changes, not the discussion",
    "/help": "this list",
    "/exit": "close the board; the discussion carries on",
}
OPTIONS = {"/finish": "nosummary"}
TAKE_MORE = {"/chair", "/round", "/role", "/rename", *OPTIONS}
WAITING = {
    "topic": "Type a topic to start.",
    "concluded": "Everyone who voted agrees. Say what to discuss next, or /finish.",
    "question": "The chair has a question for you. Your answer resumes the discussion.",
    "reported": "The chair has reported back. Say what to discuss next, /chair for more, or /finish.",
    "round_limit": "That was the last round. Say something, or /next for more rounds.",
    "stopped": "Stopped. Say something, or /next to go on.",
    "error": "Paused because of a problem. Say something, or /next to try again.",
    "resumed": "The server was restarted. Say something, or /next to go on.",
}
COLORS = ("cyan", "magenta", "yellow", "blue", "red", "bright_cyan", "bright_magenta")
# Filled, so that no seat's color comes close.
CHAIR = "bold #1b1200 on #ff9f1c"
HUMAN = "bold #ffffff on #2563eb"
BUSY = "#7cc7b0"  # as on the web board
# Seconds that the dot of a working model shows, and doesn't. hc types into a terminal only
# once it's been quiet for a while; with less than a second between changes, it never does.
LIT, UNLIT = 1.2, 0.4


def markdown(text):
    """Models end lines where they mean to; Markdown would join them."""
    return re.sub(r"(?<=\S)\n(?=\S)", "  \n", text)


class Commands(OptionList):
    """The commands that what's in the box could become."""

    can_focus = False
    text = ""

    def offer(self, text):
        if text == self.text:
            return
        self.text = text
        found = []
        if re.fullmatch(r"/[a-z]*", text):
            found = [name for name in COMMANDS if name.startswith(text)]
        elif text.endswith(" ") and text[:-1] in TAKE_MORE:
            found = [text[:-1]]  # how to go on
        self.set_options(Option(Text.assemble((f"{name:<12}", "bold"), COMMANDS[name]), name) for name in found)
        self.highlighted = 0 if found else None
        self.display = bool(found)
        self.set_class(len(found) == 1, "one")

    @property
    def picked(self):
        return self.highlighted_option.id if self.display and self.highlighted_option else None


class Prompt(TextArea):
    BINDINGS = [Binding("shift+enter,ctrl+j,alt+enter", "newline", "New line", show=False)]

    class Submitted(Message):
        def __init__(self, text):
            super().__init__()
            self.text = text

    def action_newline(self):
        self.insert("\n")

    def take(self, command, run=True):
        """Take a command from the list. One that can have more after it is only filled in."""
        if command in TAKE_MORE or not run:
            self.load_text(command + " " * (command in TAKE_MORE))
            self.move_cursor(self.document.end)
        else:
            self.post_message(self.Submitted(command))

    async def _on_key(self, event):
        menu = self.app.query_one(Commands)
        menu.offer(self.text)  # the last key may not have got there yet
        if event.key == "enter" or menu.picked and event.key in ("up", "down", "tab"):
            event.stop()
            event.prevent_default()
        if event.key == "enter":
            if menu.picked and menu.picked != self.text.strip():
                self.take(menu.picked)
            else:
                self.post_message(self.Submitted(self.text))
        elif menu.picked and event.key == "tab":
            self.take(menu.picked, run=False)
        elif menu.picked and event.key == "up":
            menu.action_cursor_up()
        elif menu.picked and event.key == "down":
            menu.action_cursor_down()
        elif event.key not in ("shift+enter", "ctrl+j", "alt+enter"):
            await super()._on_key(event)


class Driver(LinuxDriver):
    """Leaves out a mouse format that Textual turns on but can't read (1015).

    The last format turned on wins. Textual ends with the one it reads (1006), but hc
    turns them on again in its own order when a client attaches, such as after Herdr
    reconnects. From then on the wheel and clicks did nothing.
    """

    def write(self, data):
        super().write(data.replace("\x1b[?1015h", ""))


class Board(App):
    CSS = """
    #title { height: 1; padding: 0 1; background: $panel; }
    #log { padding: 0 1; }
    #seats { height: auto; padding: 0 1; background: $panel; }
    #hint { height: auto; padding: 0 1; color: $text-muted; }
    #commands { display: none; height: auto; max-height: 40%; padding: 0; border: none; background: $panel;
                text-wrap: nowrap; text-overflow: ellipsis; scrollbar-size-vertical: 1; }
    #commands.one { text-wrap: wrap; }
    #commands > .option-list--option { padding: 0 1; }
    #prompt { height: auto; min-height: 3; max-height: 10; }
    .who { margin-top: 1; }
    .plain { padding-left: 2; }
    .aside { color: $text-muted; }
    Markdown { margin: 0; padding: 0 0 0 2; background: transparent; }
    Markdown > *:last-child { margin-bottom: 0; }
    """
    BINDINGS = [
        Binding("ctrl+g", "go", "Go to the tab that needs you", priority=True),
        # Herdr has to let these two through: see "terminal" in herdr/keys.json.
        Binding("alt+shift+j", "scroll_chat(1)", "Scroll down", priority=True),
        Binding("alt+shift+k", "scroll_chat(-1)", "Scroll up", priority=True),
        Binding("escape", "escape", "Stop", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
    ]
    ENABLE_COMMAND_PALETTE = False

    def __init__(self, client, session):
        super().__init__(driver_class=Driver)
        self.client = client
        self.session = session  # the latest snapshot
        self.last = 0
        self.rounds = {}  # number -> its heading in the chat, when it began, and what it voted on
        self.escaped = 0
        self.connected = True
        self.blinker = None

    def compose(self):
        yield Static(id="title")
        yield VerticalScroll(id="log")
        yield Static(id="seats")
        yield Static(id="hint")
        yield Commands(id="commands")
        yield Prompt(id="prompt", placeholder="Message, or / for commands", highlight_cursor_line=False)

    def on_mount(self):
        self.log_view = self.query_one("#log")
        self.log_view.can_focus = False
        self.log_view.anchor()
        prompt = self.query_one(Prompt)
        prompt.cursor_blink = False  # hc types into a terminal only once it's quiet
        prompt.focus()
        self.refresh_status()
        threading.Thread(target=self.follow, daemon=True).start()

    # From the server

    def follow(self):
        """Runs on its own thread for as long as the board is open."""
        while self.is_running:
            try:
                if self.session["running"]:
                    for event, data in self.client.follow(self.session["id"], self.last):
                        self.call_from_thread(self.receive, event, data)
                self.client.find()
                session = self.client.session(self.session["id"])
                self.call_from_thread(self.receive, "status", session)
                if not session["running"]:
                    entries = self.client.call(
                        "GET", f"/sessions/{session['id']}/messages?after={self.last}")
                    for entry in entries:
                        self.call_from_thread(self.receive, "entry", entry)
                    return
            except Unreachable:
                if self.is_running:
                    self.call_from_thread(self.lost)
            except BoardError as e:
                self.call_from_thread(self.notify, str(e), severity="error")
            except RuntimeError:
                return  # the board was closed
            time.sleep(1)

    async def receive(self, event, data):
        self.connected = True
        if event == "status":
            self.session = data
        elif data["seq"] > self.last:
            self.last = data["seq"]
            widgets = self.widgets(data)
            if data["kind"] == "round":
                self.rounds[data["round"]] = {"heading": widgets[0], "began": data.get("ts"), "vote": None}
            elif data["kind"] == "vote" and data.get("round") in self.rounds:
                self.rounds[data["round"]]["vote"] = data["proposal"]
            await self.log_view.mount(*widgets)
        self.refresh_status()

    def lost(self):
        self.connected = False
        self.refresh_status()

    # What it looks like

    def color(self, name):
        if name == "human":
            return HUMAN
        # A session that isn't running only has the names.
        seats = self.session.get("seat_names") or [
            s["name"] for s in self.session.get("seats", []) if s["role"] == "seat"]
        return COLORS[seats.index(name) % len(COLORS)] if name in seats else CHAIR

    def widgets(self, entry):
        kind, sender, text = entry["kind"], entry["from"], clean(entry["text"])
        if sender == "system":
            line = {
                "round": f"── Round {entry.get('round')} ──",
                "absent": f"{entry.get('seat')} is out of this round: {text}",
                "state": f"Finished. Saved to {entry.get('file')}"
                         if entry.get("state") == "finished" else
                         WAITING.get(entry.get("reason"), "") + (f" ({text})" if text else ""),
            }.get(kind, text)
            return [Static(Text(line, "bold" if kind == "state" else ""), classes="who aside")]

        header = Text()
        color = self.color(sender)
        name = self.session["human"] if sender == "human" else sender
        header.append(f"{name} ♛" if color == CHAIR else name, color)
        if tag := label(entry, "you"):
            header.append(f"  {tag}", {
                "vote": "bold green" if entry.get("vote") == "yes" else "bold red",
                "pass": "dim", "summary": "dim"}.get(kind, "bold"))
        header.append(f"  #{entry['seq']}", "dim")
        body = []
        if text:
            # The person's own words as typed; models write Markdown.
            body = [Static(Text(text), classes="plain") if sender == "human" else Markdown(markdown(text))]
        return [Static(header, classes="who"), *body]

    def refresh_status(self):
        s = self.session
        title = Text(f"brainstorm · {' '.join(clean(s['topic']).split()) or 'new'}", no_wrap=True,
                     overflow="ellipsis")
        if s.get("round"):
            title = Text.assemble(f"round {s['round']}/{s['round_limit']} · ",
                                  self.phase(), " · ", title, no_wrap=True, overflow="ellipsis")
        self.query_one("#title", Static).update(title)

        self.show_seats()
        blocked = [seat["name"] for seat in s.get("seats", []) if seat["state"] == "blocked"]

        if not self.connected:
            hint = Text("The server isn't answering. Trying again…", "bold red")
        elif s["state"] == "finished":
            hint = Text(f"Finished. Saved to {s.get('file')}\n/exit closes the board.", "bold")
        elif not s["running"]:
            hint = Text("This session isn't running any more. To go on with it, /exit and run:\n"
                        f"brainstorm --session {s['id']}")
        elif blocked:
            hint = Text(f"{', '.join(blocked)} needs you: Ctrl+G opens the tab", "bold yellow")
        elif s["state"] == "finishing":
            hint = Text("The chair is writing the final summary… Esc twice goes back.")
        elif s["state"] == "waiting":
            hint = Text(WAITING.get(s["reason"], ""))
        elif s["phase"] == "task":
            hint = Text("Only the chair is working. /chair adds to it · Esc twice stops it")
        else:
            hint = Text("Enter sends · Shift+Enter new line · Esc twice stops")
        self.query_one("#hint", Static).update(hint)

    def show_seats(self, lit=True):
        seats, working = Text(), False
        for seat in self.session.get("seats", []):
            mark, style = self.mark(seat)
            if style == BUSY:
                working = True
                mark = mark if lit else mark.replace("●", " ")
            color = self.color(seat["name"])
            for part, look in ((seat["name"], color if color == CHAIR else f"bold {color}"),
                               (seat["effort"] or "effort n/a", "dim"), (mark, style)):
                if part != seat["name"]:
                    seats.append("\u00a0")  # kept together when the line wraps
                seats.append(part.replace(" ", "\u00a0"), look)
            seats.append("   ")
        self.query_one("#seats", Static).update(seats)
        if self.blinker:
            self.blinker.stop()
        self.blinker = working and self.connected and self.set_timer(
            LIT if lit else UNLIT, lambda: self.show_seats(not lit))

    def phase(self):
        s = self.session
        if s["state"] != "discussing":
            return {"waiting": "waiting for you"}.get(s["state"], s["state"])
        if s["phase"] == "chair":
            return "the chair decides"
        if s["phase"] == "task":
            return "the chair is working"
        if (p := s["proposal"]) and p["result"] == "open":
            votes = list(p["votes"].values())
            return f"voting on P{p['number']}: {votes.count('yes')} yes, {votes.count('no')} no"
        return "discussing"

    @staticmethod
    def mark(seat):
        state = seat["state"]
        if state == "blocked":
            return "⚠ needs you", "bold yellow"
        if state == "gone":
            return "✗ gone", "red"
        if seat["answer"] == "absent":
            return "✗ absent", "red"
        if seat["answer"] == "in":
            return "✓ answered", "green"
        if state == "error":
            return "✗ error", "red"
        return {"working": ("● working", BUSY), "starting": ("○ starting", "dim")}.get(
            state, ("○ ready", "dim"))

    # From the person

    def on_text_area_changed(self, message):
        self.query_one(Commands).offer(message.text_area.text)

    def on_option_list_option_selected(self, message):  # by a click
        self.query_one(Prompt).take(message.option_id)

    def on_prompt_submitted(self, message):
        text = message.text.strip()
        if not text:
            return
        prompt = self.query_one(Prompt)
        word, *rest = text.split()
        # A command is a line of its own; a path or a longer text isn't one.
        if not message.text.startswith("/") or not re.fullmatch(r"/[a-z]+", word):
            self.send("/messages", {"text": text}, draft=message.text)
            prompt.clear()
            return
        if word == "/rename":
            if not rest:
                self.notify("Put the new title after it: /rename New title", severity="warning")
                return
            self.send("", {"topic": " ".join(rest)}, draft=message.text, method="PATCH")
            prompt.clear()
            return
        if word == "/chair":
            if not rest:
                self.notify("Put what the chair should do after it: /chair Do this", severity="warning")
                return
            self.send("/chair", {"text": text[len(word):].strip()}, draft=message.text)
            prompt.clear()
            return
        if word == "/role":
            if self.set_role(text[len(word):].split(None, 1), message.text):
                prompt.clear()
            return
        if word == "/round" and len(rest) < 2:
            if self.go_to_round(*rest):
                prompt.clear()
            return
        if word not in COMMANDS or (rest and rest != [OPTIONS.get(word)]):
            self.notify(f"No such command: {text[:60]}. /help lists them. "
                        "To send it as a message, put a space in front.", severity="warning")
            return
        prompt.clear()
        if word == "/help":
            lines = [f"{name:<12} {about}" for name, about in COMMANDS.items()]
            lines += ["", "Ctrl+G opens the tab of a model that needs you.",
                      "Alt+Shift+J and Alt+Shift+K scroll the chat down and up.",
                      "Shift+Enter or Ctrl+J starts a new line."]
            self.tell(lines)
        elif word == "/exit":
            self.exit()
        elif word == "/finish":
            self.send("/finish", {"summary": not rest})
        elif word == "/terminate":
            self.terminate()
        else:
            self.send(word)

    def tell(self, lines):
        """Show something in the chat that isn't part of the discussion."""
        self.log_view.mount(Static(Text("\n".join(lines)), classes="who aside"))
        self.log_view.anchor()

    def set_role(self, given, draft):
        """Set a seat's role, or list them all. Returns whether the command was complete."""
        if not given or given == ["list"]:
            roles = self.session.get("roles", {})
            self.tell([*(f"{name}: {clean(role) or 'no role'}" for name, role in roles.items()), "",
                       "/role codex Doubt everything: sets codex's role for this brainstorm."])
        elif len(given) < 2:
            self.notify(f"Put the role after it: /role {given[0]} Doubt everything, or /role {given[0]} default",
                        severity="warning")
            return False
        else:
            name, role = given[0], given[1].strip()
            self.send("/role", {"seat": name, "role": None if role == "default" else role}, draft=draft)
        return True

    def go_to_round(self, which="list"):
        """Go to a round, or list them all. Returns whether that worked."""
        if which == "list":
            lines = []
            for number, r in self.rounds.items():
                began = datetime.fromisoformat(r["began"]).astimezone().strftime("%H:%M")
                lines.append(f"Round {number:<4}{began}" + (f" · vote on P{r['vote']}" if r["vote"] else ""))
            self.tell([*lines, "", "/round 3 goes to round 3."] if lines else ["No rounds yet."])
            return True
        if not which.isdecimal():
            self.notify("Put a number after it, or list: /round 3, /round list", severity="warning")
            return False
        if not (found := self.rounds.get(int(which))):
            self.notify(f"There is no round {which}. /round list shows them.", severity="warning")
            return False
        self.scroll_chat(found["heading"].virtual_region.y - 1)  # with the blank line above it
        return True

    def scroll_chat(self, line):
        """Put this line of the chat at the top. At its end, it follows new messages again."""
        if line >= self.log_view.max_scroll_y:
            self.log_view.anchor()
        else:
            self.log_view.scroll_to(y=line, animate=False)

    @work(thread=True)
    def send(self, path, body=None, draft=None, method="POST"):
        try:
            self.client.call(method, f"/sessions/{self.session['id']}{path}", body)
        except BoardError as e:
            self.call_from_thread(self.refused, str(e), draft)

    @work(thread=True)
    def terminate(self):
        """End the brainstorm, and with it the board, which returns how the session was left."""
        try:
            left = self.client.call("POST", f"/sessions/{self.session['id']}/kill")
        except BoardError as e:
            self.call_from_thread(self.refused, str(e), None)
        else:
            self.call_from_thread(self.exit, left)

    def refused(self, why, draft):
        self.notify(f"Not sent: {why}" if draft else why, severity="error")
        prompt = self.query_one(Prompt)
        if draft and not prompt.text:
            prompt.insert(draft)  # don't lose what they wrote

    def action_escape(self):
        menu = self.query_one(Commands)
        if menu.display:
            menu.display = False
            return
        if self.session.get("state") not in ("discussing", "finishing"):
            return
        if time.monotonic() - self.escaped < 2:
            self.escaped = 0
            self.send("/stop")
        else:
            self.escaped = time.monotonic()
            self.notify("Press Esc again to stop everyone.", timeout=2)

    def action_scroll_chat(self, way):
        third = max(1, round(self.log_view.size.height / 3))
        self.scroll_chat(self.log_view.scroll_y + way * third)

    def action_go(self):
        seat = next((s for s in self.session.get("seats", []) if s["state"] == "blocked"), None)
        if not seat:
            self.notify("No model needs you right now.")
        elif not seat.get("terminal"):
            self.notify(f"{seat['name']} has no tab to open.", severity="warning")
        else:
            self.show_tab(seat["terminal"])

    @work(thread=True)
    def show_tab(self, terminal):
        try:
            done = subprocess.run(["herdr-app", "do", "agent.focus", "--terminal", terminal],
                                  capture_output=True, text=True, timeout=10)
            why = done.returncode and (done.stderr or done.stdout).strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            why = str(e)
        if why:
            self.call_from_thread(self.notify, f"Couldn't open the tab: {why}", severity="error")


def own_label(label):
    """What a label of this terminal says, if it's one of Herdr's."""
    terminal = os.environ.get("HC_TERMINAL_ID")
    if not terminal or not shutil.which("hc"):
        return None
    try:
        done = subprocess.run(["hc", "get", terminal, "--json"], capture_output=True, text=True,
                              timeout=10)
        return json.loads(done.stdout)["labels"].get(label)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return None


def own_space():
    """The Herdr space this terminal is in, so that the models' tabs open beside it."""
    return own_label("herdr.space")


def name_tab():
    if tab := own_label("herdr.tab"):
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["herdr-app", "do", "tab.rename", json.dumps({"id": tab, "name": "chat board"})],
                           capture_output=True, timeout=10)


def open_board(session_id=None, seats=None):
    client = Client()
    client.connect()
    if session_id:
        session = client.session(session_id)
        if not session["running"] and session["state"] != "finished":
            session = client.call("POST", f"/sessions/{session_id}/resume", {"space": own_space()})
    else:
        session = client.call("POST", "/sessions", {
            "folder": os.getcwd(), "seats": seats, "space": own_space()})
    name_tab()
    board = Board(client, session)
    left = board.run() or board.session
    if left["state"] == "finished":
        print(f"Saved to {left.get('file')}")
    else:
        now = "Terminated, without a file." if left["state"] == "killed" else "The session is still open."
        print(f"{now} To come back:\nbrainstorm --session {session['id']}")
