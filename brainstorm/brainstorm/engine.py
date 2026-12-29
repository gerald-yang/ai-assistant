"""Runs one session: whose turn it is, and when to stop and ask the person.

A round wakes every seat and ends when each has answered or is absent. Then the
chair picks what happens next. The session is always in one of these states:

    waiting      for the person; `reason` says why
    discussing   `phase` is "seats" during a round and "chair" after it, or "task"
                 while the chair alone does what the person asked it to
    finishing    the chair writes the final summary
    finished     the file is written; nothing happens any more

Everything here is quick and runs on one thread. The driver does the slow work.
"""

import time
from dataclasses import dataclass
from typing import Protocol

from . import export, prompts
from .store import HUMAN, MAX_POST_BYTES, BoardError, LogWriter

SYSTEM = "system"
DECISIONS = {"continue", "propose", "ask"}


@dataclass(frozen=True)
class Status:
    """`ready` means waiting for input. After a wake it means that turn is over."""

    state: str  # starting, ready, working, blocked, error or gone
    detail: str = ""


class Driver(Protocol):
    """Where the models live. No method may block; slow work happens behind it."""

    def open(self, name): ...
    def state(self, name) -> Status: ...
    def terminal(self, name) -> str | None: ...
    def attached(self, name) -> bool: ...  # still there from before, with its memory
    def wake(self, name, text): ...
    def interrupt(self, name): ...
    def close(self): ...
    def end(self): ...  # close, and end the models too; may return a thread doing it


class Turn:
    """One model being asked for one thing."""

    def __init__(self, job, since):
        self.job = job
        self.since = since
        self.woken = False
        self.reminded = False
        self.done = False
        self.absent = None

    @property
    def settled(self):
        return self.done or self.absent is not None


class Run:
    def __init__(self, session, driver, max_rounds=6, turn_timeout=300, clock=time.monotonic,
                 output_dir=None, roles=None):
        self.session = session
        self.driver = driver
        self.max_rounds = max_rounds
        self.turn_timeout = turn_timeout
        self.clock = clock
        self.seats = session.info["seats"]
        self.chair = session.info["chair"]
        self.output_dir = output_dir
        self.roles = roles or {}  # what the config says about each seat's part
        self.log = LogWriter(session)

        self.state = "waiting"
        self.reason = "topic"
        self.phase = None
        self.round = 0
        self.limit = 0
        self.turns = {}
        self.proposal = None  # the latest one, open or not
        self.chair_turn = None
        self.summary = None  # {"share": bool} while one is wanted
        self.asked = []  # the entries with something for the chair alone to do
        self.unheard = False  # the person said something to everyone meanwhile
        self.briefed = set()
        self.known = set(session.info.get("briefed", []))  # by an earlier server
        self.told = dict(session.info.get("told_roles", {}))  # the role each seat knows of
        self.resumed = self._begun()
        if self.resumed:
            self._recall()
        for name in [self.chair, *self.seats]:
            driver.open(name)

    def _begun(self):
        """Whether there is a topic: a role can be set before that."""
        return any(e["from"] != SYSTEM for e in self.log.entries)

    def close(self):
        self.driver.close()
        self.log.close()

    def _recall(self):
        """Take up a session that an earlier server was running."""
        running = False
        for e in self.log.entries:
            if e["kind"] == "round":
                self.round, running = e["round"], True
            elif e.get("only"):
                running = True
            elif e["kind"] == "state":
                self.reason, running = e["reason"], False
                if e["reason"] == "concluded" and self.proposal:
                    self.proposal["result"] = "accepted"
            elif e["kind"] == "propose":
                self.proposal = {"number": e["proposal"], "text": e["text"], "votes": {},
                                 "result": "dropped", "round": None}
            elif e["kind"] == "vote" and self.proposal and e["proposal"] == self.proposal["number"]:
                self.proposal["votes"][e["from"]] = e["vote"]
        self.limit = self.round
        if running:
            self._pause("resumed")
        else:
            self.session.update(state=self.state, reason=self.reason)

    # What the person does

    def say(self, text):
        self._not_finishing()
        entry = self._post(text)
        if not self.session.info["topic"]:
            self.session.update(topic=entry["text"])
        if self.state == "waiting":
            self._resume()
        elif self.phase == "task":
            self.unheard = True
        return entry

    def ask_chair(self, text):
        """Have the chair alone do something. The seats aren't woken for it."""
        self._not_finishing()
        if not self._begun():
            raise BoardError("post a topic first")
        if self.phase in ("seats", "chair"):
            raise BoardError("the models are still discussing; wait until they're done, or stop them first")
        entry = self._post(text, only=self.chair)
        self.asked.append(entry["seq"])
        self.state, self.reason, self.phase = "discussing", None, "task"
        self.session.update(state=self.state, reason=None)
        return entry

    def role(self, name):
        return self.session.info.get("own_roles", {}).get(name, self.roles.get(name, ""))

    def set_role(self, name, role=None):
        """Give a seat a role for this session, or the config's again. It hears of it when it's next woken."""
        self._not_finishing()
        if name == self.chair:
            raise BoardError("the chair can't have a role: it moderates")
        if name not in self.seats:
            raise BoardError(f"no seat {name!r} here; seats: {', '.join(self.seats)}")
        own = {n: r for n, r in self.session.info.get("own_roles", {}).items() if n != name}
        if role is not None:
            own[name] = self.checked(role)
        self.session.update(own_roles=own)
        self._note(f"{name}'s role from its next turn on{'' if name in own else " is the config's again"}: "
                   + (" ".join(self.role(name).split()) or "none"))

    def _post(self, text, **fields):
        return self.log.append(HUMAN, self.checked(text), **fields)

    @staticmethod
    def checked(text):
        text = text.strip()
        if not text:
            raise BoardError("empty message")
        if len(text.encode()) > MAX_POST_BYTES:
            raise BoardError(f"message is over {MAX_POST_BYTES // 1024} KB")
        return text

    def stop(self):
        if self.state == "waiting" and not self.summary:
            return
        for name in [*self.seats, self.chair]:
            self._interrupt(name)
        if self.summary:
            self._note("the summary was stopped")
        self.summary = self.chair_turn = None
        if self.state != "waiting":
            self._reveal()
            self._pause("stopped")

    def finish(self, summary=True):
        """End the brainstorm: a last summary from the chair, then the file."""
        if not self._begun():
            raise BoardError("there is nothing to finish yet; /exit closes the board")
        if self.state == "finished" or self.state == "finishing" and summary:
            return
        for name in [*self.seats, self.chair]:
            self._interrupt(name)
        self._reveal()
        for path, _ in self.log.waiting(self.chair):
            self.log.set_aside(path)  # not the final summary, whatever it is
        self.summary = self.chair_turn = None
        self.phase, self.turns = None, {}
        if self.proposal and self.proposal["result"] == "open":
            self.proposal["result"] = "dropped"
        if summary:
            self.state, self.reason = "finishing", None
            self.session.update(state=self.state, reason=None)
        else:
            self._write_file()

    def _write_file(self):
        try:
            path = export.save(self.session, self.output_dir)
        except OSError as e:
            self._pause("error", f"couldn't write the file: {e}")
            return
        self.state, self.reason = "finished", None
        self._system("state", state="finished", reason=None, file=str(path))
        self.session.update(state=self.state, reason=None, file=str(path))

    def _not_finishing(self):
        if self.state == "finishing":
            raise BoardError("the final summary is being written; stop it first to go on")
        if self.state == "finished":
            raise BoardError("this session is finished")

    def next(self):
        """Don't wait any longer: end this round, or start another one."""
        self._not_finishing()
        if not self._begun():
            raise BoardError("post a topic first")
        if self.phase == "task":
            raise BoardError("the chair is still working on what you asked; wait for it, or stop it first")
        if self.state == "waiting":
            self._resume()
        elif self.phase == "seats":
            for name, turn in self.turns.items():
                if not turn.settled:
                    self._absent(name, turn, "skipped")
                    self._interrupt(name)
            self._end_round()
        else:
            if self.chair_turn and self.chair_turn.job == "decide":
                self._interrupt(self.chair)
                self.chair_turn = None
            self.limit = max(self.limit, self.round + 1)
            self._new_round()

    def summarize(self, share=False):
        self._not_finishing()
        if not self._begun():
            raise BoardError("there is nothing to summarize yet")
        if self.summary:
            self.summary["share"] |= share
        else:
            self.summary = {"share": share}

    def fail(self, why):
        """Something broke in here. Leave the session usable."""
        self.summary = self.chair_turn = None
        self._pause("error", why)

    # What the clock does

    def tick(self):
        if self.phase == "seats":
            for name, turn in self.turns.items():
                self._tick_seat(name, turn)
            if all(t.settled for t in self.turns.values()):
                self._end_round()
        else:
            for name in self.seats:
                self._take(name)  # answers that came after their round ended
        self._tick_chair()

    def _tick_seat(self, name, turn):
        # State first: a post is always written before its turn ends, so a turn
        # seen as over has nothing left to arrive.
        status = self.driver.state(name)
        self._collect(name, turn)
        if turn.settled:
            return
        if why := self._advance(name, turn, status, self._round_prompt):
            self._absent(name, turn, why)

    def _collect(self, name, turn):
        blind = self._blind()
        for path, post in self.log.waiting(name):
            if self._voting():
                answers = post["kind"] == "vote" and post["proposal"] == self.proposal["number"]
                if answers:
                    self.proposal["votes"][name] = post["vote"]
            else:
                answers = post["kind"] != "vote"
            if not blind:
                self.log.take(name, path, post, round=self.round)
            if answers:
                turn.done, turn.absent = True, None

    def _advance(self, name, turn, status, prompt):
        """Move a turn along. Returns why it's hopeless, or None."""
        state = status.state
        waited = self.clock() - turn.since > self.turn_timeout
        if state == "gone":
            return status.detail or "its tab is gone"
        if not turn.woken:
            # A model that failed last time gets another chance.
            if state in ("ready", "error"):
                self._wake(name, prompt(name))
                turn.woken, turn.since = True, self.clock()
            elif waited:
                return {"blocked": "waiting for permission or an answer in its tab",
                        "starting": "never got ready"}.get(state, "still busy")
        elif state == "error":
            return f"error: {status.detail}" if status.detail else "error"
        elif state == "ready":
            if turn.reminded:
                return "finished without posting"
            self._wake(name, prompts.REMINDER + prompt(name))
            turn.reminded = True
        elif waited and turn.job != "task":  # work takes as long as it takes
            if state == "blocked":
                # Not interrupted: that would answer the prompt for the person.
                return "waiting for permission or an answer in its tab"
            self._interrupt(name)
            return "took too long"
        return None

    def _tick_chair(self):
        status = self.driver.state(self.chair)
        for path, post in self.log.waiting(self.chair):
            if self.state == "finishing":
                # An answer to an earlier request can still turn up.
                if post["kind"] == "summary" and self.chair_turn and self.chair_turn.woken:
                    self.log.take(self.chair, path, post, to="human", final=True)
                    self.chair_turn = None
                    self._write_file()
                    return
                self.log.set_aside(path)
            elif post["kind"] == "summary" and self.summary:
                self._take_summary(path, post)
            elif post["kind"] == "report":
                # Also a late one: it says what was changed.
                self.log.take(self.chair, path, post)
                if self.chair_turn and self.chair_turn.job == "task" and self.chair_turn.woken:
                    self._task_done()
            elif post["kind"] in DECISIONS and self.phase == "chair":
                self._decide(path, post)
            else:
                self.log.set_aside(path)  # too late, or not asked for

        if self.chair_turn is None:
            job = ("final" if self.state == "finishing" else "summary" if self.summary
                   else "decide" if self.phase == "chair"
                   else "task" if self.phase == "task" else None)
            if job is None:
                return
            self.chair_turn = Turn(job, self.clock())
        turn = self.chair_turn
        prompt = {"final": self._final_prompt, "summary": self._summary_prompt,
                  "decide": self._decide_prompt, "task": self._task_prompt}[turn.job]
        if why := self._advance(self.chair, turn, status, prompt):
            self.chair_turn = None
            if turn.job == "summary":
                self.summary = None
                self._note(f"no summary: the chair {_was(why)}")
            elif turn.job == "final":
                self._pause("error", f"no final summary: the chair {_was(why)}")
            else:
                self._pause("error", f"the chair {_was(why)}")

    def _task_done(self):
        self.chair_turn = None
        self.asked.pop(0)
        if self.asked:
            return  # it's woken again for the next one
        if self.unheard:
            self._resume()
        else:
            self._pause("reported")

    # Rounds

    def _resume(self):
        self.unheard = False
        self.limit = self.round + self.max_rounds
        self._new_round()

    def _new_round(self, vote=False):
        if self.proposal and self.proposal["result"] == "open" and not vote:
            self.proposal["result"] = "dropped"
        self.round += 1
        if vote:
            self.proposal["round"] = self.round
        self.state, self.reason, self.phase = "discussing", None, "seats"
        self.turns = {name: Turn("round", self.clock()) for name in self.seats}
        self._system("round", round=self.round)
        self.session.update(state=self.state, reason=None)

    def _end_round(self):
        self._reveal()
        if not any(t.done for t in self.turns.values()):
            self._pause("error", "no model answered")
            return
        if self._voting():
            agreed = all(v == "yes" for v in self.proposal["votes"].values())
            self.proposal["result"] = "accepted" if agreed else "rejected"
            if agreed:
                missing = [n for n, t in self.turns.items() if not t.done]
                self._pause("concluded", f"without a vote from {', '.join(missing)}" if missing else "")
                return
        self.phase = "chair"

    def _decide(self, path, post):
        fields = {"round": self.round}
        if post["kind"] == "propose":
            number = self.proposal["number"] + 1 if self.proposal else 1
            fields["proposal"] = number
        self.log.take(self.chair, path, post, **fields)
        if self.chair_turn and self.chair_turn.job == "decide":
            self.chair_turn = None
        if post["kind"] == "ask":
            self._pause("question")
            return
        if post["kind"] == "propose":
            self.proposal = {"number": number, "text": post["text"], "votes": {},
                             "result": "open", "round": None}
        # A proposal made after the last round may still be voted on.
        if self.round >= self.limit + (post["kind"] == "propose"):
            self._pause("round_limit")
        else:
            self._new_round(vote=post["kind"] == "propose")

    def _take_summary(self, path, post):
        self.log.take(self.chair, path, post, to="all" if self.summary["share"] else "human",
                      upto=min(self.session.seat(self.chair).cursor, len(self.log.entries)),
                      hidden=self._hidden())
        self.summary = None
        if self.chair_turn and self.chair_turn.job == "summary":
            self.chair_turn = None

    def _pause(self, reason, detail=""):
        if self.proposal and self.proposal["result"] == "open":
            self.proposal["result"] = "dropped"
        self.state, self.reason, self.phase, self.turns = "waiting", reason, None, {}
        self.asked, self.unheard = [], False
        if self.chair_turn and self.chair_turn.job in ("decide", "task"):
            self.chair_turn = None
        self._system("state", detail, state=self.state, reason=reason)
        self.session.update(state=self.state, reason=reason)

    def _voting(self):
        return bool(self.phase == "seats" and self.proposal and self.proposal["result"] == "open")

    def _blind(self):
        return self.phase == "seats" and self.round == 1

    def _hidden(self):
        return sum(len(self.log.waiting(n)) for n in self.seats) if self._blind() else 0

    def _reveal(self):
        for name in self.seats:
            self._take(name)

    def _take(self, name):
        for path, post in self.log.waiting(name):
            self.log.take(name, path, post, round=self.round)

    def _absent(self, name, turn, why):
        turn.absent = why
        self._system("absent", why, seat=name, round=self.round)

    def _note(self, text):
        self._system("notice", text)

    def _system(self, kind, text="", **fields):
        self.log.append(SYSTEM, text, kind=kind, to="human", **fields)

    # Talking to models

    def _wake(self, name, text):
        if name not in self.briefed and not (name in self.known and self.driver.attached(name)):
            brief = prompts.CHAIR if name == self.chair else prompts.SEAT
            others = [n for n in self.seats if n != name]
            role = self.role(name)
            text = brief.format(name=name, others=", ".join(others) or "none", chair=self.chair,
                                human=self.session.info["human"],
                                role=prompts.ROLE.format(role=role) if role else "",
                                folder=self.session.info["folder"]) + "\n" + (
                self._fill(prompts.CATCH_UP, name) if self.resumed else "") + text
            self.known.add(name)
            self.session.update(briefed=sorted(self.known))
        elif name in self.seats and self.told.get(name, self.roles.get(name, "")) != self.role(name):
            text = prompts.NEW_ROLE.format(role=self.role(name) or "None in particular.") + text
        if name in self.seats and self.told.get(name) != self.role(name):
            self.told[name] = self.role(name)
            self.session.update(told_roles=self.told)
        self.briefed.add(name)
        self.driver.wake(name, text)

    def _interrupt(self, name):
        if self.driver.state(name).state == "working":
            self.driver.interrupt(name)

    def _fill(self, template, name, **fields):
        return template.format(who=f"--session {self.session.id} --as {name}",
                               round=self.round, human=self.session.info["human"], **fields)

    def _round_prompt(self, name):
        if self._voting():
            return self._fill(prompts.VOTE, name, proposal=self.proposal["number"])
        return self._fill(prompts.ROUND, name) + (prompts.BLIND if self._blind() else "")

    def _summary_prompt(self, name):
        return self._fill(prompts.SUMMARY, name) + (prompts.SUMMARY_BLIND if self._blind() else "")

    def _final_prompt(self, name):
        return self._fill(prompts.FINAL, name)

    def _task_prompt(self, name):
        return self._fill(prompts.TASK, name, number=self.asked[0])

    def _decide_prompt(self, name):
        notes = [f"{n} didn't answer ({t.absent})." for n, t in self.turns.items() if not t.done]
        if self.proposal and self.proposal["round"] == self.round:
            votes = ", ".join(f"{n} {v}" for n, v in self.proposal["votes"].items())
            notes.append(f"P{self.proposal['number']} was not accepted: {votes}.")
        if self.round >= self.limit:
            notes.append("That was the last round before the person is asked, "
                         "so propose a conclusion if there is one.")
        return self._fill(prompts.DECIDE, name, notes=" ".join(notes))

    # What clients see

    def snapshot(self):
        def member(name, role):
            status = self.driver.state(name)
            turn = self.turns.get(name)
            answer = None
            if turn and role == "seat":
                answer = "in" if turn.done else "absent" if turn.absent else "waiting"
            return {"name": name, "role": role, "state": status.state,
                    "detail": status.detail, "answer": answer,
                    "terminal": self.driver.terminal(name)}

        info = self.session.info
        return {
            "id": self.session.id, "topic": info["topic"], "folder": info["folder"],
            "human": info["human"], "created": info["created"], "running": True,
            "file": info.get("file"),
            "state": self.state, "reason": self.reason, "phase": self.phase,
            "round": self.round, "round_limit": self.limit,
            "seats": [member(self.chair, "chair"), *(member(n, "seat") for n in self.seats)],
            "roles": {n: self.role(n) for n in self.seats},
            "proposal": self.proposal and {**self.proposal, "votes": dict(self.proposal["votes"])},
            "summary_pending": self.summary is not None,
            "last_seq": len(self.log.entries),
        }


def _was(why):
    """An absence reason as the rest of a sentence about the chair."""
    if why.startswith("it "):
        return why.removeprefix("it ")
    return {"its tab is gone": "is gone", "its tab was closed": "is gone: its tab was closed",
            "still busy": "is still busy",
            "waiting for permission or an answer in its tab":
                "is waiting for permission or an answer in its tab"}.get(
                    why, f"hit an {why}" if why.startswith("error") else why)
