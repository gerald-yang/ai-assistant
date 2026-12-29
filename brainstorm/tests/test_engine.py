import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainstorm import cli, config, export, prompts  # noqa: E402
from brainstorm.engine import Run, Status  # noqa: E402
from brainstorm.store import BoardError, Session  # noqa: E402

SEATS = ["claude", "codex", "agy"]


class Driver:
    """Seats that do only what the test tells them to."""

    def __init__(self):
        self.states, self.wakes, self.interrupts, self.kept = {}, [], [], set()

    def open(self, name):
        self.states[name] = Status("ready")

    def state(self, name):
        return self.states[name]

    def terminal(self, name):
        return None

    def attached(self, name):
        return name in self.kept

    def wake(self, name, text):
        self.states[name] = Status("working")
        self.wakes.append((name, text))

    def interrupt(self, name):
        self.states[name] = Status("ready")
        self.interrupts.append(name)

    def close(self):
        pass


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"BRAINSTORM_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.now = 0
        self.driver = Driver()
        self.session = Session.create(SEATS, tmp.name, "", "gerald")
        self.run_ = Run(self.session, self.driver, max_rounds=3, turn_timeout=300,
                        clock=lambda: self.now, output_dir=Path(tmp.name) / "out")
        self.addCleanup(lambda: self.run_.close())

    def tick(self):
        self.run_.tick()

    def woken(self):
        """Who has been woken since the last call."""
        names = [n for n, _ in self.driver.wakes]
        self.last_text = dict(self.driver.wakes)
        self.driver.wakes.clear()
        return names

    def answer(self, name, text="hm", kind="message", end=True, **fields):
        self.session.seat(name).post(text, kind, **fields)
        if end:
            self.driver.states[name] = Status("ready")

    def all_answer(self, **fields):
        self.tick()
        for name in SEATS:
            self.answer(name, **fields)
        self.tick()

    def chair(self, kind, text="well"):
        self.tick()
        self.answer("chair", text, kind)
        self.tick()

    def kinds(self):
        return [e["kind"] for e in self.run_.log.entries]

    def where(self):
        return self.run_.state, self.run_.reason or self.run_.phase

    def start(self):
        self.run_.say("How should we cache X?")
        self.tick()

    def to_vote(self):
        self.start()
        self.all_answer()
        self.chair("propose", "use X")
        self.tick()
        self.woken()

    def vote(self, name, choice, proposal=1):
        self.answer(name, "because", "vote", vote=choice, proposal=proposal)


class Rounds(Case):
    def test_nobody_is_woken_before_a_topic(self):
        self.tick()
        self.assertEqual((self.woken(), self.where()), ([], ("waiting", "topic")))
        with self.assertRaises(BoardError):
            self.run_.next()

    def test_first_round_is_blind(self):
        self.start()
        self.assertEqual(self.woken(), SEATS)
        self.assertIn("nobody sees", self.last_text["codex"])
        self.answer("claude", "mine")
        self.tick()
        self.assertNotIn("message", self.kinds()[1:])
        self.assertEqual(self.session.seat("codex").history()[0][-1]["from"], "human")
        self.answer("codex")
        self.answer("agy", "", "pass")
        self.tick()
        self.assertEqual(self.where(), ("discussing", "chair"))
        self.assertEqual(self.kinds().count("message"), 3)
        self.assertEqual(self.woken(), ["chair"])

    def test_later_rounds_are_not_blind_and_brief_only_once(self):
        self.start()
        self.assertIn("one of several models", self.driver.wakes[0][1])
        self.all_answer()
        self.chair("continue", "what about invalidation?")
        self.tick()
        self.woken()
        self.assertNotIn("one of several models", self.last_text["claude"])
        self.answer("claude", "second")
        self.tick()
        self.assertEqual(self.session.seat("codex").history()[0][-1]["text"], "second")

    def test_busy_seat_is_woken_when_it_is_free(self):
        self.start()
        self.tick()
        for name in SEATS:
            self.answer(name, end=name != "codex")
        self.tick()
        self.chair("continue")
        self.woken()
        self.tick()
        self.assertNotIn("codex", self.woken())
        self.driver.states["codex"] = Status("ready")
        self.tick()
        self.assertEqual(self.woken(), ["codex"])

    def test_round_limit_pauses_and_the_person_resumes(self):
        self.start()
        for _ in range(3):
            self.all_answer()
            self.chair("continue")
        self.assertEqual(self.where(), ("waiting", "round_limit"))
        self.run_.say("go on")
        self.assertEqual((self.where(), self.run_.round, self.run_.limit),
                         (("discussing", "seats"), 4, 6))

    def test_proposal_after_the_last_round_gets_its_vote_but_only_one(self):
        self.start()
        for _ in range(2):
            self.all_answer()
            self.chair("continue")
        self.all_answer()
        self.chair("propose")
        self.assertEqual((self.run_.round, self.where()), (4, ("discussing", "seats")))
        self.tick()
        for name in SEATS:
            self.vote(name, "no")
        self.tick()
        self.chair("propose")
        self.assertEqual(self.where(), ("waiting", "round_limit"))

    def test_question_for_the_person(self):
        self.start()
        self.all_answer()
        self.chair("ask", "which budget?")
        self.assertEqual(self.where(), ("waiting", "question"))
        self.woken()
        self.tick()
        self.assertEqual(self.woken(), [])


class Votes(Case):
    def test_all_yes_concludes(self):
        self.to_vote()
        for name in SEATS:
            self.assertEqual(self.run_.state, "discussing")
            self.vote(name, "yes")
            self.tick()
        self.assertEqual(self.where(), ("waiting", "concluded"))
        self.assertEqual(self.run_.snapshot()["proposal"]["result"], "accepted")

    def test_one_no_goes_back_to_the_chair(self):
        self.to_vote()
        for name, choice in zip(SEATS, ("yes", "no", "yes")):
            self.vote(name, choice)
        self.tick()
        self.assertEqual(self.where(), ("discussing", "chair"))
        self.woken()
        self.assertIn("P1 was not accepted: claude yes, codex no, agy yes", self.last_text["chair"])

    def test_talk_is_not_a_vote_and_neither_is_an_old_one(self):
        self.to_vote()
        self.answer("claude", "I like it")
        self.vote("codex", "yes", proposal=7)
        self.tick()
        self.assertEqual(sorted(self.woken()), ["claude", "codex"])
        self.assertEqual(self.run_.proposal["votes"], {})
        self.assertIn("Your last turn ended", self.last_text["claude"])

    def test_conclusion_says_who_did_not_vote(self):
        self.to_vote()
        self.driver.states["agy"] = Status("gone")
        self.vote("claude", "yes")
        self.vote("codex", "yes")
        self.tick()
        self.assertEqual(self.where(), ("waiting", "concluded"))
        self.assertIn("agy", self.run_.log.entries[-1]["text"])

    def test_chair_cannot_conclude_by_itself(self):
        self.to_vote()
        self.answer("chair", "all agree", "propose")
        self.tick()
        self.assertEqual(self.run_.proposal["number"], 1)
        self.assertEqual(self.where(), ("discussing", "seats"))


class Absence(Case):
    def absent(self):
        return {e["seat"]: e["text"] for e in self.run_.log.entries if e["kind"] == "absent"}

    def test_one_reminder(self):
        self.start()
        self.woken()
        self.driver.states["codex"] = Status("ready")
        self.tick()
        self.assertEqual((self.woken(), self.absent()), (["codex"], {}))
        self.driver.states["codex"] = Status("ready")
        self.tick()
        self.assertEqual(self.absent(), {"codex": "finished without posting"})

    def test_error_timeout_and_blocked(self):
        self.start()
        self.driver.states["claude"] = Status("error", "rate limit")
        self.driver.states["codex"] = Status("blocked")
        self.tick()
        self.assertEqual(self.absent(), {"claude": "error: rate limit"})
        self.now = 301
        self.answer("agy")
        self.tick()
        self.assertIn("permission", self.absent()["codex"])
        self.assertEqual(self.driver.interrupts, [])
        self.assertEqual(self.where(), ("discussing", "chair"))
        self.woken()
        self.assertIn("claude didn't answer (error: rate limit)", self.last_text["chair"])

    def test_slow_seat_is_interrupted_and_a_late_answer_still_lands(self):
        self.start()
        self.answer("claude")
        self.answer("agy")
        self.now = 301
        self.tick()
        self.assertEqual(self.driver.interrupts, ["codex"])
        self.answer("codex", "sorry, late")
        self.tick()
        self.assertEqual(self.run_.log.entries[-1]["text"], "sorry, late")

    def test_failed_seat_is_tried_again_next_round(self):
        self.start()
        self.driver.states["claude"] = Status("error")
        self.answer("codex")
        self.answer("agy")
        self.tick()
        self.woken()
        self.chair("continue")
        self.tick()
        self.assertIn("claude", self.woken())

    def test_everyone_gone_stops_instead_of_looping(self):
        self.start()
        for name in SEATS:
            self.driver.states[name] = Status("gone")
        self.tick()
        self.assertEqual(self.where(), ("waiting", "error"))

    def test_silent_chair_pauses(self):
        self.start()
        self.all_answer()
        for _ in range(2):
            self.driver.states["chair"] = Status("ready")
            self.tick()
        self.assertEqual(self.where(), ("waiting", "error"))
        self.assertEqual(self.run_.log.entries[-1]["text"], "the chair finished without posting")


class Person(Case):
    def test_stop(self):
        self.start()
        self.answer("claude", "held back")
        self.run_.stop()
        self.assertEqual(self.where(), ("waiting", "stopped"))
        self.assertEqual(sorted(self.driver.interrupts), ["agy", "codex"])
        self.assertIn("held back", [e["text"] for e in self.run_.log.entries])
        self.woken()
        self.answer("codex", "late")
        self.tick()
        self.assertEqual((self.woken(), self.run_.log.entries[-1]["text"]), ([], "late"))
        before = len(self.run_.log.entries)
        self.run_.stop()
        self.assertEqual(len(self.run_.log.entries), before)
        self.run_.say("carry on")
        self.tick()
        self.assertEqual(self.woken(), SEATS)

    def test_stopped_chair_cannot_restart_the_discussion(self):
        self.start()
        self.all_answer()
        self.run_.stop()
        self.answer("chair", "go", "continue")
        self.tick()
        self.assertEqual(self.where(), ("waiting", "stopped"))

    def test_speaking_during_a_round_does_not_restart_it(self):
        self.start()
        self.run_.say("also consider cost")
        self.assertEqual(self.run_.round, 1)
        self.assertEqual(self.session.seat("codex").history()[0][-1]["text"], "also consider cost")

    def test_next_skips_whoever_is_missing(self):
        self.start()
        self.answer("claude")
        self.tick()
        self.run_.next()
        self.assertEqual(self.where(), ("discussing", "chair"))
        self.assertEqual(sorted(self.driver.interrupts), ["agy", "codex"])
        self.run_.next()
        self.assertEqual((self.run_.round, self.where()), (2, ("discussing", "seats")))
        self.run_.stop()
        self.run_.next()
        self.assertEqual(self.run_.round, 3)


class ForTheChair(Case):
    def ask(self, text="apply it"):
        """The person asks the chair alone, after a round was stopped."""
        self.start()
        self.run_.stop()
        self.tick()
        self.woken()
        entry = self.run_.ask_chair(text)
        self.tick()
        return entry

    def test_only_the_chair_is_woken_and_then_it_waits(self):
        self.to_vote()
        for name in SEATS:
            self.vote(name, "yes")
        self.tick()
        entry = self.run_.ask_chair("  apply P1  ")
        self.tick()
        self.assertEqual((entry["from"], entry["text"], entry["only"]), ("human", "apply P1", "chair"))
        self.assertEqual((self.woken(), self.where()), (["chair"], ("discussing", "task")))
        self.assertIn(f"#{entry['seq']} is for you alone", self.last_text["chair"])
        self.assertIn("[for chair alone] apply P1", cli.render(entry, self.session))
        self.assertEqual(cli.describe(self.run_.snapshot()), "the chair is working")
        self.answer("chair", "applied", "report")
        self.tick()
        self.assertEqual(self.where(), ("waiting", "reported"))
        self.tick()
        self.assertEqual((self.woken(), self.run_.round), ([], 2))
        # The others read about it once they're woken again.
        self.assertEqual([e["text"] for e in self.session.seat("codex").history()[0]][-2:],
                         ["apply P1", "applied"])

    def test_it_may_take_longer_than_a_turn(self):
        self.ask()
        self.driver.interrupts.clear()
        self.now = 100_000
        self.tick()
        self.assertEqual((self.driver.interrupts, self.where()), ([], ("discussing", "task")))
        self.driver.states["chair"] = Status("blocked")
        self.tick()
        self.assertEqual(self.where(), ("discussing", "task"))

    def test_only_while_nothing_is_discussed(self):
        with self.assertRaisesRegex(BoardError, "topic"):
            self.run_.ask_chair("apply it")
        self.start()
        before = len(self.run_.log.entries)
        with self.assertRaisesRegex(BoardError, "discussing"):
            self.run_.ask_chair("apply it")
        self.all_answer()
        with self.assertRaisesRegex(BoardError, "discussing"):
            self.run_.ask_chair("apply it")
        self.run_.stop()
        with self.assertRaisesRegex(BoardError, "empty"):
            self.run_.ask_chair("  ")
        self.assertNotIn("apply it", [e["text"] for e in self.run_.log.entries[before:]])

    def test_another_request_waits_for_the_first(self):
        self.ask()
        second = self.run_.ask_chair("and the README")
        self.tick()
        self.assertEqual(self.woken(), ["chair"])
        self.answer("chair", "applied", "report")
        self.tick()
        self.assertEqual((self.woken(), self.where()), (["chair"], ("discussing", "task")))
        self.assertIn(f"#{second['seq']} is for you alone", self.last_text["chair"])
        self.answer("chair", "README too", "report")
        self.tick()
        self.assertEqual(self.where(), ("waiting", "reported"))

    def test_a_message_to_everyone_meanwhile_is_discussed_afterwards(self):
        self.ask()
        self.run_.say("what do you all think of it?")
        self.tick()
        self.assertEqual(self.woken(), ["chair"])
        self.answer("chair", "applied", "report")
        self.tick()
        self.tick()
        self.assertEqual((self.woken(), self.where()), (SEATS, ("discussing", "seats")))
        self.all_answer()
        self.run_.stop()
        self.run_.ask_chair("one more thing")
        self.chair("report")
        self.assertEqual(self.where(), ("waiting", "reported"))  # discussed only once

    def test_stop_and_a_late_report(self):
        self.ask()
        self.driver.interrupts.clear()
        self.run_.stop()
        self.assertEqual((self.driver.interrupts, self.where()), (["chair"], ("waiting", "stopped")))
        self.woken()
        self.run_.ask_chair("something else")
        self.answer("chair", "half of it", "report")  # still about the first request
        self.tick()
        self.assertEqual((self.woken(), self.where()), (["chair"], ("discussing", "task")))
        self.assertEqual(self.run_.log.entries[-1]["text"], "half of it")

    def test_next_does_not_talk_over_it(self):
        self.ask()
        with self.assertRaisesRegex(BoardError, "still working"):
            self.run_.next()
        self.assertEqual(self.where(), ("discussing", "task"))

    def test_silent_chair(self):
        self.ask()
        for _ in range(2):
            self.driver.states["chair"] = Status("ready")
            self.tick()
        self.assertEqual(self.where(), ("waiting", "error"))
        self.assertIn("Your last turn ended", self.driver.wakes[-1][1])
        self.woken()
        self.tick()
        self.assertEqual(self.woken(), [])

    def test_a_summary_comes_after_it(self):
        self.ask()
        self.run_.summarize()
        self.tick()
        self.assertEqual(self.woken(), ["chair"])
        self.answer("chair", "applied", "report")
        self.tick()
        self.assertEqual((self.woken(), self.where()), (["chair"], ("waiting", "reported")))
        self.assertIn("asked for a summary", self.last_text["chair"])

    def test_the_file_says_who_was_asked(self):
        self.ask()
        self.answer("chair", "applied", "report")
        self.tick()
        self.run_.finish(summary=False)
        text = Path(self.session.info["file"]).read_text()
        self.assertIn("**gerald** · asks chair · ", text)
        self.assertIn("**chair** · reports back · ", text)
        self.assertIn("*Paused: the chair reported back*", text)


class Summaries(Case):
    def last(self):
        return [e for e in self.run_.log.entries if e["kind"] == "summary"][-1]

    def test_during_the_blind_round(self):
        self.start()
        self.answer("claude", "secret idea")
        self.tick()
        self.woken()
        self.run_.summarize()
        self.tick()
        self.assertEqual(self.woken(), ["chair"])
        self.assertIn("stay hidden", self.last_text["chair"])
        seat = self.session.seat("chair")
        seat.mark_read(seat.unread()[1])
        self.answer("chair", "so far: a topic", "summary")
        self.tick()
        entry = self.last()
        self.assertEqual((entry["to"], entry["upto"], entry["hidden"]), ("human", 2, 1))
        self.assertEqual(self.where(), ("discussing", "seats"))
        self.assertNotIn("summary", [e["kind"] for e in self.session.seat("codex").history()[0]])

    def test_shared_and_while_paused(self):
        self.start()
        self.run_.stop()
        self.woken()
        self.run_.summarize()
        self.run_.summarize(share=True)
        self.tick()
        self.assertEqual(self.woken(), ["chair"])
        self.answer("chair", "all of it", "summary")
        self.tick()
        self.assertEqual((self.last()["to"], self.where()), ("all", ("waiting", "stopped")))

    def test_waits_for_the_chairs_current_turn(self):
        self.start()
        self.all_answer()
        self.woken()
        self.run_.summarize()
        self.tick()
        self.assertEqual(self.woken(), [])
        self.answer("chair", "go on", "continue")
        self.tick()
        self.assertIn("chair", self.woken())
        self.assertIn("asked for a summary", self.last_text["chair"])

    def test_failure_does_not_pause_the_discussion(self):
        self.start()
        self.run_.summarize()
        self.tick()
        self.driver.states["chair"] = Status("error", "rate limit")
        self.tick()
        self.assertEqual(self.run_.log.entries[-1]["text"],
                         "no summary: the chair hit an error: rate limit")
        self.assertEqual(self.where(), ("discussing", "seats"))
        self.assertIsNone(self.run_.summary)


class Finishing(Case):
    def file(self):
        return Path(self.session.info["file"]).read_text()

    def test_done(self):
        self.to_vote()
        for name in SEATS:
            self.vote(name, "yes")
        self.tick()
        self.woken()
        self.run_.finish()
        self.assertEqual(self.run_.state, "finishing")
        with self.assertRaisesRegex(BoardError, "being written"):
            self.run_.say("wait")
        self.tick()
        self.assertEqual(self.woken(), ["chair"])
        self.assertIn("final summary", self.last_text["chair"])
        self.answer("chair", "### Use X\nBecause.", "summary")
        self.tick()
        self.assertEqual((self.run_.state, self.session.info["state"]), ("finished", "finished"))
        text = self.file()
        self.assertTrue(text.startswith("# How should we cache X?\n\n## Summary\n\n### Use X\nBecause."))
        self.assertIn("**Outcome:** P1 (#6) was accepted", text)
        self.assertEqual(text.count("### Use X"), 1)
        discussion = text[text.index("## Discussion"):]
        self.assertLess(discussion.index("**gerald** · "), discussion.index("### Round 1"))
        self.assertIn("**codex** · votes yes on P1 · ", discussion)
        for entry in self.run_.log.entries:
            if entry["from"] != "system" and not entry.get("final"):
                self.assertIn(entry["text"], discussion)
        with self.assertRaisesRegex(BoardError, "finished"):
            self.run_.say("one more")

    def test_done_in_the_middle_of_a_round(self):
        self.start()
        self.answer("claude", "held back")
        self.run_.summarize()
        self.tick()
        self.answer("chair", "an interim one", "summary")
        self.run_.finish()
        self.assertEqual(sorted(self.driver.interrupts), ["agy", "codex"])
        self.answer("chair", "also interim, and late", "summary")
        self.tick()
        self.assertEqual(self.run_.state, "finishing")
        self.answer("chair", "the final one", "summary")
        self.tick()
        self.assertEqual(self.run_.state, "finished")
        self.assertIn("## Summary\n\nthe final one", self.file())
        self.assertIn("held back", self.file())
        self.assertIn("no conclusion was voted in", self.file())

    def test_stop_goes_back(self):
        self.start()
        self.run_.finish()
        self.tick()
        self.run_.stop()
        self.assertEqual(self.where(), ("waiting", "stopped"))
        self.run_.say("one more thing")
        self.assertEqual(self.run_.state, "discussing")

    def test_without_the_chair(self):
        self.start()
        self.run_.finish()
        self.driver.states["chair"] = Status("gone", "it exited: no quota")
        self.tick()
        self.assertEqual(self.where(), ("waiting", "error"))
        self.assertIn("no final summary: the chair exited: no quota", self.run_.log.entries[-1]["text"])
        self.run_.finish(summary=False)
        self.assertEqual(self.run_.state, "finished")
        self.assertIn("*No summary was written.*", self.file())

    def test_file_names(self):
        self.run_.output_dir.mkdir()
        self.start()
        self.run_.finish(summary=False)
        first = self.session.info["file"]
        self.assertRegex(first, r"/out/\d{4}-\d\d-\d\d-how-should-we-cache-x\.md$")
        self.assertEqual(str(export.save(self.session, self.run_.output_dir)),
                         first.replace(".md", "-2.md"))
        self.session.info["topic"] = "快取要怎麼做？"
        self.assertIn("-快取要怎麼做.md", str(export.save(self.session, self.run_.output_dir)))

    def test_unwritable_folder_does_not_lose_the_session(self):
        self.start()
        self.run_.output_dir.write_text("a file is in the way")
        self.run_.finish(summary=False)
        self.assertEqual(self.where(), ("waiting", "error"))
        self.assertIn("couldn't write", self.run_.log.entries[-1]["text"])


class Resuming(Case):
    def restart(self, kept=()):
        self.run_.close()
        self.driver = Driver()
        self.driver.kept = set(kept)
        self.session = Session.open(self.session.id)
        self.run_ = Run(self.session, self.driver, max_rounds=3)

    def test_in_the_middle_of_a_round(self):
        self.start()
        self.answer("claude", "posted before the restart")
        self.restart(kept=["claude"])
        self.assertEqual((self.where(), self.run_.round), (("waiting", "resumed"), 1))
        self.tick()
        self.assertEqual(self.run_.log.entries[-1]["text"], "posted before the restart")
        self.assertEqual(self.woken(), [])
        self.run_.next()
        self.tick()
        self.assertEqual((self.woken(), self.run_.round, self.run_.limit), (SEATS, 2, 4))
        self.assertNotIn("no memory", self.last_text["claude"])
        self.assertIn("one of several models", self.last_text["codex"])
        self.assertIn("--as codex --all", self.last_text["codex"])

    def test_after_a_conclusion(self):
        self.to_vote()
        for name in SEATS:
            self.vote(name, "yes")
        self.tick()
        self.restart()
        self.assertEqual(self.where(), ("waiting", "concluded"))
        self.assertEqual((self.run_.proposal["result"], self.run_.proposal["votes"]),
                         ("accepted", dict.fromkeys(SEATS, "yes")))
        self.run_.next()
        self.tick()
        for name in SEATS:
            self.answer(name)
        self.tick()
        self.chair("propose", "use Y")
        self.assertEqual(self.run_.proposal["number"], 2)

    def test_model_that_was_never_woken_is_briefed(self):
        self.start()
        self.restart(kept=[*SEATS, "chair"])
        self.run_.next()
        self.all_answer()
        self.woken()
        self.assertIn("You moderate", self.last_text["chair"])

    def test_while_the_chair_was_working(self):
        self.start()
        self.run_.stop()
        self.run_.ask_chair("apply it")
        self.tick()
        self.answer("chair", "applied", "report")
        self.restart(kept=["chair"])
        self.assertEqual(self.where(), ("waiting", "resumed"))
        self.tick()
        self.assertEqual((self.run_.log.entries[-1]["text"], self.woken()), ("applied", []))
        self.restart(kept=["chair"])
        self.assertEqual(self.where(), ("waiting", "resumed"))

    def test_roles_outlive_a_restart(self):
        self.run_.set_role("codex", "Doubt it.")
        self.run_.set_role("agy", "Dream.")
        self.start()
        self.all_answer()
        self.run_.set_role("agy", "Be brief.")  # it hasn't heard of this one yet
        self.restart(kept=["codex", "agy"])
        self.run_.next()
        self.tick()
        self.woken()
        self.assertNotIn("role", self.last_text["codex"])  # it knows
        self.assertIn("Your role is now:\nBe brief.\n", self.last_text["agy"])
        self.restart()
        self.run_.next()
        self.tick()
        self.woken()
        self.assertIn("Your role:\nDoubt it.\n", self.last_text["codex"])

    def test_a_role_for_a_model_from_before_roles_were_noted(self):
        self.start()
        self.session.update(told_roles={})
        self.restart(kept=SEATS)
        self.run_.set_role("codex", "Doubt it.")
        self.run_.next()
        self.tick()
        self.woken()
        self.assertIn("Your role is now:\nDoubt it.\n", self.last_text["codex"])
        self.assertNotIn("role", self.last_text["claude"])

    def test_before_a_topic(self):
        self.restart(kept=SEATS)
        self.assertEqual(self.where(), ("waiting", "topic"))
        self.start()
        self.woken()
        self.assertIn("one of several models", self.last_text["codex"])
        self.assertNotIn("no memory", self.last_text["codex"])


class Roles(Case):
    def brief(self, name, **roles):
        """What a model is told the first time it's woken."""
        self.run_.roles = roles
        self.start()
        if name == "chair":
            self.all_answer()
        self.woken()
        return self.last_text[name]

    def test_a_seat_is_told_its_role(self):
        role = "Find what's wrong with it.\nUse {braces} and {human} as they are."
        text = self.brief("codex", codex=role, claude="Dream.")
        self.assertIn(f"\nYour role:\n{role}\n\n", text)
        self.assertNotIn("Dream.", text)
        for rule in ("reply with one post", "Only what you post is seen", "Don't change anything on this computer"):
            self.assertIn(rule, text)

    def test_a_role_can_be_left_out(self):
        self.assertNotIn("Your role", self.brief("codex", codex=""))

    def test_set_before_the_first_round(self):
        self.run_.roles = dict.fromkeys(SEATS, "Say what you think.")
        self.run_.set_role("codex", "  Doubt {it}.\nAll of it. ")
        self.assertEqual(self.run_.snapshot()["roles"], {
            "claude": "Say what you think.", "codex": "Doubt {it}.\nAll of it.", "agy": "Say what you think."})
        note = self.run_.log.entries[-1]
        self.assertEqual((note["to"], note["text"]),
                         ("human", "codex's role from its next turn on: Doubt {it}. All of it."))
        # That isn't a topic yet.
        self.assertEqual(self.where(), ("waiting", "topic"))
        for too_early in (self.run_.next, self.run_.summarize, self.run_.finish, lambda: self.run_.ask_chair("x")):
            self.assertRaises(BoardError, too_early)
        self.start()
        self.woken()
        self.assertIn("Your role:\nDoubt {it}.\nAll of it.\n", self.last_text["codex"])
        self.assertIn("Your role:\nSay what you think.\n", self.last_text["claude"])

    def test_set_between_rounds(self):
        self.run_.roles = dict.fromkeys(SEATS, "Say what you think.")
        self.start()
        self.woken()
        self.run_.set_role("codex", "Doubt it.")
        self.assertEqual(self.woken(), [])  # it isn't disturbed
        self.all_answer()
        self.chair("continue")
        self.tick()
        self.woken()
        self.assertTrue(self.last_text["codex"].startswith("Your role is now:\nDoubt it.\n\nRound 2."))
        self.assertNotIn("role", self.last_text["claude"])
        self.run_.set_role("codex", None)
        self.assertEqual(self.run_.log.entries[-1]["text"],
                         "codex's role from its next turn on is the config's again: Say what you think.")
        self.all_answer()
        self.chair("continue")
        self.tick()
        self.woken()
        self.assertIn("Your role is now:\nSay what you think.\n", self.last_text["codex"])
        self.all_answer()
        self.run_.next()
        self.tick()
        self.woken()
        self.assertNotIn("role", self.last_text["codex"])  # told once

    def test_roles_that_cannot_be_set(self):
        for name, role in (("chair", "Lead."), ("gpt", "Doubt it."), ("codex", " ")):
            with self.assertRaises(BoardError, msg=name):
                self.run_.set_role(name, role)
        self.assertEqual(self.run_.log.entries, [])

    def test_the_chair_has_its_own(self):
        text = self.brief("chair", codex="Find what's wrong with it.")
        self.assertIn("You moderate.", text)
        self.assertNotIn("Your role", text)


class Prompts(Case):
    def test_every_command_offered_works(self):
        self.to_vote()  # so there is a proposal to vote on
        self.run_.asked = [1]
        cli = Path(__file__).resolve().parents[1] / "bin"
        env = {**os.environ, "PATH": f"{cli}:{os.environ['PATH']}"}
        seen = []
        for name, prompt in [("codex", self.run_._round_prompt), ("chair", self.run_._decide_prompt),
                             ("chair", self.run_._summary_prompt), ("chair", self.run_._final_prompt),
                             ("chair", self.run_._task_prompt),
                             ("codex", lambda name: self.run_._fill(prompts.CATCH_UP, name))]:
            text = prompt(name)
            self.run_.proposal["result"] = "dropped"
            text += self.run_._round_prompt("codex") if not seen else ""
            for command in re.findall(
                    r"^(?:[^\n]*: )?(brainstorm [^\n<]*(?:<<'EOF'\n.*?^EOF)?)$", text, re.M | re.S):
                done = subprocess.run(["bash", "-c", command], env=env, text=True,
                                      capture_output=True)
                self.assertEqual((done.returncode, done.stderr), (0, ""), command)
                seen.append(command.split()[1])
        self.assertEqual(seen, ["read", "vote", "read", "post", "post",
                                "read", "continue", "propose", "ask-human", "read", "summary",
                                "read", "summary", "read", "report", "read"])
        self.assertEqual([p["kind"] for _, p in self.run_.log.waiting("codex")],
                         ["vote", "message", "pass"])


class Settings(Case):
    def load(self, text):
        path = Path(os.environ["BRAINSTORM_HOME"]) / "config.toml"
        path.write_text(text)
        with mock.patch.dict(os.environ, {"BRAINSTORM_CONFIG": str(path)}):
            return config.load()

    def test_shipped(self):
        c = self.load("")
        self.assertEqual([c.chair.name, *(s.name for s in c.seats)],
                         ["chair", "claude", "codex", "agy"])
        self.assertEqual({s.effort for s in (c.chair, *c.seats)}, {"high"})
        self.assertEqual(c.seats[-1].model, "gemini-4-neon")

    def test_roles(self):
        shipped = self.load("")
        self.assertIn("Say what you think and why.", shipped.role)
        self.assertEqual({s.role for s in shipped.seats}, {shipped.role})
        two = '[[seat]]\nname = "x"\nargv = ["x"]\n[[seat]]\nname = "y"\nargv = ["y"]\n'
        self.assertEqual([s.role for s in self.load(two + 'role = """\nDoubt it.\n"""').seats],
                         [shipped.role, "Doubt it."])
        self.assertEqual([s.role for s in self.load('role = "Be brief."\n' + two + 'role = ""').seats],
                         ["Be brief.", ""])
        for bad in ("role = 1", two + "role = 1", '[chair]\nname = "chair"\nargv = ["x"]\nrole = "Lead."'):
            with self.assertRaisesRegex(BoardError, "role", msg=bad):
                self.load(bad)

    def test_own(self):
        c = self.load('max_rounds = 2\n[[seat]]\nname = "x"\nargv = ["x"]')
        self.assertEqual((c.max_rounds, c.seats[0].effort), (2, "high"))
        self.assertEqual([s.name for s in c.pick(["x", "x"])], ["x"])
        for bad in ('[api]\nlisten = "0.0.0.0:8020"', "max_rounds = 0", "turn_timeout = true", 'output_dir = "notes"',
                    '[[seat]]\nname = "chair"\nargv = ["x"]', '[[seat]]\nname = "x"', "x = "):
            with self.assertRaises(BoardError, msg=bad):
                self.load(bad)
        with self.assertRaises(BoardError):
            c.pick(["nope"])


if __name__ == "__main__":
    unittest.main()
