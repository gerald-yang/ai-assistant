"""Sessions on disk.

    <home>/sessions/<id>/session.json         what the session is (server writes)
    <home>/sessions/<id>/log.jsonl            the discussion (server writes)
    <home>/sessions/<id>/seats/<name>/        the only folder a seat writes to
        outbox/*.json                         posts waiting for the server
        rejected/*                            outbox files the server couldn't use
        cursor                                last log entry the seat has read

Seats hand posts over as files because a sandboxed model can't reach a local
server. A post enters the log only when the server collects it, so the blind
first round is simply a round that is collected once everyone has posted.
"""

import errno
import fcntl
import json
import os
import re
import secrets
import stat
import time
from datetime import datetime, timezone
from pathlib import Path

HUMAN = "human"
RESERVED = {HUMAN, "all", "system"}
MAX_POST_BYTES = 256 * 1024
KINDS = {"message", "pass"}
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


class BoardError(Exception):
    """Something the person or model running the command can act on."""


def home():
    return Path(os.environ.get("BRAINSTORM_HOME") or "~/.local/share/brainstorm").expanduser()


def check_name(name, what):
    if not _NAME.fullmatch(name):
        raise BoardError(f"bad {what} {name!r}: use a-z, 0-9, - and _")
    return name


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_atomic(path, text):
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Session:
    def __init__(self, path):
        self.path = Path(path)
        self.id = self.path.name
        self.log_path = self.path / "log.jsonl"
        self.info = json.loads((self.path / "session.json").read_text(encoding="utf-8"))

    @classmethod
    def create(cls, seats, folder, topic="", human_name="human"):
        names = [check_name(s, "seat name") for s in seats]
        if len(set(names)) != len(names):
            raise BoardError("seat names must be unique")
        if taken := RESERVED.intersection(names):
            raise BoardError(f"reserved seat name: {', '.join(sorted(taken))}")
        slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:32].strip("-")
        parts = [datetime.now().strftime("%Y%m%d"), slug, secrets.token_hex(2)]
        path = home() / "sessions" / "-".join(p for p in parts if p)
        path.mkdir(parents=True, mode=0o700)
        for name in names:
            (path / "seats" / name / "outbox").mkdir(parents=True)
        (path / "log.jsonl").touch()
        info = {
            "topic": topic,
            "folder": str(Path(folder).resolve()),
            "human": human_name,
            "seats": names,
            "state": "open",
            "created": now(),
        }
        # Last, because a folder with a session.json counts as a session.
        write_atomic(path / "session.json", json.dumps(info, indent=2) + "\n")
        return cls(path)

    @classmethod
    def open(cls, session_id):
        path = home() / "sessions" / check_name(session_id, "session")
        if not (path / "session.json").is_file():
            raise BoardError(f"no session {session_id!r}")
        return cls(path)

    @classmethod
    def all(cls):
        return [cls(p.parent) for p in sorted((home() / "sessions").glob("*/session.json"))]

    @property
    def finished(self):
        return self.info["state"] == "finished"

    def update(self, **changes):
        self.info.update(changes)
        write_atomic(self.path / "session.json", json.dumps(self.info, indent=2) + "\n")

    def seat(self, name):
        if name not in self.info["seats"]:
            raise BoardError(f"no seat {name!r} in {self.id}; seats: {', '.join(self.info['seats'])}")
        return Seat(self, name)

    def entries(self, after=0):
        return [e for e in _parse_log(self.log_path) if e["seq"] > after]


def _parse_log(path):
    data = path.read_bytes()
    # Whatever follows the last newline is still being written.
    lines = data.split(b"\n")[:-1]
    entries = []
    for number, line in enumerate(lines, 1):
        try:
            entry = json.loads(line)
            if entry["seq"] != number:
                raise ValueError(f"expected seq {number}")
        except (ValueError, KeyError, TypeError) as e:
            raise BoardError(f"{path}:{number} is damaged: {e}") from e
        entries.append(entry)
    return entries


class LogWriter:
    """The one writer of a session's log. Held by the server."""

    def __init__(self, session):
        self.session = session
        self._f = open(session.log_path, "r+b", buffering=0)
        try:
            fcntl.flock(self._f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._f.close()
            raise BoardError(f"session {session.id} is already being run") from None
        try:
            data = self._f.read()
            # A crash can leave half a line; its post is still in the outbox.
            self._f.truncate(data.rfind(b"\n") + 1)
            self._f.seek(0, os.SEEK_END)
            entries = session.entries()
        except BaseException:
            self._f.close()
            raise
        self._seq = len(entries)
        self._collected = {e["post"] for e in entries if "post" in e}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._f.close()

    def append(self, sender, text, kind="message", to="all", **fields):
        """Add an entry. `to` is "all", or "human" for what seats aren't sent."""
        entry = {"seq": self._seq + 1, "ts": now(), "from": sender, "to": to,
                 "kind": kind, "text": text, **fields}
        line = json.dumps(entry, ensure_ascii=False).encode() + b"\n"
        start = self._f.tell()
        try:
            if self._f.write(line) != len(line):
                raise OSError(errno.ENOSPC, "log entry was cut short")
            os.fsync(self._f.fileno())
        except OSError:
            # Leave no half entry for the next one to be glued to.
            self._f.truncate(start)
            self._f.seek(start)
            raise
        self._seq += 1
        return entry

    def collect(self, seat_name, **fields):
        """Move a seat's waiting posts into the log and return the new entries."""
        added = []
        seat = self.session.seat(seat_name)
        for path in seat.waiting():
            post_id = f"{seat_name}/{path.name}"
            if post_id not in self._collected:
                try:
                    post = _load_post(path)
                except BoardError:
                    rejected = seat.path / "rejected"
                    rejected.mkdir(exist_ok=True)
                    os.replace(path, rejected / path.name)
                    continue
                # The folder says who posted; the file's contents don't get to.
                added.append(self.append(seat_name, post["text"], kind=post["kind"],
                                         post=post_id, posted=post["ts"], **fields))
                self._collected.add(post_id)
            path.unlink()
        return added


def _load_post(path):
    try:
        # A link here could pull any file the person can read onto the board.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise BoardError(f"can't read {path}: {e.strerror}") from e
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise BoardError(f"{path} is not a file")
    with os.fdopen(fd, "rb") as f:
        data = f.read(MAX_POST_BYTES * 2 + 1)
    if len(data) > MAX_POST_BYTES * 2:
        raise BoardError(f"{path} is too long")
    try:
        post = json.loads(data)
        ok = (post["kind"] in KINDS and isinstance(post["text"], str)
              and isinstance(post["ts"], str)
              and (post["text"].strip() or post["kind"] == "pass"))
        post["text"].encode()
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
        raise BoardError(f"{path} is not a post: {e}") from e
    if not ok:
        raise BoardError(f"{path} is not a post")
    return post


class Seat:
    """A model's side of a session. Writes only inside the seat's own folder."""

    def __init__(self, session, name):
        self.session = session
        self.name = name
        self.path = session.path / "seats" / name
        self.outbox = self.path / "outbox"

    def post(self, text, kind="message"):
        if self.session.finished:
            raise BoardError(f"session {self.session.id} is finished; nothing was posted")
        text = text.strip()
        if not text and kind != "pass":
            raise BoardError("empty message; nothing was posted")
        if len(text.encode()) > MAX_POST_BYTES:
            raise BoardError(f"message is over {MAX_POST_BYTES // 1024} KB; nothing was posted")
        # The time keeps a seat's posts in order; the suffix keeps them apart.
        path = self.outbox / f"{time.time_ns()}-{secrets.token_hex(4)}.json"
        write_atomic(path, json.dumps({"ts": now(), "kind": kind, "text": text},
                                      ensure_ascii=False))
        return path

    def waiting(self):
        """Posts the server hasn't collected, oldest first."""
        return sorted(p for p in self.outbox.iterdir()
                      if p.name.endswith(".json") and not p.name.startswith("."))

    @property
    def cursor(self):
        try:
            return int((self.path / "cursor").read_text())
        except (FileNotFoundError, ValueError):
            return 0

    def unread(self):
        """What others said since the last read, and the cursor that covers it."""
        entries = self.session.entries(self.cursor)
        last = entries[-1]["seq"] if entries else self.cursor
        return [e for e in entries if e["to"] == "all" and e["from"] != self.name], last

    def history(self):
        entries = self.session.entries()
        return [e for e in entries if e["to"] == "all"], entries[-1]["seq"] if entries else 0

    def mark_read(self, seq):
        write_atomic(self.path / "cursor", f"{seq}\n")
