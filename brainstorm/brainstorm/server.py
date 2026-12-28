"""The board's server: runs the sessions and offers them over HTTP.

Clients act as the person. Models never use this; they post through files.
"""

import asyncio
import contextlib
import fcntl
import getpass
import json
import os
import secrets
import signal
import socket
import sys
import traceback
from pathlib import Path

from . import config, export, launch, venv
from .store import BoardError, NotFound, Session, home, write_atomic

TICK = 0.25  # seconds
KEEP_ALIVE = 15

try:
    import uvicorn
    from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
    from pydantic import BaseModel
except ImportError as e:
    venv.enter(e)

from .engine import Run  # noqa: E402
from .fake import FakeDriver  # noqa: E402
from .herdr import HerdrDriver  # noqa: E402


class NewSession(BaseModel):
    folder: str
    topic: str = ""
    seats: list[str] | None = None
    space: str | None = None  # a Herdr space's id; none: a new space


class NewMessage(BaseModel):
    text: str


class SummaryRequest(BaseModel):
    share: bool = False


class Finish(BaseModel):
    summary: bool = True  # false: just the discussion, without asking the chair


class Resume(BaseModel):
    space: str | None = None


class Live:
    """A running session and the clients following it."""

    def __init__(self, run, members):
        self.run = run
        self.members = {m.name: m for m in members}
        self.changed = asyncio.Event()
        self.last = None
        self.closing = False

    def snapshot(self):
        snap = self.run.snapshot()
        for seat in snap["seats"]:
            member = self.members[seat["name"]]
            seat.update(model=member.model, effort=launch.effort(member))
        return snap

    def publish(self):
        snap = self.snapshot()
        if snap != self.last:
            self.last = snap
            self.changed.set()
            self.changed = asyncio.Event()

    def end_streams(self):
        self.closing = True
        self.changed.set()

    def end(self):
        """The session is finished: let everyone go."""
        self.end_streams()
        self.run.driver.end()
        self.run.close()

    def tick(self):
        if self.run.state == "finished":
            return
        try:
            self.run.tick()
        except Exception:
            # One broken session must not take the others down.
            traceback.print_exc()
            with contextlib.suppress(Exception):
                self.run.fail("internal error; see the server's output")
        self.publish()


class Board:
    def __init__(self, settings, driver):
        self.settings = settings
        self.driver = driver
        self.live = {}

    def create(self, new):
        folder = Path(new.folder).expanduser()
        if not folder.is_absolute() or not folder.is_dir():
            raise BoardError(f"no folder {new.folder!r}; give its full path")
        seats = self.settings.pick(new.seats)
        members = [self.settings.chair, *seats]
        for member in members:
            launch.check(member)
        session = Session.create([s.name for s in seats], folder, new.topic.strip(),
                                 getpass.getuser(), self.settings.chair.name)
        session.update(models={m.name: {"model": m.model, "effort": launch.effort(m)}
                               for m in members})
        live = self.run(session, members, new.space)
        if new.topic.strip():
            live.run.say(new.topic)
        live.publish()
        return live

    def resume(self, session_id, space):
        if session_id in self.live:
            return self.live[session_id]
        session = Session.open(session_id)
        if session.finished:
            raise BoardError(f"session {session_id} is finished")
        chair = self.settings.chair
        if chair.name != session.info["chair"]:
            raise BoardError(f"this session's chair, {session.info['chair']!r}, "
                             "isn't the one in the config any more")
        return self.run(session, [chair, *self.settings.pick(session.info["seats"])], space, True)

    def run(self, session, members, space, resume=False):
        driver = None
        try:
            for member in members:
                launch.check(member)
            driver = self.driver(session, members, space, resume)
            run = Run(session, driver, self.settings.max_rounds, self.settings.turn_timeout,
                      output_dir=self.settings.output_dir)
        except Exception:
            if driver:
                driver.close()
            session.update(state="suspended")
            raise
        live = self.live[session.id] = Live(run, members)
        return live

    def get(self, session_id):
        if live := self.live.get(session_id):
            return live
        Session.open(session_id)
        raise BoardError(f"session {session_id} isn't running")

    async def keep_ticking(self):
        while True:
            for session_id, live in list(self.live.items()):
                live.tick()
                if live.run.state == "finished":
                    del self.live[session_id]
                    live.end()
            await asyncio.sleep(TICK)

    def end_streams(self):
        for live in self.live.values():
            live.end_streams()

    def close(self):
        for live in self.live.values():
            live.run.close()
            if live.run.session.running:
                live.run.session.update(state="suspended")


def stored(session):
    """What can be said about a session that isn't running."""
    return {"id": session.id, **{k: session.info[k] for k in
            ("topic", "folder", "human", "created", "state")}, "file": session.info.get("file"),
            "running": False}


HOME_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>brainstorm</title>
<meta name="viewport" content="width=device-width">
<style>body { font: 1rem/1.5 system-ui; max-width: 36rem; margin: 4rem auto; padding: 0 1rem;
color-scheme: light dark }</style>
<h1>brainstorm is running</h1>
<p>There is no web board yet. To start a brainstorm, type <code>brainstorm</code> in a Herdr tab.</p>
<p><a href="/docs">The API</a>. Its Authorize button takes the token from
<code>~/.local/share/brainstorm/token</code>.</p>
</html>
"""


def create_app(board, token):
    bearer = HTTPBearer(auto_error=False, description="The contents of the token file")

    def authorize(given: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if not given or not secrets.compare_digest(given.credentials.encode(), token.encode()):
            raise HTTPException(401, "wrong or missing token", {"WWW-Authenticate": "Bearer"})

    @contextlib.asynccontextmanager
    async def lifespan(app):
        ticking = asyncio.create_task(board.keep_ticking())
        yield
        ticking.cancel()

    app = FastAPI(title="brainstorm", version="1", lifespan=lifespan)

    @app.exception_handler(BoardError)
    async def refused(request: Request, error: BoardError):
        return JSONResponse({"detail": str(error)}, 404 if isinstance(error, NotFound) else 409)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def front_page():
        return HOME_PAGE

    api = APIRouter(prefix="/api/v1", dependencies=[Depends(authorize)])

    @api.post("/sessions", status_code=201)
    async def create_session(new: NewSession):
        return board.create(new).snapshot()

    @api.get("/sessions")
    async def list_sessions():
        return [board.live[s.id].snapshot() if s.id in board.live else stored(s)
                for s in Session.all()]

    @api.get("/sessions/{session_id}")
    async def get_session(session_id: str):
        if session_id in board.live:
            return board.live[session_id].snapshot()
        return stored(Session.open(session_id))

    @api.get("/sessions/{session_id}/messages")
    async def get_messages(session_id: str, after: int = Query(0, ge=0)):
        return Session.open(session_id).entries(after)

    @api.post("/sessions/{session_id}/messages", status_code=201)
    async def post_message(session_id: str, message: NewMessage):
        live = board.get(session_id)
        entry = live.run.say(message.text)
        live.publish()
        return entry

    @api.post("/sessions/{session_id}/stop")
    async def stop(session_id: str):
        live = board.get(session_id)
        live.run.stop()
        live.publish()
        return live.snapshot()

    @api.post("/sessions/{session_id}/next")
    async def next_round(session_id: str):
        live = board.get(session_id)
        live.run.next()
        live.publish()
        return live.snapshot()

    @api.post("/sessions/{session_id}/summarize", status_code=202)
    async def summarize(session_id: str, wanted: SummaryRequest | None = None):
        live = board.get(session_id)
        live.run.summarize(bool(wanted and wanted.share))
        live.publish()
        return live.snapshot()

    @api.post("/sessions/{session_id}/finish", status_code=202)
    async def finish(session_id: str, how: Finish | None = None):
        live = board.get(session_id)
        live.run.finish(how is None or how.summary)
        live.publish()
        return live.snapshot()

    @api.post("/sessions/{session_id}/resume")
    async def resume(session_id: str, where: Resume | None = None):
        live = board.resume(session_id, where and where.space)
        live.publish()
        return live.snapshot()

    @api.get("/sessions/{session_id}/export", response_class=PlainTextResponse)
    async def get_export(session_id: str):
        """The final file, or what it would be if the session ended now without a summary."""
        return PlainTextResponse(export.render(Session.open(session_id)),
                                 media_type="text/markdown; charset=utf-8")

    @api.get("/sessions/{session_id}/events")
    async def events(session_id: str, after: int = Query(0, ge=0),
                     last_event_id: int | None = Header(None, ge=0)):
        """Server-sent events: `entry` for each log entry, `status` when anything else changes."""
        live = board.get(session_id)
        start = after if last_event_id is None else last_event_id
        return StreamingResponse(follow(live, start), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    app.include_router(api)
    return app


async def follow(live, last):
    sent = None
    while True:
        changed = live.changed  # before looking, so nothing slips in between
        for entry in live.run.log.entries[last:]:
            last = entry["seq"]
            yield f"id: {last}\nevent: entry\ndata: {json.dumps(entry)}\n\n"
        if (snap := live.snapshot()) != sent:
            sent = snap
            yield f"event: status\ndata: {json.dumps(snap)}\n\n"
        if live.closing:
            return
        try:
            await asyncio.wait_for(changed.wait(), KEEP_ALIVE)
        except TimeoutError:
            yield ": still here\n\n"


class Server(uvicorn.Server):
    def __init__(self, board, app, url):
        super().__init__(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2))
        self.board = board
        self.url = url

    async def startup(self, sockets=None):
        await super().startup(sockets)
        # Only now can clients connect and signals stop it cleanly.
        write_atomic(home() / "server.json", json.dumps({"url": self.url, "pid": os.getpid()}) + "\n")
        print(f"brainstorm server on {self.url} (API description: {self.url}/docs)", flush=True)

    async def shutdown(self, sockets=None):
        self.board.end_streams()  # they would never end by themselves
        await super().shutdown(sockets)


def load_token():
    path = home() / "token"
    if not path.exists():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32))
    token = path.read_text().strip()
    if not token:
        raise BoardError(f"{path} is empty; delete it and start again")
    return token


def serve(fake=False):
    settings = config.load()
    home().mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(home() / "server.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BoardError("the server is already running") from None
        address = home() / "server.json"
        address.unlink(missing_ok=True)  # from a server that was killed
        # uvicorn repeats the signal that stopped it once it's done, and by
        # default that would end the process before the cleanup below.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        # Closing the terminal it runs in is a normal way to stop it.
        signal.signal(signal.SIGHUP, lambda *_: os.kill(os.getpid(), signal.SIGTERM))
        for session in Session.all():
            if session.running:  # left behind by a server that crashed
                session.update(state="suspended")

        family = socket.AF_INET6 if ":" in settings.host else socket.AF_INET
        with socket.socket(family) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((settings.host, settings.port))
            except OSError as e:
                raise BoardError(f"can't listen on {settings.host}:{settings.port}: "
                                 f"{e.strerror}") from e
            host = f"[{settings.host}]" if ":" in settings.host else settings.host
            url = f"http://{host}:{sock.getsockname()[1]}"
            board = Board(settings, FakeDriver if fake else HerdrDriver)
            server = Server(board, create_app(board, load_token()), url)
            try:
                server.run(sockets=[sock])
            except KeyboardInterrupt:
                pass
            finally:
                address.unlink(missing_ok=True)
                board.close()
