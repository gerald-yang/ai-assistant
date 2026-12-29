"""The board's server: runs the sessions and offers them over HTTP.

Clients act as the person. Models never use this; they post through files.
"""

import asyncio
import contextlib
import fcntl
import functools
import getpass
import ipaddress
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import traceback
from pathlib import Path

from . import config, export, launch, venv
from .store import BoardError, NotFound, Session, home, write_atomic

TICK = 0.25  # seconds
KEEP_ALIVE = 15

try:
    import uvicorn
    from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, Response
    from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
except ImportError as e:
    venv.enter(e)

from .engine import Run  # noqa: E402
from .fake import FakeDriver  # noqa: E402
from .herdr import HerdrDriver  # noqa: E402
from .signin import COOKIE_LASTS, LINK_LASTS, Devices, SignIn, needs_no_sign_in  # noqa: E402


class NewSession(BaseModel):
    folder: str
    topic: str = ""
    seats: list[str] | None = None
    space: str | None = None  # a Herdr space's id; none: a new space
    roles: dict[str, str] = {}  # of seats that don't have the config's


class Rename(BaseModel):
    topic: str


class NewMessage(BaseModel):
    text: str


class Role(BaseModel):
    seat: str
    role: str | None = None  # none: the config's


class SummaryRequest(BaseModel):
    share: bool = False


class Finish(BaseModel):
    summary: bool = True  # false: just the discussion, without asking the chair


class Resume(BaseModel):
    space: str | None = None


class Login(BaseModel):
    code: str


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
        ending = self.run.driver.end()
        self.run.close()
        return ending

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
        for name, role in new.roles.items():
            if name not in {s.name for s in seats}:
                raise BoardError(f"no seat {name!r} to give a role to")
            Run.checked(role)
        session = Session.create([s.name for s in seats], folder, new.topic.strip(),
                                 getpass.getuser(), self.settings.chair.name)
        live = self.run(session, members, new.space)
        for name, role in new.roles.items():
            live.run.set_role(name, role)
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
        return self.run(session, [chair, *map(functools.partial(self.seat, session), session.info["seats"])],
                        space, True)

    def seat(self, session, name):
        """A session's seat as the config has it now, or as it was if it's no longer there."""
        if name in {s.name for s in self.settings.seats}:
            return self.settings.pick([name])[0]
        was = session.info.get("models", {}).get(name, {})
        # Older sessions don't say how it was started; most seats are named after their CLI.
        return config.Member(name, tuple(was.get("argv") or [name]), was.get("effort") or config.DEFAULT_EFFORT,
                             was.get("model"), tuple(was.get("effort_args", ())),
                             was.get("role", self.settings.role))

    def run(self, session, members, space, resume=False):
        driver = None
        try:
            for member in members:
                launch.check(member)
            driver = self.driver(session, members, space, resume)
            run = Run(session, driver, self.settings.max_rounds, self.settings.turn_timeout,
                      output_dir=self.settings.output_dir, roles={m.name: m.role for m in members})
        except Exception:
            if driver:
                driver.close()
            session.update(state="suspended")
            raise
        session.update(models={m.name: {"model": m.model, "effort": launch.effort(m), "argv": list(m.argv),
                                        "effort_args": list(m.effort_args), "role": m.role} for m in members})
        live = self.live[session.id] = Live(run, members)
        return live

    async def kill(self, session_id):
        """End a session's models without a summary or a file. It can still be resumed."""
        if live := self.live.pop(session_id, None):
            ending = live.end()
            live.run.session.update(state="killed")
            if ending:  # so that resuming it right away doesn't find them
                await asyncio.to_thread(ending.join, 10)
            return live.run.session
        session = Session.open(session_id)
        if session.finished:
            raise BoardError(f"session {session_id} is finished already")
        await asyncio.to_thread(self.driver.end_stopped, session_id)  # models that outlived their server
        session.update(state="killed")
        return session

    async def delete(self, session_id):
        session = Session.open(session_id)
        if session_id not in self.live:
            await asyncio.to_thread(self.driver.end_stopped, session_id)
        if session_id in self.live:  # maybe only since a moment ago
            raise BoardError(f"session {session_id} is running; kill it first")
        session.delete()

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
            "seat_names": session.info["seats"], "running": False}


WEB = Path(__file__).parent / "web"
PAGE_HEADERS = {
    # Even if a model's text got past the sanitizer, it couldn't run or load anything.
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
                               "img-src 'self'; connect-src 'self'; base-uri 'none'; "
                               "form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Cache-Control": "no-cache",  # ask each time, so an update shows at once
}


class PageFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(PAGE_HEADERS)
        return response


def create_app(board, token, urls):
    signin = SignIn(token)
    devices = Devices()
    hosts = {url["url"].partition("//")[2] for url in urls}
    bearer = HTTPBearer(auto_error=False, description="The contents of the token file")

    def with_token(given: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if not given or not secrets.compare_digest(given.credentials.encode(), token.encode()):
            raise HTTPException(401, "wrong or missing token", {"WWW-Authenticate": "Bearer"})

    def own_page(request):
        """Whether our own page sent this. Browsers attach the cookie for other ports' pages too."""
        return request.headers.get("origin") == f"{request.url.scheme}://{request.headers.get('host')}"

    def welcome(request):
        """Whether this device needs no sign-in."""
        # Another site's name could be made to point here; its pages would then count as ours.
        return (request.headers.get("host") in hosts
                and needs_no_sign_in(board.settings.sign_in, request.client.host, devices))

    def authorize(request: Request,
                  given: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if given:
            return with_token(given)
        if not signin.valid(request.cookies.get(signin.cookie_name)) and not welcome(request):
            raise HTTPException(401, "sign in first", {"WWW-Authenticate": "Bearer"})
        if request.method != "GET" and not own_page(request):
            raise HTTPException(403, "this didn't come from brainstorm's own page")

    @contextlib.asynccontextmanager
    async def lifespan(app):
        ticking = asyncio.create_task(board.keep_ticking())
        yield
        ticking.cancel()

    app = FastAPI(title="brainstorm", version="1", lifespan=lifespan)

    @app.exception_handler(BoardError)
    async def refused(request: Request, error: BoardError):
        return JSONResponse({"detail": str(error)}, 404 if isinstance(error, NotFound) else 409)

    @app.get("/", include_in_schema=False)
    async def front_page():
        return FileResponse(WEB / "index.html", headers=PAGE_HEADERS)

    app.mount("/web", PageFiles(directory=WEB))

    @app.post("/api/v1/links", dependencies=[Depends(with_token)])
    async def new_links():
        """Links that sign a browser in, one for each address. Each works once."""
        return {"links": [{**url, "url": f"{url['url']}/#login={signin.code()}"} for url in urls],
                "expires_in": LINK_LASTS, "sign_in": board.settings.sign_in}

    @app.get("/api/v1/login")
    def login_state(request: Request):
        """Whether this browser may come in, and whether it does so with a cookie."""
        cookie = signin.valid(request.cookies.get(signin.cookie_name))
        return {"allowed": cookie or welcome(request), "signed_in": cookie}

    @app.post("/api/v1/login", status_code=204)
    async def login(given: Login, response: Response):
        """Trade the code from a link for a cookie."""
        if not (cookie := signin.redeem(given.code)):
            raise HTTPException(401, "this link was used already, or it is too old")
        response.set_cookie(signin.cookie_name, cookie, max_age=COOKIE_LASTS, httponly=True,
                            samesite="strict")

    @app.post("/api/v1/logout", status_code=204)
    async def logout(response: Response):
        response.delete_cookie(signin.cookie_name, httponly=True, samesite="strict")

    api = APIRouter(prefix="/api/v1", dependencies=[Depends(authorize)])

    @api.get("/options")
    async def options():
        """What a new session can be started with."""
        recent = sorted(Session.all(), key=lambda s: s.info["created"], reverse=True)
        folders = dict.fromkeys(s.info["folder"] for s in recent)
        return {"seats": [{"name": s.name, "model": s.model, "effort": launch.effort(s), "role": s.role}
                          for s in board.settings.seats],
                "folders": [f for f in folders if Path(f).is_dir()][:20]}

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

    @api.patch("/sessions/{session_id}")
    async def rename(session_id: str, new: Rename):
        """Change a session's title. The models don't see it."""
        if live := board.live.get(session_id):
            live.run.session.rename(new.topic)
            live.publish()
            return live.snapshot()
        session = Session.open(session_id)
        session.rename(new.topic)
        return stored(session)

    @api.get("/sessions/{session_id}/messages")
    async def get_messages(session_id: str, after: int = Query(0, ge=0)):
        return Session.open(session_id).entries(after)

    @api.post("/sessions/{session_id}/messages", status_code=201)
    async def post_message(session_id: str, message: NewMessage):
        live = board.get(session_id)
        entry = live.run.say(message.text)
        live.publish()
        return entry

    @api.post("/sessions/{session_id}/chair", status_code=201)
    async def ask_chair(session_id: str, message: NewMessage):
        """Have the chair alone do something, while nothing is being discussed."""
        live = board.get(session_id)
        entry = live.run.ask_chair(message.text)
        live.publish()
        return entry

    @api.post("/sessions/{session_id}/role")
    async def set_role(session_id: str, wanted: Role):
        """Give a seat a role in this session. It's told when it's next woken."""
        live = board.get(session_id)
        live.run.set_role(wanted.seat, wanted.role)
        live.publish()
        return live.snapshot()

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

    @api.post("/sessions/{session_id}/kill")
    async def kill(session_id: str):
        return stored(await board.kill(session_id))

    @api.delete("/sessions/{session_id}", status_code=204)
    async def delete(session_id: str):
        """Remove a session that isn't running, and its chat, for good."""
        await board.delete(session_id)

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
    def __init__(self, board, app, urls):
        super().__init__(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2,
                                        proxy_headers=False))
        self.board = board
        self.urls = urls

    async def startup(self, sockets=None):
        await super().startup(sockets)
        # Only now can clients connect and signals stop it cleanly.
        url = self.urls[0]["url"]
        write_atomic(home() / "server.json", json.dumps(
            {"url": url, "urls": [u["url"] for u in self.urls], "pid": os.getpid()}) + "\n")
        print(f"brainstorm server on {' and '.join(u['url'] for u in self.urls)} "
              f"(API description: {url}/docs)", flush=True)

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


def tailscale_address():
    try:
        done = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def listen(addresses):
    """A socket and a URL for each address; Tailscale is left out while it's off."""
    sockets, urls, off = [], [], False
    try:
        for wanted, port in addresses:
            host = tailscale_address() if wanted == "tailscale" else wanted
            if not host:
                off = True
                continue
            sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
            sockets.append(sock)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError as e:
                raise BoardError(f"can't listen on {host}:{port}: {e.strerror}") from e
            name = f"[{host}]" if ":" in host else host
            urls.append({"url": f"http://{name}:{sock.getsockname()[1]}",
                         "local": ipaddress.ip_address(host).is_loopback})
        if not sockets:
            raise BoardError("Tailscale is off, and the config has no other address to listen on")
        if off:
            print("brainstorm: Tailscale is off, so only this computer can connect. "
                  "Restart the server once it's on.", file=sys.stderr, flush=True)
    except BaseException:
        for sock in sockets:
            sock.close()
        raise
    # Clients on this computer use the first.
    pairs = sorted(zip(sockets, urls), key=lambda pair: not pair[1]["local"])
    return [s for s, _ in pairs], [u for _, u in pairs]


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

        sockets, urls = listen(settings.listen)
        board = Board(settings, FakeDriver if fake else HerdrDriver)
        server = Server(board, create_app(board, load_token(), urls), urls)
        try:
            server.run(sockets=sockets)
        except KeyboardInterrupt:
            pass
        finally:
            address.unlink(missing_ok=True)
            board.close()
            for sock in sockets:
                sock.close()
