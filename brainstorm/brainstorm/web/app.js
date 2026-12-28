// The web board. Like the terminal's, it only uses the server's API.

import { markdown } from "/web/text.js";

const $ = (id) => document.getElementById(id);
const WAITING = {
  topic: "Waiting for a topic.",
  concluded: "Everyone who voted agrees.",
  question: "The chair has a question for you.",
  round_limit: "That was the last round.",
  stopped: "Stopped.",
  error: "Paused because of a problem.",
  resumed: "The server was restarted.",
};
const LIST_EVERY = 5000;
const RETRY = 2000;

class Refused extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

async function call(path, options) {
  const response = await fetch(`/api/v1${path}`, options);
  if (response.ok) return response.status === 204 ? null : response.json();
  const { detail } = await response.json().catch(() => ({}));
  if (response.status === 401) signedOut();
  throw new Refused(response.status, typeof detail === "string" ? detail : `error ${response.status}`);
}

const post = (path, body = {}) =>
  call(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function el(tag, name, ...children) {
  const node = document.createElement(tag);
  if (name) node.className = name;
  node.append(...children.filter((c) => c != null && c !== ""));
  return node;
}

const oneLine = (text) => text.split(/\s+/).filter(Boolean).join(" ");

// Signing in

function signedOut(why = "") {
  board.close();
  $("app").hidden = true;
  $("signin").hidden = false;
  if (why) $("signin-why").textContent = why;
}

async function signIn(code) {
  // The code works once; don't leave it in the address or the history.
  history.replaceState(null, "", "#/");
  try {
    await post("/login", { code });
    return true;
  } catch (error) {
    // An old link does no harm in a browser that is signed in already.
    if (await call("/sessions").then(() => true, () => false)) return true;
    signedOut(error.status === 401 ? "This link was used already, or it is too old. Get a new one."
      : "The server isn't answering.");
    return false;
  }
}

$("signout").onclick = async () => {
  await post("/logout").catch(() => {});
  signedOut();
};

// The list of sessions

function status(s) {
  if (s.state === "finished") return ["finished", ""];
  if (!s.running) return ["not running", ""];
  if (s.state === "waiting") return ["waiting for you", "you"];
  return [s.state === "finishing" ? "finishing" : `discussing, round ${s.round}`, "live"];
}

let listed = "";

async function refreshList() {
  if ($("app").hidden || document.hidden) return;
  let sessions;
  try {
    sessions = await call("/sessions");
  } catch {
    return; // the board says so, or the sign-in page does
  }
  sessions.sort((a, b) => b.running - a.running || b.created.localeCompare(a.created));
  const now = JSON.stringify([sessions.map((s) => [s.id, s.topic, status(s)]), board.id]);
  if (now === listed) return; // leave the focus and the selection alone
  listed = now;
  $("no-sessions").hidden = sessions.length > 0;
  $("session-list").replaceChildren(...sessions.map((s) => {
    const [text, style] = status(s);
    const day = new Date(s.created).toLocaleDateString(undefined, { month: "short", day: "numeric" });
    const link = el("a", "", el("span", "title", oneLine(s.topic) || "No topic yet"),
      el("span", "about", `${day} · `, el("span", style, text), ` · ${s.folder.split("/").pop()}`));
    link.href = `#/s/${s.id}`;
    if (s.id === board.id) link.setAttribute("aria-current", "page");
    return el("li", "", link);
  }));
}

// One session

const board = {
  id: null,
  session: null,
  last: 0,
  stream: null,
  timer: null,

  close() {
    this.stream?.close();
    clearTimeout(this.timer);
    this.id = this.session = this.stream = null;
  },

  open(id) {
    this.close();
    this.id = id;
    this.last = 0;
    $("entries").replaceChildren();
    $("newest").hidden = true;
    $("app").classList.toggle("open", Boolean(id));
    $("top").hidden = $("bottom").hidden = true;
    $("pick").hidden = Boolean(id);
    document.title = "brainstorm";
    if (id) this.load();
  },

  // Look at the session, then follow it if it's running. Also the way back after a lost connection.
  async load() {
    clearTimeout(this.timer);
    this.stream?.close();
    this.stream = null;
    const id = this.id;
    const path = `/sessions/${encodeURIComponent(id)}`;
    try {
      const session = await call(path);
      if (this.id !== id) return;
      this.show(session);
      if (session.running) {
        this.follow(path);
      } else {
        const entries = await call(`${path}/messages?after=${this.last}`);
        if (this.id === id) this.add(entries);
      }
    } catch (error) {
      if (this.id !== id) return;
      if (error instanceof Refused && error.status !== 500) {
        $("bottom").hidden = false;
        this.hint(error.status === 404 ? "There is no such session." : error.message, "bad");
      } else {
        this.lost();
      }
    }
  },

  follow(path) {
    const stream = this.stream = new EventSource(`/api/v1${path}/events?after=${this.last}`);
    let batch = [];
    stream.addEventListener("entry", (event) => {
      // A long discussion arrives as many events; drawing them together keeps the place.
      if (batch.push(JSON.parse(event.data)) > 1) return;
      setTimeout(() => {
        if (this.stream === stream) this.add(batch);
        batch = [];
      });
    });
    stream.addEventListener("status", (event) => {
      if (this.stream === stream) this.show(JSON.parse(event.data));
    });
    stream.onerror = () => {
      if (this.stream !== stream) return;
      // Entries that arrived just before the end still have to be drawn.
      this.add(batch);
      batch = [];
      stream.close();
      this.stream = null;
      this.timer = setTimeout(() => this.load(), this.session?.state === "finished" ? 300 : RETRY);
      if (this.session?.state !== "finished") this.lost(false);
    };
  },

  lost(retry = true) {
    $("bottom").hidden = false;
    this.hint("The server isn't answering. Trying again…", "bad");
    if (retry) this.timer = setTimeout(() => this.load(), RETRY);
  },

  add(entries) {
    entries = entries.filter((e) => e.seq > this.last);
    if (!entries.length) return;
    const log = $("log");
    const first = this.last === 0;
    const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
    this.last = entries.at(-1).seq;
    $("entries").append(...entries.map((e) => this.draw(e)));
    if (first || atEnd) log.scrollTop = log.scrollHeight;
    else $("newest").hidden = false;
  },

  seatStyle(node, name) {
    const { seats, seat_names: names } = this.session;
    const n = (names ?? seats.filter((s) => s.role === "seat").map((s) => s.name)).indexOf(name);
    if (n >= 0) node.style.setProperty("--seat", `var(--s${n % 7})`);
    return node;
  },

  draw(e) {
    if (e.from === "system") {
      if (e.kind === "round") return el("h3", "round", `Round ${e.round}`);
      const text = e.kind === "absent" ? `${e.seat} is out of this round: ${e.text}`
        : e.kind !== "state" ? e.text
        : e.state === "finished" ? `Finished. Saved to ${e.file}`
        : [WAITING[e.reason], e.text && `(${e.text})`].filter(Boolean).join(" ");
      return el("p", "aside", text);
    }
    const human = e.from === "human";
    const name = this.seatStyle(el("span", "name", human ? this.session.human : e.from), e.from);
    const time = new Date(e.ts).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
    const tag = label(e);
    const head = el("div", "who", name, tag && el("span", `tag ${e.vote ?? e.kind}`, tag),
      el("span", "nr", `${time} · #${e.seq}`));
    const text = e.text && (human ? el("div", "text typed", e.text) : el("div", "text", markdown(e.text)));
    return el("article", `entry ${human ? "human" : e.kind}`, head, text);
  },

  show(s) {
    this.session = s;
    const topic = oneLine(s.topic) || "No topic yet";
    $("top").hidden = $("bottom").hidden = false;
    $("topic").textContent = $("topic").title = topic;
    document.title = `${s.running && s.state === "waiting" ? "● " : ""}${topic} · brainstorm`;
    $("phase").textContent = [s.round ? `Round ${s.round} of ${s.round_limit}` : "", phase(s)]
      .filter(Boolean).join(" · ");
    $("seats").replaceChildren(...(s.seats ?? []).map((seat) => {
      const [text, style] = mark(seat);
      const name = this.seatStyle(el("span", "name", seat.name), seat.name);
      const item = el("li", "", name, el("span", "effort", seat.effort ?? "effort n/a"),
        el("span", `mark ${style}`, text));
      item.title = [seat.model, seat.detail].filter(Boolean).join(" · ");
      return item;
    }));
    const blocked = (s.seats ?? []).filter((seat) => seat.state === "blocked").map((seat) => seat.name);
    if (s.state === "finished") this.hint(`Finished. Saved to ${s.file}`);
    else if (!s.running) this.hint(`Not running. To go on with it: brainstorm --session ${s.id}`);
    else if (blocked.length) this.hint(`${blocked.join(", ")} needs you, in its Herdr tab.`, "you");
    else if (s.state === "finishing") this.hint("The chair is writing the final summary…");
    else if (s.summary_pending) this.hint("The chair is writing a summary…");
    else if (s.state === "waiting") this.hint(WAITING[s.reason] ?? "");
    else this.hint("");
  },

  hint(text, style = "") {
    if ($("hint").textContent !== text) $("hint").textContent = text;
    $("hint").className = style;
  },
};

function label(e) {
  const proposal = `P${e.proposal}`;
  if (e.kind === "summary") {
    if (e.final) return "final summary";
    const hidden = e.hidden ? `, ${e.hidden} answers still hidden` : "";
    return `summary up to #${e.upto}${hidden}${e.to === "all" ? "" : ", only you saw this"}`;
  }
  return {
    vote: `votes ${e.vote} on ${proposal}`,
    propose: `proposes ${proposal} as the conclusion`,
    pass: "has nothing to add",
    ask: "asks you",
  }[e.kind];
}

function phase(s) {
  if (!s.running) return s.state === "finished" ? "finished" : "not running";
  if (s.state !== "discussing") return s.state === "waiting" ? "waiting for you" : s.state;
  if (s.phase === "chair") return "the chair decides";
  if (s.proposal?.result === "open") {
    const votes = Object.values(s.proposal.votes);
    const count = (vote) => votes.filter((v) => v === vote).length;
    return `voting on P${s.proposal.number}: ${count("yes")} yes, ${count("no")} no`;
  }
  return "discussing";
}

function mark(seat) {
  if (seat.state === "blocked") return ["⚠ needs you", "you"];
  if (seat.state === "gone") return ["✗ gone", "bad"];
  if (seat.answer === "absent") return ["✗ absent", "bad"];
  if (seat.answer === "in") return ["✓ answered", "good"];
  if (seat.state === "error") return ["✗ error", "bad"];
  if (seat.state === "working") return ["● working", "busy"];
  return [seat.state === "starting" ? "○ starting" : "○ ready", ""];
}

$("newest").onclick = () => { $("log").scrollTop = $("log").scrollHeight; };
$("log").onscroll = () => {
  const log = $("log");
  if (log.scrollHeight - log.scrollTop - log.clientHeight < 60) $("newest").hidden = true;
};

// Getting around

async function route() {
  const code = location.hash.match(/^#login=(.+)$/)?.[1];
  if (code && !(await signIn(code))) return;
  if (!code && $("app").hidden) {
    try {
      await call("/sessions");
    } catch (error) {
      if (error.status !== 401) signedOut("The server isn't answering. Reload the page to try again.");
      return;
    }
  }
  $("signin").hidden = true;
  $("signin-why").textContent = "";
  $("app").hidden = false;
  const id = location.hash.match(/^#\/s\/([^/]+)$/)?.[1];
  if ((id ?? null) !== board.id || !id) board.open(id ? decodeURIComponent(id) : null);
  refreshList();
}

window.addEventListener("hashchange", route);
document.addEventListener("visibilitychange", () => {
  // A phone drops connections while it sleeps, and doesn't always notice.
  if (document.hidden) return;
  if (board.id && board.session?.state !== "finished") board.load();
  refreshList();
});
setInterval(refreshList, LIST_EVERY);
route();
