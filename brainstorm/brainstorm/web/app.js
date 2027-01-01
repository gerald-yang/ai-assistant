// The web board. Like the terminal's, it only uses the server's API.

import { markdown } from "/web/text.js";

const $ = (id) => document.getElementById(id);
const WAITING = {
  topic: "Waiting for a topic.",
  concluded: "Everyone who voted agrees.",
  question: "The chair has a question for you.",
  reported: "The chair has reported back.",
  round_limit: "That was the last round.",
  stopped: "Stopped.",
  error: "Paused because of a problem.",
  resumed: "The server was restarted.",
};
const HINTS = {
  topic: "Send a topic to start.",
  concluded: "Everyone who voted agrees. Say what to discuss next, or finish.",
  question: "The chair has a question for you. Your answer resumes the discussion.",
  reported: "The chair has reported back. Say what to discuss next, /chair for more, or finish.",
  round_limit: "That was the last round. Say something, or ask for another round.",
  stopped: "Stopped. Say something, or ask for another round.",
  error: "Paused because of a problem. Say something, or try another round.",
  resumed: "The server was restarted. Say something, or ask for another round.",
};
// The terminal board's commands work here too.
const COMMANDS = {
  "/stop": ["/stop"],
  "/next": ["/next"],
  "/finish": ["/finish", { summary: true }],
  "/finish nosummary": ["/finish", { summary: false }],
  "/terminate": ["/kill"],
};
const HELP = {
  "/stop": "stop everyone; nobody goes on until you speak",
  "/next": "don't wait any longer: end this round, or start another",
  "/chair": "/chair Do this: only the chair is woken, for instance to make the changes you agreed on",
  "/finish": "end the brainstorm: the chair's summary and the whole chat go into a file; /finish nosummary skips the summary",
  "/terminate": "end the brainstorm without a summary or a file; its chat can still be resumed",
  "/round": "/round 3 goes to the start of round 3; /round list shows them all",
  "/role": "/role codex Doubt everything: codex's role from its next turn on; /role codex default undoes it; "
    + "/role shows all roles",
  "/rename": "/rename New title: only the title changes, not the discussion",
  "/help": "this list",
};
const TAKE_MORE = new Set(["/chair", "/finish", "/round", "/role", "/rename"]);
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

const post = (path, body = {}, method = "POST") =>
  call(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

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
  closeDialogs();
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
  if (s.phase === "task") return ["the chair is working", "live"];
  return [s.state === "finishing" ? "finishing" : `discussing, round ${s.round}`, "live"];
}

const titleOf = (s) => oneLine(s.topic) || "No topic yet";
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
    const topic = titleOf(s);
    const link = el("a", "", el("span", "title", topic),
      el("span", "about", `${day} · `, el("span", style, text), ` · ${s.folder.split("/").pop()}`));
    link.href = `#/s/${s.id}`;
    if (s.id === board.id) link.setAttribute("aria-current", "page");
    const remove = el("button", "remove", "×");
    remove.type = "button";
    remove.title = "Remove";
    remove.setAttribute("aria-label", `Remove ${topic}`);
    remove.onclick = () => askToRemove(s);
    return el("li", "", link, remove);
  }));
}

// One session

const board = {
  id: null,
  session: null,
  last: 0,
  stream: null,
  ending: false, // by /terminate from this page, so the stream is about to end
  timer: null,
  pinned: true, // at the newest message, and staying there
  rounds: [], // each one's number, its heading in the chat and its button in the list
  jump: null, // the round last clicked, and where that scrolled to
  drafts: new Map(),

  close() {
    if (this.id) this.drafts.set(this.id, $("message").value);
    this.stream?.close();
    clearTimeout(this.timer);
    this.id = this.session = this.stream = null;
  },

  open(id) {
    this.close();
    this.id = id;
    this.last = 0;
    this.pinned = true;
    editTitle(false);
    $("message").value = this.drafts.get(id) ?? "";
    this.trouble("");
    $("entries").replaceChildren();
    $("round-list").replaceChildren();
    this.rounds = [];
    this.jump = null;
    $("rounds").hidden = $("show-rounds").hidden = true;
    $("newest").hidden = true;
    $("app").classList.toggle("open", Boolean(id));
    $("top").hidden = $("bottom").hidden = true;
    $("pick").hidden = Boolean(id);
    document.title = "brainstorm";
    if (id) this.load();
  },

  get path() {
    return `/sessions/${encodeURIComponent(this.id)}`;
  },

  // Look at the session, then follow it if it's running. Also the way back after a lost connection.
  async load() {
    clearTimeout(this.timer);
    this.stream?.close();
    this.stream = null;
    const id = this.id;
    const path = this.path;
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
    this.ending = false;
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
      const ended = this.ending || this.session?.state === "finished";
      this.timer = setTimeout(() => this.load(), ended ? 300 : RETRY);
      if (!ended) this.lost(false);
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
    this.last = entries.at(-1).seq;
    $("entries").append(...entries.map((e) => this.draw(e)));
    if (this.pinned) log.scrollTop = log.scrollHeight;
    else $("newest").hidden = false;
    this.markRound();
  },

  addRound(e, heading) {
    const button = el("button", "", `Round ${e.round}`, el("span", "about", timeOf(e)));
    const round = { number: e.round, heading, button };
    button.type = "button";
    button.onclick = () => this.goToRound(round);
    this.rounds.push(round);
    $("round-list").append(el("li", "", button));
    $("rounds").hidden = $("show-rounds").hidden = false;
  },

  goToRound(round) {
    const log = $("log");
    log.scrollTop += round.heading.getBoundingClientRect().top - log.getBoundingClientRect().top - 12;
    this.jump = { round, top: log.scrollTop };
    this.pinned = atEnd(); // now, in case the chat's size changes too
    this.markRound();
  },

  // The same list over the chat, for a screen without room for it beside the chat.
  openRounds() {
    const menu = $("rounds-menu");
    menu.querySelector("ol").replaceChildren(...this.rounds.map((round) => {
      const button = round.button.cloneNode(true);
      button.autofocus = button.hasAttribute("aria-current"); // which brings it into view
      button.onclick = () => {
        menu.close();
        this.goToRound(round);
      };
      return el("li", "", button);
    }));
    menu.showModal();
  },

  // For /round list. Only on this page.
  listRounds() {
    this.showAside(el("ul", "aside round-links", ...this.rounds.map((round) => {
      const button = el("button", "", `Round ${round.number} · ${round.button.querySelector(".about").textContent}`);
      button.type = "button";
      button.onclick = () => this.goToRound(round);
      return el("li", "", button);
    })));
  },

  // Mark the round being read in the list.
  markRound() {
    const log = $("log");
    // Close to the end, a round that was clicked can't get to the top.
    if (this.jump?.top !== log.scrollTop) this.jump = null;
    const top = log.getBoundingClientRect().top + 60;
    const now = this.jump?.round ?? (atEnd() ? this.rounds.at(-1)
      : this.rounds.findLast((r) => r.heading.getBoundingClientRect().top <= top));
    for (const round of this.rounds) {
      if (round !== now) round.button.removeAttribute("aria-current");
      else if (!round.button.hasAttribute("aria-current")) {
        round.button.setAttribute("aria-current", "true");
        round.button.scrollIntoView({ block: "nearest" });
      }
    }
  },

  seatStyle(node, name) {
    const { seats, seat_names: names } = this.session;
    const n = (names ?? seats.filter((s) => s.role === "seat").map((s) => s.name)).indexOf(name);
    if (n >= 0) node.style.setProperty("--seat", `var(--s${n % 7})`);
    else node.classList.add(name === "human" ? "human" : "chair");
    return node;
  },

  draw(e) {
    if (e.from === "system") {
      if (e.kind === "round") {
        const heading = el("h3", "round", `Round ${e.round}`);
        this.addRound(e, heading);
        return heading;
      }
      const text = e.kind === "absent" ? `${e.seat} is out of this round: ${e.text}`
        : e.kind !== "state" ? e.text
        : e.state === "finished" ? `Finished. Saved to ${e.file}`
        : [WAITING[e.reason], e.text && `(${e.text})`].filter(Boolean).join(" ");
      return el("p", "aside", text);
    }
    if (e.kind === "vote") {
      const about = this.rounds.find((r) => r.number === e.round)?.button.querySelector(".about");
      if (about && !about.textContent.includes("vote")) about.append(` · vote on P${e.proposal}`);
    }
    const human = e.from === "human";
    const name = this.seatStyle(el("span", "name", human ? this.session.human : e.from), e.from);
    const tag = label(e);
    const head = el("div", "who", name, tag && el("span", `tag ${e.vote ?? e.kind}`, tag),
      el("span", "nr", `${timeOf(e)} · #${e.seq}`));
    const text = e.text && (human ? el("div", "text typed", e.text) : el("div", "text", markdown(e.text)));
    return el("article", `entry ${human ? "human" : e.kind}`, head, text);
  },

  show(s) {
    const before = this.session;
    if (before && (s.topic !== before.topic || String(status(s)) !== String(status(before)))) refreshList();
    this.session = s;
    const topic = oneLine(s.topic) || "No topic yet";
    $("top").hidden = $("bottom").hidden = false;
    $("topic").textContent = topic;
    document.title = `${s.running && s.state === "waiting" ? "● " : ""}${topic} · brainstorm`;
    $("phase").textContent = [s.round ? `Round ${s.round} of ${s.round_limit}` : "", phase(s)]
      .filter(Boolean).join(" · ");
    $("seats").replaceChildren(...(s.seats ?? []).map((seat) => {
      const [text, style] = mark(seat);
      const name = this.seatStyle(el("span", "name", seat.name), seat.name);
      const item = el("li", "", name, el("span", "effort", seat.effort ?? "effort n/a"),
        style === "busy" ? el("span", "mark busy", el("span", "dot", text[0]), text.slice(1))
          : el("span", `mark ${style}`, text));
      item.title = [seat.model, seat.detail].filter(Boolean).join(" · ");
      return item;
    }));
    const blocked = (s.seats ?? []).filter((seat) => seat.state === "blocked").map((seat) => seat.name);
    if (s.state === "finished") this.hint(`Finished. Saved to ${s.file}`);
    else if (!s.running) this.hint("This session isn't running. Resume it to go on.");
    else if (blocked.length) this.hint(`${blocked.join(", ")} needs you, in its Herdr tab.`, "you");
    else if (s.state === "finishing") this.hint("The chair is writing the final summary…");
    else if (s.state === "waiting") this.hint(HINTS[s.reason] ?? "");
    else if (s.phase === "task") this.hint("Only the chair is working. /chair adds to it.");
    else this.hint("");
    this.offer(s);
  },

  // Only what would work right now.
  offer(s) {
    const begun = s.running && s.reason !== "topic";
    const finishing = s.state === "finishing";
    $("composer").hidden = !s.running || finishing;
    $("message").placeholder = s.reason === "topic" ? "What should they discuss?" : "Message, or /help";
    $("stop").hidden = !s.running || s.state === "waiting";
    $("next").hidden = !begun || finishing || s.phase === "task";
    $("next").textContent = s.phase === "seats" ? "End this round" : "Another round";
    $("done").hidden = !begun || finishing;
    $("set-roles").hidden = !s.running || finishing || !s.roles;
    $("resume").hidden = s.running || s.state === "finished";
    boxChanged();
  },

  trouble(text) {
    $("trouble").textContent = text;
  },

  // Returns whether it worked. What went wrong shows above the message box.
  async act(path, body, method) {
    const id = this.id;
    this.trouble("");
    if (path === "/kill") this.ending = true;
    try {
      const answer = await post(`${this.path}${path}`, body, method);
      // The stream says the same, but may be on its way back.
      if (this.id === id && answer?.topic !== undefined) this.show(answer);
      return true;
    } catch (error) {
      if (this.id === id) {
        this.ending = false;
        this.trouble(error instanceof Refused ? error.message : "The server isn't answering. Try again.");
      }
      return false;
    }
  },

  // Only on this page, like the terminal's. It isn't part of the discussion.
  help() {
    const list = el("dl", "aside help", ...Object.entries(HELP).flatMap(([name, about]) =>
      [el("dt", "", el("code", "", name)), el("dd", "", about)]));
    this.showAside(list);
  },

  listRoles() {
    this.showAside(el("dl", "aside help roles", ...Object.entries(this.session.roles ?? {}).flatMap(([name, role]) =>
      [el("dt", "", this.seatStyle(el("span", "name", name), name)), el("dd", "", role || "no role")])));
  },

  showAside(node) {
    $("entries").append(node);
    this.pinned = true;
    $("log").scrollTop = $("log").scrollHeight;
  },

  async send() {
    const box = $("message");
    const typed = box.value;
    const text = typed.trim();
    const id = this.id;
    if (!text || $("send").disabled) return;
    // A command is a line of its own; with a space in front it's a message.
    let request = ["/messages", { text }];
    if (/^\/rename(\s|$)/.test(typed)) {
      const topic = oneLine(text.slice("/rename".length));
      if (!topic) return this.trouble("Put the new title after it: /rename New title");
      request = ["", { topic }, "PATCH"];
    } else if (/^\/chair(\s|$)/.test(typed)) {
      const task = text.slice("/chair".length).trim();
      if (!task) return this.trouble("Put what the chair should do after it: /chair Do this");
      request = ["/chair", { text: task }];
    } else if (/^\/role(\s+list)?\s*$/.test(typed)) {
      this.trouble("");
      this.listRoles();
      box.value = "";
      boxChanged();
      return;
    } else if (/^\/role\s/.test(typed)) {
      const [, seat, role] = text.match(/^\/role\s+(\S+)\s*([^]*)$/);
      if (!role) {
        return this.trouble(`Put the role after it: /role ${seat} Doubt everything, or /role ${seat} default`);
      }
      request = ["/role", { seat, role: role === "default" ? null : role }];
    } else if (/^\/round(\s+\S+)?\s*$/.test(typed)) {
      const which = text.split(/\s+/)[1] ?? "list";
      const round = this.rounds.find((r) => String(r.number) === which);
      if (which !== "list" && !round) {
        return this.trouble(/^\d+$/.test(which) ? `There is no round ${which}. /round list shows them.`
          : "Put a number after it, or list: /round 3, /round list");
      }
      if (which === "list" && !this.rounds.length) return this.trouble("No rounds yet.");
      this.trouble("");
      box.value = "";
      boxChanged();
      if (round) this.goToRound(round);
      else this.listRounds();
      return;
    } else if (/^\/[a-z]+(\s+[a-z]+)?\s*$/.test(typed)) {
      const command = text.split(/\s+/).join(" ");
      if (command === "/help") {
        this.trouble("");
        this.help();
        box.value = "";
        boxChanged();
        return;
      }
      request = COMMANDS[command];
      if (!request) {
        this.trouble(`There is no command ${text}. /help lists them. `
          + "To send it as a message, put a space in front.");
        return;
      }
    }
    this.pinned = true;
    $("send").disabled = true;
    const sent = await this.act(...request);
    $("send").disabled = false;
    if (!sent) return; // it's still in the box
    if (this.id !== id) this.drafts.delete(id);
    else if (box.value === typed) box.value = ""; // unless they typed on
    boxChanged();
  },

  hint(text, style = "") {
    if ($("hint").textContent !== text) $("hint").textContent = text;
    $("hint").className = style;
  },
};

const timeOf = (e) => new Date(e.ts).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });

function label(e) {
  if (e.only) return `asks ${e.only}`;
  const proposal = `P${e.proposal}`;
  if (e.kind === "summary") {
    if (e.final) return "final summary";
    // Asked for during the discussion; older versions could.
    const hidden = e.hidden ? `, ${e.hidden} answers still hidden` : "";
    return `summary up to #${e.upto}${hidden}${e.to === "all" ? "" : ", only you saw this"}`;
  }
  return {
    vote: `votes ${e.vote} on ${proposal}`,
    propose: `proposes ${proposal} as the conclusion`,
    pass: "has nothing to add",
    ask: "asks you",
    report: "reports back",
  }[e.kind];
}

function phase(s) {
  if (!s.running) return s.state === "finished" ? "finished" : "not running";
  if (s.state !== "discussing") return s.state === "waiting" ? "waiting for you" : s.state;
  if (s.phase === "chair") return "the chair decides";
  if (s.phase === "task") return "the chair is working";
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

const sizeOf = (box) => `${box.clientWidth}x${box.clientHeight}`;
let logSize = "";
const toEnd = () => { $("log").scrollTop = $("log").scrollHeight; };
function atEnd() {
  const log = $("log");
  return log.scrollHeight - log.scrollTop - log.clientHeight < 60;
}

$("newest").onclick = toEnd;
$("log").onscroll = () => {
  const log = $("log");
  // While the size changes, being away from the end isn't the person's doing.
  if (atEnd() || logSize === sizeOf(log)) board.pinned = atEnd();
  if (board.pinned) $("newest").hidden = true;
  board.markRound();
};
// The keyboard opening, the box growing, the phone turning: keep the newest message in view.
new ResizeObserver(() => {
  logSize = sizeOf($("log"));
  if (board.pinned) toEnd();
}).observe($("log"));

// Taking part

function fitHeight(box) {
  box.style.height = "auto";
  if (box.scrollHeight) box.style.height = `${box.scrollHeight + box.offsetHeight - box.clientHeight}px`;
}

const touch = matchMedia("(pointer: coarse)");

// The commands that what's in the box could become, as on the terminal board.
const menu = {
  text: "",
  picked: null,

  offer(text) {
    if (text === this.text) return; // so that Esc closes it until something is typed
    this.text = text;
    let found = [];
    if (/^\/[a-z]*$/.test(text)) found = Object.keys(HELP).filter((name) => name.startsWith(text));
    else if (text.endsWith(" ") && TAKE_MORE.has(text.slice(0, -1))) found = [text.slice(0, -1)]; // how to go on
    $("commands").replaceChildren(...found.map((name) => {
      const item = el("li", "", el("code", "", name), ` ${HELP[name]}`);
      item.id = `command-${name.slice(1)}`;
      item.dataset.name = name;
      item.setAttribute("role", "option");
      item.onmousedown = (event) => event.preventDefault(); // or the box would lose the focus
      item.onclick = () => this.take(name);
      return item;
    }));
    $("commands").hidden = !found.length;
    this.pick(found[0] ?? null);
  },

  pick(name) {
    this.picked = name;
    $("message").removeAttribute("aria-activedescendant");
    for (const item of $("commands").children) {
      const chosen = item.dataset.name === name;
      item.setAttribute("aria-selected", chosen);
      if (!chosen) continue;
      $("message").setAttribute("aria-activedescendant", item.id);
      item.scrollIntoView({ block: "nearest" });
    }
  },

  move(by) {
    const names = [...$("commands").children].map((item) => item.dataset.name);
    this.pick(names.at((names.indexOf(this.picked) + by) % names.length));
  },

  close() {
    $("commands").hidden = true;
    this.pick(null);
  },

  // One that can have more after it is only filled in.
  take(name, run = true) {
    const more = TAKE_MORE.has(name);
    $("message").value = more ? `${name} ` : name;
    if (run && !more) board.send();
    else boxChanged();
  },
};

function boxChanged() {
  fitHeight($("message"));
  menu.offer($("message").value);
}

$("message").oninput = boxChanged;
$("message").onkeydown = (event) => {
  // Enter also picks a word while typing Chinese or Japanese.
  if (event.shiftKey || event.isComposing || event.keyCode === 229) return;
  const { picked } = menu;
  if (picked && event.key === "ArrowDown") menu.move(1);
  else if (picked && event.key === "ArrowUp") menu.move(-1);
  else if (picked && event.key === "Tab") menu.take(picked, false);
  else if (picked && event.key === "Escape") menu.close();
  else if (event.key !== "Enter" || touch.matches) return; // on a phone it's a new line
  else if (picked && picked !== $("message").value.trim()) menu.take(picked);
  else board.send();
  event.preventDefault();
};
$("composer").onsubmit = (event) => {
  event.preventDefault();
  board.send();
};

// The title turns into a box while it is changed. Enter or leaving it saves, Esc doesn't.
function editTitle(on) {
  if (on) $("title").value = oneLine(board.session.topic);
  $("rename").hidden = !on;
  $("topic").hidden = $("edit").hidden = on;
  if (on) $("title").select();
}

async function saveTitle() {
  if ($("rename").hidden) return;
  const topic = oneLine($("title").value);
  const changed = topic && topic !== oneLine(board.session.topic);
  editTitle(false); // which leaves the box, and so comes back here
  if (changed) await board.act("", { topic }, "PATCH");
}

$("topic").onclick = $("edit").onclick = () => editTitle(true);
$("title").onblur = saveTitle;
$("title").onkeydown = (event) => { if (event.key === "Escape") editTitle(false); };
$("rename").onsubmit = (event) => {
  event.preventDefault();
  saveTitle();
};

function button(id, action) {
  $(id).onclick = async () => {
    $(id).disabled = true;
    await action();
    $(id).disabled = false;
  };
}

button("stop", () => board.act("/stop"));
button("next", () => board.act("/next"));
button("resume", async () => {
  if (await board.act("/resume")) board.load();
});
$("show-rounds").onclick = () => board.openRounds();
$("rounds-back").onclick = () => $("rounds-menu").close();
$("done").onclick = () => $("finish").showModal();
$("finish-cancel").onclick = () => $("finish").close();
for (const [id, summary] of [["finish-summary", true], ["finish-plain", false]]) {
  $(id).onclick = () => {
    $("finish").close();
    board.act("/finish", { summary });
  };
}

function closeDialogs() {
  for (const dialog of document.querySelectorAll("dialog[open]")) dialog.close();
}

// Removes a session and its chat for good. One that is running is ended first.
function askToRemove(session, trouble = "") {
  const path = `/sessions/${encodeURIComponent(session.id)}`;
  $("remove-topic").textContent = titleOf(session);
  $("remove-what").textContent = session.running
    ? "It's still running: its models stop and their tabs close. The chat is removed for good, without a summary or a file."
    : session.file ? `The chat is removed for good. The file it was saved to stays: ${session.file}`
      : "The chat isn't saved in a file. Once it's removed, it can't be brought back.";
  $("remove-trouble").textContent = trouble;
  $("remove-yes").textContent = session.running ? "Stop and remove" : "Remove";
  button("remove-yes", async () => {
    $("remove-trouble").textContent = "";
    try {
      const now = await call(path);
      if (now.running !== session.running) {
        askToRemove(now, now.running ? "It was resumed meanwhile." : "It ended meanwhile.");
        return;
      }
      if (now.running) await post(`${path}/kill`);
      await call(path, { method: "DELETE" });
    } catch (error) {
      if (error.status !== 404) { // or somebody else has removed it
        $("remove-trouble").textContent = error instanceof Refused ? error.message : "The server isn't answering. Try again.";
        return;
      }
    }
    $("remove").close();
    if (board.id === session.id) location.replace("#/");
    else refreshList();
  });
  if (!$("remove").open) $("remove").showModal();
}

$("remove-cancel").onclick = () => $("remove").close();

// Shows a box for each role. `save` gets one that was changed, null for the config's, and
// returns what went wrong, if anything did.
function editRoles(roles, save) {
  const boxes = Object.entries(roles).map(([name, role]) => {
    const box = el("textarea");
    Object.assign(box, { rows: 2, value: role, placeholder: "The role in the config" });
    box.oninput = () => fitHeight(box);
    return { name, role, box };
  });
  $("role-list").replaceChildren(...boxes.map(({ name, box }) => el("label", "", el("span", "name", name), box)));
  $("roles-trouble").textContent = "";
  button("roles-save", async () => {
    $("roles-trouble").textContent = "";
    for (const one of boxes) {
      const role = one.box.value.trim();
      if (role === one.role.trim()) continue;
      const wrong = await save(one.name, role || null);
      if (wrong) {
        $("roles-trouble").textContent = wrong;
        return;
      }
      one.role = role; // so that another try doesn't send it again
    }
    $("roles").close();
  });
  $("roles").showModal();
  for (const { box } of boxes) fitHeight(box);
}

$("roles-cancel").onclick = () => $("roles").close();
$("set-roles").onclick = () => editRoles(board.session.roles, async (seat, role) => {
  if (await board.act("/role", { seat, role })) return "";
  const wrong = $("trouble").textContent;
  board.trouble("");
  return wrong;
});

// A new session

const start = { seats: [], roles: {} }; // the roles that aren't the config's
const chosenSeats = () => [...$("new-seats").querySelectorAll("input:checked")].map((box) => box.value);

function markOwnRoles() {
  for (const box of $("new-seats").querySelectorAll("input")) {
    box.parentElement.querySelector(".own").textContent = box.value in start.roles ? "own role" : "";
  }
}

$("new-roles").onclick = () => {
  const chosen = chosenSeats();
  if (!chosen.length) {
    $("start-trouble").textContent = "Pick at least one model.";
    return;
  }
  $("start-trouble").textContent = "";
  const roles = start.seats.filter((s) => chosen.includes(s.name)).map((s) => [s.name, start.roles[s.name] ?? s.role]);
  editRoles(Object.fromEntries(roles), async (name, role) => {
    if (role && role !== start.seats.find((s) => s.name === name).role) start.roles[name] = role;
    else delete start.roles[name];
    markOwnRoles();
  });
};

async function openStart() {
  $("start-trouble").textContent = "";
  $("new-seats").replaceChildren(); // not last time's, which would lose a quick click
  let options;
  try {
    options = await call("/options");
  } catch (error) {
    $("start-trouble").textContent = error instanceof Refused ? error.message : "The server isn't answering.";
    return;
  }
  $("folders").replaceChildren(...options.folders.map((folder) => {
    const option = el("option");
    option.value = folder;
    return option;
  }));
  $("new-folder").value ||= options.folders[0] ?? "";
  $("new-seats").replaceChildren(...options.seats.map((seat) => {
    const box = el("input");
    Object.assign(box, { type: "checkbox", checked: true, value: seat.name });
    const about = [seat.model, seat.effort && `${seat.effort} effort`].filter(Boolean).join(", ");
    return el("label", "", box, seat.name, el("span", "", about), el("span", "own"));
  }));
  start.seats = options.seats;
  markOwnRoles();
  if (!touch.matches) $("new-topic").focus();
}

$("start").onsubmit = async (event) => {
  event.preventDefault();
  const trouble = (text) => { $("start-trouble").textContent = text; };
  const topic = $("new-topic").value.trim();
  const folder = $("new-folder").value.trim();
  const seats = chosenSeats();
  const roles = Object.fromEntries(Object.entries(start.roles).filter(([name]) => seats.includes(name)));
  if (!topic) return trouble("Type a topic first.");
  if (!folder) return trouble("Which folder may the models read?");
  if (!seats.length) return trouble("Pick at least one model.");
  trouble("");
  $("start-button").disabled = true;
  try {
    const session = await post("/sessions", { topic, folder, seats, roles });
    $("new-topic").value = "";
    start.roles = {};
    location.replace(`#/s/${session.id}`);
  } catch (error) {
    trouble(error instanceof Refused ? error.message : "The server isn't answering. Try again.");
  } finally {
    $("start-button").disabled = false;
  }
};

// Getting around

async function route() {
  closeDialogs(); // they were about the page that was there
  const code = location.hash.match(/^#login=(.+)$/)?.[1];
  if (code && !(await signIn(code))) return;
  if (!code && $("app").hidden) {
    try {
      if (!(await call("/login")).allowed) return signedOut();
    } catch {
      return signedOut("The server isn't answering. Reload the page to try again.");
    }
  }
  // Nothing to sign out of on a device that is let in anyway.
  call("/login").then((state) => { $("signout").hidden = !state.signed_in; }, () => {});
  $("signin").hidden = true;
  $("signin-why").textContent = "";
  $("app").hidden = false;
  const id = location.hash.match(/^#\/s\/([^/]+)$/)?.[1];
  if ((id ?? null) !== board.id || !id) board.open(id ? decodeURIComponent(id) : null);
  const starting = location.hash === "#/new";
  $("start").hidden = !starting;
  if (starting) {
    $("app").classList.add("open");
    $("pick").hidden = true;
    openStart();
  }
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
