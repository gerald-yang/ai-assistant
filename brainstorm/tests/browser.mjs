// Drives the web board in a headless Chrome of its own. Run by test_web.py:
//   node browser.mjs CHROME '{"link": …, "used": …, "running": ID, "hostile": ID, "long": ID, "server": PID, "shots": DIR}'
// Prints {"check name": true or what was wrong}.

import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [chrome, json] = process.argv.slice(2);
const given = JSON.parse(json);
const profile = mkdtempSync(join(tmpdir(), "brainstorm-chrome-"));
const browser = spawn(chrome, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--disable-background-networking", "--disable-sync", "about:blank"],
  { stdio: ["ignore", "ignore", "pipe"] });
const results = {};
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

const address = await new Promise((done, failed) => {
  let output = "";
  browser.stderr.on("data", (data) => {
    output += data;
    const found = output.match(/ws:\/\/\S+/);
    if (found) done(found[0]);
  });
  browser.on("exit", () => failed(new Error(`Chrome didn't start: ${output}`)));
});
const socket = new WebSocket(address);
await new Promise((done) => { socket.onopen = done; });
const waiting = new Map();
const problems = [];
const requested = [];
let count = 0;
socket.onmessage = ({ data }) => {
  const message = JSON.parse(data);
  if (message.id) {
    waiting.get(message.id)(message);
  } else if (message.method === "Runtime.exceptionThrown") {
    problems.push(message.params.exceptionDetails.exception?.description ?? "exception");
  } else if (message.method === "Page.javascriptDialogOpening") {
    problems.push("a dialog opened");
  } else if (message.method === "Network.requestWillBeSent") {
    requested.push(message.params.request.url);
  }
};
let session;
function send(method, params = {}, to = session) {
  const id = ++count;
  socket.send(JSON.stringify({ id, method, params, sessionId: to }));
  return new Promise((done, failed) => waiting.set(id, (m) =>
    (m.error ? failed(new Error(`${method}: ${m.error.message}`)) : done(m.result))));
}

async function page(expression) {
  const { result, exceptionDetails } = await send("Runtime.evaluate",
    { expression, returnByValue: true, awaitPromise: true });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? expression);
  return result.value;
}

async function check(name, expression, wait = 8000) {
  const end = Date.now() + wait;
  let value;
  do {
    value = await page(expression).catch((error) => String(error));
    if (value === true) break;
    await sleep(50);
  } while (Date.now() < end);
  results[name] = value === true || `got ${JSON.stringify(value)}; the page says: ${
    (await page("document.body.innerText").catch(() => "")).slice(0, 600)}`;
}

async function shot(name) {
  if (!given.shots) return;
  const { data } = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(given.shots, `${name}.png`), Buffer.from(data, "base64"));
}

const size = (width, height, mobile = false) =>
  send("Emulation.setDeviceMetricsOverride", { width, height, mobile, deviceScaleFactor: mobile ? 2 : 1 });
const scheme = (value) =>
  send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value }] });
const visible = (id) => `document.getElementById("${id}").checkVisibility()`;
const text = (id) => `document.getElementById("${id}").innerText`;
// On the screen, not just on the page.
const inView = (id) => `(() => { const box = document.getElementById("${id}").getBoundingClientRect();
  return box.height > 0 && box.top >= 0 && box.bottom <= innerHeight + 1; })()`;
const atEnd = `(() => { const log = document.getElementById("log");
  return log.scrollHeight > log.clientHeight && log.scrollHeight - log.scrollTop - log.clientHeight < 2; })()`;
async function tapInto(id) {
  const [x, y] = await page(`(() => { const box = document.getElementById("${id}").getBoundingClientRect();
    return [box.x + box.width / 2, box.y + box.height / 2]; })()`);
  for (const type of ["mousePressed", "mouseReleased"]) {
    await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
  }
}
async function key(name, modifiers = 0, code = 13) {
  const press = { key: name, code: name, windowsVirtualKeyCode: code, modifiers, text: code === 13 ? "\r" : "" };
  await send("Input.dispatchKeyEvent", { type: "keyDown", ...press });
  await send("Input.dispatchKeyEvent", { type: "keyUp", ...press });
}
const currentRound = `document.querySelector("#rounds [aria-current]")?.innerText.split("\\n")[0]`;
// The commands on offer, with the one Enter would take in brackets.
const offered = `[...document.querySelectorAll("#commands [role=option]")].filter((o) => o.checkVisibility())
  .map((o) => (o.getAttribute("aria-selected") === "true" ? \`[\${o.dataset.name}]\` : o.dataset.name)).join(" ")`;
const goTo = (hash) => page(`location.hash = "${hash}"`);

try {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" }, undefined);
  ({ sessionId: session } = await send("Target.attachToTarget", { targetId, flatten: true }, undefined));
  await Promise.all(["Page", "Runtime", "Network"].map((domain) => send(`${domain}.enable`)));
  await size(1200, 800);
  const home = given.link.split("#")[0];

  await send("Page.navigate", { url: home });
  await check("a stranger only sees how to sign in", `${visible("signin")} && !${visible("app")}`);
  await shot("signin");
  await send("Page.navigate", { url: given.used });
  await check("a used link says so", `${text("signin-why")}.includes("used already")`);
  await send("Page.navigate", { url: "about:blank" });
  await send("Page.navigate", { url: given.link });
  await check("a link signs in", `${visible("sessions")} && !${visible("signin")}`);
  await check("the code is gone from the address", `!location.href.includes("login")`);
  await check("scripts can't read the cookie", `document.cookie === ""`);
  await send("Page.reload");
  await check("still signed in after a reload", visible("sessions"));
  await check("the sessions are listed", `document.querySelectorAll("#session-list a").length === 3`);

  await goTo(`#/s/${given.running}`);
  await check("a discussion runs to its conclusion",
    `${text("phase")}.includes("waiting for you") && ${text("hint")}.includes("Everyone who voted agrees")`, 20000);
  await check("entries are in order, each once", `(() => {
    const seen = [...document.querySelectorAll(".nr")].map((n) => +n.textContent.split("#")[1]);
    return seen.length > 5 && seen.every((n, i) => !i || n > seen[i - 1]); })()`);
  await check("the end of the discussion is in view", `${inView("top")} && ${inView("bottom")} && ${atEnd}`);
  await check("the proposal and the votes show",
    `/proposes P1/.test(${text("entries")}) && document.querySelectorAll(".tag.yes").length > 0`);
  await check("the chair and the person stand out, each in one color, and nobody else does", `(() => {
    const filled = [...document.querySelectorAll("#board .name")]
      .map((n) => [n.closest(".entry.human") ? "human" : n.textContent, getComputedStyle(n).backgroundColor])
      .filter(([, color]) => color !== "rgba(0, 0, 0, 0)");
    const names = new Set(filled.map(([name]) => name)), colors = new Set(filled.map(([, color]) => color));
    const looks = new Set(filled.map(String));
    return names.size === 2 && names.has("chair") && names.has("human") && colors.size === 2 && looks.size === 2; })()`);
  await check("the seats show their effort", `/codex\\s*high/.test(${text("seats")})`);
  await check("the list says it's waiting", `${text("session-list")}.includes("waiting for you")`);
  await check("the rounds are listed, and which was a vote", `(() => {
    const rounds = [...document.querySelectorAll("#rounds button")].map((b) => b.innerText);
    return ${visible("rounds")} && rounds.length === 3 && rounds.every((r, i) => r.startsWith("Round " + (i + 1)))
      && rounds[2].includes("vote on P1") && !rounds[0].includes("vote"); })()`);
  await check("beside the chat they need no button", `!${visible("show-rounds")}`);
  await check("the newest round is marked at the end", `${currentRound} === "Round 3"`);
  await page(`document.querySelector("#rounds button").click()`);
  await check("a click on a round moves the chat to it", `(() => {
    const top = document.querySelector("#entries .round").getBoundingClientRect().top;
    const log = document.getElementById("log").getBoundingClientRect().top;
    return top >= log && top < log + 40 && ${currentRound} === "Round 1"; })()`);
  await shot("rounds");
  await page(`document.querySelectorAll("#rounds button")[1].click()`);
  await check("the round clicked is marked, even close to the end", `${currentRound} === "Round 2"`);
  await page(`(() => { const log = document.getElementById("log"); log.scrollTop = 0; })()`);
  await sleep(100);
  await page(`(() => { const log = document.getElementById("log"); log.scrollTop = log.scrollHeight; })()`);
  await check("scrolling marks the round in view", `${currentRound} === "Round 3" && ${atEnd}`);
  await shot("board");
  await scheme("dark");
  await shot("board-dark");
  await size(390, 780, true);
  await shot("phone-dark");
  await scheme("light");
  await check("a phone shows the board alone", `${visible("board")} && !${visible("sessions")} && !${visible("rounds")}`);
  await check("with a button for the rounds", `${visible("show-rounds")} && ${inView("show-rounds")}`);
  await check("which leaves the state on one line", `document.getElementById("phase").getBoundingClientRect().height < 30`, 1000);
  await tapInto("show-rounds");
  await check("which lists them over the chat", `(() => {
    const menu = document.getElementById("rounds-menu"), box = menu.getBoundingClientRect();
    const listed = [...menu.querySelectorAll("li button")];
    return menu.open && box.left >= 0 && box.right <= innerWidth && box.bottom <= innerHeight
      && listed.length === 3 && listed[2].innerText.includes("vote on P1")
      && listed.findIndex((b) => b.hasAttribute("aria-current")) === 2; })()`);
  await shot("phone-rounds-menu");
  await page(`document.querySelector("#rounds-menu li button").id = "first-round"`);
  await tapInto("first-round");
  await check("a tap on one goes there and closes the list", `(() => {
    const top = document.querySelector("#entries .round").getBoundingClientRect().top;
    const log = document.getElementById("log").getBoundingClientRect().top;
    return !document.getElementById("rounds-menu").open && top >= log && top < log + 60; })()`);
  await tapInto("show-rounds");
  await check("the round being read is marked", `document.querySelector("#rounds-menu [aria-current]")?.innerText.startsWith("Round 1")`);
  await tapInto("rounds-back");
  await check("the list can be closed again", `!document.getElementById("rounds-menu").open`);
  await page(`document.getElementById("log").scrollTop = 1e9`);
  await check("nothing sticks out on a phone", `document.documentElement.scrollWidth <= 390`);
  await check("a phone shows the topic and the seats", `${inView("top")} && ${inView("bottom")}`);
  await shot("phone");
  await page(`document.getElementById("back").click()`);
  await check("and then the list alone", `!${visible("board")} && ${visible("sessions")}`);
  await shot("phone-list");

  for (const [width, height, mobile] of [[390, 780, true], [1200, 800, false]]) {
    await size(width, height, mobile);
    await goTo(`#/s/${given.long}`);
    await check(`a long topic leaves the chat in view at ${width}`, `(() => {
      const last = [...document.querySelectorAll(".entry")].at(-1)?.getBoundingClientRect();
      return last?.left >= 0 && last.right <= innerWidth && last.bottom <= innerHeight
        && document.documentElement.scrollWidth <= innerWidth
        && document.documentElement.scrollHeight <= innerHeight; })()`, 3000);
    await check(`no list without rounds at ${width}`, `!${visible("rounds")} && !${visible("show-rounds")}`);
    await shot(`long-${width}`);
    await goTo("#/");
  }
  // Its title can be changed, also while it isn't running.
  await size(390, 780, true);
  await goTo(`#/s/${given.long}`);
  await check("the title is there", `${inView("topic")} && ${inView("edit")}`);
  await tapInto("edit");
  await check("it turns into a box", `document.activeElement.id === "title" && ${inView("title")} && !${visible("topic")}`);
  await send("Input.insertText", { text: "Never mind" });
  await key("Escape", 0, 27);
  await check("Esc leaves it", `${text("topic")}.startsWith("A review of my patch") && !${visible("title")}`);
  await tapInto("topic");
  await send("Input.insertText", { text: "My patch" });
  await shot("phone-rename");
  await key("Enter");
  await check("Enter renames it, in the list too",
    `${text("topic")} === "My patch" && document.getElementById("session-list").textContent.includes("My patch")`);
  await check("the first message stays", `${text("entries")}.includes("A review of my patch")`);

  // Taking part, first from the phone.
  await goTo(`#/s/${given.running}`);
  await check("a phone shows the message box", `${inView("message")} && ${inView("send")} && ${inView("done")}`);
  await check("only what works is offered", `!${visible("stop")} && !${visible("resume")} && ${visible("next")}`);
  await tapInto("message");
  await send("Input.insertText", { text: "What about 快取 <b>invalidation</b>?" });
  await size(390, 420, true); // the keyboard opens
  await check("the box and the newest message stay in view", `${inView("message")} && ${atEnd}`);
  await shot("phone-typing");
  await tapInto("send");
  await check("the message arrives as typed",
    `[...document.querySelectorAll(".human .text")].at(-1).textContent === "What about 快取 <b>invalidation</b>?"`);
  await check("and the box is empty again", `document.getElementById("message").value === ""`);
  await size(390, 780, true);
  await check("the discussion goes on", `${text("phase")}.includes("Round 4")`);
  await check("it can be stopped", visible("stop"));
  await tapInto("stop");
  await check("and it stops", `${text("phase")}.includes("waiting for you") && ${text("hint")}.startsWith("Stopped")`);

  // A scroll event in the middle of a resize, as it can happen when the keyboard opens.
  await check("a resize doesn't stop it following", `(async () => {
    const log = document.getElementById("log");
    log.scrollTop = log.scrollHeight;
    await new Promise((done) => setTimeout(done, 100));
    log.style.maxHeight = "150px";
    log.dispatchEvent(new Event("scroll"));
    await new Promise((done) => setTimeout(done, 100));
    const followed = ${atEnd};
    log.style.maxHeight = "";
    await new Promise((done) => setTimeout(done, 100));
    return followed && ${atEnd}; })()`);
  await check("scrolling back does", `(async () => {
    const log = document.getElementById("log");
    log.scrollTop = 0;
    await new Promise((done) => setTimeout(done, 100));
    log.style.maxHeight = "150px";
    await new Promise((done) => setTimeout(done, 100));
    const stayed = log.scrollTop === 0;
    log.style.maxHeight = "";
    log.scrollTop = log.scrollHeight;
    await new Promise((done) => setTimeout(done, 100));
    return stayed; })()`);

  // With a keyboard.
  await send("Emulation.setTouchEmulationEnabled", { enabled: false });
  await size(1200, 800);
  await tapInto("message");
  await send("Input.insertText", { text: "one" });
  await key("Enter", 8);
  await send("Input.insertText", { text: "two" });
  await check("Shift+Enter is a new line", `document.getElementById("message").value === "one\\ntwo"`);
  await page(`document.getElementById("message").dispatchEvent(new KeyboardEvent("keydown",
    { key: "Enter", isComposing: true, bubbles: true, cancelable: true }))`);
  await check("Enter while composing doesn't send", `document.getElementById("message").value === "one\\ntwo"`);
  await key("Enter");
  await check("Enter sends", `[...document.querySelectorAll(".human .text")].at(-1).textContent === "one\\ntwo"`);
  await check("the box empties", `document.getElementById("message").value === ""`);
  await send("Input.insertText", { text: "/stopp" });
  await key("Enter");
  await check("a mistyped command isn't sent", `${text("trouble")}.includes("no command /stopp")
    && document.getElementById("message").value === "/stopp"`);
  await page(`document.getElementById("message").value = ""`);
  await send("Input.insertText", { text: "/stop" });
  await key("Enter");
  await check("commands work", `${text("hint")}.startsWith("Stopped") && ${text("trouble")} === ""`);
  await page(`window.before = document.querySelectorAll(".entry").length`);
  await send("Input.insertText", { text: "/help" });
  await key("Enter");
  await check("/help lists the commands", `document.querySelector(".help").innerText.includes("/finish nosummary")
    && document.querySelectorAll(".help dt").length === 9 && ${atEnd}
    && document.getElementById("message").value === "" && ${text("trouble")} === ""`);
  await shot("help");
  await size(390, 780, true);
  await shot("phone-help");
  await size(1200, 800);
  await sleep(300);
  await check("/help isn't sent to anyone", `document.querySelectorAll(".entry").length === window.before
    && ${text("hint")}.startsWith("Stopped")`);
  // The commands are listed while one is typed, as on the terminal board.
  const type = async (typed) => {
    await page(`document.getElementById("message").select()`);
    await send("Input.insertText", { text: typed });
  };
  const holds = (typed) => `document.getElementById("message").value === ${JSON.stringify(typed)}`;
  await type("/");
  await check("/ lists the commands", `${offered} === "[/stop] /next /chair /finish /terminate /round /role /rename /help"
    && ${inView("commands")} && document.getElementById("commands").getBoundingClientRect().bottom
      <= document.getElementById("message").getBoundingClientRect().top
    && document.getElementById("message").getAttribute("aria-activedescendant") === "command-stop"`);
  await shot("commands");
  await type("/ro");
  await check("fewer as you type", `${offered} === "[/round] /role"`);
  for (const other of ["/rox", " /", "/etc/hosts", "a /", "/chair do", "/stop ", "/\n"]) {
    await type("/");
    await type(other);
    await check(`no list for ${JSON.stringify(other)}`, `${offered} === ""`, 1000);
  }
  await type("/");
  await key("ArrowDown", 0, 40);
  await check("the arrows choose", `${offered}.startsWith("/stop [/next] /chair")`);
  await key("ArrowUp", 0, 38);
  await key("ArrowUp", 0, 38);
  await check("round the end", `${offered}.endsWith("/rename [/help]")`);
  await key("Enter");
  await check("Enter runs the chosen one", `document.querySelectorAll(".help").length === 2 && ${holds("")} && ${offered} === ""`);
  await type("/f");
  await key("Enter");
  await check("one that can take more is only filled in", `${holds("/finish ")} && ${offered} === "[/finish]"
    && document.getElementById("commands").innerText.includes("/finish nosummary skips the summary")
    && ${text("hint")}.startsWith("Stopped")`);
  await type("/ne");
  await key("Tab", 0, 9);
  await check("Tab only fills it in", `${holds("/next")} && document.activeElement.id === "message"
    && ${text("hint")}.startsWith("Stopped")`);
  await type("/s");
  await key("Escape", 0, 27);
  await check("Esc closes the list", `${offered} === "" && ${holds("/s")}`);
  await key("Enter");
  await check("then it's as typed", `${text("trouble")}.includes("no command /s.") && ${holds("/s")}`);
  await send("Input.insertText", { text: "t" });
  await check("typing on opens it again", `${offered} === "[/stop]"`);
  await tapInto("phase");
  await check("it goes away with the focus", `${offered} === ""`);
  await size(390, 780, true);
  await tapInto("message");
  await type("/");
  await check("it fits on a phone", `${offered}.startsWith("[/stop]") && ${inView("commands")}
    && document.documentElement.scrollWidth <= 390`);
  await shot("phone-commands");
  await tapInto("command-role");
  await check("a tap picks one", `${holds("/role ")} && document.activeElement.id === "message" && ${offered} === "[/role]"`);
  await shot("phone-command");
  await size(1200, 800);
  await page(`document.getElementById("message").value = ""`);
  await send("Input.insertText", { text: "/round 99" });
  await key("Enter");
  await check("/round needs a round there is", `${text("trouble")}.includes("no round 99")`);
  await page(`document.getElementById("message").value = ""`);
  await send("Input.insertText", { text: "/round 1" });
  await key("Enter");
  await sleep(200); // the message above the box is gone, which changes the chat's size
  await check("/round goes to a round", `(() => {
    const top = document.querySelector("#entries .round").getBoundingClientRect().top;
    const log = document.getElementById("log").getBoundingClientRect().top;
    return top >= log && top < log + 40 && ${text("trouble")} === "" && document.getElementById("message").value === ""; })()`);
  await size(390, 780, true);
  await send("Input.insertText", { text: "/round list" });
  await page(`document.getElementById("composer").requestSubmit()`);
  await check("/round list lists them, also on a phone", `(() => {
    const listed = [...document.querySelectorAll(".round-links button")].map((b) => b.innerText);
    return listed.length > 3 && listed.length === document.querySelectorAll("#round-list button").length
      && /^Round 3 .*vote on P1/.test(listed[2]) && ${atEnd}; })()`);
  await shot("phone-rounds");
  await page(`document.querySelectorAll(".round-links button")[1].click()`);
  await check("and each one can be tapped", `(() => {
    const top = document.querySelectorAll("#entries .round")[1].getBoundingClientRect().top;
    const log = document.getElementById("log").getBoundingClientRect().top;
    return top >= log && top < log + 40; })()`);
  await size(1200, 800);
  await check("none of it is sent", `document.querySelectorAll(".entry").length === window.before`);
  await send("Input.insertText", { text: "/rename Caching the results" });
  await key("Enter");
  await check("/rename changes the title", `${text("topic")} === "Caching the results"
    && document.getElementById("message").value === "" && ${text("trouble")} === ""
    && document.querySelectorAll(".entry").length === window.before`);
  await send("Input.insertText", { text: "/chair" });
  await key("Enter");
  await check("/chair needs a request", `${text("trouble")}.includes("/chair Do this")
    && document.querySelectorAll(".entry").length === window.before`);
  await page(`document.getElementById("message").value = ""`);
  await send("Input.insertText", { text: "/chair apply it,\nthen test it" });
  await key("Enter");
  await check("/chair asks the chair alone", `(() => {
    const [asked, report] = [...document.querySelectorAll(".entry")].slice(-2);
    return asked.querySelector(".text").textContent === "apply it,\\nthen test it"
      && asked.querySelector(".tag").textContent === "asks chair"
      && report.querySelector(".name").textContent === "chair"
      && report.querySelector(".tag").textContent === "reports back"; })()`);
  await check("and then it's my turn", `${text("phase")}.includes("waiting for you")
    && ${text("hint")}.startsWith("The chair has reported back") && ${text("trouble")} === ""`);
  await shot("chair");
  await page(`window.before = document.querySelectorAll(".entry").length`);
  await send("Input.insertText", { text: "/role codex" });
  await key("Enter");
  await check("/role needs a role", `${text("trouble")}.includes("/role codex default")`);
  await send("Input.insertText", { text: " Doubt it.\nAll of it." });
  await key("Enter");
  await check("/role sets a model's role", `${text("entries")}.includes("codex's role from its next turn on: Doubt it. All of it.")
    && document.getElementById("message").value === "" && ${text("trouble")} === ""`);
  await send("Input.insertText", { text: "/role" });
  await key("Enter");
  await check("/role alone shows them all", `(() => {
    const list = document.querySelector(".roles");
    const names = [...list.querySelectorAll("dt")].map((n) => n.textContent);
    return names.join() === "claude,codex,agy"
      && list.querySelectorAll("dd")[names.indexOf("codex")].textContent === "Doubt it.\\nAll of it."; })()`);
  await check("and none of it is a message", `document.querySelectorAll(".entry").length === window.before`);
  await shot("roles");
  const role = (name) => `[...document.querySelectorAll("#role-list label")].find(
    (l) => l.textContent.startsWith("${name}")).querySelector("textarea")`;
  await tapInto("set-roles");
  await check("a button shows each model's role", `document.getElementById("roles").open
    && document.querySelectorAll("#role-list textarea").length === 3
    && ${role("codex")}.value === "Doubt it.\\nAll of it." && ${role("agy")}.value.startsWith("Say what you think")`);
  await shot("roles-dialog");
  await page(`${role("codex")}.value = ""; ${role("agy")}.value = "Dream <b>big</b>."; window.lines = ${text("entries")}.length`);
  await tapInto("roles-save");
  await check("where they can be changed", `(() => { const added = ${text("entries")}.slice(window.lines);
    return !document.getElementById("roles").open && added.includes("agy's role from its next turn on: Dream <b>big</b>.")
      && added.includes("codex's role from its next turn on is the config's again") && !added.includes("claude's role"); })()`);
  await tapInto("set-roles");
  await check("and the emptied one is the default again", `${role("codex")}.value.startsWith("Say what you think")
    && ${role("agy")}.value === "Dream <b>big</b>."`);
  await page(`${role("codex")}.value = "Never mind."`);
  await tapInto("roles-cancel");
  await check("going back changes nothing", `!document.getElementById("roles").open
    && !${text("entries")}.includes("Never mind.")`);
  await size(390, 780, true);
  await tapInto("set-roles");
  await check("the roles fit on a phone", `document.getElementById("roles").getBoundingClientRect().right <= 390
    && document.getElementById("roles").scrollWidth <= document.getElementById("roles").clientWidth`);
  await shot("phone-roles");
  await goTo("#/");
  await check("leaving the page closes them", `!document.getElementById("roles").open`);
  await size(1200, 800);
  await goTo(`#/s/${given.running}`);
  await check("and the discussion is back", `${visible("composer")} && ${text("topic")}.includes("Caching")`);
  await tapInto("message");
  await send("Input.insertText", { text: "a draft" });
  await goTo("#/new");
  await check("the form offers the seats and the last folder", `document.querySelectorAll("#new-seats input:checked").length === 3
    && document.getElementById("new-folder").value.length > 1`);
  await shot("new");
  await goTo(`#/s/${given.running}`);
  await check("a draft survives a look elsewhere", `document.getElementById("message").value === "a draft"`);

  // Starting, finishing, resuming.
  await goTo("#/new");
  await check("the form is back", `${visible("start")} && document.querySelectorAll("#new-seats input").length === 3`);
  await tapInto("start-button");
  await check("a topic is needed", `${text("start-trouble")}.includes("topic")`);
  await tapInto("new-topic");
  await send("Input.insertText", { text: "Started on the web" });
  await page(`(() => { const folder = document.getElementById("new-folder"); window.good = folder.value;
    folder.value = "/no/such/folder"; document.querySelector("#new-seats input[value=claude]").click(); })()`);
  await tapInto("start-button");
  await check("a wrong folder is explained", `${text("start-trouble")}.includes("no folder")`);
  await page(`document.getElementById("new-folder").value = window.good`);
  await tapInto("new-roles");
  await check("roles can be set before the first round", `document.getElementById("roles").open
    && document.querySelectorAll("#role-list textarea").length === 2 && ${role("agy")}.value.startsWith("Say what you think")`);
  await page(`${role("codex")}.value = "Doubt it from the start."`);
  await tapInto("roles-save");
  await check("the form says who has one", `!document.getElementById("roles").open
    && [...document.querySelectorAll("#new-seats label")].map((l) => l.innerText.includes("own role")).join() === "false,true,false"`);
  await shot("new-roles");
  await tapInto("start-button");
  await check("the dot of a working model blinks", `(() => {
    const dot = document.querySelector("#seats .busy .dot");
    return dot?.textContent === "●" && dot.parentElement.textContent === "● working"
      && getComputedStyle(dot).animationName === "blink"; })()`);
  await check("a session starts", `${text("topic")} === "Started on the web" && !${visible("start")}
    && ${text("seats")}.includes("agy") && !${text("seats")}.includes("claude")`);
  await check("with the role it was given", `document.querySelector("#entries .aside").innerText.includes("Doubt it from the start.")
    && !${text("entries")}.includes("agy's role")`);
  await check("it is discussed", `${text("entries")}.includes("what codex thinks in round 1")`);
  await tapInto("done");
  await check("finishing asks first", `document.getElementById("finish").open`);
  await shot("finish");
  await tapInto("finish-summary");
  await check("it finishes with a summary and a file", `${text("entries")}.includes("final summary")
    && ${text("hint")}.startsWith("Finished. Saved to /") && !${visible("composer")} && !${visible("resume")}`);
  await check("the list says so at once", `document.querySelector("#session-list [aria-current]").innerText.includes("finished")`, 1500);
  await shot("finished");
  await size(390, 780, true);
  await tapInto("show-rounds");
  await check("the rounds of a finished one are listed too", `document.getElementById("rounds-menu").open
    && document.querySelectorAll("#rounds-menu li").length > 0`);
  await tapInto("rounds-back");
  await size(1200, 800);
  await goTo(`#/s/${given.hostile}`);
  await check("a stopped session can be resumed", `${visible("resume")} && !${visible("composer")}`);
  await tapInto("resume");
  await check("and takes messages again", `${visible("composer")} && ${text("phase")}.includes("waiting for you")`);
  await page(`window.hints = []; new MutationObserver(() => window.hints.push(${text("hint")}))
    .observe(document.getElementById("hint"), { childList: true, characterData: true, subtree: true })`);
  await type("/terminate");
  await key("Enter");
  await check("/terminate stops it without a file", `${visible("resume")} && !${visible("composer")} && ${holds("")}
    && ${text("hint")}.startsWith("This session isn't running") && ${text("trouble")} === ""`);
  await sleep(500); // the stream ends too
  await check("and that isn't taken for a lost connection", `!window.hints.some((hint) => hint.includes("isn't answering"))`, 100);
  await check("the chat stays", `${text("entries")}.includes("the end of it") && fetch("/api/v1/sessions/${given.hostile}")
    .then((r) => r.json()).then((s) => s.state === "killed" && !s.file)`);
  await shot("terminated");
  await tapInto("resume");
  await check("and it can be resumed", `${visible("composer")} && ${text("phase")}.includes("waiting for you")`);
  await size(390, 780, true);

  requested.length = 0;
  await goTo("#/");
  await goTo(`#/s/${given.hostile}`);
  await check("hostile text is shown", `${text("entries")}.includes("the end of it")`);
  await sleep(300);
  await check("but does nothing", `!window.hacked && !document.querySelector(
    "#entries :is(script, img, iframe, svg, form, input, style, [style*=position], [onclick], [onerror], [id])")`);
  await check("its links are harmless", `(() => { const links = [...document.querySelectorAll("#entries a")];
    return links.length > 1 && links.every((a) => !a.hasAttribute("href") ||
      /^https?:/.test(a.getAttribute("href")) && a.rel.includes("noopener")); })()`);
  await check("a summary from an older version", `${text("entries")}.includes("summary up to #2, 1 answers still hidden, only you saw this")`);
  await check("generics stay readable", `${text("entries")}.includes("Vec<T>")`);
  await check("wide text stays inside on a phone", `document.documentElement.scrollWidth <= 390`);
  const elsewhere = requested.filter((url) => !url.startsWith(home));
  results["it fetches nothing from elsewhere"] = !elsewhere.length || elsewhere.join(" ");
  await shot("hostile");

  await size(1200, 800);
  await goTo(`#/s/${given.running}`);
  await check("back to the discussion", `${text("topic")}.includes("Caching") && ${visible("composer")}`);

  // Removing sessions from the list.
  const listed = (topic) => `document.getElementById("session-list").innerText.includes(${JSON.stringify(topic)})`;
  const askToRemove = async (topic) => {
    await check(`${topic} is listed`, listed(topic));
    await page(`(() => { for (const one of document.querySelectorAll("#session-list .remove")) one.id = "";
      [...document.querySelectorAll("#session-list li")].find((li) => li.innerText.includes(${JSON.stringify(topic)}))
        .querySelector(".remove").id = "remove-it"; })()`);
    await tapInto("remove-it");
  };
  const asked = `document.getElementById("remove").open`;
  const api = (path, method, body = {}) => page(`fetch("/api/v1${path}", { method: "${method}",
    headers: { "Content-Type": "application/json" }, body: ${JSON.stringify(JSON.stringify(body))} }).then((r) => r.status)`);
  await askToRemove("My patch");
  await check("removing asks first", `${asked} && ${text("remove-topic")} === "My patch"
    && ${text("remove-what")}.includes("isn't saved in a file") && document.activeElement.id === "remove-cancel"`);
  await shot("remove");
  await tapInto("remove-cancel");
  await check("and can be called off", `!${asked} && ${listed("My patch")}`);
  await askToRemove("My patch");
  await api(`/sessions/${given.long}/resume`, "POST");
  await tapInto("remove-yes");
  await check("it asks again if it was resumed meanwhile", `${asked} && ${text("remove-what")}.includes("still running")
    && ${text("remove-yes")} === "Stop and remove" && ${text("remove-trouble")} !== ""`);
  await shot("remove-running");
  await tapInto("remove-yes");
  await check("a running one is stopped and removed", `!${asked} && !${listed("My patch")}`);
  await check("for good", `fetch("/api/v1/sessions/${given.long}").then((r) => r.status === 404)`);
  await check("the open discussion stays", `${text("topic")}.includes("Caching") && ${visible("composer")}`);

  await askToRemove("Started on the web");
  await check("it says that the file stays", `/stays: \\/.+\\.md$/.test(${text("remove-what")})`);
  const file = (await page(text("remove-what"))).split("stays: ")[1];
  await tapInto("remove-yes");
  await check("a finished one is removed", `!${asked} && !${listed("Started on the web")}`);
  results["and its file does stay"] = existsSync(file) || `no ${file}`;

  await goTo(`#/s/${given.hostile}`);
  await check("the one to remove is open", `${text("topic")}.includes("Hostile") && ${visible("composer")}`);
  await askToRemove("Hostile");
  await api(`/sessions/${given.hostile}/kill`, "POST");
  await api(`/sessions/${given.hostile}`, "DELETE");
  await tapInto("remove-yes");
  await check("one that is gone already is no problem", `!${asked} && !${listed("Hostile")}`);
  await check("an open one is left", `location.hash === "#/" && ${visible("pick")} && !${visible("composer")}`);

  await size(390, 780, true);
  await askToRemove("Caching");
  await check("it works on a phone", `${asked} && document.getElementById("remove").getBoundingClientRect().right <= 390`);
  await shot("phone-remove");
  await tapInto("remove-cancel");
  await shot("phone-list-remove");
  await size(1200, 800);
  await goTo(`#/s/${given.running}`);
  await check("the last one is back", `${text("topic")}.includes("Caching") && ${visible("composer")}`);
  process.kill(given.server, "SIGTERM");
  await check("it says when the server is gone", `${text("hint")}.includes("isn't answering")`);
  results["no errors on the page"] = !problems.length || problems.join("\n");
} catch (error) {
  results["the browser"] = String(error.stack);
} finally {
  browser.removeAllListeners("exit");
  const gone = new Promise((done) => browser.once("exit", done));
  await Promise.race([send("Browser.close", {}, undefined).catch(() => {}), sleep(2000)]);
  await Promise.race([gone, sleep(3000).then(() => browser.kill("SIGKILL"))]);
  // Its helpers can still be writing for a moment.
  rmSync(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
}
console.log(JSON.stringify(results));
process.exit();
