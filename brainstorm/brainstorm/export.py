"""The final file: the chair's summary, then the whole discussion from the log.

No model touches the discussion part; it is what was posted, word for word.
"""

import re
from datetime import datetime
from pathlib import Path

# Models' text must not be able to control a terminal.
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def clean(text):
    return CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))


def label(entry, human):
    """What an entry is, when it's more than a message."""
    if entry.get("only"):
        return f"asks {entry['only']}"
    kind, proposal = entry["kind"], f"P{entry.get('proposal')}"
    if kind == "summary":
        if entry.get("final"):
            return "final summary"
        # Asked for during the discussion; older versions could.
        hidden = f", {entry['hidden']} answers still hidden" if entry.get("hidden") else ""
        seen = "" if entry["to"] == "all" else f", only {human} saw this"
        return f"summary up to #{entry.get('upto')}{hidden}{seen}"
    return {"vote": f"votes {entry.get('vote')} on {proposal}",
            "propose": f"proposes {proposal} as the conclusion",
            "pass": "has nothing to add", "ask": f"asks {human}", "report": "reports back"}.get(kind, "")


def _local(stamp, form):
    return datetime.fromisoformat(stamp).astimezone().strftime(form)


def _outcome(entries):
    proposals = {e["proposal"]: e for e in entries if e["kind"] == "propose"}
    concluded = [e for e in entries if e["kind"] == "state" and e.get("reason") == "concluded"]
    if not concluded:
        return "no conclusion was voted in"
    seq = concluded[-1]["seq"]
    number = max(n for n, e in proposals.items() if e["seq"] < seq)
    return f"P{number} (#{proposals[number]['seq']}) was accepted, {concluded[-1]['text']}".rstrip(", ")


def render(session):
    info, entries = session.info, session.entries()
    human = info["human"]
    title = " ".join(clean(info["topic"]).split()) or "Brainstorm"
    final = next((e for e in reversed(entries) if e.get("final")), None)
    rounds = max((e["round"] for e in entries if e["kind"] == "round"), default=0)
    models = info.get("models", {})

    def member(name):
        known = models.get(name, {})
        extra = ", ".join(filter(None, [known.get("model"),
                                        known.get("effort") and f"{known['effort']} effort"]))
        return f"{name} ({extra})" if extra else name

    out = [f"# {title if len(title) <= 100 else title[:99] + '…'}", "## Summary",
           clean(final["text"]) if final else "*No summary was written.*",
           "## Details",
           "\n".join([f"- **Date:** {_local(info['created'], '%Y-%m-%d %H:%M')}",
                      f"- **Outcome:** {_outcome(entries)}", f"- **Rounds:** {rounds}",
                      f"- **Models:** {', '.join(member(n) for n in info['seats'])}",
                      f"- **Chair:** {member(info['chair'])}",
                      f"- **Folder:** `{info['folder']}`", f"- **Session:** `{session.id}`"]),
           "## Discussion"]
    for e in entries:
        text = clean(e["text"])
        if e["from"] != "system":
            if e is final:
                continue  # it's at the top
            who = human if e["from"] == "human" else e["from"]
            head = " · ".join(filter(None, [f"**{who}**", label(e, human),
                                            _local(e["ts"], "%H:%M"), f"#{e['seq']}"]))
            out += [head, text] if text else [head]
        elif e["kind"] == "round":
            out.append(f"### Round {e['round']}")
        elif e["kind"] == "absent":
            out.append(f"*{e['seat']} was out of this round: {text}*")
        elif e["kind"] == "state" and e.get("state") == "waiting":
            why = {"concluded": "everyone who voted agreed", "question": f"a question for {human}",
                   "round_limit": "the round limit", "stopped": f"stopped by {human}",
                   "reported": "the chair reported back",
                   "resumed": "the server was restarted"}.get(e["reason"], "a problem")
            out.append(f"*Paused: {why}{f' ({text})' if text else ''}*")
        elif text:
            out.append(f"*{text}*")
    return "\n\n".join(out) + "\n"


def save(session, folder):
    """Write the final file under a name that isn't taken, and return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"\W+", "-", clean(session.info["topic"]).lower()).strip("-")[:50].strip("-")
    stem = f"{_local(session.info['created'], '%Y-%m-%d')}-{slug or 'brainstorm'}"
    text = render(session)
    for n in range(1, 1000):
        path = folder / f"{stem}{f'-{n}' if n > 1 else ''}.md"
        try:
            with open(path, "x", encoding="utf-8") as f:
                f.write(text)
            return path
        except FileExistsError:
            continue
    raise FileExistsError(f"{folder} is full of files named {stem}")
