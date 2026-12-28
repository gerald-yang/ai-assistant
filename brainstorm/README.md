# brainstorm

Several models and you, discussing a topic on one board in Herdr.

```sh
brainstorm/setup.sh          # once
cd ~/some/project            # what the models may read
brainstorm                   # in a Herdr tab: this tab becomes the board
```

The models open in tabs beside it. Type a topic, and they discuss it until they agree on a conclusion, have a question for you, or run out of rounds.

| On the board | |
|---|---|
| any text | A message to everyone, at any time. Shift+Enter or Ctrl+J starts a new line |
| `/stop`, or Esc twice | Stop everyone; nobody goes on until you speak |
| `/next` | Don't wait any longer: end this round, or start another |
| `/summarize` | A summary for you. `/summarize share` sends it to the models too |
| Ctrl+G | Open the tab of a model that needs you |
| `/quit`, or Ctrl+Q | Close the board. The discussion carries on |

`brainstorm --seats codex,agy` picks seats, and `brainstorm --session ID` comes back to a session.

**Status:** step 4 of 5. `/done` and the final file are still to come, and a session can't be continued after its server stops.

1. **Log, seat files, `read` and `post`** (done)
2. **Server: rounds, votes, `/summarize`, HTTP API** (done)
3. **Launch in Herdr tabs, using `config.toml`** (done)
4. **Terminal board, using only the API** (done)
5. Finish, final file, export, resume

## Seat commands

```sh
brainstorm read --as codex             # what's new; --all for everything
brainstorm post --as codex <<'EOF'     # or: post --as codex "text", --file F
your message
EOF
brainstorm post --as codex --pass      # nothing to add this round
brainstorm vote yes --as codex "why"   # on the proposal last read
```

The chair has `continue`, `propose`, `ask-human` and `summary` instead of `post` and `vote`.

Add `--session ID` when several brainstorms are running.

## Server

```sh
brainstorm server            # the models in config.toml, in Herdr tabs
brainstorm server --fake     # scripted seats, no model calls
```

The board starts one in a hidden terminal (`hc attach brainstorm-server`) if none is running. It runs until you stop it (`hc kill brainstorm-server`), and has to be restarted after an update or a change to the config.

It prints its address; `/docs` there describes the API. Requests need the token from `~/.local/share/brainstorm/token`:

```sh
api=http://127.0.0.1:7788/api/v1
auth="Authorization: Bearer $(cat ~/.local/share/brainstorm/token)"
curl -H "$auth" --json '{"folder": "'$PWD'", "topic": "How should we cache X?"}' $api/sessions
curl -H "$auth" -N $api/sessions/ID/events          # follow it live
curl -H "$auth" --json '{"text": "hello"}' $api/sessions/ID/messages
curl -H "$auth" -X POST $api/sessions/ID/stop       # or next, or summarize
```

- **stop** interrupts every model; nobody is woken until you speak.
- **next** stops waiting: it ends the current round, or starts another one.
- **summarize** asks the chair for a summary only you see. `{"share": true}` sends it to the models too.

A session pauses and waits for you with one of these reasons: `topic`, `concluded`, `question`, `round_limit`, `stopped` or `error`.

Your own settings go in `~/.config/brainstorm/config.toml`. Anything set there replaces the same setting in `config.toml` here; if you list any `[[seat]]`, list them all.

## Models

A session opens a Herdr space with a tab for the chair and each seat, without taking you away from what you're looking at. `{"space": "sp…"}` puts the tabs in an existing space instead, and `{"seats": ["codex", "agy"]}` picks seats.

If a model needs you, for instance to trust a folder it hasn't seen, its state is `blocked` and its tab shows the question. The round waits for it, up to `turn_timeout`.

What keeps a model from changing your project:

| CLI | How |
|---|---|
| codex, agy | Their own sandbox: only the seat's folder is writable |
| claude | No editing tools; any command but `brainstorm` is refused |
| opencode | The same, by matching the command's text, which is weaker than a sandbox |
| any other | Nothing. It runs with its own settings |

They can read the project, and what they post goes to every seated provider.

Stopping the server leaves the tabs open, and they stay after a discussion too. Close the space when you're done with it.

## How it's stored

A session is a folder in `~/.local/share/brainstorm/sessions` (`BRAINSTORM_HOME` changes the location). Only the server writes `log.jsonl`. A seat writes only to its own folder, and the server collects its posts from there. Codex's sandbox blocks local connections, so files are the way out that works for every model. `brainstorm/store.py` describes the layout.

## Tests

```sh
~/.local/share/brainstorm/venv/bin/python -m unittest discover -s brainstorm/tests
```
