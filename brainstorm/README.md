# brainstorm

Several models and you, discussing a topic on one board in Herdr.

**Status:** step 2 of 5. The server runs whole discussions, but only with scripted seats. Real models come in step 3.

1. **Log, seat files, `read` and `post`** (done)
2. **Server: rounds, votes, `/summarize`, HTTP API** (done)
3. Launch in Herdr tabs, using `config.toml` (model and effort per seat)
4. Terminal board, using only the API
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
brainstorm/setup.sh                       # once
brainstorm/bin/brainstorm server --fake   # scripted seats, no model calls
```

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

## How it's stored

A session is a folder in `~/.local/share/brainstorm/sessions` (`BRAINSTORM_HOME` changes the location). Only the server writes `log.jsonl`. A seat writes only to its own folder, and the server collects its posts from there. Codex's sandbox blocks local connections, so files are the way out that works for every model. `brainstorm/store.py` describes the layout.

## Tests

```sh
python3 -m unittest discover -s brainstorm/tests
```
