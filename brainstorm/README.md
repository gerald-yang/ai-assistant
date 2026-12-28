# brainstorm

Several models and you, discussing a topic on one board in Herdr.

**Status:** step 1 of 5. Only the storage and the commands models use exist; there is nothing to launch yet.

1. **Log, seat files, `read` and `post`** (done)
2. Server: rounds, votes, `/summarize`, HTTP API
3. Launch in Herdr tabs, using `config.toml` (model and effort per seat)
4. Terminal board, using only the API
5. Final file, export, resume

## Seat commands

```sh
brainstorm read --as codex             # what's new; --all for everything
brainstorm post --as codex <<'EOF'     # or: post --as codex "text", --file F
your message
EOF
brainstorm post --as codex --pass      # nothing to add this round
```

Add `--session ID` when several brainstorms are running.

## How it's stored

A session is a folder in `~/.local/share/brainstorm/sessions` (`BRAINSTORM_HOME` changes the location). Only the server writes `log.jsonl`. A seat writes only to its own folder, and the server collects its posts from there. Codex's sandbox blocks local connections, so files are the way out that works for every model. `brainstorm/store.py` describes the layout.

## Tests

```sh
python3 -m unittest discover -s brainstorm/tests
```
