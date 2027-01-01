# brainstorm

Several models and you, discussing a topic on one board in Herdr.

```sh
brainstorm/setup.sh          # once
cd ~/some/project            # where the models start
brainstorm                   # in a Herdr tab: this tab becomes the board
```

This tab is now called "chat board". Beside it open a tab "chair", and a tab "seats" with a pane for each of the other models, one above the other. Type a topic, and they discuss it until they agree on a conclusion, have a question for you, or run out of rounds.

| On the board | |
|---|---|
| any text | A message to everyone, at any time. Shift+Enter or Ctrl+J starts a new line |
| `/` | List the commands, fewer as you type. ↑ and ↓ choose, Enter runs the command or fills it in if more can follow, Tab only fills it in, Esc closes the list |
| `/stop`, or Esc twice | Stop everyone; nobody goes on until you speak |
| `/next` | Don't wait any longer: end this round, or start another |
| `/chair Do this` | Wake only the chair, for instance to make the changes you agreed on. It reports back, and nobody else is woken until you speak; what you say to everyone meanwhile is discussed after the report. Not during a round: wait for its end, or `/stop` first. For a summary so far, ask for one here; the other models see the report, so have it put into a file if they shouldn't read it |
| `/finish` | End the brainstorm. The chair writes a summary, and it goes into a file above the whole discussion. `/finish nosummary` skips the summary |
| `/terminate` | End the brainstorm without a summary or a file. The models stop at once, their tabs close, and so does the board. The chat stays in the list, and can be resumed or removed |
| `/round 3` | Go to the start of round 3. `/round list` shows them all, and goes back to the end |
| `/role codex Doubt everything` | Give one model a role for this brainstorm, before the first topic or later. It counts from the model's next turn. `/role codex default` goes back to the config's, and `/role` shows them all |
| `/rename New title` | Change the title, for instance when the first message was long. The discussion isn't affected |
| Alt+Shift+J, Alt+Shift+K | Scroll the chat down or up by a third of its height. Herdr swaps panes with them unless its `keys.json` leaves them to terminals, as `herdr/keys.json` here does |
| Ctrl+G | Open the tab of a model that needs you |
| `/exit`, or Ctrl+Q | Close the board. The discussion carries on |

`brainstorm --seats codex,agy` picks seats.

`brainstorm --session ID` comes back to a session, also after its server stopped. Models whose tabs are still open carry on with what they remember; the others start again and read the discussion first. A seat that has left the config since comes back as it was. A finished session can only be read.

`/finish` writes to `output_dir` in the config, `~/brainstorms` unless you change it, and closes the models' tabs. The discussion in the file is copied from the log, not written by a model.

## Managing sessions

```sh
brainstorm list              # the running sessions; --all for the others too
brainstorm rename ID Title   # change a session's title
brainstorm kill ID           # end a running session, or remove one that isn't running
```

- **A running session:** its models stop and their tabs close. No summary or file is written, as with `/terminate` on the board. The chat is kept, and `brainstorm --session ID` still resumes it, with models that start again and read it first.
- **A stopped, killed or finished one:** it is removed for good, with its chat and any tabs still open. A file that `/finish` saved stays. If the chat isn't in a saved file, `kill` asks first; `--yes` skips that.

`kill` takes several IDs. These commands refuse to run from a model's tab.

## On the web

```sh
brainstorm web               # --no-open only shows the address
brainstorm web --link        # to sign in a device that has to
```

This opens the board in your browser, and shows the address and a QR code for your phone or another computer on your Tailscale network. It can do what the terminal board does: start, follow, resume and finish a brainstorm, and take part in it. Both can be open on the same session.

- Enter sends and Shift+Enter starts a new line; on a phone Enter starts a new line and the button sends. The terminal board's commands, like `/finish nosummary`, work in the message box too, and `/` lists them there as well; click or tap one to pick it.
- Click or tap the title to change it.
- The × beside a brainstorm in the list removes it and its chat for good, after asking. A running one is stopped first. A file that `/finish` saved stays.
- "Roles…" shows each model's role in a box to change it. It's in the form for a new brainstorm too, for the first round.
- The rounds are listed on the right, if the window is wide enough. Click one to go to it. In a narrower one, as on a phone, the "Rounds" button at the top lists them.
- A session started here opens its models in a Herdr space of its own. If a model needs you, for instance to sign in, the page says so, but you answer in its Herdr tab.


Who gets in:

- `sign_in` in the config says who has to sign in. With `"others"`, your own devices on Tailscale don't, and someone else's needs a link. With `"never"`, everyone on your Tailscale network gets in, and with `"always"` every browser needs a link. A shared or tagged device counts as someone else's.
- Each link signs in one browser and works once, within 5 minutes. The browser stays signed in for 90 days. To sign out every browser, delete `~/.local/share/brainstorm/token` and restart the server.
- `listen` in the config says where the server can be reached: by default only at this computer's Tailscale address, which this computer uses as well. `127.0.0.1` can be added; other addresses are refused. Whoever gets in can start models with full access to this computer.
- Tailscale has to be on, for the terminal board too.

## Seat commands

```sh
brainstorm read --as codex             # what's new; --all for everything
brainstorm post --as codex <<'EOF'     # or: post --as codex "text", --file F
your message
EOF
brainstorm post --as codex --pass      # nothing to add this round
brainstorm vote yes --as codex "why"   # on the proposal last read
```

The chair has `continue`, `propose`, `ask-human`, `summary` and `report` instead of `post` and `vote`.

Add `--session ID` when several brainstorms are running.

## Server

```sh
brainstorm server start      # in the background
brainstorm server stop
brainstorm server            # in this terminal, to see its output
brainstorm server --fake     # scripted seats, no model calls
```

The board and `brainstorm web` start it by themselves if it isn't running. In the background means a hidden terminal: `hc attach brainstorm-server` shows it. It has to be restarted after an update or a change to the config. Stopping it leaves the models' tabs open, so its sessions can be resumed.

It prints its addresses; `/docs` there describes the API. Requests need the token from `~/.local/share/brainstorm/token`:

```sh
api=http://$(tailscale ip -4):8020/api/v1
auth="Authorization: Bearer $(cat ~/.local/share/brainstorm/token)"
curl -H "$auth" --json '{"folder": "'$PWD'", "topic": "How should we cache X?"}' $api/sessions
curl -H "$auth" -N $api/sessions/ID/events          # follow it live
curl -H "$auth" --json '{"text": "hello"}' $api/sessions/ID/messages
curl -H "$auth" --json '{"text": "apply P1"}' $api/sessions/ID/chair
curl -H "$auth" --json '{"seat": "codex", "role": "Doubt everything"}' $api/sessions/ID/role
curl -H "$auth" -X POST $api/sessions/ID/stop       # or next, finish, kill, resume
curl -H "$auth" $api/sessions/ID/export             # the final file's text, at any time
```

- **chair** wakes only the chair, to do something. `turn_timeout` doesn't apply; **stop** ends it.
- **role** sets a seat's role from its next turn on. Without `role`, it's the config's again.
- **stop** interrupts every model; nobody is woken until you speak.
- **next** stops waiting: it ends the current round, or starts another one.
- **finish** has the chair write the final summary, saves the file and ends the models. `{"summary": false}` saves it without asking the chair.
- **kill** ends the models without a summary or a file. `DELETE $api/sessions/ID` removes a session that isn't running.
- `PATCH $api/sessions/ID` with `{"topic": "…"}` changes a session's title, which only people see.
- **resume** takes up a session that was killed or whose server stopped.

A session pauses and waits for you with one of these reasons: `topic`, `concluded`, `question`, `reported`, `round_limit`, `stopped`, `resumed` or `error`.

Your own settings go in `~/.config/brainstorm/config.toml`. Anything set there replaces the same setting in `config.toml` here; if you list any `[[seat]]`, list them all.

`role` says what part the seats play in the discussion. The one at the top is for all of them; a `role` in a `[[seat]]` replaces it for that model:

```toml
[[seat]]
name = "codex"
argv = ["codex"]
role = "You are the skeptic: look for what could go wrong, and say what would convince you. Stay under 500 words."
```

After a change, restart the server. New brainstorms have the new role, and so do resumed ones from a model's next turn on. For a single brainstorm, `/role` on the board sets it without the config. How to use the board, and to change nothing on the computer unless you ask, is told to every model whatever its role. The chair always moderates.

## Models

A session opens a Herdr space with a tab for the chair and one for the seats, without taking you away from what you're looking at. `{"space": "sp…"}` puts the tabs in an existing space instead, `{"seats": ["codex", "agy"]}` picks seats, and `{"roles": {"codex": "Doubt everything"}}` gives them roles.

If a model needs you all the same, for instance to sign in, its state is `blocked` and its tab shows the question. The round waits for it, up to `turn_timeout`.

**Every model has full access to this computer**, so that none of them stops to ask. Permission requests are off, there is no sandbox, and the project folder counts as trusted:

| CLI | Started with |
|---|---|
| claude | `--dangerously-skip-permissions`; the folder is recorded as trusted in `~/.claude.json`, which also holds outside brainstorm |
| codex | `--dangerously-bypass-approvals-and-sandbox`; trusts the folder for the session |
| agy | `--dangerously-skip-permissions`; trusts the folder for the session |
| opencode | `--auto` |
| omp | `--auto-approve` |
| any other | Its own settings; put its flags in `argv` |

They are told not to change anything unless you ask them to, but nothing enforces that. A model can also be misled by what it reads, such as a file in the project or a web page. Anyone who gets in to the web board can use the models, and so this computer.

Signing in to a CLI can't be skipped: do that once in a terminal. What the models post goes to every seated provider.

Stopping the server leaves the tabs open, so the session can be resumed. `/finish` closes them.

## How it's stored

A session is a folder in `~/.local/share/brainstorm/sessions` (`BRAINSTORM_HOME` changes the location). Only the server writes `log.jsonl`. A seat writes only to its own folder, and the server collects its posts from there. That works whatever a CLI lets its model reach. `brainstorm/store.py` describes the layout.

## Tests

```sh
~/.local/share/brainstorm/venv/bin/python -m unittest discover -s brainstorm/tests
```

The web board is tested in a headless Chrome, if Chrome and Node are installed.
