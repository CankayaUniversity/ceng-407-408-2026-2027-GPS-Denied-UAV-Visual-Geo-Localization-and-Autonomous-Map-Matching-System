---
name: setup-colab-cli
description: Set up Google Colab for this project on this computer - the Colab CLI (`colab`) on Windows through WSL 2, macOS or Linux, the sign-in, the team's Drive folder in `.env`, and the Start Colab button of the GCS UI. Use when asked to set up Colab, the Colab CLI or the shared Drive folder, when `colab` is missing or keeps asking to sign in, or when Start Colab fails.
---

# Set up Colab for this project

Agent-neutral procedure. The [Colab CLI](https://github.com/googlecolab/google-colab-cli) starts and controls
Colab runtimes from a terminal, and the **Start Colab** button of the GCS UI uses it. It is a personal tool: never
add it to `pyproject.toml`.

**Only a human can:** sign in to Google, give admin rights, and approve starting a runtime, which uses paid
compute units. Agents prepare the command, ask the human to run it, and then verify.

## 0. Before you start
- Use your **own** Google account. It needs Colab Pro, or a positive compute unit balance: without one, Colab
  does not allow using a runtime mainly through another web UI, and may stop it
  ([Colab FAQ](https://research.google.com/colaboratory/faq.html)).
- CLI already set up? If `colab version` and `colab sessions` (step 3) both work without a question, go to step 5.

## 1. Find the operating system

| System | Where every command below runs |
|---|---|
| macOS | Terminal |
| Linux | Terminal |
| Windows | **Inside Ubuntu on WSL 2.** The CLI does not support Windows itself |

**Windows only.** Check in PowerShell:
```powershell
wsl -l -v
```
- `Ubuntu` with version `2` is listed: open it with `wsl -d Ubuntu` and continue there.
- Not listed: a human runs `wsl --install -d Ubuntu` in PowerShell **as administrator**, restarts if asked, and
  chooses a Linux user name. `docker-desktop` in the list does not count.
- Version `1`: `wsl --set-version Ubuntu 2`.

Agents on Windows: `$HOME` and `$VAR` in `wsl -- bash -c "..."` can be replaced by the Windows shell first. Write
the commands to a file and pipe it in from Git Bash: `wsl -d Ubuntu -- bash -s < steps.sh`.

## 2. Install
Install `uv` if `uv --version` does not work. On Windows, `uv` is needed inside Ubuntu too, even if Windows has it:
```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```
Then install the CLI:

**macOS, or Linux with a desktop** (sign-in is kept in the system keychain):
```sh
uv tool install "google-colab-cli==0.8.1"
```
**Windows (WSL 2), or Linux without a desktop** (these have no keychain):
```sh
uv tool install --force "google-colab-cli==0.8.1" --with keyrings.alt
```
`keyrings.alt` keeps the sign-in in `~/.local/share/python_keyring/keyring_pass.cfg`. The file is not encrypted, but
only your user can read it. Without it, the CLI asks you to sign in again for every command. Do not copy or
share this file.

Check: `colab version` prints `0.8.1`. If `colab` is not found, run `uv tool update-shell` and open a new terminal.

Check where the sign-in will be kept, before signing in:
```sh
"$(uv tool dir)/google-colab-cli/bin/python" -c "import keyring; print(keyring.get_keyring())"
```
| Output contains | Meaning |
|---|---|
| `macOS`, `SecretService` or `kwallet` | System keychain, good |
| `keyrings.alt.file` | File from `keyrings.alt`, good |
| `fail` | Nothing is kept: use the second install command |
| `chainer` | Several stores together, good |

## 3. Sign in (human)
In your own terminal, not through an agent:
```sh
colab sessions
```
Open the printed address, sign in, allow **all** requested access, and paste the code back into the terminal.
Never paste the code or a token into a chat, an issue or a file.

`colab auth` is something else: it signs a running Colab machine in to Google Cloud. It is not needed here.

## 4. Verify
```sh
colab sessions   # again: must not ask to sign in
```
It prints `No active sessions found on server.` or a list. That is enough. It starts nothing and costs nothing.

Optional full test, only after the human agrees, because it starts a runtime (without a GPU):
```sh
colab new -s setup-check
echo 'print("ok")' | colab exec -s setup-check
colab stop -s setup-check
```
Always run the last command, also when the test fails. A forgotten runtime keeps using compute units.

## 5. Connect the team's Drive folder
Needed for UAV-VisLoc. It also keeps model weights, tile features and results between sessions.

1. **Human:** ask a team member for access to the shared folder. In Google Drive, signed in with the **same account
   as in step 3**, add a shortcut to it to "My Drive".
2. If the repository has no `.env`, create it: `cp .env.example .env`. On Windows this is the `.env` in Windows, not in
   Ubuntu. If there is one already, only add or change the line below.
3. Set the folder ID in `.env`. It is the last part of the folder's address, after `/folders/` and before any `?`:
   ```dotenv
   UAV_GEOLOC_DRIVE_FOLDER_ID=<shared-drive-folder-id>
   ```
4. Check that Git ignores the file: `git check-ignore .env` prints `.env`.

The ID and link are private and this repository is public. They belong **only** in `.env`: never in code, docs,
`.env.example`, commits, issues or pull requests. Agents: if the ID is missing, ask the human for it, and do not
repeat it in your report. `tests/test_private_links.py` fails if a real folder address is committed.

## 6. Check the Start Colab button
1. Start the GUI, or restart it, because `.env` is only read at the start:
   ```sh
   uv run python scripts/launch_gcs_ui.py
   ```
2. Open <http://127.0.0.1:8000/api/colab>. It must show `"available": true` and `"drive_folder_configured": true`.
3. **Human**, because it uses compute units: click the **Backend** badge, tick **Use Google Drive**, press **Start
   Colab**, open the approval link, allow access, and press **I have allowed it**. The first start installs
   packages and takes a few minutes. Press **Stop Colab** at the end.
4. `colab sessions` must then list no session `uav-gcs`.

How the button works, and its other settings: `docs/colab-mcp.md`, "With the Start Colab Button".

## 7. If something fails

| Problem | What to do |
|---|---|
| Asks to sign in on every command | No keychain: use the second install command in step 2, then sign in once more |
| Hangs or warns about a locked keyring (Linux) | Unlock the desktop keyring, or use the second install command |
| Sign-in fails after not allowing all access | `colab logout`, then step 3 with all access allowed |
| HTTP 502 or 503 when starting | Open <https://colab.research.google.com/> once and accept the terms. Otherwise there is no free capacity: wait, or try another GPU |
| "Allocation refused" | Too many sessions: `colab sessions`, then stop your own with `colab stop -s <name>` |
| "Drive credentials could not be propagated" | Approve Drive access with the same Google account as in step 3 |
| "The Colab CLI is not installed" in the GUI on Windows | The CLI is in another WSL distribution than `Ubuntu`: set `UAV_GEOLOC_WSL_DISTRO` in `.env` |
| "Google did not give access to Drive", or `mount failed` | The button was pressed before all steps in the browser were finished, or another Google account was chosen. Use the account of step 3 |
| "No project folder" in the GUI | The shortcut is missing, or it was added in another account: step 5 |
| "The shared Drive folder must contain a folder 'data'" | The ID is of another folder. Use the folder that holds `data`, or the one directly above it |
| UAV-VisLoc is `[MISSING]` in the GUI | Started without **Use Google Drive** |
| The runtime may still be running | `colab stop -s uav-gcs`, then `colab sessions` to check |
| `termios` error | The CLI runs on Windows itself. Use WSL 2 (step 1) |

`colab stop --all` also stops sessions of your other projects. Do not use it unless the human asks for it.

## 8. Report
Say which system and CLI version were set up, whether steps 4 and 6 worked, and which steps a human still has to do.
Do not include the folder ID, tokens or codes.
