---
name: setup-colab-cli
description: Set up the Google Colab CLI (`colab`) on this computer - Windows through WSL 2, macOS or Linux - including sign-in, verification and troubleshooting. Use when asked to install or set up the Colab CLI, when `colab` is missing or keeps asking to sign in, or before a task that needs it.
---

# Set up the Colab CLI

Agent-neutral procedure. The [Colab CLI](https://github.com/googlecolab/google-colab-cli) starts and controls
Colab runtimes from a terminal. It is a personal tool: never add it to `pyproject.toml`.

**Only a human can:** sign in to Google, give admin rights, and approve starting a runtime, which uses paid
compute units. Agents prepare the command, ask the human to run it, and then verify.

## 0. Before you start
- Use your **own** Google account. It needs Colab Pro, or a positive compute unit balance: without one, Colab
  does not allow using a runtime mainly through another web UI, and may stop it
  ([Colab FAQ](https://research.google.com/colaboratory/faq.html)).
- Already set up? If `colab version` and `colab sessions` (step 3) both work without a question, stop here.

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

## 5. If something fails

| Problem | What to do |
|---|---|
| Asks to sign in on every command | No keychain: use the second install command in step 2, then sign in once more |
| Hangs or warns about a locked keyring (Linux) | Unlock the desktop keyring, or use the second install command |
| Sign-in fails after not allowing all access | `colab logout`, then step 3 with all access allowed |
| HTTP 502 or 503 when starting | Open <https://colab.research.google.com/> once and accept the terms. Otherwise there is no free capacity: wait, or try another GPU |
| "Allocation refused" | Too many sessions: `colab sessions`, then stop your own with `colab stop -s <name>` |
| "Drive credentials could not be propagated" | Approve Drive access with the same Google account as in step 3 |
| `termios` error | The CLI runs on Windows itself. Use WSL 2 (step 1) |

`colab stop --all` also stops sessions of your other projects. Do not use it unless the human asks for it.

## 6. Report
Say which system and CLI version were set up, whether step 4 worked, and which steps a human still has to do.
