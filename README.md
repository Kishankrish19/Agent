# Agent Hub

An agent that carries out tasks in your own apps. **freellmapi** is the brain, each app is an **MCP server**, and your web or Android app talks to one **HTTP API**.

```
 Web / Android app
        │  HTTP (JSON or live events)
        ▼
 ┌─────────────── Agent Hub ───────────────┐        ┌────────────┐
 │ api.py    your endpoints                │        │ freellmapi │
 │ loop.py   think → act → pause if needed │ ─────► │  (brain)   │
 │ store.py  encrypted logins, chats       │        └────────────┘
 │ hub.py    MCP client                    │
 └──────┬──────────────┬───────────────────┘
        ▼              ▼
  your app's MCP    your next MCP  …
        ▼              ▼
   its REST API     its REST API
```

No apps are connected yet (`apps.yaml` is empty). Section 2 shows how to add one; section 1 lets you try the whole flow with a pretend app first.

## 1. Run it

### On the Oracle VM (Ubuntu, with freellmapi on the same machine)

**a. freellmapi (the brain), port 5555**

```bash
sudo ss -ltnp 'sport = :5555'            # what is on 5555? (nothing is normal)
sudo kill <PID>                          # only if something unwanted showed up, and only that PID
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git openssl
git clone https://github.com/tashfeenahmed/freellmapi.git ~/freellmapi
cd ~/freellmapi
printf "ENCRYPTION_KEY=%s\nPORT=5555\nHOST_BIND=0.0.0.0\n" "$(openssl rand -hex 32)" > .env
chmod 600 .env
sudo docker compose up -d
sudo docker compose logs freellmapi | grep -i "setup code"
```

- Back up `~/freellmapi/.env`. Without its `ENCRYPTION_KEY` the stored provider keys cannot be read again.
- Open `http://<vm-public-ip>:5555`, create the account (enter the setup code from the log), import your keys file, and copy the **unified key**.
- The Oracle security list needs an ingress rule for TCP 5555. Limit its source to your own IP (`x.x.x.x/32`), because the page is plain HTTP.
- If the page hangs although the rule exists, the VM firewall is the cause: `sudo iptables -I INPUT 5 -p tcp --dport 5555 -j ACCEPT && sudo netfilter-persistent save`.

**b. Agent Hub (the agent)**

The deploy script from your Mac (`deploy.sh`) installs it as a service that starts on boot. By hand:

```bash
cd ~/agent-hub
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python init_env.py                 # creates .env and prints your agent API key
nano .env                                    # paste the unified key after FREELLM_API_KEY=
.venv/bin/python -m uvicorn agent.api:app --host 127.0.0.1 --port 8000
```

Agent Hub reaches freellmapi at `http://127.0.0.1:5555/v1`, on the same machine, so the brain never needs a public address. Keep Agent Hub on `127.0.0.1` and open it from your laptop through an SSH tunnel:

```bash
ssh -i ~/Downloads/key.key -L 8000:127.0.0.1:8000 ubuntu@<vm-public-ip>
```

then browse to <http://127.0.0.1:8000>.

### On a PC (Windows PowerShell, Python 3.10+)

```powershell
cd agent-hub
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python init_env.py          # creates .env and prints your agent API key
notepad .env                # paste your freellmapi unified key; set FREELLM_BASE_URL to its address + /v1
uvicorn agent.api:app --port 8000
```

On Linux or macOS, activate with `source .venv/bin/activate`.

### Try it with a pretend app

In one terminal: `uvicorn demo.mock_app:app --port 8100`. In another, start the agent with `APPS_FILE=apps.demo.yaml` (PowerShell: `$env:APPS_FILE="apps.demo.yaml"`). Open <http://127.0.0.1:8000>, paste the agent API key, sign in with `demo@example.com` / `demo123` when asked, and type:

> Create a group named Goofads and add Kareen

## 2. Add an app

**a.** `mcp_servers/notes.py`

```python
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from appkit import AppAPI, bearer_login

mcp = MCPServer("notes")
api = AppAPI("https://notes.example.com", login=bearer_login("/login", token_field="data.token"))

@mcp.tool()
async def create_note(title: str, text: str, ctx: Context) -> dict:
    """Create a note."""
    return await api.request(ctx, "POST", "/notes", json={"title": title, "text": text})

if __name__ == "__main__":
    mcp.run()
```

**b.** Add a block to `apps.yaml`

```yaml
  notes:
    description: Personal notes.
    server: { command: python, args: ["mcp_servers/notes.py"] }
    auth:
      fields:
        - { name: email, label: Email }
        - { name: password, label: Password, secret: true }
    confirm: ["delete_*"]
```

**c.** Restart the agent. Nothing in `agent/` changes.

`appkit.py` supports three kinds of sign-in: `bearer_login` (POST credentials, get a token), `session_cookie_login` (paste a cookie, for sites that only offer Google sign-in) or your own small `login(http, creds)` function. `auth: help:` text is shown on the sign-in card.

Tips:
- The tool's docstring and parameter names are all the model knows about it. Make them clear.
- Return short, useful results, not raw API responses. Smaller models do much better.
- Put app-specific rules under `instructions:` in `apps.yaml`.
- A remote MCP server works too: `server: { url: https://host/mcp }` (use HTTPS).
- Only add MCP servers you trust. A server with `auth:` receives that app's login.
- Above 25 tools in total, the agent loads them app by app so small models are not swamped.

## 3. API for your web / Android app

Every call sends `Authorization: Bearer <agent API key>`. Interactive docs are at `/docs`.

| Call | Body | Purpose |
|---|---|---|
| `POST /v1/chat` | `{"message": "...", "session_id": null}` | Start or continue a chat |
| `POST /v1/sessions/{id}/credentials` | `{"values": {"email": "...", "password": "..."}}` | Answer a sign-in request |
| `POST /v1/sessions/{id}/approval` | `{"approve": true}` | Allow or refuse a risky action |
| `GET /v1/sessions/{id}` | | Chat history and anything waiting |
| `DELETE /v1/sessions/{id}` | | Delete a chat |
| `GET /v1/apps` | | Apps, tools, whether a login is saved |
| `DELETE /v1/apps/{name}/credentials` | | Forget a saved login |

The three POST calls return:

```json
{
  "session_id": "6e07…",
  "status": "credentials_required",
  "reply": null,
  "action_required": {
    "type": "credentials_required",
    "app": "notes",
    "fields": [{"name": "email", "label": "Email"}, {"name": "password", "label": "Password", "secret": true}],
    "help": "",
    "error": null
  },
  "steps": []
}
```

| `status` | What your app does |
|---|---|
| `completed` | Show `reply` |
| `credentials_required` | Show a form built from `fields` (and `help`), post to `/credentials`. `error` is set when a saved login stopped working |
| `approval_required` | Show app, tool and arguments with Allow / Cancel |
| `error` | Show `reply` |

Add `?stream=true` to any of the three POSTs to get live progress as server-sent events (`session`, `tool_call`, `tool_result`, `reply`, …).

`web/index.html` is a complete working client you can copy from.

## 4. Safety: what is and is not protected

**Protected**
- Passwords, tokens and cookies never go to the model. They travel in the MCP request metadata.
- Saved logins are encrypted with `VAULT_KEY`. Keep `.env` private and backed up.
- Tools matching `confirm:` (or marked destructive) wait for your approval.
- A failed or interrupted action is never retried automatically by the agent.

**Not protected**
- Your messages **and the data tools return** (names, amounts, group contents) are sent to whichever free provider freellmapi picks. Do not connect anything confidential.
- Never type a password or cookie into the chat box. Use the sign-in card.
- An API key built into a web page or APK can be extracted. That is fine for your own devices. Before other people use it, add real user login.
- The agent listens on this computer only (`127.0.0.1:8000`). For phone access use a private network such as Tailscale, or an HTTPS tunnel. Do not open port 8000 to the internet as plain HTTP.
- freellmapi's dashboard on port 5555 holds all your provider keys and uses plain HTTP. Restrict its Oracle ingress rule to your own IP, or close the rule and use an SSH tunnel (`ssh -L 5555:127.0.0.1:5555 ...`).

## 5. Tests

```powershell
python tests/test_e2e.py
```

Generic flow (password login, approvals, streaming, user separation) against the pretend app, with a **scripted stand-in model**.

This test does not measure how well your free models choose tools. If they pick badly, try a specific model id in `FREELLM_MODEL`, or sharpen the tool descriptions.

## Ideas for later
- Reload `apps.yaml` without a restart
- Real user accounts (JWT) for multiple users
- Android client with the same four `status` values
- Scheduled tasks ("every Friday, …")
- An audit log of every action taken
