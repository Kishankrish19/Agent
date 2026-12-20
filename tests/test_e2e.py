"""End-to-end check of the generic flow (password login): real agent API + demo MCP server
+ mock app + scripted model.

Run from the project folder:  python tests/test_e2e.py
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    llm_port, app_port, agent_port = free_port(), free_port(), free_port()
    tmp = Path(tempfile.mkdtemp())
    env = {**os.environ,
           "AGENT_API_KEYS": "test-key:me,other-key:friend", "VAULT_KEY": Fernet.generate_key().decode(),
           "FREELLM_BASE_URL": f"http://127.0.0.1:{llm_port}/v1", "FREELLM_API_KEY": "x",
           "DEMO_BASE_URL": f"http://127.0.0.1:{app_port}", "DB_PATH": str(tmp / "agent.db"),
           "APPS_FILE": str(ROOT / "apps.demo.yaml"),
           "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    os.environ.update(NO_PROXY=env["NO_PROXY"], no_proxy=env["no_proxy"])

    def serve(target, port):
        return subprocess.Popen([sys.executable, "-m", "uvicorn", target, "--port", str(port),
                                 "--log-level", "warning"], cwd=ROOT, env=env)

    procs = [serve("tests.fake_llm:app", llm_port), serve("demo.mock_app:app", app_port),
             serve("agent.api:app", agent_port)]
    try:
        api = httpx.Client(base_url=f"http://127.0.0.1:{agent_port}", timeout=60,
                           headers={"Authorization": "Bearer test-key"})
        for port, path in ((agent_port, "/health"), (llm_port, "/seen"), (app_port, "/docs")):
            for _ in range(100):
                try:
                    httpx.get(f"http://127.0.0.1:{port}{path}").raise_for_status()
                    break
                except httpx.HTTPError:
                    time.sleep(0.2)

        def ok(label, condition, detail=""):
            if not condition:
                raise AssertionError(f"{label} {detail}")
            print("PASS", label)

        ok("rejects a missing API key", httpx.post(f"{api.base_url}/v1/chat", json={"message": "hi"}).status_code == 401)
        apps = api.get("/v1/apps").json()
        ok("MCP server connected with 6 tools", apps[0]["connected"] and len(apps[0]["tools"]) == 6, apps)

        r = api.post("/v1/chat", json={"message": "Create a group Goofads and add Kareen"}).json()
        sid = r["session_id"]
        ok("asks for credentials", r["status"] == "credentials_required", r)

        r = api.post(f"/v1/sessions/{sid}/credentials",
                     json={"values": {"email": "demo@example.com", "password": "WRONG-pass"}}).json()
        ok("wrong password asks again", r["status"] == "credentials_required" and r["action_required"]["error"], r)

        r = api.post(f"/v1/sessions/{sid}/credentials",
                     json={"values": {"email": "demo@example.com", "password": "demo123"}}).json()
        done = [s["tool"] for s in r["steps"] if s["type"] == "tool_result" and s["ok"]]
        ok("logs in, creates group, adds Kareen",
           r["status"] == "completed" and done == ["create_group", "search_users", "add_member"], r)

        r = api.post("/v1/chat", json={"message": "delete the group", "session_id": sid}).json()
        ok("delete needs approval", r["status"] == "approval_required", r)
        r = api.post(f"/v1/sessions/{sid}/approval", json={"approve": False}).json()
        ok("declined delete is not run", "declined" in r["reply"], r)
        r = api.post("/v1/chat", json={"message": "delete the group", "session_id": sid}).json()
        ok("group still there, asks again", r["status"] == "approval_required", r)
        r = api.post(f"/v1/sessions/{sid}/approval", json={"approve": True}).json()
        ok("approved delete runs, saved login reused", "deleted" in r["reply"], r)

        other = {"Authorization": "Bearer other-key"}
        ok("another user cannot read the chat", api.get(f"/v1/sessions/{sid}", headers=other).status_code == 404)
        ok("another user has no saved login",
           api.get("/v1/apps", headers=other).json()[0]["credentials_saved"] is False)

        events = []
        with api.stream("POST", "/v1/chat?stream=true", json={"message": "make Goofads with Kareen"}) as s:
            for line in s.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:])["type"])
        ok("streaming sends progress events",
           events[0] == "session" and events.count("tool_result") == 3 and events[-1] == "reply", events)

        seen = json.dumps(httpx.get(f"http://127.0.0.1:{llm_port}/seen").json())
        ok("the model never saw passwords or tokens",
           not any(secret in seen for secret in ("demo123", "WRONG-pass", "tok-")))
        ok("database holds no plain-text password", b"demo123" not in (tmp / "agent.db").read_bytes())
        print("\nAll checks passed.")
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=10)


if __name__ == "__main__":
    main()
