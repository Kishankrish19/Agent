"""A pretend expense-app API so you can try everything before wiring up the real one.

Sign in with  demo@example.com / demo123
Run:  uvicorn demo.mock_app:app --port 8100
"""
import secrets

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

app = FastAPI(title="Mock app")
ACCOUNT = {"email": "demo@example.com", "password": "demo123"}
USERS = {"u1": {"id": "u1", "name": "Demo", "email": "demo@example.com"},
         "u2": {"id": "u2", "name": "Kareen", "email": "kareen@example.com"}}
GROUPS: dict[str, dict] = {}
TOKENS: set[str] = set()


class Login(BaseModel):
    email: str
    password: str


class Group(BaseModel):
    name: str


class Member(BaseModel):
    user_id: str


def signed_in(request: Request):
    if request.headers.get("authorization", "").removeprefix("Bearer ") not in TOKENS:
        raise HTTPException(401, "Not signed in")


@app.post("/auth/login")
def login(body: Login):
    if body.model_dump() != ACCOUNT:
        raise HTTPException(401, "Wrong email or password")
    token = "tok-" + secrets.token_hex(16)
    TOKENS.add(token)
    return {"token": token}


@app.get("/auth/me", dependencies=[Depends(signed_in)])
def me():
    return USERS["u1"]


@app.get("/users", dependencies=[Depends(signed_in)])
def users(q: str = ""):
    return {"users": [u for u in USERS.values() if q.lower() in (u["name"] + u["email"]).lower()]}


@app.get("/groups", dependencies=[Depends(signed_in)])
def groups():
    return {"groups": list(GROUPS.values())}


@app.post("/groups", dependencies=[Depends(signed_in)])
def create(body: Group):
    gid = "g" + secrets.token_hex(3)
    GROUPS[gid] = {"id": gid, "name": body.name, "members": ["u1"]}
    return GROUPS[gid]


@app.post("/groups/{gid}/members", dependencies=[Depends(signed_in)])
def add(gid: str, body: Member):
    if gid not in GROUPS or body.user_id not in USERS:
        raise HTTPException(404, "Unknown group or user")
    if body.user_id not in GROUPS[gid]["members"]:
        GROUPS[gid]["members"].append(body.user_id)
    return GROUPS[gid]


@app.delete("/groups/{gid}", dependencies=[Depends(signed_in)])
def delete(gid: str):
    if not GROUPS.pop(gid, None):
        raise HTTPException(404, "Unknown group")
    return {"deleted": gid}
