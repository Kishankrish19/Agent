"""A scripted stand-in for freellmapi, used only by the tests."""
import json

from fastapi import FastAPI, Request

app = FastAPI()
SEEN: list[dict] = []


def call(n: int, tool: str, **arguments) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{n}-{tool}", "type": "function",
         "function": {"name": tool, "arguments": json.dumps(arguments)}}]}


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}


@app.post("/v1/chat/completions")
async def completions(request: Request):
    body = await request.json()
    SEEN.append(body)
    messages = body["messages"]
    last = max(i for i, m in enumerate(messages) if m["role"] == "user")
    ask = messages[last]["content"].lower()
    results = [m["content"] for m in messages[last + 1:] if m["role"] == "tool"]
    step, turn = len(results), len(SEEN)

    if "goofads" in ask and "delete" not in ask:
        if step == 0:
            message = call(turn, "demo__create_group", name="Goofads")
        elif step == 1:
            message = call(turn, "demo__search_users", query="Kareen")
        elif step == 2:
            message = call(turn, "demo__add_member",
                           group_id=json.loads(results[0])["id"],
                           user_id=json.loads(results[1])["users"][0]["id"])
        else:
            message = say("Created Goofads and added Kareen.")
    elif "delete" in ask:
        if step == 0:
            message = call(turn, "demo__list_groups")
        elif step == 1:
            message = call(turn, "demo__delete_group", group_id=json.loads(results[0])["groups"][0]["id"])
        else:
            message = say(results[-1])
    else:
        message = say("Hello")
    return {"choices": [{"message": message}]}


@app.get("/seen")
def seen():
    return SEEN
