"""Demo MCP server for demo/mock_app.py (email + password login).

A small example of the "log in with a password, get a bearer token" pattern.
Copy this file as the starting point for your own app's MCP server.
"""
import os
from urllib.parse import quote

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp_types import ToolAnnotations

from appkit import AppAPI, bearer_login

mcp = MCPServer("demo", log_level="WARNING")
api = AppAPI(
    os.environ.get("DEMO_BASE_URL", "http://127.0.0.1:8100"),
    login=bearer_login("/auth/login", token_field="token"),
)


@mcp.tool()
async def check_login(ctx: Context) -> dict:
    """Sign in to the app and show whose account this is."""
    return await api.request(ctx, "GET", "/auth/me")


@mcp.tool()
async def list_groups(ctx: Context) -> dict:
    """List the user's groups with their ids and members."""
    return await api.request(ctx, "GET", "/groups")


@mcp.tool()
async def create_group(name: str, ctx: Context) -> dict:
    """Create a new group. Returns the group id."""
    return await api.request(ctx, "POST", "/groups", json={"name": name})


@mcp.tool()
async def search_users(query: str, ctx: Context) -> dict:
    """Find users by name or email. Returns their user ids."""
    return await api.request(ctx, "GET", "/users", params={"q": query})


@mcp.tool()
async def add_member(group_id: str, user_id: str, ctx: Context) -> dict:
    """Add a user to a group."""
    return await api.request(ctx, "POST", f"/groups/{quote(group_id, safe='')}/members",
                             json={"user_id": user_id})


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
async def delete_group(group_id: str, ctx: Context) -> dict:
    """Permanently delete a group."""
    return await api.request(ctx, "DELETE", f"/groups/{quote(group_id, safe='')}")


if __name__ == "__main__":
    mcp.run()
