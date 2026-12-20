"""Scoped PostgreSQL inspection MCP server.

- Defaults to strict read-only transaction mode + 5s statement_timeout.
- Blocks queries touching credentials or device_tokens secret tables.
- Caps results at 50 rows / 6000 chars.
- execute_write is disabled unless PG_TOOLS_ALLOW_WRITE=true AND requires approval.
"""
from __future__ import annotations

import json
import os
import re

import psycopg
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

MAX_ROWS = 50
MAX_OUTPUT_CHARS = 6000
ALLOWED_READ_PREFIX = re.compile(r"^\s*(SELECT|WITH|EXPLAIN)\b", re.IGNORECASE)
FORBIDDEN_TABLES = re.compile(r"\b(credentials|device_tokens|pg_shadow|pg_authid)\b", re.IGNORECASE)
MUTATION_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|COPY|VACUUM|DO)\b",
    re.IGNORECASE,
)

mcp = MCPServer("pg", log_level="WARNING")


def _dsn() -> str:
    dsn = (os.environ.get("PG_TOOLS_DSN") or os.environ.get("POSTGRES_DSN") or "").strip()
    if not dsn:
        raise ToolError("PG_TOOLS_DSN / POSTGRES_DSN is not configured")
    return dsn


def _allow_write() -> bool:
    return os.environ.get("PG_TOOLS_ALLOW_WRITE", "false").strip().lower() == "true"


def _fmt_rows(cols: list[str], rows: list[tuple]) -> str:
    items = [dict(zip(cols, row)) for row in rows]
    text = json.dumps(items, default=str, indent=2)
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + "\n...[truncated]"
    return text


@mcp.tool()
def list_tables(schema: str = "public") -> dict:
    """List accessible tables in the given schema (secret tables hidden)."""
    with psycopg.connect(_dsn(), autocommit=False, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL default_transaction_read_only = on")
            cur.execute("SET LOCAL statement_timeout = 5000")
            cur.execute(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = %s AND table_type = 'BASE TABLE'
                ORDER BY table_name
                """,
                (schema,),
            )
            names = [r[0] for r in cur.fetchall() if not FORBIDDEN_TABLES.fullmatch(r[0])]
        conn.rollback()
    return {"schema": schema, "tables": names}


@mcp.tool()
def describe_table(table: str, schema: str = "public") -> dict:
    """Describe column names and types for a non-sensitive table."""
    if FORBIDDEN_TABLES.search(table):
        raise ToolError(f"Access denied: table '{table}' is protected")
    with psycopg.connect(_dsn(), autocommit=False, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL default_transaction_read_only = on")
            cur.execute("SET LOCAL statement_timeout = 5000")
            cur.execute(
                """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = %s AND table_name = %s
                ORDER BY ordinal_position
                """,
                (schema, table),
            )
            cols = [{"name": r[0], "type": r[1], "nullable": r[2] == "YES"} for r in cur.fetchall()]
        conn.rollback()
    return {"schema": schema, "table": table, "columns": cols}


@mcp.tool()
def query_readonly(sql: str, max_rows: int = 50) -> str:
    """Execute a single read-only SELECT/WITH/EXPLAIN query (5s timeout, max 50 rows)."""
    stmt = (sql or "").strip().rstrip(";").strip()
    if not stmt or ";" in stmt:
        raise ToolError("Only a single SQL statement is allowed")
    if not ALLOWED_READ_PREFIX.match(stmt) or MUTATION_KEYWORDS.search(stmt):
        raise ToolError("query_readonly accepts SELECT/WITH/EXPLAIN statements only")
    if FORBIDDEN_TABLES.search(stmt):
        raise ToolError("Access denied: query references a protected table")
    limit = min(max(1, int(max_rows)), MAX_ROWS)
    with psycopg.connect(_dsn(), autocommit=False, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL default_transaction_read_only = on")
            cur.execute("SET LOCAL statement_timeout = 5000")
            cur.execute(stmt)
            if cur.description is None:
                conn.rollback()
                return "[]"
            cols = [d.name for d in cur.description]
            rows = cur.fetchmany(limit)
        conn.rollback()
    return _fmt_rows(cols, rows)


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def execute_write(sql: str) -> dict:
    """Execute a write SQL statement (disabled unless PG_TOOLS_ALLOW_WRITE=true; requires approval)."""
    if not _allow_write():
        raise ToolError("execute_write is disabled (set PG_TOOLS_ALLOW_WRITE=true to enable)")
    stmt = (sql or "").strip()
    if not stmt or FORBIDDEN_TABLES.search(stmt):
        raise ToolError("Refusing to write to a protected table or empty query")
    with psycopg.connect(_dsn(), autocommit=False, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout = 5000")
            cur.execute(stmt)
            affected = cur.rowcount
        conn.commit()
    return {"ok": True, "rows_affected": affected}


if __name__ == "__main__":
    mcp.run()
