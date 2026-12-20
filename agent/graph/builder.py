"""Compile the multi-agent StateGraph with AsyncPostgresSaver checkpointing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from .ceo import make_ceo_node
from .state import CompanyState
from .supervisor import make_supervisor_node
from .workers import make_worker_node


@dataclass
class GraphDeps:
    settings: Any
    store: Any
    hub: Any
    llm: Any
    memory: Any
    hot_state: Any = None


async def open_postgres_checkpointer(postgres_dsn: str):
    """Open an autocommit psycopg AsyncConnectionPool + AsyncPostgresSaver and run setup()."""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(
        conninfo=postgres_dsn,
        min_size=1,
        max_size=6,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await pool.open(wait=True, timeout=15)
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    return pool, checkpointer


ALL_ROLES = ("voice_concierge", "ceo", "pm_supervisor", "architect", "coder", "devops_deployer", "qa_reviewer")


def _entry_router(state: CompanyState) -> str:
    if state.get("channel") == "voice":
        return "voice_concierge"
    if state.get("active_role") == "ceo":
        return "ceo"
    return "pm_supervisor"


def _after_supervisor(state: CompanyState) -> str:
    target = state.get("next_role", "done")
    if target in ("voice_concierge", "ceo", "architect", "coder", "devops_deployer", "qa_reviewer"):
        return target
    return END


def _after_worker(role: str):
    def _route(state: CompanyState) -> str:
        target = state.get("next_role", "done")
        if target in ALL_ROLES:
            return target
        return END

    return _route


def build_company_graph(deps: GraphDeps, checkpointer=None):
    async def memory_node(state: CompanyState) -> dict[str, Any]:
        mode = "voice" if state.get("channel") == "voice" else "work"
        msgs = state.get("messages") or []
        last_user = next(
            (str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"),
            state.get("task_goal") or "",
        )
        assembled = await deps.memory.build(
            deps.store,
            user_id=state["user_id"],
            session_id=state["session_id"],
            project_key=state.get("project_key", "global"),
            query=last_user,
            mode=mode,
            messages=msgs,
        )
        return {
            "memory_context": assembled.context_text,
            "task_digest": assembled.task_digest,
            "messages": assembled.history,
        }

    graph = StateGraph(CompanyState)
    graph.add_node("memory_inject", memory_node)
    graph.add_node("ceo", make_ceo_node(deps))
    graph.add_node("pm_supervisor", make_supervisor_node(deps))
    for role in ("voice_concierge", "architect", "coder", "devops_deployer", "qa_reviewer"):
        graph.add_node(role, make_worker_node(deps, role))

    graph.add_edge(START, "memory_inject")
    graph.add_conditional_edges(
        "memory_inject",
        _entry_router,
        {"voice_concierge": "voice_concierge", "ceo": "ceo", "pm_supervisor": "pm_supervisor"},
    )
    route_map = {r: r for r in ALL_ROLES}
    route_map[END] = END
    graph.add_conditional_edges("ceo", _after_worker("ceo"), route_map)
    graph.add_conditional_edges("pm_supervisor", _after_supervisor, route_map)
    for role in ("voice_concierge", "architect", "coder", "devops_deployer", "qa_reviewer"):
        graph.add_conditional_edges(role, _after_worker(role), route_map)
    return graph.compile(checkpointer=checkpointer)
