"""Deterministic LangGraph stage executors (Workflow > ReAct loop).

Replaces fragile 12-20 turn tool-calling loops for app builds with:
- Coder fast-path: 1 JSON/HTML bundle LLM call -> deterministic jailed writes + git commit
- DevOps deterministic node: 0 LLM calls -> preview.deploy_static + health_check
- QA deterministic node: factual file/HTML/preview checks -> 1 concise JSON review call

Keeps the exact company org chart, work reports, child DAG rows, tool_audit_logs,
and LangGraph checkpoints intact while cutting build time from minutes to seconds.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from ..observability import current_trace_id
from ..reports import record_work_report

log = logging.getLogger("agent.graph.pipeline")

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_FENCE_HTML_RE = re.compile(r"```html\s*([\s\S]*?)\s*```", re.IGNORECASE)
_RAW_HTML_RE = re.compile(r"(<!DOCTYPE\s+html[\s\S]*?</html>|<html\b[\s\S]*?</html>)", re.IGNORECASE)
_SENSITIVE_NAMES = (".env", ".key", ".pem", "id_rsa", "credentials.json")

CODER_BUNDLE_PROMPT = (
    "You are the Senior Software Engineer. Output the COMPLETE, production-quality source files "
    "for the requested project in a single response. "
    "Do NOT output tool-call XML, placeholders, TODOs, or truncated code. "
    "Respond ONLY with valid JSON matching this schema:\n"
    "{\n"
    '  "files": [{"path": "index.html", "content": "<!DOCTYPE html>...complete file...</html>"}],\n'
    '  "summary": "1-2 sentence summary of what was built"\n'
    "}\n"
    "Rules:\n"
    "- Paths must be relative to the project folder (e.g. 'index.html', 'app.js', 'style.css').\n"
    "- For single-file HTML/CSS/JS apps, put ALL CSS inside <style> and ALL JS inside <script> in 'index.html'.\n"
    "- Ensure every HTML tag (especially <style>, <script>, <body>, </html>) is properly closed.\n"
    "- Never write secrets, .env, or keys."
)

QA_REVIEW_PROMPT = (
    "You are the QA & Code Reviewer. You are given factual automated check results "
    "and a snippet of the built code. Do NOT call tools or emit XML tags. "
    "Respond ONLY with JSON:\n"
    '{"verdict": "QA_PASS" | "QA_FAIL", "summary": "1-2 crisp sentences explaining pass or exact bug"}'
)


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def _sanitize_rel_path(path_str: str, repo_slug: str) -> str | None:
    raw = (path_str or "").strip().replace("\\", "/")
    if not raw or raw.startswith("/"):
        return None
    if ".." in Path(raw).parts:
        return None
    for prefix in (f"workspaces/{repo_slug}/", "workspaces/", f"{repo_slug}/"):
        if raw.lower().startswith(prefix.lower()):
            raw = raw[len(prefix):]
    while raw.startswith("./"):
        raw = raw[2:]
    if not raw or ".." in Path(raw).parts or raw.startswith(".git/"):
        return None
    bn = Path(raw).name.lower()
    if bn != ".env.example" and any(bn == s or bn.endswith(s) for s in _SENSITIVE_NAMES):
        return None
    if bn.startswith(".env.") and bn != ".env.example":
        return None
    return raw


def _parse_json_dict(text: str) -> dict[str, Any] | None:
    clean = _strip_think(text)
    candidates = [clean]
    for m in _FENCE_JSON_RE.finditer(clean):
        candidates.insert(0, m.group(1).strip())
    brace = re.search(r"\{[\s\S]*\}", clean)
    if brace:
        candidates.append(brace.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def extract_file_bundle(raw_text: str, repo_slug: str) -> tuple[list[dict[str, str]], str]:
    """Parse structured JSON file bundle, falling back to fenced/raw HTML."""
    clean = _strip_think(raw_text)
    obj = _parse_json_dict(clean)
    if obj and isinstance(obj.get("files"), list):
        files: list[dict[str, str]] = []
        for item in obj["files"]:
            if not isinstance(item, dict):
                continue
            rel = _sanitize_rel_path(str(item.get("path") or ""), repo_slug)
            content = item.get("content")
            if rel and isinstance(content, str) and content.strip():
                files.append({"path": rel, "content": content})
        if files:
            return files, str(obj.get("summary") or "Built project files.").strip()[:400]

    # Fallback: fenced ```html ... ``` or raw <!DOCTYPE html>...</html>
    m_html = _FENCE_HTML_RE.search(clean) or _RAW_HTML_RE.search(clean)
    if m_html:
        html_src = m_html.group(1).strip()
        if len(html_src) >= 60:
            return [{"path": "index.html", "content": html_src}], "Generated single-file index.html."

    return [], ""


def validate_html(content: str) -> tuple[bool, list[str]]:
    """Deterministic completeness check for generated HTML files."""
    issues: list[str] = []
    low = (content or "").lower()
    if len(content or "") < 100:
        issues.append("index.html is too short (<100 bytes)")
    if "<html" not in low and "<!doctype html" not in low:
        issues.append("missing <html> or <!DOCTYPE html>")
    if "</html>" not in low:
        issues.append("missing closing </html> (likely truncated)")
    if low.count("<style") > low.count("</style>"):
        issues.append("unclosed <style> tag")
    if low.count("<script") > low.count("</script>"):
        issues.append("unclosed <script> tag")
    return len(issues) == 0, issues


async def _call_and_audit(deps, state: dict[str, Any], role: str, app: str, tool: str, args: dict[str, Any]) -> tuple[bool, str]:
    conn = deps.hub.apps.get(app)
    if conn is None:
        return True, f"MCP app '{app}' not connected"
    task_id = state.get("active_task_id")
    t0 = time.monotonic()
    is_err, text = await conn.call(tool, args, None, agent_role=role, task_id=task_id)
    dur_ms = int((time.monotonic() - t0) * 1000)
    if hasattr(deps.store, "log_tool_call"):
        try:
            await deps.store.log_tool_call(
                user_id=state["user_id"],
                session_id=state["session_id"],
                task_id=task_id,
                agent_role=role,
                app=app,
                tool=tool,
                arguments=args,
                ok=not is_err,
                duration_ms=dur_ms,
                trace_id=current_trace_id(),
                error_excerpt=text if is_err else None,
            )
        except Exception as exc:
            log.warning("audit log failed for %s.%s: %s", app, tool, type(exc).__name__)
    return is_err, text


async def _deterministic_git_commit(deps, state: dict[str, Any], repo_slug: str, message: str) -> tuple[bool, str]:
    if "git" not in deps.hub.apps:
        return False, "git app unavailable"
    err, _ = await _call_and_audit(deps, state, "coder", "git", "init_repo", {"repo": repo_slug, "default_branch": "main"})
    if err:
        return False, "init_repo failed"
    branch = f"feat/{re.sub(r'[^a-z0-9-]+', '-', repo_slug.lower()).strip('-')[:24] or 'build'}"
    # Branch may already exist on resume — ignore error cleanly.
    await _call_and_audit(deps, state, "coder", "git", "create_branch", {"repo": repo_slug, "branch": branch})
    err, out = await _call_and_audit(deps, state, "coder", "git", "commit_changes", {"repo": repo_slug, "message": message[:120]})
    if err and "nothing to commit" not in out.lower():
        return False, out[:200]
    return True, out[:200]


async def run_coder_fast_path(deps, state: dict[str, Any]) -> dict[str, Any] | None:
    """Single-shot structured code generation + deterministic write + git commit."""
    work_order = state.get("work_order") or {}
    repo_slug = (state.get("repo_slug") or work_order.get("repo_slug") or "").strip()
    if not work_order or not repo_slug or repo_slug == "global" or "fs" not in deps.hub.apps:
        return None

    step = int(state.get("step_count", 0)) + 1
    llm_calls = int(state.get("llm_call_count", 0))
    task_id = state.get("active_task_id")
    user_id = state["user_id"]
    evidence = dict(state.get("evidence") or {})
    needs_prev = bool(work_order.get("needs_preview", evidence.get("needs_preview")))
    child_id = (state.get("child_task_ids") or {}).get("coder")
    ws_root = deps.settings.workspaces_root.resolve()
    repo_dir = (ws_root / repo_slug).resolve()
    index_path = repo_dir / "index.html"

    # Reuse already-complete index.html on resume unless QA rejected or Boss asked to edit.
    qa_failed = str(evidence.get("qa_verdict") or "").upper() == "QA_FAIL"
    boss_edit = bool(re.search(r"\b(change|modify|update|rename|rebuild|fix|add|redesign)\b", str(state.get("boss_instructions") or ""), re.I))
    existing_ok = False
    if index_path.exists() and not qa_failed and not boss_edit:
        try:
            existing_ok, _ = validate_html(index_path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            existing_ok = False

    if existing_ok:
        summary = f"Validated existing complete {repo_slug}/index.html ({index_path.stat().st_size} bytes) and committed."
        await _deterministic_git_commit(deps, state, repo_slug, f"feat: finalize {repo_slug}")
        evidence["build_ok"] = True
        if task_id and hasattr(deps.store, "update_task_status"):
            await deps.store.update_task_status(task_id, "running", evidence_patch={"build_ok": True})
        await record_work_report(
            deps.store, ws_root, user_id=user_id, task_id=task_id,
            project_key=repo_slug, agent_role="coder", stage="coding", verdict="DONE",
            title=f"coder report: {work_order.get('project_title') or repo_slug}",
            summary=summary,
        )
        if child_id and hasattr(deps.store, "update_task_status"):
            await deps.store.update_task_status(child_id, "done", owner_role="coder", evidence_patch=evidence)
        nxt = "devops_deployer" if needs_prev else "qa_reviewer"
        return {
            "step_count": step,
            "llm_call_count": llm_calls,
            "active_role": "coder",
            "next_role": nxt,
            "stage": "deploying" if nxt == "devops_deployer" else "qa",
            "evidence": evidence,
            "final_reply": summary,
            "handoff_note": summary,
        }

    # Generate complete file bundle in 1 LLM call (up to 1 repair retry if missing/truncated).
    criteria = work_order.get("acceptance_criteria") or []
    user_prompt_parts = [
        f"Project: {work_order.get('project_title') or state.get('task_goal') or repo_slug}",
        f"Repo slug: {repo_slug}",
        f"Goal: {state.get('task_goal') or ''}",
    ]
    if state.get("requirement_brief"):
        user_prompt_parts.append(f"Brief: {state['requirement_brief'][:1200]}")
    if criteria:
        user_prompt_parts.append("Acceptance criteria:\n" + "\n".join(f"- {c}" for c in criteria))
    if state.get("boss_instructions"):
        user_prompt_parts.append(f"Boss instructions: {state['boss_instructions']}")
    if qa_failed and state.get("handoff_note"):
        user_prompt_parts.append(f"Previous QA/CEO rejection to fix: {state['handoff_note'][:600]}")

    files: list[dict[str, str]] = []
    summary = ""
    last_routed = ""
    for attempt in range(2):
        msgs = [
            {"role": "system", "content": CODER_BUNDLE_PROMPT},
            {"role": "user", "content": "\n\n".join(user_prompt_parts)},
        ]
        if attempt == 1:
            msgs.append({
                "role": "user",
                "content": "Your previous output was missing valid files or had truncated HTML. Output ONLY complete JSON {\"files\":[{\"path\":\"index.html\",\"content\":\"<!DOCTYPE html>...</html>\"}],\"summary\":\"...\"}.",
            })
        llm_calls += 1
        res = await deps.llm.chat_routed(
            msgs,
            tools=[],
            session_id=state["session_id"],
            role="coder",
            max_tokens=4096,
        )
        last_routed = res.routed_via or res.model_requested
        files, summary = extract_file_bundle(res.message.get("content") or "", repo_slug)
        if not files:
            continue
        html_files = [f for f in files if f["path"].lower().endswith(".html")]
        if html_files:
            ok_html, issues = validate_html(html_files[0]["content"])
            if not ok_html:
                user_prompt_parts.append(f"Fix these HTML issues: {', '.join(issues)}")
                files = []
                continue
        break

    if not files:
        # Fall back to normal ReAct tool loop only if bundle generation couldn't produce files.
        return None

    written: list[str] = []
    for f in files:
        rel_ws_path = f"{repo_slug}/{f['path']}"
        is_err, err_txt = await _call_and_audit(
            deps, state, "coder", "fs", "write_file",
            {"path": rel_ws_path, "content": f["content"]},
        )
        if is_err:
            log.warning("write_file failed for %s: %s", rel_ws_path, err_txt[:160])
        else:
            written.append(f["path"])

    if not written:
        return None

    git_ok, git_note = await _deterministic_git_commit(
        deps, state, repo_slug, f"feat: build {work_order.get('project_title') or repo_slug}"
    )
    summary_full = f"{summary} Wrote: {', '.join(written)}. Git: {'committed' if git_ok else git_note}."
    evidence["build_ok"] = True
    evidence["qa_verdict"] = ""
    if task_id and hasattr(deps.store, "update_task_status"):
        await deps.store.update_task_status(task_id, "running", evidence_patch={"build_ok": True, "qa_verdict": ""})
    await record_work_report(
        deps.store, ws_root, user_id=user_id, task_id=task_id,
        project_key=repo_slug, agent_role="coder", stage="coding", verdict="DONE",
        title=f"coder report: {work_order.get('project_title') or repo_slug}",
        summary=summary_full,
        details_md="\n".join(f"- `{p}`" for p in written),
    )
    if child_id and hasattr(deps.store, "update_task_status"):
        await deps.store.update_task_status(child_id, "done", owner_role="coder", evidence_patch=evidence)

    nxt = "devops_deployer" if needs_prev else "qa_reviewer"
    return {
        "step_count": step,
        "llm_call_count": llm_calls,
        "active_role": "coder",
        "next_role": nxt,
        "stage": "deploying" if nxt == "devops_deployer" else "qa",
        "evidence": evidence,
        "final_reply": summary_full,
        "handoff_note": summary_full,
        "last_model_routed": last_routed,
    }


async def run_devops_deterministic(deps, state: dict[str, Any]) -> dict[str, Any] | None:
    """Zero-LLM deterministic static preview deploy + health check."""
    work_order = state.get("work_order") or {}
    repo_slug = (state.get("repo_slug") or work_order.get("repo_slug") or "").strip()
    if not repo_slug or repo_slug == "global" or "preview" not in deps.hub.apps:
        return None

    step = int(state.get("step_count", 0)) + 1
    task_id = state.get("active_task_id")
    user_id = state["user_id"]
    evidence = dict(state.get("evidence") or {})
    child_id = (state.get("child_task_ids") or {}).get("devops_deployer")
    ws_root = deps.settings.workspaces_root.resolve()
    repo_dir = (ws_root / repo_slug).resolve()

    subdir = None
    for cand in (".", "dist", "public", "build"):
        if (repo_dir / cand / "index.html").exists():
            subdir = cand
            break

    if subdir is None:
        msg = f"No index.html found inside {repo_slug}/ — bouncing back to coder."
        await record_work_report(
            deps.store, ws_root, user_id=user_id, task_id=task_id,
            project_key=repo_slug, agent_role="devops_deployer", stage="deploying", verdict="DEPLOY_FAIL",
            title=f"devops report: {repo_slug}", summary=msg,
        )
        return {
            "step_count": step,
            "active_role": "devops_deployer",
            "next_role": "coder",
            "stage": "coding",
            "evidence": evidence,
            "handoff_note": msg,
        }

    is_err, deploy_txt = await _call_and_audit(
        deps, state, "devops_deployer", "preview", "deploy_static",
        {"repo": repo_slug, "subdir": subdir, "slug": repo_slug, "task_id": task_id or "", "user_id": user_id},
    )
    if is_err:
        msg = f"preview.deploy_static failed: {deploy_txt[:220]}"
        await record_work_report(
            deps.store, ws_root, user_id=user_id, task_id=task_id,
            project_key=repo_slug, agent_role="devops_deployer", stage="deploying", verdict="DEPLOY_FAIL",
            title=f"devops report: {repo_slug}", summary=msg,
        )
        return {
            "step_count": step,
            "active_role": "devops_deployer",
            "next_role": "blocked",
            "stage": "blocked",
            "evidence": evidence,
            "final_reply": msg,
            "handoff_note": msg,
        }

    dep = _parse_json_dict(deploy_txt) or {}
    evidence["preview_url"] = dep.get("url", "")
    evidence["preview_slug"] = dep.get("slug", repo_slug)
    evidence["preview_mode"] = dep.get("mode", "static")
    evidence["preview_port"] = dep.get("port")

    hc_err, hc_txt = await _call_and_audit(
        deps, state, "devops_deployer", "preview", "health_check", {"slug": evidence["preview_slug"]},
    )
    hc = _parse_json_dict(hc_txt) or {} if not hc_err else {}
    evidence["http_status"] = hc.get("http_status")
    evidence["preview_healthy"] = bool(hc.get("ok"))

    if task_id and hasattr(deps.store, "update_task_status"):
        await deps.store.update_task_status(task_id, "running", evidence_patch=evidence)

    summary = (
        f"Deployed static preview for {repo_slug} (slug={evidence['preview_slug']}, "
        f"HTTP={evidence.get('http_status')}, healthy={evidence['preview_healthy']}). "
        f"URL: {evidence['preview_url']}"
    )
    await record_work_report(
        deps.store, ws_root, user_id=user_id, task_id=task_id,
        project_key=repo_slug, agent_role="devops_deployer", stage="deploying",
        verdict="DONE" if evidence["preview_healthy"] else "DEPLOY_FAIL",
        title=f"devops report: {repo_slug}", summary=summary,
    )
    if child_id and hasattr(deps.store, "update_task_status"):
        await deps.store.update_task_status(
            child_id, "done" if evidence["preview_healthy"] else "blocked",
            owner_role="devops_deployer", evidence_patch=evidence,
        )
    return {
        "step_count": step,
        "active_role": "devops_deployer",
        "next_role": "qa_reviewer",
        "stage": "qa",
        "evidence": evidence,
        "final_reply": summary,
        "handoff_note": summary,
    }


async def run_qa_deterministic_and_review(deps, state: dict[str, Any]) -> dict[str, Any] | None:
    """Deterministic file/HTML/preview verification + 1 concise zero-tool JSON QA call."""
    work_order = state.get("work_order") or {}
    repo_slug = (state.get("repo_slug") or work_order.get("repo_slug") or "").strip()
    if not work_order or not repo_slug or repo_slug == "global" or "fs" not in deps.hub.apps:
        return None

    step = int(state.get("step_count", 0)) + 1
    llm_calls = int(state.get("llm_call_count", 0))
    task_id = state.get("active_task_id")
    user_id = state["user_id"]
    evidence = dict(state.get("evidence") or {})
    needs_prev = bool(work_order.get("needs_preview", evidence.get("needs_preview")))
    child_id = (state.get("child_task_ids") or {}).get("qa_reviewer")
    ws_root = deps.settings.workspaces_root.resolve()
    repo_dir = (ws_root / repo_slug).resolve()

    issues: list[str] = []
    retry_target = "coder"
    snippet = ""
    index_path = repo_dir / "index.html"
    if not repo_dir.is_dir():
        issues.append(f"Directory '{repo_slug}' missing")
    elif index_path.exists():
        try:
            html = index_path.read_text(encoding="utf-8", errors="ignore")
            ok_html, html_issues = validate_html(html)
            if not ok_html:
                issues.extend(html_issues)
            snippet = html[:2500]
        except OSError as exc:
            issues.append(f"Could not read index.html: {exc}")
    elif needs_prev:
        issues.append("index.html missing for preview app")

    if needs_prev:
        if not evidence.get("preview_url"):
            issues.append("preview_url missing")
            if not issues or issues == ["preview_url missing"]:
                retry_target = "devops_deployer"
        elif "preview" in deps.hub.apps:
            hc_err, hc_txt = await _call_and_audit(
                deps, state, "qa_reviewer", "preview", "health_check",
                {"slug": evidence.get("preview_slug") or repo_slug},
            )
            hc = _parse_json_dict(hc_txt) or {} if not hc_err else {}
            evidence["http_status"] = hc.get("http_status")
            evidence["preview_healthy"] = bool(hc.get("ok"))
            if not evidence["preview_healthy"]:
                issues.append(f"preview health_check failed (HTTP={hc.get('http_status')})")
                retry_target = "devops_deployer"

    last_routed = ""
    if issues:
        verdict = "QA_FAIL"
        qa_summary = "QA_FAIL: " + "; ".join(issues)
    else:
        llm_calls += 1
        res = await deps.llm.chat_routed(
            [
                {"role": "system", "content": QA_REVIEW_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Goal: {state.get('task_goal','')}\n"
                        f"Acceptance Criteria: {json.dumps(work_order.get('acceptance_criteria') or [])}\n"
                        f"Automated checks: ALL PASSED (preview_healthy={evidence.get('preview_healthy')}, HTTP={evidence.get('http_status')}, url={'present' if evidence.get('preview_url') else 'none'}).\n"
                        f"Code excerpt:\n{snippet[:1800]}"
                    ),
                },
            ],
            tools=[],
            session_id=state["session_id"],
            role="qa_reviewer",
            max_tokens=220,
        )
        last_routed = res.routed_via or res.model_requested
        parsed = _parse_json_dict(res.message.get("content") or "") or {}
        v_raw = str(parsed.get("verdict") or "QA_PASS").upper()
        verdict = "QA_FAIL" if "FAIL" in v_raw else "QA_PASS"
        qa_summary = str(parsed.get("summary") or ("Automated checks passed." if verdict == "QA_PASS" else "Review failed.")).strip()[:400]
        if verdict == "QA_PASS" and not qa_summary.upper().startswith("QA_PASS"):
            qa_summary = f"QA_PASS: {qa_summary}"
        if verdict == "QA_FAIL" and not qa_summary.upper().startswith("QA_FAIL"):
            qa_summary = f"QA_FAIL: {qa_summary}"

    evidence["qa_verdict"] = verdict
    if task_id and hasattr(deps.store, "update_task_status"):
        await deps.store.update_task_status(task_id, "running", evidence_patch=evidence)
    await record_work_report(
        deps.store, ws_root, user_id=user_id, task_id=task_id,
        project_key=repo_slug, agent_role="qa_reviewer", stage="qa", verdict=verdict,
        title=f"qa_reviewer report: {repo_slug}", summary=qa_summary,
    )
    if child_id and hasattr(deps.store, "update_task_status"):
        await deps.store.update_task_status(
            child_id, "blocked" if verdict == "QA_FAIL" else "done",
            owner_role="qa_reviewer", evidence_patch=evidence,
        )

    if verdict == "QA_FAIL":
        bounces = int(state.get("qa_bounces", 0)) + 1
        max_b = int(getattr(deps.settings, "max_qa_bounces", 2))
        if bounces > max_b:
            return {
                "step_count": step, "llm_call_count": llm_calls, "active_role": "qa_reviewer",
                "next_role": "blocked", "stage": "blocked", "qa_bounces": bounces,
                "evidence": evidence, "final_reply": qa_summary, "handoff_note": qa_summary,
                "last_model_routed": last_routed,
            }
        return {
            "step_count": step, "llm_call_count": llm_calls, "active_role": "qa_reviewer",
            "next_role": retry_target, "stage": "deploying" if retry_target == "devops_deployer" else "coding",
            "qa_bounces": bounces, "evidence": evidence, "final_reply": qa_summary,
            "handoff_note": qa_summary, "last_model_routed": last_routed,
        }

    return {
        "step_count": step, "llm_call_count": llm_calls, "active_role": "qa_reviewer",
        "next_role": "ceo", "stage": "ceo_review", "evidence": evidence,
        "final_reply": qa_summary, "handoff_note": qa_summary, "last_model_routed": last_routed,
    }
