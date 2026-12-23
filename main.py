# ============================================================
#  main.py — FastAPI Backend — SQL Assistant
#
#  MODELS SUPPORTED:
#    openrouter    → OpenRouter AI (cloud)
#    keyword_engine → keyword_sql_engine.py (no AI)
#    rule_engine   → custom_nlp.py (rule-based)
#    agent         → agentic AI (multi-step)
#
#  ROUTING LOGIC:
#    selected_model is read from req.model
#    Each branch has its own complete return statement
#    No branch falls through to another
#    OpenRouter is ONLY called when model = "openrouter" or "agent"
# ============================================================

import re
import sys
import json
import logging
import requests

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from database import get_schema, execute_query, test_connection
from ai_agent import generate_sql, OPENROUTER_KEY, OPENROUTER_MODEL, OPENROUTER_URL
from keyword_sql_engine import generate_sql_keywords
from nlp_rewriter import rewrite_and_generate
#new model
from visualization_engine import generate_sql_with_viz
from diagnostic_agent import diagnose_query_failure
from context_manager import (
    get_context,
    is_follow_up,
    is_chart_only_follow_up,
    merge_follow_up,
    save_context,
    clear_context,
)


# Force unbuffered output so prints show immediately
sys.stdout.reconfigure(line_buffering=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

print("=" * 60)
print(">>> main.py loaded — keyword_engine + diagnostic_agent active <<<")
print("=" * 60)

app = FastAPI(title="SQL Assistant API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Models ────────────────────────────────────────────────────

class ConnectionConfig(BaseModel):
    db_type:   str
    host:      Optional[str] = None
    port:      Optional[int] = None
    username:  Optional[str] = None
    password:  Optional[str] = None
    database:  Optional[str] = None
    file_path: Optional[str] = None
    warehouse: Optional[str] = None


class QueryRequest(BaseModel):
    connection: ConnectionConfig
    question:   str
    model:      Optional[str] = "openrouter"
    use_agent:  Optional[bool] = False
    session_id: Optional[str] = "default"


class QueryResponse(BaseModel):
    sql:                    Optional[str]           = None
    results:                List[Dict[str, Any]]    = []
    columns:                List[str]               = []
    row_count:              int                     = 0
    explanation:            str                     = ""
    thinking:               Optional[List[str]]     = []
    retries:                Optional[int]           = 0
    mode:                   Optional[str]           = "simple"
    pipeline_trace:         Optional[Dict[str, Any]] = None
    needs_clarification:    bool                    = False
    clarification_questions: List[str]              = []
    output:                 Optional[Dict[str, Any]] = None
    #new model
    chart_type:   Optional[str]            = None
    chart_config: Optional[Dict[str, Any]] = None
    effective_question: Optional[str]      = None

# ── Helper — empty output block ───────────────────────────────

def _output(sql: str, action: str = "EXECUTE_DIRECT") -> Dict:
    return {
        "execution_action":    action,
        "generated_sql":       sql,
        "clarification_prompt": {
            "message":            None,
            "missing_info":       [],
            "suggested_questions": [],
        },
    }


def _clarify_response(
    question: str,
    schema: Dict[str, Any],
    error_msg: str,
    mode: str,
    failed_sql: Optional[str] = None,
    pipeline_trace: Optional[Dict[str, Any]] = None,
) -> QueryResponse:
    """Run the hidden diagnostic agent and return a clarification QueryResponse."""
    questions, diag_steps = diagnose_query_failure(
        question=question,
        schema=schema,
        error_msg=error_msg,
        failed_sql=failed_sql,
        trace=pipeline_trace,
    )
    return QueryResponse(
        sql=failed_sql,
        explanation="",
        thinking=diag_steps,
        mode=mode,
        pipeline_trace=pipeline_trace,
        needs_clarification=True,
        clarification_questions=questions,
        output=_output(failed_sql or "", action="CLARIFY"),
    )



def _engine_guess_reason(sql, trace):
    """
    The K-SQL / NLP / Viz engines never return empty SQL: when nothing matches they
    silently fall back to the first table (SELECT * FROM <first table>) or emit
    'SUM(None)'. Detect that so the diagnostic agent can ask a clarification question.
    Returns a reason string, or None if the SQL looks like a real match.
    """
    if not sql:
        return "Engine could not generate SQL."
    if not (trace or {}).get("tables_seen"):
        return "no table in the question matched the schema"
    if re.search(r"\bNone\b", sql):
        return "Unknown column 'None' - no column in the question matched the schema"
    unresolved = ((trace or {}).get("slots") or {}).get("unresolved") or []
    if unresolved:
        return f"Unknown column '{unresolved[0]}' in WHERE clause — did not match any column in schema"
    unresolved = ((trace or {}).get("slots") or {}).get("unresolved") or []
    return None


# ── Helper — run SELECT and return result ─────────────────────

def _run_select(req, sql: str, explanation: str,
                mode: str, pipeline_trace=None, schema=None) -> QueryResponse:
    """Execute SELECT SQL and return QueryResponse."""
    sql_upper = sql.strip().upper()

    # Write operations — return SQL only (Run button handles execution)
    if sql_upper.startswith(("INSERT","UPDATE","DELETE")):
        return QueryResponse(
            sql=sql, results=[], columns=[], row_count=0,
            explanation=explanation, mode=mode,
            pipeline_trace=pipeline_trace,
            output=_output(sql),
        )

    result = execute_query(req.connection, sql)
    if "error" in result:
        active_schema = schema if schema is not None else get_schema(req.connection)
        return _clarify_response(
            question=req.question,
            schema=active_schema,
            error_msg=result["error"],
            mode=mode,
            failed_sql=sql,
            pipeline_trace=pipeline_trace,
        )

    return QueryResponse(
        sql=sql,
        results=result["rows"],
        columns=result["columns"],
        row_count=result["row_count"],
        explanation=explanation,
        mode=mode,
        pipeline_trace=pipeline_trace,
        output=_output(sql),
    )


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "running", "message": "SQL Assistant API v2.0"}


@app.post("/test-connection")
def api_test_connection(config: ConnectionConfig):
    result = test_connection(config)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])
    return {"success": True, "message": f"Connected to '{config.database}' successfully"}


@app.post("/schema")
def api_get_schema(config: ConnectionConfig):
    schema = get_schema(config)
    if "error" in schema:
        raise HTTPException(status_code=500, detail=schema["error"])
    return schema

@app.post("/clear-context")
def api_clear_context(session_id: str = "default"):
    clear_context(session_id)
    return {"success": True, "message": f"Cleared context for session '{session_id}'"}

# ── AUTO MODE helpers (K-SQL first, OpenRouter only on trouble) ──

def _norm_rows(rows):
    """Order- and name-insensitive fingerprint of a result set (for compare mode)."""
    out = []
    for r in rows or []:
        vals = [round(v, 2) if isinstance(v, float) else v
                for v in r.values() if v is not None]
        out.append(tuple(sorted(vals, key=str)))
    return sorted(out, key=str)


def _ksql_trouble(sql, trace, result):
    """Return a reason string if the K-SQL answer should not be trusted, else None."""
    if not sql:
        return "K-SQL produced no SQL"
    if not (trace or {}).get("tables_seen"):
        return "no table in the question matched the schema"
    if (trace or {}).get("confidence", 1) < 0.7:
        return "low confidence"
    if "error" in result:
        return f"SQL failed to run: {str(result['error'])[:120]}"
    return None


def _auto_query(req, schema, compare=False) -> QueryResponse:
    """
    auto    : run K-SQL; if it errors / matches no table / low confidence,
              answer with OpenRouter instead.
    compare : run BOTH; if their result sets agree return K-SQL, else OpenRouter.
    """
    k_sql = k_expl = k_trace = None
    k_result = {"error": "not run"}
    try:
        k_sql, k_expl, _conf, k_trace = generate_sql_keywords(
            req.question, schema, req.connection.db_type)
        if k_sql and not k_sql.strip().upper().startswith(("INSERT", "UPDATE", "DELETE")):
            k_result = execute_query(req.connection, k_sql)
        elif k_sql:
            k_result = {"rows": [], "columns": [], "row_count": 0}
    except Exception as exc:
        k_result = {"error": str(exc)}

    reason = _ksql_trouble(k_sql, k_trace, k_result)
    write_op = bool(k_sql) and k_sql.strip().upper().startswith(("INSERT", "UPDATE", "DELETE"))

    # --- compare mode: also ask the AI and check agreement ---
    ai_sql = ai_expl = None
    ai_result = {"error": "not run"}
    if compare or reason:
        try:
            ai_sql, ai_expl = generate_sql(req.question, schema, req.connection.db_type, req.model)
            if ai_sql:
                ai_result = execute_query(req.connection, ai_sql)
        except Exception as exc:
            ai_result = {"error": str(exc)}
            logger.warning("[AUTO] OpenRouter failed: %s", exc)

    ai_ok = bool(ai_sql) and "error" not in ai_result

    if not reason:
        if compare and ai_ok and _norm_rows(k_result.get("rows")) != _norm_rows(ai_result.get("rows")):
            logger.info("[AUTO] compare: results differ -> using OpenRouter")
            note = "Auto (compare): K-SQL and AI disagreed, AI answer shown"
            return QueryResponse(sql=ai_sql, results=ai_result["rows"], columns=ai_result["columns"],
                                 row_count=ai_result["row_count"], explanation=f"{note}. {ai_expl or ''}",
                                 mode="auto:openrouter", output=_output(ai_sql))
        note = "Auto: answered by K-SQL engine"
        if compare and ai_ok:
            note = "Auto (compare): K-SQL and AI agree"
        if write_op:
            return QueryResponse(sql=k_sql, explanation=f"{note}. {k_expl}", mode="auto:keyword_engine",
                                 pipeline_trace=k_trace, output=_output(k_sql))
        return QueryResponse(sql=k_sql, results=k_result["rows"], columns=k_result["columns"],
                             row_count=k_result["row_count"], explanation=f"{note}. {k_expl}",
                             mode="auto:keyword_engine", pipeline_trace=k_trace, output=_output(k_sql))

    logger.info("[AUTO] K-SQL rejected (%s) -> OpenRouter", reason)
    if ai_ok:
        return QueryResponse(sql=ai_sql, results=ai_result["rows"], columns=ai_result["columns"],
                             row_count=ai_result["row_count"],
                             explanation=f"Auto: K-SQL could not answer ({reason}); answered by OpenRouter AI. {ai_expl or ''}",
                             mode="auto:openrouter", pipeline_trace=k_trace, output=_output(ai_sql))

    combined_error = f"{reason}. {ai_result.get('error', '')}".strip()
    return _clarify_response(
        question=req.question,
        schema=schema,
        error_msg=combined_error,
        mode="auto",
        failed_sql=ai_sql or k_sql,
        pipeline_trace=k_trace,
    )


@app.post("/query", response_model=QueryResponse)
def api_run_query(req: QueryRequest):
    # Read model — clean and lowercase
    selected_model = (req.model or "openrouter").lower().strip()

    print(f"\n{'='*55}")
    print(f">>> QUESTION : {req.question}")
    print(f">>> MODEL    : {selected_model}")
    print(f"{'='*55}\n")

    logger.info("[QUERY] model=%s question=%s", selected_model, req.question)

    blocked_match = re.search(r"\b(drop|alter|truncate|create|exec|execute)\b", req.question, re.IGNORECASE)
    if blocked_match:
        cmd = blocked_match.group(1).upper()
        logger.warning("[SECURITY] Blocked DDL/EXEC command '%s' in question: %s", cmd, req.question)
        return QueryResponse(
            sql=None,
            explanation="",
            thinking=[f"[SECURITY GUARD] Blocked forbidden keyword '{cmd}' before SQL generation."],
            mode="blocked",
            needs_clarification=True,
            clarification_questions=[
                f"I am not allowed to perform '{cmd}' operations. "
                "For database safety, DROP, ALTER, TRUNCATE, CREATE, and EXEC commands are permanently disabled."
            ],
            output=_output("", action="BLOCKED"),
        )

    # Get schema — needed by all models
    schema = get_schema(req.connection)
    if "error" in schema:
        raise HTTPException(status_code=500, detail=f"Schema error: {schema['error']}")

    # ══════════════════════════════════════════════════════════
    #  AUTO / COMPARE — K-SQL first, OpenRouter only when needed
    # ══════════════════════════════════════════════════════════
    if selected_model in ("auto", "compare"):
        logger.info("[BRANCH] %s", selected_model)
        return _auto_query(req, schema, compare=(selected_model == "compare"))

    # ══════════════════════════════════════════════════════════
    #  KEYWORD ENGINE — 100% rule-based, no AI (+ Multi-Turn Context)
    # ══════════════════════════════════════════════════════════
    if selected_model == "keyword_engine":
        print(">>> BRANCH: keyword_engine")
        logger.info("[BRANCH] keyword_engine")

        session_id = req.session_id or "default"
        effective_question = req.question

        if is_follow_up(req.question, session_id):
            ctx = get_context(session_id)
            if is_chart_only_follow_up(req.question) and ctx.get("last_results"):
                from visualization_engine import detect_chart_type, build_chart_config
                new_chart = detect_chart_type(req.question, ctx["last_sql"], ctx["last_columns"])
                new_config = build_chart_config(new_chart, ctx["last_results"], ctx["last_columns"], ctx["last_sql"])
                save_context(session_id, ctx["last_question"], ctx["last_sql"], ctx["last_results"], ctx["last_columns"], new_chart)
                return QueryResponse(
                    sql=ctx["last_sql"],
                    results=ctx["last_results"],
                    columns=ctx["last_columns"],
                    row_count=len(ctx["last_results"]),
                    explanation=f"Context: Switched chart to {new_chart} using cached results",
                    mode="keyword_engine",
                    chart_type=new_chart,
                    chart_config=new_config,
                    effective_question=f"{ctx['last_question']} ({req.question})",
                    output=_output(ctx["last_sql"]),
                )
            effective_question = merge_follow_up(ctx["last_question"], req.question)

        sql, explanation, confidence, trace = generate_sql_keywords(
            effective_question, schema, req.connection.db_type
        )

        # Catch JOIN requested with fewer than 2 matched tables
        q_l = effective_question.lower()
        if any(t in q_l for t in ("joined with", "join with", "inner join", "left join", "right join", "full join", "full outer join", "along with")) \
                and len(trace.get("tables_seen") or []) < 2:
            return _clarify_response(
                question=effective_question,
                schema=schema,
                error_msg="Missing second table for JOIN",
                mode="keyword_engine",
                failed_sql=sql,
                pipeline_trace=trace,
            )
        
        print(f">>> SQL: {sql}")
        print(f">>> CONFIDENCE: {confidence}")
        logger.info("[KEYWORD] sql=%s confidence=%.2f", sql, confidence)

        reason = _engine_guess_reason(sql, trace)
        if reason:
            return _clarify_response(
                question=effective_question,
                schema=schema,
                error_msg=reason,
                mode="keyword_engine",
                pipeline_trace=trace,
            )

        resp = _run_select(req, sql, f"Keyword Engine: {explanation}",
                           "keyword_engine", trace, schema=schema)
        if not resp.needs_clarification:
            save_context(session_id, effective_question, sql, resp.results, resp.columns, "table")
        return resp

    # ══════════════════════════════════════════════════════════
    #  visualization model (+ Multi-Turn Context)
    # ══════════════════════════════════════════════════════════
    elif selected_model == "viz_engine":
        session_id = req.session_id or "default"
        effective_question = req.question

        if is_follow_up(req.question, session_id):
            ctx = get_context(session_id)
            if is_chart_only_follow_up(req.question) and ctx.get("last_results"):
                from visualization_engine import detect_chart_type, build_chart_config
                new_chart = detect_chart_type(req.question, ctx["last_sql"], ctx["last_columns"])
                new_config = build_chart_config(new_chart, ctx["last_results"], ctx["last_columns"], ctx["last_sql"])
                save_context(session_id, ctx["last_question"], ctx["last_sql"], ctx["last_results"], ctx["last_columns"], new_chart)
                return QueryResponse(
                    sql=ctx["last_sql"],
                    results=ctx["last_results"],
                    columns=ctx["last_columns"],
                    row_count=len(ctx["last_results"]),
                    explanation=f"Context: Switched chart to {new_chart} using cached results",
                    mode="viz_engine",
                    chart_type=new_chart,
                    chart_config=new_config,
                    effective_question=f"{ctx['last_question']} ({req.question})",
                    output=_output(ctx["last_sql"]),
                )
            effective_question = merge_follow_up(ctx["last_question"], req.question)

        sql, explanation, confidence, chart_type, chart_config, trace = generate_sql_with_viz(
            effective_question, schema, req.connection.db_type
        )

        # Catch JOIN requested with fewer than 2 matched tables
        q_l = effective_question.lower()
        if any(t in q_l for t in ("joined with", "join with", "inner join", "left join", "right join", "full join", "full outer join", "along with")) \
                and len(trace.get("tables_seen") or []) < 2:
            return _clarify_response(
                question=effective_question,
                schema=schema,
                error_msg="Missing second table for JOIN",
                mode="keyword_engine",
                failed_sql=sql,
                pipeline_trace=trace,
            )

        reason = _engine_guess_reason(sql, trace)
        if reason:
            return _clarify_response(
                question=effective_question,
                schema=schema,
                error_msg=reason,
                mode="viz_engine",
                pipeline_trace=trace,
            )
        result = execute_query(req.connection, sql)
        if "error" in result:
            return _clarify_response(
                question=effective_question,
                schema=schema,
                error_msg=result["error"],
                mode="viz_engine",
                failed_sql=sql,
                pipeline_trace=trace,
            )
        rows = result["rows"]
        cols = result["columns"]
        from visualization_engine import build_chart_config
        if rows and cols and chart_type != "table":
            chart_config = build_chart_config(chart_type, rows, cols, sql)

        save_context(session_id, effective_question, sql, rows, cols, chart_type)

        return QueryResponse(
            sql=sql, results=rows, columns=cols,
            row_count=result["row_count"],
            explanation=f"Visualization Engine: {explanation}",
            mode="viz_engine", pipeline_trace=trace,
            chart_type=chart_type, chart_config=chart_config,
            effective_question=effective_question,
            output={"execution_action": "EXECUTE_DIRECT", "generated_sql": sql},
        )

    if selected_model == "nlp_engine":
        print("BRANCH → nlp_engine")
        logger.info("[BRANCH] nlp_engine")

        sql, explanation, confidence, trace = rewrite_and_generate(
            req.question, schema, req.connection.db_type
        )
        print(f"SQL: {sql}")

        reason = _engine_guess_reason(sql, trace)
        if reason:
            return _clarify_response(
                question=req.question,
                schema=schema,
                error_msg=reason,
                mode="nlp_engine",
                pipeline_trace=trace,
            )

        return _run_select(req, sql, explanation, "nlp_engine", trace, schema=schema)

    # ══════════════════════════════════════════════════════════
    #  OPENROUTER — cloud AI (default)
    # ══════════════════════════════════════════════════════════
    else:
        print(f">>> BRANCH: openrouter (model={selected_model})")
        logger.info("[BRANCH] openrouter model=%s", selected_model)

        try:
            sql, explanation = generate_sql(
                req.question, schema, req.connection.db_type, req.model
            )
        except Exception as exc:
            return _clarify_response(
                question=req.question,
                schema=schema,
                error_msg=str(exc),
                mode="simple",
            )

        if not sql:
            return _clarify_response(
                question=req.question,
                schema=schema,
                error_msg="OpenRouter could not generate SQL.",
                mode="simple",
            )

        return _run_select(req, sql, explanation, "simple", schema=schema)


# ── Execute SQL directly (Run button) ─────────────────────────

@app.post("/execute-sql")
def api_execute_raw_sql(config: ConnectionConfig, sql: str):
    """
    Called when user clicks Run Query button in frontend.
    Password verification is done in frontend before this call.
    """
    sql_clean = sql.strip().upper()

    # Block dangerous operations permanently
    dangerous = any(sql_clean.startswith(kw)
                    for kw in ["DROP","TRUNCATE","ALTER","CREATE","EXEC"])
    if dangerous:
        raise HTTPException(
            status_code=403,
            detail="DROP, TRUNCATE, ALTER, CREATE are permanently blocked."
        )

    logger.info("Executing raw SQL: %s", sql[:100])
    result = execute_query(config, sql)

    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])

    return {
        "columns":   result.get("columns", []),
        "rows":      result.get("rows", []),
        "row_count": result.get("row_count", 0),
        "sql":       sql,
    }