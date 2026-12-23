# ============================================================
#  diagnostic_agent.py — Hybrid Rule-First + AI Error Diagnosis
#
#  Works seamlessly with:
#    - K-SQL Engine (keyword_sql_engine.py)
#    - Visualization Engine (visualization_engine.py)
#    - Multi-Turn Context Window (context_manager.py)
#
#  ARCHITECTURE (Rule-First, AI-Fallback):
#    STEP 1 — Check empty schema
#    STEP 2 — Deterministic Rule Checks (instant, offline, zero API)
#             2A: Table not found / no table matched
#             2B: Ambiguous column across joined tables
#             2C: Invalid / misspelled column (checks other tables too)
#             2D: Engine emitted 'None' column
#             2E: GROUP BY / aggregate error
#             2F: Aggregate on text/varchar OR data type mismatch ───
#             2G: JOIN requested, but fewer than 2 tables matched ───
#    STEP 3 — AI Fallback (only if rules could not diagnose the error)
#    STEP 4 — Safe Offline Fallback (if AI is down or rate-limited)
# ============================================================

import os
import re
import json
import logging
import requests
from typing import Any, Dict, List, Optional, Tuple

try:
    import rapidfuzz
except Exception:
    rapidfuzz = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ============================================================
#  OPTIONAL AI FALLBACK SETTINGS
#  Only called when Step 2 (rule-based checks) cannot diagnose.
# ============================================================
DIAG_API_KEY  = os.getenv("DIAG_API_KEY", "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")
DIAG_PROVIDER = "openai"
DIAG_API_URL  = "https://openrouter.ai/api/v1/chat/completions"
DIAG_MODEL    = "openrouter/free"  # auto-routes to an available free model

DIAGNOSTIC_INSTRUCTIONS = """You are the Diagnostic Agent of a natural-language-to-SQL assistant.
Work out what went wrong using the real DATABASE SCHEMA and ask a short, specific clarification question.
RULES:
- Use ONLY table and column names that exist in the schema.
- Put every table or column name in single quotes, exactly as in the schema.
- Plain English, no raw DB error, no SQL. Keep each question under 40 words.
Respond ONLY with JSON:
{"issue": "<3-8 words naming the problem>", "questions": ["<question 1>", "<optional question 2>"]}"""


# ============================================================
#  SCHEMA & FUZZY HELPERS
# ============================================================

def _real_tables(schema: Dict[str, Any]) -> List[str]:
    return [
        t for t, info in (schema.get("tables") or {}).items()
        if not info.get("is_system_users")
    ]


def _table_columns(schema: Dict[str, Any], table: str) -> List[Dict[str, Any]]:
    return (schema.get("tables") or {}).get(table, {}).get("columns", [])


def _closest(word: str, candidates: List[str], limit: int = 3, min_score: int = 55) -> List[str]:
    if not word or not candidates:
        return []
    if rapidfuzz is None:
        wl = word.lower()
        return [c for c in candidates if wl in c.lower() or c.lower() in wl][:limit]
    scored = []
    for c in candidates:
        score = rapidfuzz.fuzz.ratio(word.lower(), c.lower())
        if score >= min_score:
            scored.append((score, c))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:limit]]


def _schema_for_ai(schema: Dict[str, Any], limit: int = 6000) -> str:
    lines: List[str] = []
    for tname, tinfo in (schema.get("tables") or {}).items():
        cols = ", ".join(f"{c.get('name')} {c.get('type', '')}" for c in tinfo.get("columns", []))
        sysnote = "  [system table]" if tinfo.get("is_system_users") else ""
        lines.append(f"{tname}({cols}){sysnote}")
        for fk in tinfo.get("foreign_keys", []):
            lines.append(f"  FK {tname}.{fk['column']} -> {fk['references_table']}.{fk['references_column']}")
    text = "\n".join(lines)
    return text[:limit] + ("\n...(truncated)" if len(text) > limit else "")


def _parse_ai_reply(raw: str) -> Tuple[str, List[str]]:
    raw = re.sub(r"```(?:json)?", "", raw or "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            qs = [str(q).strip() for q in data.get("questions", []) if str(q).strip()]
            if qs:
                return str(data.get("issue", "")).strip(), qs
        except Exception:
            pass
    qs = [
        re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        for line in raw.split("\n")
        if line.strip().endswith("?")
    ]
    return "", qs


def _call_diag_api(system_prompt: str, user_prompt: str) -> str:
    if not DIAG_API_KEY:
        raise RuntimeError("DIAG_API_KEY is empty")
    resp = requests.post(
        DIAG_API_URL,
        headers={
            "Authorization": f"Bearer {DIAG_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "SQL Assistant Diagnostics",
        },
        json={
            "model": DIAG_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 300,
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"API error: {data['error']}")
    return data["choices"][0]["message"]["content"]


# ============================================================
#  STEP 2 — DETERMINISTIC RULE-BASED DIAGNOSIS (instant, offline)
# ============================================================

def _rule_based_diagnose(
    question: str,
    schema: Dict[str, Any],
    error_msg: str,
    failed_sql: Optional[str],
    trace: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], List[str]]:
    """
    Returns (issue_label, [clarification_questions]) if a rule matches,
    or (None, []) to escalate to Step 3 (AI fallback).
    """
    err_l = (error_msg or "").lower()
    real_tables = _real_tables(schema)
    tables_seen = (trace or {}).get("tables_seen") or []
    all_cols_map: Dict[str, List[str]] = {}
    for t in real_tables:
        for c in _table_columns(schema, t):
            all_cols_map.setdefault(c["name"].lower(), []).append(t)

    # ── 2A: Table not found / no table matched ────────────────
    if "no table" in err_l or "invalid object name" in err_l or "does not exist" in err_l or "no such table" in err_l:
        words = [w for w in re.findall(r"\w+", question) if len(w) >= 3]
        suggestions = []
        for w in words:
            for match in _closest(w, real_tables, limit=2, min_score=60):
                if match not in suggestions:
                    suggestions.append(match)
        if suggestions:
            opts = ", ".join(f"'{t}'" for t in suggestions[:3])
            logger.info("[DIAG STEP 2A | RULE] Table not found -> suggest %s", opts)
            return "Table not found", [
                f"I could not find that table in the database. Did you mean {opts}?"
            ]
        all_list = ", ".join(f"'{t}'" for t in real_tables[:6])
        logger.info("[DIAG STEP 2A | RULE] No table matched -> list real tables")
        return "Table not specified", [
            f"I could not tell which table to query. Available tables are: {all_list}. Which table would you like to use?"
        ]

    # ── 2B: Ambiguous column across joined tables ─────────────
    m_amb = re.search(r"ambiguous column(?: name)?\s*['\"]?(\w+)['\"]?", err_l)
    if m_amb:
        col = m_amb.group(1)
        holders = all_cols_map.get(col.lower(), [])
        tbl_list = ", ".join(f"'{t}'" for t in holders) if holders else "multiple tables"
        logger.info("[DIAG STEP 2B | RULE] Ambiguous column '%s' in %s", col, tbl_list)
        return "Ambiguous column", [
            f"The column '{col}' exists in {tbl_list}. Which table should I take '{col}' from?"
        ]

    # ── 2C: Invalid / misspelled column ───────────────────────
    m_col = re.search(r"(?:invalid column name|unknown column|no such column)\s*['\"]?(\w+)['\"]?", err_l)
    if m_col:
        bad_col = m_col.group(1)
        active_tbl = tables_seen[0] if tables_seen else (real_tables[0] if real_tables else None)
        if bad_col.lower() in all_cols_map:
            other_tbls = ", ".join(f"'{t}'" for t in all_cols_map[bad_col.lower()])
            logger.info("[DIAG STEP 2C | RULE] Column '%s' found in other table(s): %s", bad_col, other_tbls)
            return "Column in different table", [
                f"'{bad_col}' is not in '{active_tbl}', but it exists in {other_tbls}. Would you like to query {other_tbls} instead?"
            ]
        if active_tbl:
            tbl_cols = [c["name"] for c in _table_columns(schema, active_tbl)]
            close = _closest(bad_col, tbl_cols, limit=3, min_score=55)
            if close:
                opts = ", ".join(f"'{c}'" for c in close)
                logger.info("[DIAG STEP 2C | RULE] Column '%s' typo -> suggest %s", bad_col, opts)
                return "Column not found", [
                    f"The column '{bad_col}' does not exist in '{active_tbl}'. Did you mean {opts}?"
                ]
            sample_cols = ", ".join(f"'{c}'" for c in tbl_cols[:6])
            return "Column not found", [
                f"The column '{bad_col}' does not exist in '{active_tbl}'. Available columns include: {sample_cols}. Which one did you mean?"
            ]

    # ── 2D: Engine emitted 'None' column ──────────────────────
    if "unknown column 'none'" in err_l or (failed_sql and re.search(r"\bNone\b", failed_sql)):
        active_tbl = tables_seen[0] if tables_seen else None
        if active_tbl:
            num_cols = [
                c["name"] for c in _table_columns(schema, active_tbl)
                if any(t in (c.get("type") or "").upper() for t in ("INT", "DECIMAL", "NUMERIC", "FLOAT", "MONEY", "DOUBLE", "REAL"))
            ]
            cols_hint = ", ".join(f"'{c}'" for c in (num_cols or [c["name"] for c in _table_columns(schema, active_tbl)])[:5])
            logger.info("[DIAG STEP 2D | RULE] Missing target column in '%s'", active_tbl)
            return "Missing target column", [
                f"I could not tell which column to calculate on in '{active_tbl}'. Available options include: {cols_hint}. Which column do you want?"
            ]

    # ── 2E: GROUP BY / aggregate error ────────────────────────
    if "group by" in err_l or "aggregate function" in err_l:
        active_tbl = tables_seen[0] if tables_seen else None
        if active_tbl:
            cols_hint = ", ".join(f"'{c['name']}'" for c in _table_columns(schema, active_tbl)[:6])
            logger.info("[DIAG STEP 2E | RULE] GROUP BY / aggregate mismatch on '%s'", active_tbl)
            return "GROUP BY mismatch", [
                f"Your query mixes grouped and ungrouped columns in '{active_tbl}'. Which column would you like to group by (for example: {cols_hint})?"
            ]
    '''
    # ── 2F: Data type / conversion error ──────────────────────
    if any(k in err_l for k in ("conversion failed", "data type", "invalid input syntax", "operand data type")):
        logger.info("[DIAG STEP 2F | RULE] Data type mismatch")
        return "Data type mismatch", [
            "A value in your filter does not match the column data type. Please use a plain number for numeric columns or YYYY-MM-DD for dates."
        ]
    '''
    # ── 2F: Aggregate on text/varchar OR data type mismatch ───
    if any(k in err_l for k in (
        "invalid for sum", "invalid for average", "invalid for avg",
        "is invalid for sum", "operand data type varchar is invalid",
        "conversion failed", "data type", "invalid input syntax", "operand data type"
    )):
        if failed_sql and re.search(r"\b(SUM|AVG)\s*\(\s*(\w+)\s*\)", failed_sql, re.IGNORECASE):
            m_agg = re.search(r"\b(SUM|AVG)\s*\(\s*(\w+)\s*\)", failed_sql, re.IGNORECASE)
            agg_func, agg_col = m_agg.group(1).upper(), m_agg.group(2)
            active_tbl = tables_seen[0] if tables_seen else None
            num_cols = []
            if active_tbl:
                num_cols = [
                    c["name"] for c in _table_columns(schema, active_tbl)
                    if any(t in (c.get("type") or "").upper() for t in ("INT", "DECIMAL", "NUMERIC", "FLOAT", "MONEY", "DOUBLE", "REAL"))
                ]
            hint = ", ".join(f"'{c}'" for c in num_cols[:5]) if num_cols else "a numeric column"
            logger.info("[DIAG STEP 2F | RULE] %s on non-numeric column '%s'", agg_func, agg_col)
            return "Aggregate on text column", [
                f"Cannot apply {agg_func} to '{agg_col}' because it is text (varchar), not a number. "
                f"Use COUNT for text columns, or choose a numeric column such as: {hint}."
            ]

        logger.info("[DIAG STEP 2F | RULE] Data type mismatch")
        return "Data type mismatch", [
            "A value in your filter does not match the column data type. "
            "Please use a plain number for numeric columns or YYYY-MM-DD for dates."
        ]

    # ── 2G: JOIN requested, but fewer than 2 tables matched ───
    q_l = (question or "").lower()
    join_triggers = ("joined with", "join with", "inner join", "left join", "right join", "full join", "full outer join", "along with")
    if any(t in q_l for t in join_triggers) and len(tables_seen) < 2:
        matched_str = f"'{tables_seen[0]}'" if len(tables_seen) == 1 else "no tables"
        other_tables = [t for t in real_tables if t not in tables_seen]
        hint = ", ".join(f"'{t}'" for t in other_tables[:5]) if other_tables else ", ".join(f"'{t}'" for t in real_tables[:5])
        logger.info("[DIAG STEP 2G | RULE] JOIN requested but only %d table(s) matched: %s", len(tables_seen), tables_seen)
        return "Missing join table", [
            f"You asked to join tables, but I only recognized {matched_str}. "
            f"Which second table would you like to join with (available: {hint})?"
        ]    
    
    return None, []

    

# ============================================================
#  MAIN ENTRY POINT — called by main.py
# ============================================================

def diagnose_query_failure(
    question: str,
    schema: Dict[str, Any],
    error_msg: str = "",
    failed_sql: Optional[str] = None,
    trace: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[str]]:
    """
    Hybrid diagnosis:
      STEP 1 — Validate schema
      STEP 2 — Instant rule-based checks (offline, deterministic)
      STEP 3 — AI fallback for unknown/complex errors
      STEP 4 — Safe offline fallback if AI is unavailable
    """
    thinking: List[str] = [f"Diagnostic Agent triggered for question: '{question}'"]
    thinking.append(f"Captured error: {error_msg}" if error_msg else "No SQL could be generated.")
    if failed_sql:
        thinking.append(f"Inspecting failed SQL: {failed_sql}")

    # STEP 1 — Schema check
    real_tables = _real_tables(schema or {})
    if not real_tables:
        logger.info("[DIAG STEP 1 | SCHEMA] 0 tables found")
        thinking.append("Schema contains 0 tables.")
        return ["Your connected database has no tables yet. Please check that you selected the right database."], thinking

    # STEP 2 — Rule-based diagnosis (instant, offline)
    issue, rule_questions = _rule_based_diagnose(question, schema, error_msg, failed_sql, trace)
    if rule_questions:
        thinking.append(f"Rule-based check diagnosed: {issue}")
        return rule_questions, thinking

    # STEP 3 — AI fallback (only for rare/unrecognized errors)
    logger.info("[DIAG STEP 3 | AI FALLBACK] No rule matched — escalating to AI")
    tables_seen = (trace or {}).get("tables_seen") or []
    user_prompt = (
        f"DATABASE SCHEMA:\n{_schema_for_ai(schema)}\n\n"
        f"USER QUESTION: {question}\n"
        f"TABLES RECOGNIZED: {', '.join(tables_seen) if tables_seen else '(none)'}\n"
        f"FAILED SQL: {failed_sql or '(none generated)'}\n"
        f"ERROR: {error_msg or '(no SQL could be generated)'}"
    )
    try:
        raw = _call_diag_api(DIAGNOSTIC_INSTRUCTIONS, user_prompt)
        ai_issue, ai_questions = _parse_ai_reply(raw)
        ai_questions = [q[:300] for q in ai_questions][:2]
        if ai_questions:
            thinking.append("Rules did not match; escalated to AI for diagnosis.")
            if ai_issue:
                thinking.append(f"AI diagnosed: {ai_issue}")
            return ai_questions, thinking
    except Exception as exc:
        logger.warning("[DIAG STEP 3 | AI FALLBACK FAILED] %s", exc)
        thinking.append(f"AI fallback unavailable ({type(exc).__name__}).")

    # STEP 4 — Safe offline fallback with real table list
    tbl_hint = ", ".join(f"'{t}'" for t in real_tables[:6])
    return [
        f"I could not run that query. Please check your table and column names (available tables: {tbl_hint}) and try again."
    ], thinking