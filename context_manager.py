# ============================================================
#  context_manager.py — Deterministic Multi-Turn Context Engine
#
#  PURPOSE:
#    Stores the latest query state per session (1 active slot)
#    and merges short follow-up prompts into it before running
#    keyword_sql_engine.py or visualization_engine.py.
#
#  ZERO AI/LLM CALLS — 100% rule-based, offline, deterministic.
#
#  STEPS:
#    STEP 1 — Check if session has prior context & prompt is a follow-up
#    STEP 2 — Detect follow-up type (chart-only vs SQL refinement)
#    STEP 3 — Merge follow-up into last_question (or reuse cached results)
#    STEP 4 — Save updated context back to session store
# ============================================================

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# In-memory session store: { session_id: { ...last query state... } }
CONTEXT_STORE: Dict[str, Dict[str, Any]] = {}

# Block CRUD verbs from ever merging as follow-ups (safety guard)
CRUD_BLOCK_PATTERN = re.compile(
    r"\b(?:insert|update|delete|remove|drop|truncate|alter|modify|change record)\b",
    re.IGNORECASE,
)

# Chart-only follow-up triggers (skips SQL + DB when results are already cached)
CHART_KEYWORDS = [
    "horizontal bar chart", "horizontal bar graph", "horizontal bar", "hbar",
    "stacked bar chart", "stacked bar graph", "stacked bar",
    "grouped bar chart", "grouped bar graph", "grouped bar", "multi bar",
    "multi line chart", "multi line graph", "multi line", "multiple lines",
    "doughnut chart", "doughnut", "donut chart", "donut",
    "polar area chart", "polar area", "polar chart",
    "radar chart", "spider chart", "radar",
    "area chart", "area graph",
    "scatter plot", "scatter chart", "scatter graph", "scatter",
    "bar chart", "bar graph", "column chart",
    "pie chart", "pie graph",
    "line chart", "line graph",
    "as table", "in table", "table only", "no chart",
]

# Pronoun / filler words stripped when merging follow-ups
FILLER_PREFIX_RE = re.compile(
    r"^(?:now|also|then|please|can you|show me|show|make it|change it to|switch it to|switch to|change to|give me)\s+",
    re.IGNORECASE,
)

# Clause patterns used to replace existing clauses cleanly
LIMIT_RE = re.compile(r"\b(?:top|first|limit|limited to|only)\s+(\d+)\b", re.IGNORECASE)
ORDER_BY_RE = re.compile(r"\b(?:order|sort)\s+by\s+\w+(?:\s+(?:asc|desc|ascending|descending))?\b", re.IGNORECASE)
GROUP_BY_RE = re.compile(r"\b(?:grouped\s+by|group\s+by|breakdown\s+by|by|per|each)\s+\w+\b", re.IGNORECASE)
HAVING_RE = re.compile(r"\bhaving\b[^,;]*", re.IGNORECASE)
JOIN_RE = re.compile(r"\b(?:left|right|full|inner)?\s*(?:outer\s+)?join(?:ed)?\s+(?:with\s+)?\w+\b", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(?:in\s+(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|october|oct|november|nov|december|dec)\s+(?:19|20)\d{2}"
    r"|in\s+(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|october|oct|november|nov|december|dec)"
    r"|(?:in|for|only for|year)\s+(?:19|20)\d{2}"
    r"|last\s+month|this\s+month|last\s+year|this\s+year|last\s+week|this\s+week|today|yesterday"
    r"|(?:last|past)\s+\d+\s+days?)\b",
    re.IGNORECASE,
)
DISTINCT_RE = re.compile(r"\b(?:distinct|unique|unique only|no duplicates|remove duplicates)\b", re.IGNORECASE)
ADD_COL_RE = re.compile(r"\b(?:also\s+add|also\s+show|add|include|plus)\s+(.+)$", re.IGNORECASE)


def get_context(session_id: str = "default") -> Optional[Dict[str, Any]]:
    return CONTEXT_STORE.get(session_id)


def clear_context(session_id: str = "default") -> None:
    if session_id in CONTEXT_STORE:
        del CONTEXT_STORE[session_id]
        logger.info("[CONTEXT] Cleared context for session=%s", session_id)


# ============================================================
#  STEP 1 — CHECK IF PROMPT IS A FOLLOW-UP
#  Returns True only if:
#    - Prior context exists for this session
#    - No "from <table>" starts a fresh query
#    - Not a CRUD command (safety guard)
#    - Matches at least one follow-up trigger
# ============================================================
def is_follow_up(question: str, session_id: str = "default") -> bool:
    ctx = CONTEXT_STORE.get(session_id)
    if not ctx or not ctx.get("last_question"):
        return False

    q = question.strip()
    q_lower = q.lower()

    if " from " in q_lower or q_lower.startswith("from "):
        logger.info("[CONTEXT STEP 1 | CHECK] Contains 'from' -> fresh query")
        return False

    if CRUD_BLOCK_PATTERN.search(q_lower):
        logger.info("[CONTEXT STEP 1 | CHECK] CRUD verb detected -> blocked from context merge")
        return False

    triggers_hit = any([
        any(kw in q_lower for kw in CHART_KEYWORDS),
        bool(LIMIT_RE.search(q_lower)),
        bool(ORDER_BY_RE.search(q_lower)),
        bool(GROUP_BY_RE.search(q_lower)),
        bool(HAVING_RE.search(q_lower)),
        bool(JOIN_RE.search(q_lower)),
        bool(DATE_RE.search(q_lower)),
        bool(DISTINCT_RE.search(q_lower)),
        bool(ADD_COL_RE.search(q_lower)),
        q_lower.startswith(("where ", "and ", "only for ", "only where ", "filter by ")),
    ])

    logger.info("[CONTEXT STEP 1 | CHECK] is_follow_up=%s | q='%s'", triggers_hit, q)
    return triggers_hit


# ============================================================
#  STEP 2 — DETECT CHART-ONLY FOLLOW-UP
#  Example: "as pie chart", "make it a line chart"
#  Allows main.py to skip SQL generation & DB execution.
# ============================================================
def is_chart_only_follow_up(question: str) -> bool:
    q_lower = question.lower().strip()
    has_chart_kw = any(kw in q_lower for kw in CHART_KEYWORDS)
    if not has_chart_kw:
        return False

    # Make sure no SQL refinement was also requested in the same sentence
    has_sql_change = any([
        bool(LIMIT_RE.search(q_lower)),
        bool(ORDER_BY_RE.search(q_lower)),
        bool(GROUP_BY_RE.search(q_lower)),
        bool(HAVING_RE.search(q_lower)),
        bool(JOIN_RE.search(q_lower)),
        bool(DATE_RE.search(q_lower)),
        bool(DISTINCT_RE.search(q_lower)),
        bool(ADD_COL_RE.search(q_lower)),
        "where " in q_lower,
        "only for " in q_lower,
    ])

    if not has_sql_change:
        logger.info("[CONTEXT STEP 2 | TYPE] Chart-only follow-up detected")
        return True

    logger.info("[CONTEXT STEP 2 | TYPE] SQL refinement (+ optional chart) detected")
    return False


# ============================================================
#  STEP 3 — MERGE FOLLOW-UP INTO LAST QUESTION
#  Applies deterministic clause replacements/insertions onto
#  last_question so keyword_sql_engine parses it cleanly.
# ============================================================
def merge_follow_up(last_question: str, follow_up: str) -> str:
    merged = last_question.strip()
    fu = FILLER_PREFIX_RE.sub("", follow_up.strip()).strip()
    fu_lower = fu.lower()

    # 3A — DISTINCT
    if DISTINCT_RE.search(fu_lower) and "distinct" not in merged.lower():
        if merged.lower().startswith("show "):
            merged = "show distinct " + merged[5:]
        else:
            merged = "show distinct " + merged
        logger.info("[CONTEXT STEP 3 | MERGE DISTINCT] -> '%s'", merged)
        return merged

    # 3B — LIMIT (replace existing top N or prepend)
    m_lim = LIMIT_RE.search(fu_lower)
    if m_lim:
        new_lim = f"top {m_lim.group(1)}"
        if LIMIT_RE.search(merged):
            merged = LIMIT_RE.sub(new_lim, merged, count=1)
        else:
            merged = f"{new_lim} {merged}"
        logger.info("[CONTEXT STEP 3 | MERGE LIMIT] -> '%s'", merged)
        return merged

    # 3C — ORDER BY (replace existing order by or append)
    m_ord = ORDER_BY_RE.search(fu)
    if m_ord:
        if ORDER_BY_RE.search(merged):
            merged = ORDER_BY_RE.sub(m_ord.group(0), merged, count=1)
        else:
            merged = f"{merged} {m_ord.group(0)}"
        logger.info("[CONTEXT STEP 3 | MERGE ORDER BY] -> '%s'", merged)
        return merged

    # 3D — GROUP BY (replace existing grouped by or append)
    m_grp = GROUP_BY_RE.search(fu)
    if m_grp:
        if GROUP_BY_RE.search(merged):
            merged = GROUP_BY_RE.sub(m_grp.group(0), merged, count=1)
        else:
            merged = f"{merged} {m_grp.group(0)}"
        logger.info("[CONTEXT STEP 3 | MERGE GROUP BY] -> '%s'", merged)
        return merged

    # 3E — HAVING (replace existing having or append)
    m_hav = HAVING_RE.search(fu)
    if m_hav:
        if HAVING_RE.search(merged):
            merged = HAVING_RE.sub(m_hav.group(0), merged, count=1)
        else:
            merged = f"{merged} {m_hav.group(0)}"
        logger.info("[CONTEXT STEP 3 | MERGE HAVING] -> '%s'", merged)
        return merged

    # 3F — JOIN (insert right after "from <table>")
    m_join = JOIN_RE.search(fu)
    if m_join:
        m_from = re.search(r"\bfrom\s+\w+", merged, re.IGNORECASE)
        if m_from:
            idx = m_from.end()
            merged = f"{merged[:idx]} {m_join.group(0)} {merged[idx:]}".strip()
        else:
            merged = f"{merged} {m_join.group(0)}"
        logger.info("[CONTEXT STEP 3 | MERGE JOIN] -> '%s'", merged)
        return merged

    # 3G — DATE RANGE (replace old date phrase or append)
    m_date = DATE_RE.search(fu)
    if m_date:
        date_phrase = m_date.group(0).replace("only for ", "in ")
        if DATE_RE.search(merged):
            merged = DATE_RE.sub(date_phrase, merged, count=1)
        else:
            merged = f"{merged} {date_phrase}"
        logger.info("[CONTEXT STEP 3 | MERGE DATE] -> '%s'", merged)
        return merged

    # 3H — ADD COLUMN / MULTI-AGGREGATE (insert before "from")
    m_add = ADD_COL_RE.search(fu)
    if m_add:
        addition = m_add.group(1).strip()
        m_from = re.search(r"\s+from\s+", merged, re.IGNORECASE)
        if m_from:
            idx = m_from.start()
            merged = f"{merged[:idx]} {addition}{merged[idx:]}"
        else:
            merged = f"{addition} {merged}"
        logger.info("[CONTEXT STEP 3 | MERGE ADD COL/AGG] -> '%s'", merged)
        return merged

    # 3I — WHERE / general filter (append cleanly)
    if fu_lower.startswith(("where ", "and ")):
        merged = f"{merged} {fu}"
    elif fu_lower.startswith(("only for ", "only where ", "filter by ")):
        cleaned = re.sub(r"^(?:only for|only where|filter by)\s+", "", fu, flags=re.IGNORECASE)
        joiner = "and" if " where " in merged.lower() else "where"
        merged = f"{merged} {joiner} {cleaned}"
    else:
        merged = f"{merged} {fu}"

    logger.info("[CONTEXT STEP 3 | MERGE FILTER] -> '%s'", merged)
    return merged


# ============================================================
#  STEP 4 — SAVE UPDATED CONTEXT (1 active slot per session)
# ============================================================
def save_context(
    session_id: str,
    effective_question: str,
    sql: str,
    results: Optional[List[Dict[str, Any]]] = None,
    columns: Optional[List[str]] = None,
    chart_type: str = "table",
) -> None:
    prev = CONTEXT_STORE.get(session_id) or {}
    history = list(prev.get("history", []))
    if prev.get("last_question") and prev["last_question"] != effective_question:
        history.append(prev["last_question"])
        history = history[-10:]  # keep last 10 turns

    CONTEXT_STORE[session_id] = {
        "last_question": effective_question,
        "last_sql": sql,
        "last_results": results or [],
        "last_columns": columns or [],
        "last_chart_type": chart_type,
        "history": history,
    }
    logger.info(
        "[CONTEXT STEP 4 | SAVE] session=%s | q='%s' | rows=%d | chart=%s | history=%d",
        session_id,
        effective_question,
        len(results or []),
        chart_type,
        len(history),
    )

# ============================================================
#  STEP 5 — UNDO / RESET HELPERS
# ============================================================
def is_undo_or_reset(question: str) -> Optional[str]:
    q = (question or "").strip().lower()
    if q in ("undo", "go back", "back", "previous", "previous query"):
        return "undo"
    if any(p in q for p in ("remove filter", "clear filter", "clear where")):
        return "remove_where"
    if any(p in q for p in ("remove limit", "clear limit")):
        return "remove_limit"
    if any(p in q for p in ("remove sort", "clear order", "remove order")):
        return "remove_order"
    return None


def pop_previous_question(session_id: str = "default") -> Optional[str]:
    ctx = CONTEXT_STORE.get(session_id)
    if not ctx or not ctx.get("history"):
        return None
    prev_q = ctx["history"].pop()
    ctx["last_question"] = prev_q
    logger.info("[CONTEXT STEP 5 | UNDO] session=%s -> '%s'", session_id, prev_q)
    return prev_q


def strip_clause(last_question: str, action: str) -> str:
    if action == "remove_where":
        return re.sub(
            r"\s+where\b.*?(?=\s+(?:order|group|grouped|having|top|limit)\b|$)",
            "", last_question, flags=re.IGNORECASE
        ).strip()
    if action == "remove_limit":
        return re.sub(
            r"\s+(?:top|first|limited to)\s+\d+\b",
            "", last_question, flags=re.IGNORECASE
        ).strip()
    if action == "remove_order":
        return re.sub(
            r"\s+order\s+by\s+\w+(?:\s+(?:asc|desc|ascending|descending))?\b",
            "", last_question, flags=re.IGNORECASE
        ).strip()
    return last_question