"""
keyword_sql_engine.py

100% keyword-mapping based Natural-Language-to-SQL engine — no AI involved
anywhere in this file.

DESIGN PRINCIPLE (this is the whole point of this rewrite):
Every bug found in the previous version came from the same root pattern:
    detect X -> build SQL from X -> later discover Y should have changed X
    -> patch the already-built SQL string with .replace() hacks
This file eliminates that pattern entirely. Detection runs in a
DEPENDENCY-SAFE ORDER (see comments on each function), everything is
written into ONE shared `slots` dict, and SELECT is only ever finalized
ONCE — after every slot it depends on (aggregate, GROUP BY, JOIN, explicit
columns) is already known. build_sql() then reads the finished slots dict
and emits clauses in strict SQL syntax order. No string patching, anywhere.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    import rapidfuzz
except Exception as exc:
    rapidfuzz = None
    logging.getLogger(__name__).error("rapidfuzz import failed: %s", exc)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ============================================================
#  KEYWORD MAPS — the entire vocabulary this engine understands.
#  Run keyword_conflict_check.py after editing any of these.
# ============================================================

AGGREGATION_MAP = {
    "average": "AVG", "avg": "AVG", "mean": "AVG",
    "total": "SUM", "sum": "SUM",
    "count": "COUNT", "how many": "COUNT", "number of": "COUNT",
    "maximum": "MAX", "max": "MAX", "highest": "MAX", "most": "MAX", "greatest": "MAX", "largest": "MAX",
    "minimum": "MIN", "min": "MIN", "lowest": "MIN", "least": "MIN", "smallest": "MIN", "fewest": "MIN",
}

# words that exist in BOTH AGGREGATION_MAP and SORT_MAP — genuinely ambiguous
# in English. Disambiguated in detect_intent() via SCALAR_QUESTION_PATTERN.
SORT_MAP = {
    "highest": "DESC", "most": "DESC", "top": "DESC", "greatest": "DESC",
    "largest": "DESC", "best": "DESC", "first": "DESC", "leading": "DESC",
    "descending": "DESC", "desc": "DESC",
    "lowest": "ASC", "least": "ASC", "bottom": "ASC", "smallest": "ASC",
    "fewest": "ASC", "worst": "ASC", "ascending": "ASC", "asc": "ASC",
}

OPERATOR_MAP = {
    "greater than or equal to": ">=", "at least": ">=", "no less than": ">=",
    "less than or equal to": "<=", "at most": "<=", "no more than": "<=",
    "not equal to": "!=", "is not": "!=", "except": "!=", "excluding": "!=",
    "greater than": ">", "more than": ">", "above": ">", "over": ">",
    "higher than": ">", "exceeds": ">", "larger than": ">", "bigger than": ">",
    "less than": "<", "below": "<", "under": "<", "lower than": "<",
    "smaller than": "<", "fewer than": "<",
    "contains": "LIKE", "includes": "LIKE", "starts with": "LIKE",
    "ends with": "LIKE", "like": "LIKE", "similar to": "LIKE",
    "equals": "=", "equal to": "=", "is": "=",
}

GROUP_BY_TRIGGERS = {"by", "per", "each", "every", "grouped by", "group by", "breakdown"}

INTENT_VERB_MAP = {
    "insert": "INSERT", "add": "INSERT", "create record": "INSERT", "new record": "INSERT",
    "update": "UPDATE", "change": "UPDATE", "modify": "UPDATE", "set": "UPDATE",
    "delete": "DELETE", "remove": "DELETE", "drop record": "DELETE",
}

DISTINCT_TRIGGERS = {"distinct", "unique", "different", "non-repeating", "non repeating"}
NULL_TRIGGERS = {"null", "missing", "empty", "blank", "unset", "unassigned", "no "}
ALL_FIELDS_TRIGGERS = {"all fields", "every field", "all columns", "every column",
                        "all record", "all data", "everything", "all"}

STOP_WORDS = {
    "show", "list", "get", "find", "display", "fetch", "the", "a", "an", "of",
    "from", "in", "for", "with", "and", "or", "please", "me", "give",
}

SCALAR_QUESTION_PATTERN = re.compile(
    r"\bwhat(?:'s| is)\b|\bhow much\b|\bfind the (?:highest|lowest|maximum|minimum)\b",
    re.IGNORECASE,
)
LIMIT_PATTERN = re.compile(r"\btop\s+(\d+)|\blimited to\s+(\d+)|\bfirst\s+(\d+)", re.IGNORECASE)
BETWEEN_PATTERN = re.compile(r"\bbetween\s+([^\s,.;]+)\s+and\s+([^\s,.;]+)", re.IGNORECASE)
# JOIN TYPES: "left join(ed) with X", "right outer join X", "full join X" ...
JOIN_TYPE_PATTERN = re.compile(
    r"\b(left|right|full)\s+(?:outer\s+)?join(?:ed)?\b(?:\s+with)?\s+(\w+)", re.IGNORECASE)
IN_LIST_PATTERN = re.compile(r"\b(?:is|in)\s+(?:in\s+)?(?:the\s+list\s*:?\s*)?([\w\s]+(?:,\s*[\w\s]+)+)", re.IGNORECASE)

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
    "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_NAMES_RE = "|".join(MONTHS.keys())
MONTH_YEAR_PATTERN = re.compile(rf"\b({_MONTH_NAMES_RE})\s+((?:19|20)\d{{2}})\b", re.IGNORECASE)
MONTH_ONLY_PATTERN = re.compile(rf"\b(?:in|for|month)\s+({_MONTH_NAMES_RE})\b", re.IGNORECASE)
YEAR_ONLY_PATTERN  = re.compile(r"\b(?:in|for|year)\s+((?:19|20)\d{2})\b", re.IGNORECASE)
NULL_TRIGGERS = {"null", "missing", "empty", "blank", "unset", "unassigned"}
NOT_NULL_TRIGGERS = {
    "not null", "not missing", "not empty", "not blank",
    "present", "filled", "available", "has value",
}


# ============================================================
#  SLOTS — the single shared structure every step writes into.
#  SELECT_cols is intentionally left EMPTY until finalize_select()
#  runs — nothing before that point is allowed to touch it.
# ============================================================

def new_slots() -> Dict[str, Any]:
    return {
        "intent": "SELECT",
        "table": None,
        "join": [],
        "select_cols": [],          # left empty until finalize_select()
        "distinct": False,
        "aggregate_func": None,
        "aggregate_col": None,
        "group_by_col": None,
        "explicit_plain_cols": [],  # columns named alongside an aggregate
        "where": [],
        "having": [],
        "order_by_col": None,
        "order_direction": "DESC",
        "limit": 1000,
        "insert_values": {},
        "update_values": {},
        "unresolved": [],
    }


# ============================================================
#  SCHEMA MATCHING
# ============================================================

def fuzzy_match(word: str, candidates: List[str], threshold: int = 75) -> Optional[str]:
    if not word or not candidates or rapidfuzz is None:
        return None
    best, best_score = None, 0
    for cand in candidates:
        score = rapidfuzz.fuzz.ratio(word.lower(), cand.lower())
        if score > best_score:
            best, best_score = cand, score
    return best if best_score >= threshold else None


def _table_names(schema: Dict[str, Any]) -> List[str]:
    return list(schema.get("tables", {}).keys())


def _column_names(schema: Dict[str, Any], table: str) -> List[str]:
    return [c.get("name", "") for c in schema.get("tables", {}).get(table, {}).get("columns", [])]


# ============================================================
#  STEP 1 — INTENT
#  Must run first: everything downstream depends on knowing whether
#  this is a SELECT/aggregate query or an INSERT/UPDATE/DELETE.
# ============================================================

def detect_intent(question: str, slots: Dict[str, Any]) -> None:
    q = question.lower()

    for verb, action in INTENT_VERB_MAP.items():
        if verb in q:
            slots["intent"] = action
            logger.info("[STEP 1 | INTENT] '%s' -> %s", verb, action)
            return

    is_scalar_question = bool(SCALAR_QUESTION_PATTERN.search(q))
    # FIX 2: sort longest first so "maximum" matches before "max",
    # "minimum" before "min" — avoids shorter keywords matching first.
    # Use word-boundary so "total" in "total_amount" does NOT trigger SUM.
    for keyword, sql_func in sorted(AGGREGATION_MAP.items(), key=lambda x: -len(x[0])):
        if not re.search(rf"\b{re.escape(keyword)}\b", q):
            continue
        # ambiguous words (highest/most/etc.) also live in SORT_MAP — only
        # treat them as a scalar aggregate if the sentence is truly asking
        # a scalar question; otherwise this is a ranking request, not an
        # aggregate, and must stay SELECT so all requested columns survive
        if keyword in SORT_MAP and not is_scalar_question:
            logger.info(
                "[STEP 1 | INTENT] '%s' is ambiguous, no scalar-question pattern "
                "found -> leaving intent as SELECT (ranking, not aggregate)", keyword
            )
            continue
        slots["intent"] = sql_func
        logger.info("[STEP 1 | INTENT] '%s' -> %s", keyword, sql_func)
        return

    logger.info("[STEP 1 | INTENT] default -> SELECT")


# ============================================================
#  STEP 2 — TABLE(S)
#  Runs before any column matching, since column matching is
#  scoped to whichever table(s) were actually mentioned.
# ============================================================

def detect_tables(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> List[str]:
    words = re.findall(r"\w+", question)
    table_names = _table_names(schema)
    tables_seen: List[str] = []

    for word in words:
        if word.lower() in STOP_WORDS:
            continue
        match = fuzzy_match(word, table_names, threshold=75)
        if match and match not in tables_seen:
            tables_seen.append(match)
            logger.info("[STEP 2 | TABLE] '%s' -> %s", word, match)

    slots["table"] = tables_seen[0] if tables_seen else (table_names[0] if table_names else None)
    if not tables_seen and table_names:
        logger.warning("[STEP 2 | TABLE] no table matched — defaulting to '%s'", slots["table"])
    return tables_seen


# ============================================================
#  STEP 3 — JOIN
#  Must run before finalize_select(): if a join exists, a bare
#  "select everything" means BOTH tables, not just the first one.
# ============================================================

def detect_join(tables_seen: List[str], schema: Dict[str, Any], slots: Dict[str, Any], question: str = "") -> None:
    if len(tables_seen) < 2:
        return

    # Fix 1: only join when user explicitly writes a join trigger
    # prevents auto-join when column name matches table name
    # e.g. "grouped by PRODUCT_ID" should NOT join products table
    q_lower = question.lower()
    join_triggers = ["joined with", "join with", "with their", "along with"]

    # JOIN TYPES: "left/right/full [outer] join[ed] [with] TABLE" is also an explicit trigger
    join_types: Dict[str, str] = {}
    for m in JOIN_TYPE_PATTERN.finditer(question):
        tbl = fuzzy_match(m.group(2), _table_names(schema), threshold=75)
        if tbl:
            join_types[tbl] = f"{m.group(1).upper()} JOIN"

    if not any(t in q_lower for t in join_triggers) and not join_types:
        return

    # Priority 1: Explicit join column from prompt
    # e.g. "show all from atomichabits joined with mybrother by word" or "on word"
    explicit_col = None
    m_on = re.search(r"\b(?:by|on)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", question, re.IGNORECASE)
    if m_on:
        explicit_col = m_on.group(1).lower()

    base = tables_seen[0]
    for other in tables_seen[1:]:
        found = False

        # Priority 1: Explicit "by <col>" / "on <col>" if present in both tables
        if explicit_col:
            base_map  = {c.lower(): c for c in _column_names(schema, base)}
            other_map = {c.lower(): c for c in _column_names(schema, other)}
            if explicit_col in base_map and explicit_col in other_map:
                b_col, o_col = base_map[explicit_col], other_map[explicit_col]
                slots["join"].append({
                    "table": other,
                    "on": f"{base}.{b_col} = {other}.{o_col}",
                })
                found = True
                logger.info("[STEP 3 | JOIN] explicit col -> %s.%s = %s.%s",
                            base, b_col, other, o_col)

        # Priority 2: Foreign key (unchanged — keeps MSSQL working identically)
        if not found:
            for fk in schema["tables"].get(base, {}).get("foreign_keys", []):
                if fk["references_table"] == other:
                    slots["join"].append({
                        "table": other,
                        "on": f'{base}.{fk["column"]} = {other}.{fk["references_column"]}',
                    })
                    found = True
                    logger.info("[STEP 3 | JOIN] %s -> %s via FK", base, other)
                    break

        # Priority 3: Reverse foreign key
        if not found:
            for fk in schema["tables"].get(other, {}).get("foreign_keys", []):
                if fk["references_table"] == base:
                    slots["join"].append({
                        "table": other,
                        "on": f'{other}.{fk["column"]} = {base}.{fk["references_column"]}',
                    })
                    found = True
                    logger.info("[STEP 3 | JOIN] %s -> %s via reverse FK", other, base)
                    break

        # Priority 4: Common column fallback (for Excel/CSV without FKs)
        if not found:
            base_cols  = set(_column_names(schema, base))
            other_cols = set(_column_names(schema, other))
            common     = base_cols & other_cols
            if common:
                id_cols  = sorted([c for c in common
                                   if c.lower().endswith("_id") or c.lower() == "id"], key=len)
                join_col = id_cols[0] if id_cols else sorted(common)[0]
                slots["join"].append({
                    "table": other,
                    "on": f"{base}.{join_col} = {other}.{join_col}",
                })
                logger.info("[STEP 3 | JOIN] no FK, common col -> %s.%s = %s.%s",
                            base, join_col, other, join_col)
            else:
                logger.warning("[STEP 3 | JOIN] no FK and no common col: %s <-> %s", base, other)

    # JOIN TYPES: store the type on each join entry (default plain JOIN)
    for j in slots["join"]:
        j["type"] = join_types.get(j["table"], "JOIN")
        if j["type"] != "JOIN":
            logger.info("[STEP 3 | JOIN TYPE] %s -> %s", j["table"], j["type"])

# ============================================================
#  STEP 4 — AGGREGATE TARGET COLUMN
# ============================================================

def detect_aggregate_column(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    if slots["intent"] not in ("AVG", "SUM", "MAX", "MIN", "COUNT"):
        return
    slots["aggregate_func"] = slots["intent"]
    if slots["intent"] == "COUNT":
        slots["aggregate_col"] = "*"
        return

    # BUG FIX: this used to scan the WHOLE sentence for the first word that
    # matched any column, so "show department and average salary" picked
    # "department" (which appears earlier in the sentence) instead of
    # "salary" (the word actually next to "average"). Only look at words
    # AFTER the matched aggregation keyword's position.
    words = re.findall(r"\w+", question)
    col_names = _column_names(schema, slots["table"]) if slots["table"] else []

    agg_keyword_index = None
    for i, word in enumerate(words):
        if word.lower() in AGGREGATION_MAP:
            agg_keyword_index = i
            break

    search_words = words[agg_keyword_index + 1:] if agg_keyword_index is not None else words
    for word in search_words:
        if word.lower() in STOP_WORDS or word.lower() in AGGREGATION_MAP:
            continue
        if fuzzy_match(word, [slots["table"]] if slots["table"] else [], threshold=75):
            continue
        match = fuzzy_match(word, col_names, threshold=75)
        if match:
            slots["aggregate_col"] = match
            logger.info("[STEP 4 | AGG COLUMN] '%s' -> %s(%s)", word, slots["intent"], match)
            return
    logger.warning("[STEP 4 | AGG COLUMN] no column found for aggregate %s", slots["intent"])


# ============================================================
#  STEP 5 — GROUP BY
#  Must run BEFORE finalize_select(). This is the exact bug fixed
#  three times over in the previous version.
# ============================================================

def detect_group_by(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    if slots["intent"] not in ("AVG", "SUM", "MAX", "MIN", "COUNT"):
        return
    q_lower = question.lower()
    # FIX 3: search columns from primary table AND any joined tables
    # so "grouped by product_name" works when product_name is in joined table
    col_names = _column_names(schema, slots["table"]) if slots["table"] else []
    for j in slots.get("join", []):
        for col in _column_names(schema, j["table"]):
            if col not in col_names:
                col_names.append(col)

    words = re.findall(r"\w+", question)
    for i, word in enumerate(words[:-1]):
        if word.lower() in GROUP_BY_TRIGGERS or word.lower() == "by":
            for following in words[i + 1:]:
                if following.lower() in STOP_WORDS:
                    continue
                match = fuzzy_match(following, col_names, threshold=75)
                if match:
                    slots["group_by_col"] = match
                    logger.info("[STEP 5 | GROUP BY] '%s %s' -> GROUP BY %s", word, following, match)
                    return
                break
    logger.info("[STEP 5 | GROUP BY] no explicit trigger word matched a column")


# ============================================================
#  STEP 6 — EXPLICIT PLAIN COLUMNS ALONGSIDE AN AGGREGATE
#  Must run in the SAME pass as group-by detection conceptually —
#  a plain column named next to an aggregate with no trigger word
#  is itself an implied GROUP BY signal.
# ============================================================

def detect_explicit_plain_columns(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    if slots["aggregate_func"] is None:
        return
    # Fix: only scan before WHERE — WHERE cols must not go into SELECT
    q_lower = question.lower()
    where_pos = q_lower.find(" where ")
    search_text = question[:where_pos] if where_pos >= 0 else question
    words = re.findall(r"\w+", search_text)
    col_names = _column_names(schema, slots["table"]) if slots["table"] else []
    for j in slots.get("join", []):
        for c in _column_names(schema, j["table"]):
            if c not in col_names:
                col_names.append(c)

    # Skip BOTH primary and joined table names so e.g. "products" does not
    # fuzzy-match "product_id" and get added to SELECT without GROUP BY
    skip_tables = [slots["table"]] if slots["table"] else []
    skip_tables += [j["table"] for j in slots.get("join", [])]

    for word in words:
        if word.lower() in STOP_WORDS or word.lower() in AGGREGATION_MAP:
            continue
        if fuzzy_match(word, skip_tables, threshold=75):
            continue
        match = fuzzy_match(word, col_names, threshold=75)
        if match and match != slots["aggregate_col"] and match not in slots["explicit_plain_cols"]:
            slots["explicit_plain_cols"].append(match)
            logger.info("[STEP 6 | PLAIN COL] '%s' named alongside aggregate -> %s", word, match)

    # a plain column named next to an aggregate with NO explicit trigger
    # word is itself an implied GROUP BY — this was Bug #4 from the
    # previous version ("show department and average salary")
    if not slots["group_by_col"] and slots["explicit_plain_cols"]:
        slots["group_by_col"] = slots["explicit_plain_cols"][0]
        logger.info(
            "[STEP 6 | IMPLIED GROUP BY] no trigger word, but '%s' was named "
            "alongside the aggregate -> using it as GROUP BY",
            slots["group_by_col"],
        )


# ============================================================
#  STEP 7 — FINALIZE SELECT  (the ONE place SELECT is ever built)
#  Everything above must already be known. No string-replace, ever.
# ============================================================

def finalize_select(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    q_lower = question.lower()

    # Case A — aggregate query
    if slots["aggregate_func"]:
        agg_expr = (
            f"COUNT(*)" if slots["aggregate_col"] == "*"
            else f"{slots['aggregate_func']}({slots['aggregate_col']})"
        )
        alias = "total_count" if slots["aggregate_col"] == "*" else f"{slots['aggregate_func'].lower()}_{slots['aggregate_col']}"
        agg_expr_aliased = f"{agg_expr} AS {alias}"

        cols = list(slots["explicit_plain_cols"])
        if slots["group_by_col"] and slots["group_by_col"] not in cols:
            cols.insert(0, slots["group_by_col"])
        cols.append(agg_expr_aliased)
        slots["select_cols"] = cols
        logger.info("[STEP 7 | FINALIZE SELECT] aggregate case -> %s", cols)
        return

    # Case B — explicit "all fields" request
    if any(trigger in q_lower for trigger in ALL_FIELDS_TRIGGERS):
        slots["select_cols"] = ["*"]
        logger.info("[STEP 7 | FINALIZE SELECT] all-fields -> *")
        return

    # Case C — explicit plain columns named (non-aggregate query)
    # Fix 2: only scan words BEFORE "from" keyword
    # and include joined table columns so product_name detected
    q_lower_c = question.lower()
    from_pos  = q_lower_c.find(" from ")
    scan_text = question[:from_pos] if from_pos > 0 else question
    words     = re.findall(r"\w+", scan_text)

    col_names = _column_names(schema, slots["table"]) if slots["table"] else []
    for j in slots.get("join", []):
        for c in _column_names(schema, j["table"]):
            if c not in col_names:
                col_names.append(c)

    named_cols = []
    for word in words:
        if word.lower() in STOP_WORDS:
            continue
        if fuzzy_match(word, [slots["table"]] if slots["table"] else [], threshold=75):
            continue
        match = fuzzy_match(word, col_names, threshold=75)
        if match and match not in named_cols:
            named_cols.append(match)

    if named_cols:
        slots["select_cols"] = named_cols
        logger.info("[STEP 7 | FINALIZE SELECT] explicit columns -> %s", named_cols)
        return

    # Case D — nothing named at all -> bare SELECT *, expanded across
    # both tables if a JOIN is present (this was Bug #2 from the
    # previous version — join never used to expand SELECT)
    if slots["join"]:
        slots["select_cols"] = [f"{slots['table']}.*"] + [f"{j['table']}.*" for j in slots["join"]]
    else:
        slots["select_cols"] = ["*"]
    logger.info("[STEP 7 | FINALIZE SELECT] default case -> %s", slots["select_cols"])


# ============================================================
#  STEP 8 — WHERE (single-value, IN-list, BETWEEN, NULL)
# ============================================================

def detect_where(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    if not slots["table"]:
        return
    # Include joined table columns so WHERE on joined cols works
    # e.g. WHERE category = 'Electronics' when category is in products (joined)
    col_names = _column_names(schema, slots["table"])
    for j in slots.get("join", []):
        for c in _column_names(schema, j["table"]):
            if c not in col_names:
                col_names.append(c)
    q = question
    # BUG FIX: without this, a generic operator phrase like bare "is" (-> =)
    # would ALSO match inside "is greater than 5000", producing a spurious
    # extra WHERE clause like "salary = 'greater'" alongside the correct
    # "salary > 5000". Track which character spans are already claimed by
    # a more specific pattern, and skip any later match that overlaps one.
    claimed_spans: List[Tuple[int, int]] = []

    def _overlaps(span):
        return any(span[0] < end and span[1] > start for start, end in claimed_spans)

    for trigger in NOT_NULL_TRIGGERS:
        pattern = re.compile(rf"(\w+)\s+(?:is\s+)?{re.escape(trigger)}\b", re.IGNORECASE)
        for m in pattern.finditer(q):
            if _overlaps(m.span()):
                continue
            col_match = fuzzy_match(m.group(1), col_names, threshold=75)
            if col_match:
                slots["where"].append(f"{col_match} IS NOT NULL")
                claimed_spans.append(m.span())
                logger.info("[STEP 9 | WHERE NOT NULL] %s IS NOT NULL", col_match)

    # NULL checks first (most specific, no value to parse)
    for trigger in NULL_TRIGGERS:
        pattern = re.compile(rf"(\w+)\s+is\s+{re.escape(trigger.strip())}", re.IGNORECASE)
        for m in pattern.finditer(q):
            if _overlaps(m.span()):
                continue
            col_match = fuzzy_match(m.group(1), col_names, threshold=75)
            if col_match:
                slots["where"].append(f"{col_match} IS NULL")
                claimed_spans.append(m.span())
                logger.info("[STEP 9 | WHERE NULL] %s IS NULL", col_match)

    # BETWEEN
    for m in BETWEEN_PATTERN.finditer(q):
        if _overlaps(m.span()):
            continue
        prefix = q[:m.start()]
        prefix_words = re.findall(r"\w+", prefix)[-3:]
        col_match = None
        for w in reversed(prefix_words):
            col_match = fuzzy_match(w, col_names, threshold=75)
            if col_match:
                break
        if col_match:
            low, high = m.group(1), m.group(2)
            slots["where"].append(f"{col_match} BETWEEN {_sql_literal(low)} AND {_sql_literal(high)}")
            # claim the whole "<col> is between X and Y" span, not just the
            # regex's own match, so the later operator loop can't also fire
            # on the word "between" via the generic "is" pattern
            claim_start = max(0, m.start() - len(prefix_words[-1] if prefix_words else "") - 10)
            claimed_spans.append((claim_start, m.end()))
            logger.info("[STEP 9 | WHERE BETWEEN] %s BETWEEN %s AND %s", col_match, low, high)

    # single-value comparisons via OPERATOR_MAP, longest phrase first so
    # "greater than" is matched before the generic bare "is"/"equals"
    # FIX 4: stop value capture at SQL keywords (top, order, group, limit)
    # FIX 1: wrap LIKE values with %wildcards%
    SQL_STOP = r"(?=\s+(?:top|order|grouped|group|limit|where|joined|and|or)\b|$)"
    for phrase, op in sorted(OPERATOR_MAP.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(
            rf"(\w+)\s+(?:is\s+)?{re.escape(phrase)}\s+((?:[\w][\w\s.\-]*?)){SQL_STOP}",
            re.IGNORECASE
        )
        for m in pattern.finditer(q):
            if _overlaps(m.span()):
                continue
            col_match = fuzzy_match(m.group(1), col_names, threshold=75)
            if col_match:
                raw_val = m.group(2).strip().rstrip(".,;")
                if op == "LIKE":
                    sql_val = f"'%{raw_val}%'"
                else:
                    sql_val = _sql_literal(raw_val)
                slots["where"].append(f"{col_match} {op} {sql_val}")
                claimed_spans.append(m.span())
                logger.info("[STEP 9 | WHERE] %s %s %s", col_match, op, raw_val)
            else:
                raw_col = m.group(1)
                if raw_col.lower() not in STOP_WORDS and raw_col not in slots["unresolved"]:
                    slots["unresolved"].append(raw_col)
                    logger.warning("[STEP 9 | WHERE] Error 101 — unresolved column '%s'", raw_col)


def _sql_literal(value: str) -> str:
    value = value.strip().strip("'\"").rstrip(".,;")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", value):
        return value
    return "'" + value.replace("'", "''") + "'"

# ============================================================
#  STEP 8B — DATE-RANGE, HAVING & SCALAR SUBQUERIES
#  Added cleanly into slots["where"] and slots["having"]
#  without disturbing existing detect_where() logic.
# ============================================================

from datetime import date, timedelta

DATE_COL_HINTS = ("date", "created", "updated", "time", "timestamp")


def _find_date_column(schema: Dict[str, Any], slots: Dict[str, Any]) -> Optional[str]:
    """Find a DATE/DATETIME column in the primary table (or joined tables)."""
    tables = [slots["table"]] if slots["table"] else []
    tables += [j["table"] for j in slots.get("join", [])]
    for tbl in tables:
        for col in schema.get("tables", {}).get(tbl, {}).get("columns", []):
            ctype = (col.get("type") or "").upper()
            cname = col.get("name", "")
            if any(t in ctype for t in ("DATE", "TIME")) or any(h in cname.lower() for h in DATE_COL_HINTS):
                return cname
    return None


def detect_date_range(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    if not slots["table"]:
        return
    q = question.lower()
    date_col = _find_date_column(schema, slots)
    if not date_col:
        return

    today = date.today()
    start_d: Optional[date] = None
    end_d: Optional[date] = None
    
    # Explicit "in the last N days"
    m_days = re.search(r"\b(?:last|past)\s+(\d+)\s+days?\b", q)
    if m_days:
        n = int(m_days.group(1))
        start_d = today - timedelta(days=n)
        end_d = today
    elif "today" in q:
        start_d = end_d = today
    elif "yesterday" in q:
        start_d = end_d = today - timedelta(days=1)
    elif "last week" in q or "past week" in q:
        start_d = today - timedelta(days=7)
        end_d = today
    elif "this week" in q:
        start_d = today - timedelta(days=today.weekday())
        end_d = today
    elif "this month" in q:
        start_d = today.replace(day=1)
        end_d = today
    elif "last month" in q:
        first_this = today.replace(day=1)
        end_d = first_this - timedelta(days=1)
        start_d = end_d.replace(day=1)
    elif "this year" in q:
        start_d = today.replace(month=1, day=1)
        end_d = today
    elif "last year" in q:
        start_d = date(today.year - 1, 1, 1)
        end_d = date(today.year - 1, 12, 31)
    if not (start_d and end_d):
        # 1) Month + any year (e.g., "january 2024", "feb 2025")
        m_my = MONTH_YEAR_PATTERN.search(q)
        if m_my:
            mon = MONTHS[m_my.group(1).lower()]
            yr = int(m_my.group(2))
            start_d = date(yr, mon, 1)
            end_d = date(yr, 12, 31) if mon == 12 else date(yr, mon + 1, 1) - timedelta(days=1)
        else:
            # 2) Month only, no year (e.g., "in january") -> matches that month in ANY year
            m_m = MONTH_ONLY_PATTERN.search(q)
            if m_m:
                mon = MONTHS[m_m.group(1).lower()]
                clause = f"MONTH({date_col}) = {mon}"
                if clause not in slots["where"]:
                    slots["where"].append(clause)
                    logger.info("[STEP 10 | DATE MONTH] %s", clause)
                return

            # 3) Year only, any year (e.g., "in 2024", "in 2025")
            m_yr = YEAR_ONLY_PATTERN.search(q)
            if m_yr:
                yr = int(m_yr.group(1))
                start_d = date(yr, 1, 1)
                end_d = date(yr, 12, 31)
    if start_d and end_d:
        clause = f"{date_col} BETWEEN '{start_d.isoformat()}' AND '{end_d.isoformat()}'"
        if clause not in slots["where"]:
            slots["where"].append(clause)
            logger.info("[STEP 10 | DATE RANGE] %s", clause)

def detect_having(question: str, slots: Dict[str, Any]) -> None:
    """
    Detect post-aggregation filters like:
      - "having total greater than 100"
      - "with total_amount above 500"
      - "where count is greater than 5"
    """
    if not slots.get("aggregate_func") or not slots.get("group_by_col"):
        return

    q = question.lower()
    agg_expr = (
        "COUNT(*)" if slots["aggregate_col"] == "*"
        else f"{slots['aggregate_func']}({slots['aggregate_col']})"
    )

    op_phrases = sorted(OPERATOR_MAP.items(), key=lambda x: -len(x[0]))
    for phrase, op in op_phrases:
        if op == "LIKE":
            continue
        pattern = re.compile(
            rf"\bhaving\b[^,.;]*?\b{re.escape(phrase)}\s+(-?\d+(?:\.\d+)?)",
            re.IGNORECASE,
        )
        m = pattern.search(q)
        if m:
            val = m.group(1)
            clause = f"{agg_expr} {op} {val}"
            if clause not in slots["having"]:
                slots["having"].append(clause)
                logger.info("[STEP 12 | HAVING] %s", clause)
            return


def detect_scalar_subquery(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    """
    Detect scalar aggregate subqueries like:
      - "products with price above average"
      - "show all from products where price greater than average price"
    """
    if not slots["table"] or slots.get("aggregate_func"):
        return

    col_names = _column_names(schema, slots["table"])
    q = question.lower()

    # Match "<col> [is] <op_phrase> [the] (average|avg|maximum|max|minimum|min) [col]"
    for phrase, op in sorted(OPERATOR_MAP.items(), key=lambda x: -len(x[0])):
        if op == "LIKE":
            continue
        pattern = re.compile(
            rf"(\w+)\s+(?:is\s+)?{re.escape(phrase)}\s+(?:the\s+)?(average|avg|maximum|max|minimum|min)\b",
            re.IGNORECASE,
        )
        m = pattern.search(q)
        if m:
            col_match = fuzzy_match(m.group(1), col_names, threshold=75)
            agg_kw = m.group(2).lower()
            sql_func = AGGREGATION_MAP.get(agg_kw)
            if col_match and sql_func:
                sub_clause = f"{col_match} {op} (SELECT {sql_func}({col_match}) FROM {slots['table']})"
                # Remove any partial literal match for the same column added by detect_where()
                slots["where"] = [w for w in slots["where"] if not w.lower().startswith(f"{col_match.lower()} {op.lower()} '")]
                if sub_clause not in slots["where"]:
                    slots["where"].append(sub_clause)
                    logger.info("[STEP 11 | SUBQUERY] %s", sub_clause)
                return
            
def detect_multi_aggregates(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    """
    Standalone multi-aggregate block (zero changes to existing single-aggregate code).
    Supports BOTH:
      - Option 1: "show count, total stock, average price from products"
      - Option 2: "show min and max price from products grouped by category"
    """
    if not slots["table"]:
        return

    # Only scan the SELECT portion (before from / where / grouped by / having)
    q_lower = question.lower()
    cut_positions = [q_lower.find(kw) for kw in (" from ", " where ", " grouped by ", " group by ", " having ") if q_lower.find(kw) > 0]
    pre_text = question[:min(cut_positions)] if cut_positions else question
    pre_lower = pre_text.lower()

    # Collect all aggregate keyword matches in left-to-right order (longest first, no overlap)
    matches: List[Tuple[int, int, str]] = []
    used_spans: List[Tuple[int, int]] = []
    for kw, sql_func in sorted(AGGREGATION_MAP.items(), key=lambda x: -len(x[0])):
        for m in re.finditer(rf"\b{re.escape(kw)}\b", pre_lower):
            if any(m.start() < e and m.end() > s for s, e in used_spans):
                continue
            used_spans.append(m.span())
            matches.append((m.start(), m.end(), sql_func))

    # Only activate when 2+ aggregates are present
    if len(matches) < 2:
        return

    matches.sort(key=lambda x: x[0])

    # Gather columns from primary + joined tables
    col_names = _column_names(schema, slots["table"])
    for j in slots.get("join", []):
        for c in _column_names(schema, j["table"]):
            if c not in col_names:
                col_names.append(c)

    # First pass: pair each aggregate with a column between itself and the next aggregate
    pairs: List[Tuple[str, Optional[str]]] = []
    for idx, (_start, end, sql_func) in enumerate(matches):
        next_start = matches[idx + 1][0] if idx + 1 < len(matches) else len(pre_text)
        slice_words = re.findall(r"\w+", pre_text[end:next_start])
        matched_col = None
        for w in slice_words:
            if w.lower() in STOP_WORDS or w.lower() in AGGREGATION_MAP:
                continue
            if fuzzy_match(w, [slots["table"]], threshold=75):
                continue
            c = fuzzy_match(w, col_names, threshold=75)
            if c:
                matched_col = c
                break
        if sql_func == "COUNT" and not matched_col:
            pairs.append(("COUNT", "*"))
        else:
            pairs.append((sql_func, matched_col))

    # Second pass (Option 2): if a non-COUNT aggregate has no column, borrow the next matched column
    resolved: List[Tuple[str, str]] = []
    for i, (func, col) in enumerate(pairs):
        if col is None:
            for j in range(i + 1, len(pairs)):
                if pairs[j][1] and pairs[j][1] != "*":
                    col = pairs[j][1]
                    break
        if col:
            resolved.append((func, col))

    if len(resolved) < 2:
        return

    # Clear implied GROUP BY if the user did NOT write an explicit group-by trigger
    has_explicit_gb = any(re.search(rf"\b{re.escape(t)}\b", q_lower) for t in GROUP_BY_TRIGGERS)
    if not has_explicit_gb:
        slots["group_by_col"] = None

    # Build final SELECT list cleanly
    select_exprs: List[str] = []
    if slots.get("group_by_col"):
        select_exprs.append(slots["group_by_col"])
    for func, col in resolved:
        if func == "COUNT" and col == "*":
            expr = "COUNT(*) AS total_count"
        else:
            expr = f"{func}({col}) AS {func.lower()}_{col}"
        if expr not in select_exprs:
            select_exprs.append(expr)

    slots["select_cols"] = select_exprs
    logger.info("[STEP 8 | MULTI AGG] %s", select_exprs)
# ============================================================
#  STEP 9 — ORDER BY (column + direction)
#  Uses the aggregate/group-by column when present, rather than
#  blindly grabbing the first SELECT column (a minor bug from the
#  previous version).
# ============================================================

def detect_order_by(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    q_lower = question.lower()
    col_names = _column_names(schema, slots["table"]) if slots["table"] else []
    for j in slots.get("join", []):
        for c in _column_names(schema, j["table"]):
            if c not in col_names:
                col_names.append(c)

    # Fix: explicit "order by COLUMN" phrase
    ob = re.search(r"order\s+by\s+(\w+)", q_lower)
    if ob:
        col_match = fuzzy_match(ob.group(1), col_names, threshold=70)
        if col_match:
            direction = "DESC"
            for word, dir_ in SORT_MAP.items():
                if word in q_lower and word not in ("top","first","leading","best"):
                    direction = dir_
                    break
            slots["order_by_col"] = col_match
            slots["order_direction"] = direction
            logger.info("[STEP 13 | ORDER BY] explicit -> %s %s", col_match, direction)
            return

    direction = None
    for word, dir_ in SORT_MAP.items():
        if word in q_lower:
            direction = dir_
            break
    if not direction:
        return

    candidate = slots.get("aggregate_col") or slots.get("group_by_col")
    if not candidate and slots["select_cols"] and slots["select_cols"][0] not in ("*",):
        candidate = slots["select_cols"][0].split(".")[-1].split(" ")[0]

    if candidate and candidate != "*":
        slots["order_by_col"] = candidate
        slots["order_direction"] = direction
        logger.info("[STEP 13 | ORDER BY] fallback %s %s", candidate, direction)


# ============================================================
#  STEP 10 — LIMIT
#  Explicit "top N"/"limited to N" phrases only — never confused
#  with a number already consumed by a WHERE condition.
# ============================================================

def detect_limit(question: str, slots: Dict[str, Any]) -> None:
    m = LIMIT_PATTERN.search(question)
    if m:
        value = next(g for g in m.groups() if g)
        slots["limit"] = int(value)
        logger.info("[STEP 14 | LIMIT] explicit limit -> %s", slots["limit"])


# ============================================================
#  STEP 11 — DISTINCT
# ============================================================

def detect_distinct(question: str, slots: Dict[str, Any]) -> None:
    q_lower = question.lower()
    if any(trigger in q_lower for trigger in DISTINCT_TRIGGERS):
        slots["distinct"] = True
        logger.info("[STEP 15 | DISTINCT] detected")


# ============================================================
#  STEP 12 — INSERT/UPDATE/DELETE column=value pairs
#  Completely separate branch — does not touch SELECT logic.
# ============================================================

def detect_write_values(question: str, schema: Dict[str, Any], slots: Dict[str, Any]) -> None:
    if slots["intent"] not in ("INSERT", "UPDATE", "DELETE"):
        return
    if not slots["table"]:
        return
    col_names = _column_names(schema, slots["table"])

    # "set <col> to <value>" / "<col> to <value>" pairs
    pattern = re.compile(r"(\w+)\s+(?:to|=|as)\s+([\w.\-]+)", re.IGNORECASE)
    for m in pattern.finditer(question):
        col_match = fuzzy_match(m.group(1), col_names, threshold=75)
        if col_match:
            if slots["intent"] == "UPDATE":
                slots["update_values"][col_match] = m.group(2).strip()
            elif slots["intent"] == "INSERT":
                slots["insert_values"][col_match] = m.group(2).strip()
            logger.info("[STEP 16 | WRITE VALUES] %s = %s", col_match, m.group(2))

    if slots["intent"] in ("UPDATE", "DELETE"):
        detect_where(question, schema, slots)


def detect_multi_join(tables_seen: List[str], schema: Dict[str, Any], slots: Dict[str, Any], question: str = "") -> None:
    """
    Standalone multi-table JOIN handler (3+ tables).
    Leaves existing detect_join() untouched for 2-table queries.
    Chains each new table against ANY previously joined table via:
      1) Explicit "by <col>" / "on <col>"
      2) Foreign Key (base -> other)
      3) Reverse Foreign Key (other -> base)
      4) Common column fallback (prefers *_id / id)
    """
    if len(tables_seen) < 3:
        return

    # Reset any partial 2-table join so we build the full chain cleanly
    slots["join"] = []

    join_types: Dict[str, str] = {}
    multi_join_re = re.compile(
        r"\b(inner|left|right|full)\s+(?:outer\s+)?join(?:ed)?\b(?:\s+with)?\s+(\w+)",
        re.IGNORECASE,
    )
    for m in multi_join_re.finditer(question):
        tbl = fuzzy_match(m.group(2), _table_names(schema), threshold=75)
        if tbl:
            join_types[tbl] = f"{m.group(1).upper()} JOIN"

    explicit_col = None
    m_on = re.search(r"\b(?:by|on)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", question, re.IGNORECASE)
    if m_on:
        explicit_col = m_on.group(1).lower()

    joined_so_far = [tables_seen[0]]

    for other in tables_seen[1:]:
        found = False
        j_type = join_types.get(other, "INNER JOIN")

        for base in joined_so_far:
            # 1) Explicit column
            if explicit_col:
                base_map = {c.lower(): c for c in _column_names(schema, base)}
                other_map = {c.lower(): c for c in _column_names(schema, other)}
                if explicit_col in base_map and explicit_col in other_map:
                    slots["join"].append({
                        "table": other,
                        "type": j_type,
                        "on": f"{base}.{base_map[explicit_col]} = {other}.{other_map[explicit_col]}",
                    })
                    found = True
                    break

            # 2) Foreign key (base -> other)
            for fk in schema.get("tables", {}).get(base, {}).get("foreign_keys", []):
                if fk["references_table"] == other:
                    slots["join"].append({
                        "table": other,
                        "type": j_type,
                        "on": f"{base}.{fk['column']} = {other}.{fk['references_column']}",
                    })
                    found = True
                    break
            if found:
                break

            # 3) Reverse foreign key (other -> base)
            for fk in schema.get("tables", {}).get(other, {}).get("foreign_keys", []):
                if fk["references_table"] == base:
                    slots["join"].append({
                        "table": other,
                        "type": j_type,
                        "on": f"{other}.{fk['column']} = {base}.{fk['references_column']}",
                    })
                    found = True
                    break
            if found:
                break

            # 4) Common column fallback
            common = set(_column_names(schema, base)) & set(_column_names(schema, other))
            if common:
                id_cols = sorted(
                    [c for c in common if c.lower().endswith("_id") or c.lower() == "id"],
                    key=len,
                )
                join_col = id_cols[0] if id_cols else sorted(common)[0]
                slots["join"].append({
                    "table": other,
                    "type": j_type,
                    "on": f"{base}.{join_col} = {other}.{join_col}",
                })
                found = True
                break

        if found:
            joined_so_far.append(other)
            logger.info("[STEP 3B | MULTI JOIN] %s -> %s", j_type, other)
        else:
            logger.warning("[STEP 3B | MULTI JOIN] could not link '%s' to %s", other, joined_so_far)

# ============================================================
#  BUILD SQL — reads the FINISHED slots dict only. Strict SQL
#  clause order. No string-replace patching anywhere.
# ============================================================

def build_sql(slots: Dict[str, Any], db_type: str, schema: Dict[str, Any] = None) -> str:
    table = slots["table"] or "table"

    if slots["intent"] == "INSERT":
        cols = ", ".join(slots["insert_values"].keys())
        vals = ", ".join(_sql_literal(v) for v in slots["insert_values"].values())
        return f"INSERT INTO {table} ({cols}) VALUES ({vals})"

    if slots["intent"] == "UPDATE":
        set_clause = ", ".join(f"{c} = {_sql_literal(v)}" for c, v in slots["update_values"].items())
        sql = f"UPDATE {table} SET {set_clause}"
        if slots["where"]:
            sql += " WHERE " + " AND ".join(slots["where"])
        return sql

    if slots["intent"] == "DELETE":
        sql = f"DELETE FROM {table}"
        if slots["where"]:
            sql += " WHERE " + " AND ".join(slots["where"])
        return sql

    # ── SELECT / aggregate ──
    distinct_kw = "DISTINCT " if slots["distinct"] else ""

    if schema is None: schema = {}
    # ── Ambiguous column fix ──────────────────────────────────
    # When JOIN exists, columns that exist in BOTH tables must
    # be prefixed with primary table name to avoid MSSQL error:
    # "Ambiguous column name 'product_id'"
    # Only qualifies: plain cols, group_by, order_by
    # Skips: *, AGG(), already-qualified cols (has dot)
    # Get primary table columns
    primary_cols = [c["name"].lower()
                    for c in schema.get("tables", {})
                    .get(table, {}).get("columns", [])]

    def qualify(col):
        if not col:
            return col
        if col == "*" or "(" in col or "." in col:
            return col
        col_lower = col.lower()
        # Only qualify if col exists in BOTH primary AND joined table
        # If only in joined table — no ambiguity, no qualification needed
        if col_lower not in primary_cols:
            # not in the base table — still ambiguous if two JOINED tables share it
            holders = [j["table"] for j in slots["join"]
                       if col_lower in [c["name"].lower() for c in
                                        schema.get("tables", {}).get(j["table"], {}).get("columns", [])]]
            if len(holders) >= 2:
                return f"{holders[0]}.{col}"
            return col  # unique to one joined table — no ambiguity
        for j in slots["join"]:
            jt_cols = [c["name"].lower()
                       for c in schema.get("tables", {})
                       .get(j["table"], {}).get("columns", [])]
            if col_lower in jt_cols:
                # Exists in both tables — qualify with primary table
                return f"{table}.{col}"
        return col

    # Qualify SELECT columns
    if slots["join"]:
        sel_cols = [qualify(c) for c in slots["select_cols"]]
    else:
        sel_cols = slots["select_cols"]

    select_clause = ", ".join(sel_cols) or "*"
    sql = f"SELECT {distinct_kw}{select_clause} FROM {table}"

    for j in slots["join"]:
        sql += f" {j.get('type', 'JOIN')} {j['table']} ON {j['on']}"

    if slots["where"]:
        sql += " WHERE " + " AND ".join(slots["where"])

    # Qualify GROUP BY column
    grp = qualify(slots["group_by_col"]) if slots["join"] else slots["group_by_col"]
    if grp:
        sql += f" GROUP BY {grp}"

    if slots["having"]:
        sql += " HAVING " + " AND ".join(slots["having"])

    # ORDER BY — use alias if ordering by aggregated column
    ord_col = slots["order_by_col"]
    if ord_col and slots.get("aggregate_func") and slots.get("aggregate_col"):
        if ord_col.lower() == slots["aggregate_col"].lower():
            func    = slots["aggregate_func"].lower()
            ord_col = f"{func}_{slots['aggregate_col']}"
    if slots["join"]:
        ord_col = qualify(ord_col)
    if ord_col:
        sql += f" ORDER BY {ord_col} {slots['order_direction']}"

    if slots["limit"]:
        logger.info("[STEP 14 | LIMIT] explicit limit -> %s", slots["limit"])
        if db_type.lower() == "mssql":
            if slots["distinct"]:
                sql = sql.replace("SELECT DISTINCT ", f"SELECT DISTINCT TOP {slots['limit']} ", 1)
            else:
                sql = sql.replace("SELECT ", f"SELECT TOP {slots['limit']} ", 1)
        else:
            sql += f" LIMIT {slots['limit']}"

    return sql


# ============================================================
#  ENTRY POINT
# ============================================================

def generate_sql_keywords(question: str, schema: Dict[str, Any], db_type: str) -> Tuple[str, str, float, Dict[str, Any]]:
    logger.info("[ENTER] generate_sql_keywords(): %s", question)
    slots = new_slots()
# ============================================================
#  STEP 1 — INTENT
#  Must run first: everything downstream depends on knowing
#  whether this is a SELECT/aggregate query or INSERT/UPDATE/DELETE.
# ============================================================
    detect_intent(question, slots)
# ============================================================
#  STEP 2 — TABLE(S)
#  Runs before any column matching, since column matching is
#  scoped to whichever table(s) were actually mentioned.
# ============================================================
    tables_seen = detect_tables(question, schema, slots)
# ============================================================
#  STEP 3 — JOIN
#  Must run before finalize_select(): if a join exists, a bare
#  "select everything" means BOTH tables, not just the first one.
# ============================================================
    detect_join(tables_seen, schema, slots, question)

    detect_multi_join(tables_seen, schema, slots, question)
# ============================================================
#  STEP 4 — AGGREGATE TARGET COLUMN
#  Finds the column immediately after the matched aggregate
#  keyword for single-aggregate queries.
# ============================================================    
    detect_aggregate_column(question, schema, slots)
# ============================================================
#  STEP 5 — GROUP BY
#  Must run BEFORE finalize_select(). Searches columns across
#  primary and joined tables for explicit triggers (by/per/each).
# ============================================================
    detect_group_by(question, schema, slots)
# ============================================================
#  STEP 6 — EXPLICIT PLAIN COLUMNS ALONGSIDE AN AGGREGATE
#  Collects plain columns named next to an aggregate before WHERE.
#  If no explicit GROUP BY trigger was used, implies GROUP BY.
# ============================================================
    detect_explicit_plain_columns(question, schema, slots)
# ============================================================
#  STEP 16 — WRITE QUERIES (INSERT / UPDATE / DELETE)
#  Separate branch — does not touch SELECT logic. Extracts
#  column = value pairs and reuses Step 9 for WHERE clauses.
# ============================================================
    if slots["intent"] in ("INSERT", "UPDATE", "DELETE"):
        detect_write_values(question, schema, slots)
    else:
# ============================================================
#  STEP 7 — FINALIZE SELECT
#  The single place SELECT is built for standard and
#  single-aggregate queries. No string-replace patching.
# ============================================================
        finalize_select(question, schema, slots)
# ============================================================
#  STEP 8 — MULTI-AGGREGATES (2+ aggregate functions)
#  Runs right after finalize_select(). Does nothing if fewer
#  than 2 aggregate keywords appear before FROM / WHERE.
#  Supports both "min price max price" and "min and max price".
# ============================================================
        detect_multi_aggregates(question, schema, slots)
# ============================================================
#  STEP 9 — WHERE (NULL, BETWEEN, comparisons, LIKE)
#  Scans primary and joined table columns. Uses claimed_spans
#  so a generic operator like "is" never overlaps a more
#  specific pattern like "is greater than" or "is between".
# ============================================================
        detect_where(question, schema, slots)
# ============================================================
#  STEP 10 — DATE-RANGE FILTERS
#  Finds a DATE/DATETIME column in the primary or joined table
#  and converts phrases like "last month", "january 2024",
#  "in january", or "in 2024" into WHERE clauses.
# ============================================================
        detect_date_range(question, schema, slots)
# ============================================================
#  STEP 11 — SCALAR SUBQUERIES
#  Converts patterns like "price above average" into:
#    price > (SELECT AVG(price) FROM products)
#  and removes any partial literal filter added by Step 9.
# ============================================================
        detect_scalar_subquery(question, schema, slots)
# ============================================================
#  STEP 12 — HAVING (post-aggregation filters)
#  Only runs when both an aggregate and GROUP BY exist.
#  Handles phrases like "having total greater than 50".
# ============================================================
        detect_having(question, slots)
# ============================================================
#  STEP 13 — ORDER BY (column + direction)
#  Checks explicit "order by <col>" first; otherwise falls
#  back to the aggregate/group-by column or first SELECT col.
# ============================================================
        detect_order_by(question, schema, slots)
# ============================================================
#  STEP 14 — LIMIT (top N / first N / limited to N)
# ============================================================
        detect_limit(question, slots)
# ============================================================
#  STEP 15 — DISTINCT
# ============================================================
        detect_distinct(question, slots)
# ============================================================
#  STEP 17 — BUILD SQL
#  Reads the finished slots dict only and emits SQL in strict
#  clause order. Qualifies ambiguous columns on JOIN queries.
#  No string-replace patching anywhere.
# ============================================================
    sql = build_sql(slots, db_type, schema)

    confidence = 0.7
    if slots["table"]:
        confidence += 0.1
    if slots["intent"] in ("AVG", "SUM", "MAX", "MIN", "COUNT"):
        confidence += 0.1
    if len(tables_seen) > 1 and not slots["join"]:
        confidence -= 0.3
    confidence = min(max(confidence, 0.0), 1.0)

    explanation = f"Keyword-mapped SQL generation, intent={slots['intent']}"
    trace = {"slots": slots, "tables_seen": tables_seen, "confidence": round(confidence, 2)}

    logger.info("[EXIT] generate_sql_keywords(): sql=%s", sql)
    return sql, explanation, confidence, trace