# ============================================================
#  visualization_engine.py — Rule-Based SQL + Chart Engine
#
#  PURPOSE:
#    Same as keyword_sql_engine but also detects chart type
#    and returns chart configuration for frontend rendering
#
#  HOW USER WRITES QUERY:
#    Same format as keyword engine PLUS chart keyword at end:
#    "show total sales by product as bar chart"
#    "count orders by store as pie chart"
#    "show sales over time as line chart"
#    "show all from products as table"
#
#  CHART TYPES SUPPORTED:
#    bar   — comparisons, GROUP BY queries
#    pie   — distributions, percentages
#    line  — trends over time, date-based
#    table — just show data, no chart
#
#  AUTO-DETECTION (no chart keyword needed):
#    GROUP BY + SUM/COUNT → bar chart
#    GROUP BY + date col  → line chart
#    Simple SELECT        → table
#
#  RETURNS:
#    sql, explanation, confidence, chart_type, chart_config, trace
# ============================================================

import re
import logging
from typing import Dict, Any, Optional, Tuple, List

logger = logging.getLogger(__name__)

# ── Import keyword engine — reuse all SQL detection ──────────
from keyword_sql_engine import generate_sql_keywords


# ============================================================
#  CHART KEYWORD MAP
#  User writes these words → chart type detected
# ============================================================

CHART_KEYWORD_MAP = {
    # Horizontal bar chart (check before "bar" — longest match wins)
    "horizontal bar chart": "horizontalBar",
    "horizontal bar graph": "horizontalBar",
    "horizontal bar":       "horizontalBar",
    "hbar chart":           "horizontalBar",
    "hbar":                 "horizontalBar",

    # Bar chart
    "bar chart":            "bar",
    "bar graph":            "bar",
    "bar":                  "bar",
    "column chart":         "bar",
    "column graph":         "bar",
    "comparison":           "bar",
    "compare":              "bar",

    # Doughnut chart
    "doughnut chart":       "doughnut",
    "doughnut graph":       "doughnut",
    "doughnut":             "doughnut",
    "donut chart":          "doughnut",
    "donut graph":          "doughnut",
    "donut":                "doughnut",

    # Pie chart
    "pie chart":            "pie",
    "pie graph":            "pie",
    "pie":                  "pie",
    "percentage":           "pie",
    "distribution":         "pie",
    "breakdown":            "pie",
    "proportion":           "pie",
    "share":                "pie",

    # Polar Area chart
    "polar area chart":     "polarArea",
    "polar area":           "polarArea",
    "polar chart":          "polarArea",
    "polar":                "polarArea",

    # Radar chart
    "radar chart":          "radar",
    "radar graph":          "radar",
    "radar":                "radar",
    "spider chart":         "radar",

    # Area chart
    "area chart":           "area",
    "area graph":           "area",
    "area":                 "area",

    # Line chart
    "line chart":           "line",
    "line graph":           "line",
    "line":                 "line",
    "trend":                "line",
    "over time":            "line",
    "monthly":              "line",
    "yearly":               "line",
    "daily":                "line",
    "weekly":               "line",
    "timeline":             "line",

    # Scatter plot (two numeric columns, no GROUP BY needed)
    "scatter plot":         "scatter",
    "scatter chart":        "scatter",
    "scatter graph":        "scatter",
    "scatter":              "scatter",
    "correlation":          "scatter",
    "relationship between": "scatter",
    "vs":                   "scatter",

    # Tier 3: Multi-series charts (multiple numeric columns)
    "stacked bar chart":    "stackedBar",
    "stacked bar graph":    "stackedBar",
    "stacked bar":          "stackedBar",
    "stacked column":       "stackedBar",
    "grouped bar chart":    "groupedBar",
    "grouped bar graph":    "groupedBar",
    "grouped bar":          "groupedBar",
    "multi bar chart":      "groupedBar",
    "multi bar":            "groupedBar",
    "multi line chart":     "multiLine",
    "multi line graph":     "multiLine",
    "multi line":           "multiLine",
    "multiple lines":       "multiLine",

    # Table only
    "as table":             "table",
    "in table":             "table",
    "table only":           "table",
    "no chart":             "table",
}

# ============================================================
#  STEP 3 — AUTO-DETECT CHART TYPE (SQL + column fallback)
#  GROUP BY + date col -> line
#  GROUP BY + agg      -> bar
#  Default             -> table
# ============================================================

def auto_detect_chart(sql: str, columns: List[str], question: str) -> str:
    """
    Auto-detect best chart type from SQL structure.

    Rules:
      GROUP BY + date column    → line  (trend over time)
      GROUP BY + SUM/COUNT/AVG  → bar   (comparison per group)
      Simple SELECT             → table (just show data)
    """
    sql_upper   = sql.upper()
    q_lower     = question.lower()
    cols_lower  = [c.lower() for c in columns]

    # Date-based GROUP BY → line chart
    date_hints = ["date","month","year","week","day","time","period"]
    has_date_col = any(d in c for d in date_hints for c in cols_lower)
    has_group_by = "GROUP BY" in sql_upper

    if has_group_by and has_date_col:
        logger.info("[VIZ STEP 3 | AUTO] GROUP BY + date col -> line")
        return "line"

    # Aggregation + GROUP BY → bar chart
    has_agg = any(f in sql_upper for f in ["SUM(","COUNT(","AVG(","MAX(","MIN("])
    if has_group_by and has_agg:
        logger.info("[VIZ STEP 3 | AUTO] GROUP BY + AGG → bar")
        return "bar"

    # Default → table
    logger.info("[VIZ STEP 3 | AUTO] Auto-detect: default → table")
    return "table"


# ============================================================
#  STEP 2 — DETECT CHART TYPE (explicit keyword first)
#  Checks CHART_KEYWORD_MAP longest-match first. Falls back
#  to Step 3 (auto_detect_chart) if no keyword is found.
# ============================================================

def detect_chart_type(question: str, sql: str, columns: List[str]) -> str:
    """
    Detect chart type from:
      1. Explicit keyword in question (e.g. "as bar chart")
      2. Auto-detection from SQL structure
    """
    q_lower = question.lower()

    # Check explicit keywords — longest match first
    for keyword, chart_type in sorted(
            CHART_KEYWORD_MAP.items(), key=lambda x: -len(x[0])):
        if keyword in q_lower:
            logger.info("[VIZ STEP 2 | CHART KEYWORD] '%s' -> %s", keyword, chart_type)
            return chart_type

    # Auto-detect from SQL
    return auto_detect_chart(sql, columns, question)

# ============================================================
#  STEP 4 — BUILD CHART.JS CONFIG
#  Branches:
#    4A: Scatter plot ({x, y} from 2 numeric columns)
#    4B: Multi-series (stackedBar, groupedBar, multiLine)
#    4C: Standard single-series (bar, hbar, pie, doughnut,
#        polarArea, radar, line, area)
# ============================================================

def build_chart_config(chart_type: str, results: List[Dict],
                       columns: List[str], sql: str) -> Dict:
    """
    Build Chart.js configuration from query results.

    For bar/line/pie charts:
      label_col  = first column (categories/x-axis)
      value_col  = first numeric column (values/y-axis)

    Returns dict that frontend passes directly to Chart.js
    """
    if chart_type == "table" or not results or not columns:
        return {"type": "table", "data": None}

    # ── Scatter Plot: {x, y} points from two numeric columns ──
    if chart_type == "scatter":
        numeric_hints = ["count","sum","avg","total","amount","price",
                         "quantity","stock","salary","sales","revenue","score","gpa"]
        num_cols = []
        for col in columns:
            if any(h in col.lower() for h in numeric_hints):
                num_cols.append(col)
            else:
                sample = next((r.get(col) for r in results if r.get(col) is not None), None)
                if isinstance(sample, (int, float)):
                    num_cols.append(col)

        if len(num_cols) < 2:
            # Fallback to table if fewer than 2 numeric columns
            return {"type": "table", "data": None}

        x_col, y_col = num_cols[0], num_cols[1]
        points = []
        for row in results:
            try:
                xv = float(row.get(x_col)) if row.get(x_col) is not None else None
                yv = float(row.get(y_col)) if row.get(y_col) is not None else None
                if xv is not None and yv is not None:
                    points.append({"x": xv, "y": yv})
            except (ValueError, TypeError):
                continue

        if not points:
            return {"type": "table", "data": None}

        logger.info("[VIZ STEP 4 | SCATTER] x=%s y=%s points=%d", x_col, y_col, len(points))

        return {
            "type":      "scatter",
            "label_col": x_col,
            "value_col": y_col,
            "data": {
                "datasets": [{
                    "label":           f"{y_col.replace('_',' ').title()} vs {x_col.replace('_',' ').title()}",
                    "data":            points,
                    "backgroundColor": "rgba(99, 102, 241, 0.75)",
                    "borderColor":     "rgba(99, 102, 241, 1)",
                    "pointRadius":     5,
                    "pointHoverRadius": 7,
                }]
            },
            "options": {
                "responsive":          True,
                "maintainAspectRatio": True,
                "plugins": {
                    "legend": {"display": True},
                    "title": {
                        "display": True,
                        "text":    f"{y_col.replace('_',' ').title()} vs {x_col.replace('_',' ').title()}",
                        "font":    {"size": 14}
                    }
                },
                "scales": {
                    "x": {
                        "type":  "linear",
                        "title": {"display": True, "text": x_col.replace("_", " ").title()}
                    },
                    "y": {
                        "beginAtZero": True,
                        "title": {"display": True, "text": y_col.replace("_", " ").title()}
                    }
                }
            }
        }

    # ── Tier 3: Multi-Series (stackedBar, groupedBar, multiLine) ──
    if chart_type in ("stackedBar", "groupedBar", "multiLine"):
        label_col = columns[0]
        numeric_hints = ["count","sum","avg","total","amount","price",
                         "quantity","stock","salary","sales","revenue","score","gpa"]
        num_cols = []
        for col in columns[1:]:
            if any(h in col.lower() for h in numeric_hints):
                num_cols.append(col)
            else:
                sample = next((r.get(col) for r in results if r.get(col) is not None), None)
                if isinstance(sample, (int, float)):
                    num_cols.append(col)

        if not num_cols:
            return {"type": "table", "data": None}

        COLORS = [
            "rgba(99, 102, 241, 0.8)",
            "rgba(16, 185, 129, 0.8)",
            "rgba(245, 158, 11, 0.8)",
            "rgba(239, 68, 68, 0.8)",
            "rgba(59, 130, 246, 0.8)",
            "rgba(168, 85, 247, 0.8)",
        ]
        BORDER_COLORS = [c.replace("0.8", "1") for c in COLORS]

        labels = [str(row.get(label_col, "")) for row in results]
        datasets = []
        for idx, col in enumerate(num_cols):
            vals = []
            for row in results:
                v = row.get(col, 0)
                try:
                    vals.append(float(v) if v is not None else 0)
                except (ValueError, TypeError):
                    vals.append(0)
            color_idx = idx % len(COLORS)
            datasets.append({
                "label":           col.replace("_", " ").title(),
                "data":            vals,
                "backgroundColor": COLORS[color_idx],
                "borderColor":     BORDER_COLORS[color_idx],
                "borderWidth":     2,
                "fill":            False,
                "tension":         0.35 if chart_type == "multiLine" else 0,
            })

        is_stacked = chart_type == "stackedBar"
        js_type = "line" if chart_type == "multiLine" else "bar"
        title_cols = ", ".join(c.replace("_", " ").title() for c in num_cols)

        logger.info("[VIZ STEP 4 | MULTI SERIES] type=%s labels=%d series=%d", chart_type, len(labels), len(datasets))

        return {
            "type":      js_type,
            "label_col": label_col,
            "value_col": num_cols[0],
            "data": {
                "labels":   labels,
                "datasets": datasets
            },
            "options": {
                "responsive":          True,
                "maintainAspectRatio": True,
                "plugins": {
                    "legend": {"display": True},
                    "title": {
                        "display": True,
                        "text":    f"{title_cols} by {label_col.replace('_',' ').title()}",
                        "font":    {"size": 14}
                    }
                },
                "scales": {
                    "x": {"stacked": is_stacked, "grid": {"display": False}},
                    "y": {
                        "stacked":     is_stacked,
                        "beginAtZero": True,
                        "grid":        {"color": "rgba(0,0,0,0.05)"}
                    }
                }
            }
        }

    # Find label column (first col — usually category/group)
    label_col = columns[0] if columns else None

    # Find value column (first numeric-looking col)
    value_col = None
    numeric_hints = ["count","sum","avg","total","amount","price",
                     "quantity","salary","sales","revenue","score","gpa"]

    for col in columns[1:]:
        col_lower = col.lower()
        if any(h in col_lower for h in numeric_hints):
            value_col = col
            break

    # Fallback — second column
    if not value_col and len(columns) > 1:
        value_col = columns[1]

    if not label_col or not value_col:
        return {"type": "table", "data": None}

    # Extract labels and values from results
    labels = []
    values = []

    for row in results:
        lbl = str(row.get(label_col, ""))
        val = row.get(value_col, 0)
        try:
            val = float(val) if val is not None else 0
        except (ValueError, TypeError):
            val = 0
        labels.append(lbl)
        values.append(val)

    # Color palette
    COLORS = [
        "rgba(99, 102, 241, 0.8)",   # indigo
        "rgba(16, 185, 129, 0.8)",   # emerald
        "rgba(245, 158, 11, 0.8)",   # amber
        "rgba(239, 68, 68, 0.8)",    # red
        "rgba(59, 130, 246, 0.8)",   # blue
        "rgba(168, 85, 247, 0.8)",   # purple
        "rgba(236, 72, 153, 0.8)",   # pink
        "rgba(20, 184, 166, 0.8)",   # teal
        "rgba(249, 115, 22, 0.8)",   # orange
        "rgba(132, 204, 22, 0.8)",   # lime
    ]

    BORDER_COLORS = [c.replace("0.8", "1") for c in COLORS]

    is_radial_multi = chart_type in ("pie", "doughnut", "polarArea")
    is_radar        = chart_type == "radar"
    is_hbar         = chart_type == "horizontalBar"
    is_area         = chart_type == "area"

    # Chart.js native type string
    js_type = "bar" if is_hbar else ("line" if is_area else chart_type)

    if is_radial_multi:
        bg_colors     = (COLORS * ((len(labels) // len(COLORS)) + 1))[:len(labels)]
        border_colors = (BORDER_COLORS * ((len(labels) // len(BORDER_COLORS)) + 1))[:len(labels)]
    elif is_radar or is_area:
        bg_colors     = "rgba(99, 102, 241, 0.25)"
        border_colors = BORDER_COLORS[0]
    else:
        bg_colors     = COLORS[0]
        border_colors = BORDER_COLORS[0]

    # Scales per chart family
    if is_radial_multi:
        scales = {}
    elif is_radar:
        scales = {"r": {"beginAtZero": True}}
    elif is_hbar:
        scales = {
            "x": {"beginAtZero": True, "grid": {"color": "rgba(0,0,0,0.05)"}},
            "y": {"grid": {"display": False}}
        }
    else:
        scales = {
            "x": {"grid": {"display": False}},
            "y": {"beginAtZero": True, "grid": {"color": "rgba(0,0,0,0.05)"}}
        }

    config = {
        "type":       js_type,
        "label_col":  label_col,
        "value_col":  value_col,
        "data": {
            "labels": labels,
            "datasets": [{
                "label":           value_col.replace("_", " ").title(),
                "data":            values,
                "backgroundColor": bg_colors,
                "borderColor":     border_colors,
                "borderWidth":     2,
                "fill":            is_area or is_radar,
                "tension":         0.4 if (chart_type == "line" or is_area) else 0,
            }]
        },
        "options": {
            "responsive":          True,
            "maintainAspectRatio": True,
            "indexAxis":           "y" if is_hbar else "x",
            "plugins": {
                "legend": {
                    "display": is_radial_multi or is_radar
                },
                "title": {
                    "display": True,
                    "text":    f"{value_col.replace('_',' ').title()} by {label_col.replace('_',' ').title()}",
                    "font":    {"size": 14}
                }
            },
            "scales": scales
        }
    }

    logger.info("[VIZ STEP 4 | CONFIG BUILT] type=%s labels=%d values=%d", chart_type, len(labels), len(values))
    return config


# ============================================================
#  MAIN FUNCTION — generate_sql_with_viz()
#  Called by main.py when model = "viz_engine"
# ============================================================

def generate_sql_with_viz(question: str, schema: Dict,
                          db_type: str = "mssql",
                          results: List[Dict] = None,
                          columns: List[str] = None
                          ) -> Tuple[str, str, float, str, Dict, Dict]:
    """
    MAIN VISUALIZATION ENGINE FUNCTION

    Step 1: Generate SQL using keyword engine (reused)
    Step 2: Detect chart type from question
    Step 3: Build chart config from results

    Parameters:
      question — user query with optional chart keyword
      schema   — database schema
      db_type  — mssql / snowflake
      results  — query results (rows) for chart building
      columns  — column names from results

    Returns:
      (sql, explanation, confidence, chart_type, chart_config, trace)
    """
    logger.info("[VIZ ENGINE] Input: '%s'", question)

# ============================================================
    #  STEP 1 — CLEAN QUESTION & GENERATE SQL
    #  Removes chart keywords so they do not confuse SQL parsing,
    #  then delegates SQL generation to keyword_sql_engine.py.
    # ============================================================
    clean_question = question
    for kw in CHART_KEYWORD_MAP.keys():
        clean_question = re.sub(
            rf"\b{re.escape(kw)}\b", "", clean_question,
            flags=re.IGNORECASE
        ).strip()

    # Also remove trailing "as" if left over
    clean_question = re.sub(r"\s+as\s*$", "", clean_question).strip()
    logger.info("[VIZ STEP 1 | CLEAN SQL INPUT] '%s'", clean_question)

    sql, explanation, confidence, trace = generate_sql_keywords(
        clean_question, schema, db_type
    )
    clean_question = question
    for kw in CHART_KEYWORD_MAP.keys():
        clean_question = re.sub(
            rf"\b{re.escape(kw)}\b", "", clean_question,
            flags=re.IGNORECASE
        ).strip()

    # Also remove "as" at end if left over
    clean_question = re.sub(r"\s+as\s*$", "", clean_question).strip()

    logger.info("[VIZ ENGINE] Clean question for SQL: '%s'", clean_question)

    sql, explanation, confidence, trace = generate_sql_keywords(
        clean_question, schema, db_type
    )

    # ============================================================
    #  STEP 2 & 3 — DETECT CHART TYPE (keyword or auto-detect)
    # ============================================================
    chart_type = detect_chart_type(question, sql, columns or [])

    # ============================================================
    #  STEP 4 — BUILD CHART CONFIG (if results exist)
    # ============================================================
    chart_config = {}
    if results and columns and chart_type != "table":
        chart_config = build_chart_config(chart_type, results, columns, sql)
    else:
        chart_config = {"type": chart_type, "data": None}
    # ============================================================
    #  STEP 5 — EXIT
    # ============================================================
    logger.info("[VIZ ENGINE] Done: sql=%s chart=%s", sql[:60], chart_type)

    return sql, explanation, confidence, chart_type, chart_config, trace