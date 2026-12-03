"""
STEP 8-9-10: Streamlit App — Natural Language to SQL + Execution
=================================================================
Multi-Agent Pipeline:
  Agent 1 — Graph Builder     : rule-based graph (graph_builder.py)
  Agent 2 — LLM Edge Agent    : re-scores weak edges via Groq LLM
  Agent 3 — Subgraph Agent    : traverses enriched graph (subgraph_traversal.py)
  Agent 4 — SQL Agent         : generates SQL via Groq LLM
  Agent 5 — Execution Agent   : runs SQL on MySQL

ALL 6 ERROR FIXES:
  FIX 1 — Wrong table selection    : master_targets pinned in query_understanding.py
  FIX 2 — Incomplete joins         : join_map injected into prompt; bridge tables added
  FIX 3 — Aggregation / GROUP BY   : action_intent detected; GROUP BY rules in prompt
  FIX 4 — Missing subquery logic   : subquery_comparison intent triggers template
  FIX 5 — Schema grounding         : strict schema context injected; validator blocks bad SQL
  FIX 6 — Semantic output mismatch : output_hints resolve to real columns; SELECT * blocked

Run with:  py -m streamlit run APP.py
"""

import json
import re
import requests
import streamlit as st
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph_builder      import load_schema, build_graph, get_table_schema_context
from subgraph_traversal import get_best_subgraph
from llm_graph_agent    import score_pair_with_llm
from query_understanding import resolve_column_hints

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
import os
from dotenv import load_dotenv

load_dotenv()

XAI_KEY = os.getenv("GROQ_API_KEY")
if not XAI_KEY:
    raise ValueError("GROQ_API_KEY not found. Please check your .env file.")
MODEL_ID    = "llama-3.3-70b-versatile"
API_URL     = "https://api.groq.com/openai/v1/chat/completions"
SCHEMA_PATH = "schema.json"
MAX_ROWS    = 500

WEAK_EDGE_MAX   = 0.45
WEAK_EDGE_MIN   = 0.28
MAX_SQL_RETRIES = 2


# ─────────────────────────────────────────────
# Cache schema + graph (Agent 1)
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Agent 1: Loading schema and building rule-based graph...")
def load_everything():
    schema = load_schema(SCHEMA_PATH)
    graph  = build_graph(schema)
    return schema, graph


# ─────────────────────────────────────────────
# Agent 2 — LLM Edge Enrichment
# ─────────────────────────────────────────────

def enrich_weak_edges(graph, candidate_tables, schema):
    adjacency = graph["adjacency"]
    enriched  = {}

    for i, t1 in enumerate(candidate_tables):
        for t2 in candidate_tables[i + 1:]:
            rule_score = adjacency.get(t1, {}).get(t2, 0.0)
            if WEAK_EDGE_MIN <= rule_score <= WEAK_EDGE_MAX:
                llm_score = score_pair_with_llm(t1, t2, schema)
                if llm_score is not None:
                    enriched[(t1, t2)] = {
                        "rule_score": rule_score,
                        "llm_score":  llm_score,
                    }
                    adjacency.setdefault(t1, {})[t2] = llm_score
                    adjacency.setdefault(t2, {})[t1] = llm_score

    return enriched


# ─────────────────────────────────────────────
# FIX 5: SQL Validator
# ─────────────────────────────────────────────

def validate_sql_against_schema(sql, schema_context):
    """
    FIX 5: Validate generated SQL against strict schema before execution.
    Returns list of error strings. Empty = valid.
    """
    errors       = []
    valid_tables = set(schema_context["tables"].keys())

    from_pattern = re.compile(
        r'\b(?:FROM|JOIN)\s+(\w+)(?:\s+(?:AS\s+)?(\w+))?',
        re.IGNORECASE
    )
    alias_map = {}

    for match in from_pattern.finditer(sql):
        table_name = match.group(1)
        alias      = match.group(2) or table_name

        if table_name.upper() in ("SELECT", "WHERE", "ON", "SET", "LATERAL"):
            continue

        alias_map[alias]      = table_name
        alias_map[table_name] = table_name

        if table_name not in valid_tables:
            errors.append(
                f"Table '{table_name}' does not exist in schema. "
                f"Valid tables: {sorted(valid_tables)}"
            )

    col_pattern = re.compile(r'\b(\w+)\.(\w+)\b')
    for match in col_pattern.finditer(sql):
        prefix   = match.group(1)
        col_name = match.group(2)
        if col_name == "*":
            continue
        real_table = alias_map.get(prefix)
        if real_table is None or real_table not in valid_tables:
            continue
        valid_cols = schema_context["tables"][real_table]["columns"]
        if col_name not in valid_cols:
            errors.append(
                f"Column '{col_name}' does not exist in '{real_table}'. "
                f"Valid columns: {valid_cols}"
            )

    # FIX 3: GROUP BY check — detect aggregation without GROUP BY
    has_agg    = bool(re.search(r'\b(COUNT|SUM|AVG|MAX|MIN)\s*\(', sql, re.IGNORECASE))
    has_group  = bool(re.search(r'\bGROUP\s+BY\b', sql, re.IGNORECASE))
    has_select_non_agg = _has_non_aggregated_select_cols(sql)

    if has_agg and has_select_non_agg and not has_group:
        errors.append(
            "GROUP BY missing: query uses aggregate functions with non-aggregated "
            "SELECT columns. Add GROUP BY for all non-aggregated columns."
        )

    return errors


def _has_non_aggregated_select_cols(sql):
    """Check if SELECT clause has non-aggregated columns alongside aggregate functions."""
    select_match = re.search(
        r'\bSELECT\b(.*?)\bFROM\b', sql, re.IGNORECASE | re.DOTALL
    )
    if not select_match:
        return False
    select_clause = select_match.group(1)
    # Strip aggregate functions
    stripped = re.sub(r'\b(COUNT|SUM|AVG|MAX|MIN)\s*\([^)]*\)', '', select_clause, flags=re.IGNORECASE)
    # If anything non-trivial remains, there are non-aggregated columns
    remaining = re.sub(r'[\s,*]', '', stripped)
    return bool(remaining)


# ─────────────────────────────────────────────
# FIX 3 + 4: SQL intent instructions
# ─────────────────────────────────────────────

def build_intent_instructions(action_intent, resolved_cols):
    """
    FIX 3: Inject GROUP BY rules based on detected intent.
    FIX 4: Inject subquery template when comparison-with-aggregate detected.
    """
    primary        = action_intent.get("primary", "lookup")
    needs_group_by = action_intent.get("needs_group_by", False)
    needs_subquery = action_intent.get("needs_subquery", False)

    lines = []

    if needs_subquery:
        lines.append(
            "SUBQUERY REQUIRED: The query compares individual rows against an "
            "aggregate value. Use a subquery pattern like:\n"
            "  SELECT ... FROM t WHERE t.col > (SELECT AVG(t2.col) FROM t2)"
        )
    elif primary == "aggregate_count":
        lines.append("Use COUNT(*) or COUNT(column). Add GROUP BY for non-aggregated columns.")
    elif primary == "aggregate_sum":
        lines.append("Use SUM(column). Add GROUP BY for non-aggregated columns.")
    elif primary == "aggregate_avg":
        lines.append("Use AVG(column). Add GROUP BY for non-aggregated columns.")
    elif primary == "aggregate_max_min":
        lines.append("Use MAX() or MIN(). Add GROUP BY for non-aggregated columns.")

    if needs_group_by and not needs_subquery:
        lines.append(
            "GROUP BY RULE: Every column in SELECT that is NOT inside an aggregate "
            "function (COUNT/SUM/AVG/MAX/MIN) MUST appear in the GROUP BY clause. "
            "MySQL only_full_group_by mode is ON — violations will cause errors."
        )

    if resolved_cols:
        col_hints_str = "\n".join(
            f"  '{kw}' → use one of: {', '.join(cols[:3])}"
            for kw, cols in resolved_cols.items()
        )
        lines.append(f"COLUMN HINTS from query (use these real column names):\n{col_hints_str}")

    return "\n".join(lines) if lines else ""


# ─────────────────────────────────────────────
# FIX 6: SELECT column resolver
# ─────────────────────────────────────────────

def build_select_hint(output_hints, resolved_cols, tables, schema_context):
    """
    FIX 6: Prevent SELECT * and semantic column mismatch.
    Returns a hint string for the prompt telling the LLM which columns to select.
    """
    if not output_hints:
        return ""

    suggested = []
    for hint in output_hints:
        if hint in resolved_cols:
            suggested.extend(resolved_cols[hint][:2])

    if not suggested:
        return ""

    return (
        "SELECT COLUMNS: The user wants to see these specific columns — "
        "do NOT use SELECT *. Use only: " + ", ".join(suggested)
    )


# ─────────────────────────────────────────────
# Agent 4 — Build SQL prompt
# ─────────────────────────────────────────────

def build_prompt(query, best_subgraph, schema, graph=None, validation_errors=None, entities=None):
    """
    ALL FIXES APPLIED:
    FIX 2: exact join conditions from join_map
    FIX 3: GROUP BY rules from action_intent
    FIX 4: subquery template when needed
    FIX 5: strict column list injected
    FIX 6: output column hints, SELECT * blocked
    """
    tables     = best_subgraph["tables"]
    join_map   = graph.get("join_map", {}) if graph else {}
    schema_ctx = get_table_schema_context(tables, schema)

    # Strict table+column block
    table_lines = []
    for tname in tables:
        if tname not in schema_ctx["tables"]:
            continue
        col_info = schema_ctx["tables"][tname]
        col_parts = [
            f"{col} ({col_info['column_types'].get(col, '?')})"
            for col in col_info["columns"]
        ]
        table_lines.append(f"  {tname}:\n    columns: {', '.join(col_parts)}")

    # FIX 2: join paths — prefer FK-declared, fall back to join_map
    join_lines = list(schema_ctx["join_paths"])
    if not join_lines:
        seen = set()
        for t1 in tables:
            for t2 in tables:
                if t1 != t2:
                    jp = join_map.get(t1, {}).get(t2)
                    if jp and jp not in seen:
                        join_lines.append(jp)
                        seen.add(jp)

    join_section = (
        "ALLOWED JOIN CONDITIONS (use these exactly, do not invent joins):\n"
        + "\n".join(f"  {j}" for j in join_lines)
        if join_lines else
        "No explicit FK join paths — infer joins only from _id column name patterns."
    )

    # FIX 3 + 4 + 6: intent instructions
    intent_instructions = ""
    select_hint         = ""
    if entities:
        action_intent = entities.get("action_intent", {})
        output_hints  = entities.get("output_hints", [])
        resolved_cols = resolve_column_hints(
            entities.get("keywords", []), schema, tables
        )
        intent_instructions = build_intent_instructions(action_intent, resolved_cols)
        select_hint         = build_select_hint(output_hints, resolved_cols, tables, schema_ctx)

    # FIX 5: correction section
    correction_section = ""
    if validation_errors:
        correction_section = (
            "PREVIOUS SQL HAD THESE ERRORS — FIX THEM:\n"
            + "\n".join(validation_errors)
            + "\n\n"
        )

    intent_block = ""
    if intent_instructions or select_hint:
        intent_block = "\nQUERY INTENT RULES:\n"
        if intent_instructions:
            intent_block += intent_instructions + "\n"
        if select_hint:
            intent_block += select_hint + "\n"

    return f"""You are an expert MySQL query generator.

STRICT RULES — follow ALL of these exactly:
1. ONLY use the tables listed below — NEVER invent or guess table names
2. ONLY use the columns listed for each table — NEVER guess column names
3. Use the join conditions provided exactly — do NOT assume FK relationships
4. NEVER use SELECT * — always name the specific columns to return
5. Every non-aggregated SELECT column MUST appear in GROUP BY (if aggregating)
6. Return ONLY the SQL query — no explanation, no markdown, no backticks

{correction_section}AVAILABLE TABLES AND EXACT COLUMNS:
{chr(10).join(table_lines)}

{join_section}
{intent_block}
User question: {query}

SQL:"""


# ─────────────────────────────────────────────
# Agent 4 — Call LLM for SQL
# ─────────────────────────────────────────────

def call_grok(prompt):
    headers = {
        "Authorization": f"Bearer {XAI_KEY}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":    MODEL_ID,
        "messages": [
            {
                "role":    "system",
                "content": (
                    "You are an expert MySQL query generator. "
                    "Return ONLY the SQL query. "
                    "Use ONLY the exact table names and column names provided in the prompt. "
                    "NEVER invent table or column names. "
                    "NEVER use SELECT *. "
                    "Always include GROUP BY when using aggregate functions with other columns. "
                    "No explanation, no markdown, no backticks."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "max_tokens":  600,
        "temperature": 0.1,
    }

    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        if response.status_code == 401:
            return "ERROR: Invalid API key."
        if response.status_code == 402:
            return "ERROR: Quota exceeded."
        if response.status_code == 429:
            return "ERROR: Rate limit. Wait and retry."
        response.raise_for_status()
        data = response.json()
        sql  = data["choices"][0]["message"]["content"].strip()
        sql  = re.sub(r"^```sql\s*", "", sql, flags=re.IGNORECASE)
        sql  = re.sub(r"^```\s*",    "", sql, flags=re.IGNORECASE)
        sql  = re.sub(r"\s*```$",    "", sql)
        return sql.strip()
    except requests.exceptions.Timeout:
        return "ERROR: Request timed out."
    except requests.exceptions.HTTPError as e:
        return f"ERROR: {e}\n{response.text[:200]}"
    except Exception as e:
        return f"ERROR: {str(e)}"


# ─────────────────────────────────────────────
# SQL Generation with Validation + Retry
# ─────────────────────────────────────────────

def generate_validated_sql(query, best, schema, graph, entities=None):
    """
    Generate SQL, validate against schema, retry with error feedback.
    Returns (sql, validation_errors, attempts_used)
    """
    tables     = best["tables"]
    schema_ctx = get_table_schema_context(tables, schema)
    errors     = []

    for attempt in range(MAX_SQL_RETRIES + 1):
        prompt = build_prompt(
            query, best, schema, graph,
            validation_errors=errors if attempt > 0 else None,
            entities=entities,
        )
        sql = call_grok(prompt)

        if sql.startswith("ERROR"):
            return sql, [], attempt + 1

        errors = validate_sql_against_schema(sql, schema_ctx)

        if not errors:
            return sql, [], attempt + 1

        print(f"[SQL Agent] Attempt {attempt+1} failed: {errors}")

    return sql, errors, MAX_SQL_RETRIES + 1


# ─────────────────────────────────────────────
# Agent 5 — SQL Execution
# ─────────────────────────────────────────────

def execute_sql(sql, config, max_rows=MAX_ROWS):
    try:
        import mysql.connector
    except ImportError:
        return {
            "success": False,
            "error": "mysql-connector-python not installed.",
            "rows": [], "columns": [], "row_count": 0, "elapsed_ms": 0,
        }

    import time
    start = time.time()

    try:
        conn   = mysql.connector.connect(
            host=config["host"], port=config["port"],
            database=config["database"],
            user=config["user"], password=config["password"],
            connect_timeout=10,
        )
        cursor = conn.cursor(buffered=True)
        cursor.execute(sql)
        columns  = [d[0] for d in cursor.description] if cursor.description else []
        rows     = cursor.fetchall()[:max_rows]
        cursor.close()
        conn.close()
        elapsed = round((time.time() - start) * 1000)
        return {
            "success": True, "error": None,
            "rows": [list(r) for r in rows],
            "columns": columns, "row_count": len(rows), "elapsed_ms": elapsed,
        }
    except Exception as e:
        return {
            "success": False, "error": str(e),
            "rows": [], "columns": [], "row_count": 0, "elapsed_ms": 0,
        }


def test_connection(config):
    try:
        import mysql.connector
        conn = mysql.connector.connect(
            host=config["host"], port=config["port"],
            database=config["database"],
            user=config["user"], password=config["password"],
            connect_timeout=5,
        )
        conn.close()
        return True, f"Connected to {config['database']} on {config['host']}"
    except ImportError:
        return False, "mysql-connector-python not installed."
    except Exception as e:
        return False, f"Connection failed: {str(e)}"


# ─────────────────────────────────────────────
# Render SQL results
# ─────────────────────────────────────────────

def render_results(result):
    if not result["success"]:
        st.error(f"Execution Error: {result['error']}")
        return

    col1, col2 = st.columns(2)
    col1.metric("Rows returned", result["row_count"])
    col2.metric("Query time",    f"{result['elapsed_ms']} ms")

    if result["row_count"] == 0:
        st.info("Query executed successfully but returned no rows.")
        return

    df  = pd.DataFrame(result["rows"], columns=result["columns"])
    st.dataframe(df, use_container_width=True, hide_index=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download as CSV", data=csv,
        file_name="query_results.csv", mime="text/csv",
    )


# ─────────────────────────────────────────────
# Sidebar — DB connection
# ─────────────────────────────────────────────

def db_config_sidebar():
    with st.sidebar:
        st.header("Database Connection")
        execute_enabled = st.toggle("Enable SQL Execution", value=False)

        if not execute_enabled:
            st.caption("Toggle on to connect your MySQL database.")
            return None

        st.divider()
        host     = st.text_input("Host",     value="localhost")
        port     = st.number_input("Port",   value=3306, step=1)
        database = st.text_input("Database", placeholder="your_db_name")
        user     = st.text_input("User",     placeholder="root")
        password = st.text_input("Password", type="password")

        config = {
            "host": host, "port": int(port),
            "database": database, "user": user, "password": password,
        }

        if st.button("Test Connection", use_container_width=True):
            if not database or not user:
                st.warning("Fill in database and user.")
            else:
                ok, msg = test_connection(config)
                if ok:
                    st.success(msg)
                    st.session_state["db_connected"] = True
                else:
                    st.error(msg)
                    st.session_state["db_connected"] = False

        if st.session_state.get("db_connected"):
            st.success("DB Connected")
        elif execute_enabled:
            st.warning("Not connected — test connection above.")

        st.divider()
        max_rows = st.slider("Max rows", 10, 500, MAX_ROWS, step=10)
        config["max_rows"] = max_rows
        return config if (execute_enabled and database and user) else None


# ─────────────────────────────────────────────
# Render Agent Pipeline
# ─────────────────────────────────────────────

def render_agent_pipeline(enriched, agent2_skipped, validation_errors, sql_attempts):
    st.subheader("Multi-Agent Pipeline")

    sql_status = "✅"
    if validation_errors:
        sql_status = f"⚠️ {sql_attempts} attempts"
    elif sql_attempts > 1:
        sql_status = f"✅ fixed in {sql_attempts} attempts"

    agents = [
        ("Agent 1", "Graph Builder",   "Rule-based schema graph",     "✅"),
        ("Agent 2", "LLM Edge Agent",  "Re-scores weak edges",        "Skipped" if agent2_skipped else "✅"),
        ("Agent 3", "Subgraph Agent",  "Traverses enriched graph",    "✅"),
        ("Agent 4", "SQL Agent",       "Generates validated SQL",     sql_status),
        ("Agent 5", "Execution Agent", "Runs SQL on MySQL",           "Needs DB"),
    ]

    cols = st.columns(5)
    for col, (num, name, desc, status) in zip(cols, agents):
        with col:
            st.markdown(f"**{num}**")
            st.caption(name)
            st.caption(desc)
            st.markdown(status)

    if enriched:
        st.divider()
        st.markdown("**Agent 2 — Edge Score Changes:**")
        rows = []
        for (t1, t2), scores in enriched.items():
            delta = round(scores["llm_score"] - scores["rule_score"], 4)
            arrow = "↑" if delta > 0 else "↓" if delta < 0 else "→"
            rows.append({
                "Table 1": t1, "Table 2": t2,
                "Rule Score": scores["rule_score"],
                "LLM Score":  scores["llm_score"],
                "Change":     f"{arrow} {delta:+.4f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="QueryAgent — NL to SQL",
        page_icon="🗂",
        layout="wide",
    )

    for key in ["db_connected", "generated_sql", "last_result", "last_best",
                "exec_result", "enriched", "agent2_skipped",
                "validation_errors", "sql_attempts", "last_entities"]:
        if key not in st.session_state:
            st.session_state[key] = (
                False if key in ("db_connected", "agent2_skipped")
                else [] if key == "validation_errors"
                else 1 if key == "sql_attempts"
                else None
            )

    st.title("QueryAgent")
    st.caption("Natural Language → SQL → Results  |  Multi-Agent Pipeline")
    st.divider()

    db_config     = db_config_sidebar()
    schema, graph = load_everything()

    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "Ask a question about your data",
            placeholder="e.g. Show employee name, department and leave balance",
        )
    with col2:
        st.write(""); st.write("")
        run = st.button("Generate SQL", use_container_width=True)

    if run and query.strip():

        with st.spinner("Agent 1: Building rule-based graph..."):
            result = get_best_subgraph(query, schema, graph)

        candidate_names = [c[0] for c in result["candidates"]]
        entities        = result["entities"]

        agent2_skipped = False
        if candidate_names:
            with st.spinner("Agent 2: LLM scoring weak edges..."):
                enriched = enrich_weak_edges(graph, candidate_names, schema)
            st.session_state["enriched"] = enriched
        else:
            enriched       = {}
            agent2_skipped = True

        st.session_state["agent2_skipped"] = agent2_skipped

        with st.spinner("Agent 3: Traversing enriched graph..."):
            result   = get_best_subgraph(query, schema, graph)
            entities = result["entities"]

        best = result["best_subgraph"]
        if not best:
            st.error("Could not find relevant tables for this query.")
            return

        with st.spinner("Agent 4: Generating SQL with schema validation..."):
            sql, validation_errors, sql_attempts = generate_validated_sql(
                query, best, schema, graph, entities=entities
            )

        st.session_state["generated_sql"]    = sql
        st.session_state["last_result"]      = result
        st.session_state["last_best"]        = best
        st.session_state["last_entities"]    = entities
        st.session_state["validation_errors"] = validation_errors
        st.session_state["sql_attempts"]     = sql_attempts
        st.session_state["exec_result"]      = None

    elif run and not query.strip():
        st.warning("Please enter a question first.")

    if st.session_state.get("generated_sql"):
        sql               = st.session_state["generated_sql"]
        result            = st.session_state["last_result"]
        best              = st.session_state["last_best"]
        entities          = st.session_state.get("last_entities") or {}
        enriched          = st.session_state.get("enriched") or {}
        agent2_skipped    = st.session_state.get("agent2_skipped", False)
        validation_errors = st.session_state.get("validation_errors") or []
        sql_attempts      = st.session_state.get("sql_attempts", 1)

        render_agent_pipeline(enriched, agent2_skipped, validation_errors, sql_attempts)
        st.divider()

        # ── Subgraph display ──
        st.subheader("Selected Subgraph")
        cols = st.columns(len(best["tables"]))
        for i, tname in enumerate(best["tables"]):
            with cols[i]:
                domain   = schema[tname].get("domain", "?")
                col_list = [c["name"] for c in schema[tname].get("columns", [])]
                pinned   = " ★" if tname in entities.get("master_targets", []) else ""
                st.markdown(f"**{tname}{pinned}**")
                st.caption(f"{domain}")
                st.caption(f"{', '.join(col_list[:5])}{'...' if len(col_list) > 5 else ''}")

        with st.expander("Subgraph score breakdown"):
            bd = best["breakdown"]
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Score",          best["score"])
            c2.metric("Edge Weight",    bd["avg_edge_weight"])
            c3.metric("Keyword Cov",    bd["keyword_coverage"])
            c4.metric("Seed Cov",       bd["seed_coverage"])
            c5.metric("Strong Edges",   bd.get("strong_edge_ratio", "—"))
            c6.metric("Penalty",        bd["irrelevance_penalty"])
            if best.get("low_confidence"):
                st.warning("Low confidence subgraph — results may be less accurate.")

        # ── Intent analysis ──
        if entities.get("action_intent"):
            ai = entities["action_intent"]
            with st.expander("Query intent analysis"):
                st.write(f"**Primary intent:** `{ai['primary']}`")
                st.write(f"**Needs GROUP BY:** {ai['needs_group_by']}")
                st.write(f"**Needs subquery:** {ai['needs_subquery']}")
                st.write(f"**Master targets:** {entities.get('master_targets', [])}")
                st.write(f"**Output hints:** {entities.get('output_hints', [])}")

        # ── Schema context injected ──
        tables     = best["tables"]
        schema_ctx = get_table_schema_context(tables, schema)
        with st.expander("Schema context injected into SQL Agent"):
            for tname, info in schema_ctx["tables"].items():
                st.markdown(f"**{tname}**: `{', '.join(info['columns'])}`")
            if schema_ctx["join_paths"]:
                st.markdown("**Join paths:**")
                for jp in schema_ctx["join_paths"]:
                    st.code(jp, language="sql")

        with st.expander("Prompt sent to SQL Agent"):
            prompt = build_prompt(
                result["query"], best, schema, graph,
                entities=entities
            )
            st.code(prompt, language="text")

        # ── Generated SQL ──
        st.subheader("Generated SQL")
        if sql.startswith("ERROR"):
            st.error(sql)
        else:
            st.code(sql, language="sql")

            if validation_errors:
                st.warning(
                    f"Schema validation found {len(validation_errors)} issue(s) "
                    f"after {sql_attempts} attempt(s). Review before running:"
                )
                for err in validation_errors:
                    st.caption(err)
            else:
                note = f" (self-corrected in {sql_attempts} attempts)" if sql_attempts > 1 else ""
                st.success(
                    f"{len(best['tables'])} tables  |  "
                    f"Schema validated{note}  |  "
                    f"Subgraph score: {best['score']}  |  "
                    f"Enriched edges: {len(enriched)}"
                )

            # ── Agent 5: Execution ──
            st.divider()
            st.subheader("Agent 5: Query Results")

            if db_config is None:
                st.info(
                    "Enable SQL Execution in the sidebar to run this query "
                    "against your MySQL database."
                )
            else:
                max_rows   = db_config.pop("max_rows", MAX_ROWS)
                edited_sql = st.text_area(
                    "Review / edit SQL before running",
                    value=sql, height=120,
                    key=f"sql_editor_{hash(sql)}",
                )

                col_run, _ = st.columns([1, 3])
                with col_run:
                    run_query = st.button("Run Query", use_container_width=True)

                if run_query:
                    pre_errors = validate_sql_against_schema(
                        edited_sql,
                        get_table_schema_context(tables, schema)
                    )
                    if pre_errors:
                        st.error("Cannot execute — SQL has schema errors:")
                        for err in pre_errors:
                            st.caption(err)
                    else:
                        with st.spinner("Executing query..."):
                            exec_result = execute_sql(edited_sql, db_config, max_rows)
                        st.session_state["exec_result"] = exec_result

                if st.session_state.get("exec_result"):
                    render_results(st.session_state["exec_result"])

        with st.expander("All candidate tables considered"):
            for tname, score in result["candidates"]:
                domain = schema[tname].get("domain", "?")
                pinned = " ★ PINNED" if tname in entities.get("master_targets", []) else ""
                st.write(f"  **{tname}** — score `{score}` — {domain}{pinned}")


if __name__ == "__main__":
    main()