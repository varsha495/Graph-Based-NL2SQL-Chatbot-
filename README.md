# QueryAgent — Graph-Based Text-to-SQL System

Ask questions in plain English. Get back validated, executable SQL and live results — without ever exposing your full database schema to an LLM.

---

## Project Overview

Large production databases routinely have hundreds of tables. Sending that entire schema into an LLM prompt every time a user asks a question is expensive, slow, and actively hurts SQL quality: the model has to search through hundreds of irrelevant tables and columns, which is exactly the condition under which LLMs hallucinate table names, invent columns, and build wrong joins.

**QueryAgent** solves this with a graph-based retrieval step that sits *between* the user's question and the LLM:

- The full database schema (`schema.json`, 505 tables in the bundled HRMS+CRM example) is converted into a **weighted relationship graph**, where tables are nodes and edges represent how strongly two tables are related (foreign keys, shared columns, shared business domain).
- When a user asks a question, the system identifies the handful of tables that are actually relevant and **traverses the graph** to pull out a small, tightly connected subgraph — typically 2 to 4 tables.
- Only that subgraph's exact table names, column names, and join paths are sent to the LLM.

This is the core idea behind why graph-based schema retrieval is useful here: it turns a "search 500 tables" problem into a "search 4 tables" problem before the LLM ever sees a token of schema. Reducing schema context this way directly improves SQL generation quality because the model is constrained to a small, explicit vocabulary of real table/column names and real join conditions — there is far less room to invent something that doesn't exist, and the prompt itself states the exact JOIN syntax to use rather than asking the LLM to infer it.

## Highlights

- **Multi-agent pipeline** — five distinct agents (graph builder, LLM edge scorer, subgraph traversal, SQL generation, SQL execution) each with a single responsibility and visible intermediate output in the UI.
- **Schema-grounded generation** — the LLM is given only real table/column names and real FK join paths for the selected subgraph; `SELECT *` is explicitly banned in the prompt.
- **Self-correcting SQL** — generated SQL is checked against the schema with a regex-based validator (unknown tables, unknown columns, missing `GROUP BY`); failures are fed back into a retry prompt up to a configurable retry limit.
- **Hybrid scoring** — table-relationship edges are scored by deterministic rules (FK declarations, shared columns, domain similarity) *and* optionally re-scored by an LLM for ambiguous pairs, blended so the LLM can only add signal, never degrade a known-good rule-based edge.
- **Read-only execution safety** — a dedicated executor blocks `INSERT/UPDATE/DELETE/DROP/TRUNCATE/ALTER/CREATE` and enforces a hard row cap before any query touches the database.
- **Full pipeline transparency** — the Streamlit UI shows candidate tables, subgraph scoring breakdown, detected query intent, the exact schema context and prompt sent to the LLM, and the generated SQL before execution.

## Key Features

*(Each item below is implemented in the code, not assumed.)*

- Schema loading from a JSON schema file (`graph_builder.load_schema`)
- Weighted semantic + structural graph construction over all table pairs (`graph_builder.build_graph`)
- FK-first edge scoring with three tiers: explicit FK, heuristic FK (naming pattern match), shared-column signal (`structural_score`)
- Edge-strength classification (`strong` / `medium` / `weak` / `noise`) used to bias traversal toward FK-backed paths
- Cross-domain false-connection dampening (e.g. generic suffix collisions like `*_categories`)
- LLM-based edge re-scoring for "weak" edges only, via Groq's `llama-3.3-70b-versatile`, blended with the rule score (`llm_graph_agent.score_pair_with_llm`)
- Natural-language query tokenization with a stop-word list, column/table/domain keyword matching (`query_understanding.extract_entities`)
- **Master-table pinning** — if a query mentions "employee", "customer", "vendor", etc., the matching master table is forced into the candidate set regardless of its raw score (`find_master_targets`)
- **Action-intent detection** — regex-based detection of aggregation (`COUNT`/`SUM`/`AVG`/`MAX`/`MIN`), comparison-to-average (triggers subquery template), `GROUP BY` needs, `HAVING` patterns, and `NOT EXISTS` / `EXISTS` exclusion patterns (`detect_action_intent`)
- Column-alias resolution mapping natural-language terms (e.g. "salary") to real column name fragments across candidate tables (`resolve_column_hints`)
- Output-column hint extraction so the SQL Agent selects only the columns the user actually asked for, never `SELECT *`
- Multi-strategy subgraph generation: single-seed expansion, seed-pair combinations, and shared-neighbor growth, scored on edge weight, keyword coverage, seed coverage, join compactness, master-target coverage, table-type quality, and strong-edge ratio, with a penalty for off-topic tables (`subgraph_traversal.score_subgraph`)
- Confidence-based re-traversal: if the best subgraph scores below threshold, a second traversal pass with relaxed edge thresholds is attempted automatically
- Strict schema-context extraction per subgraph — exact column lists, column types, and FK-derived join strings (`get_table_schema_context`)
- Prompt construction that injects: allowed tables/columns, exact join conditions, GROUP BY rules, subquery templates, output-column constraints, and (on retry) the prior SQL's validation errors
- SQL validation against the live subgraph schema: unknown table detection, unknown column detection (via alias resolution), and missing-`GROUP BY`-with-aggregate detection
- Up to 2 automatic regeneration retries when validation fails, with the validator's error messages fed back into the next prompt
- Read-only SQL executor with a forbidden-statement regex guard and an automatic `LIMIT` injection if the LLM's SQL omits one
- Streamlit front end: DB connection sidebar with a "Test Connection" button, editable SQL before execution, results table with CSV download, and a five-agent status panel showing per-agent outcome

## Technologies Used

| Category | Technology |
|---|---|
| Language | Python 3 |
| Web UI | Streamlit |
| Database | MySQL (via `mysql-connector-python`) |
| LLM Provider | Groq API (`llama-3.3-70b-versatile`, OpenAI-compatible chat completions endpoint) |
| Data handling | `pandas` |
| HTTP | `requests` |
| Graph & NLP logic | Pure Python (`re`, `itertools`, `collections`) — no ML/embedding models, no vector database |
| Schema format | JSON (`schema.json`) |

## System Architecture

The pipeline runs in eight stages:

1. **Schema Upload** — `schema.json` is loaded once at startup (`load_schema`) and cached by Streamlit (`@st.cache_resource`).
2. **Graph Construction** — every table pair is scored and a weighted adjacency graph is built (`build_graph`), with FK-declared relationships scored highest and dampened name-collision edges filtered out below a threshold.
3. **Query Understanding** — the user's natural-language question is tokenized, master entities are pinned, action intent (aggregate/subquery/HAVING/NOT EXISTS/etc.) is detected, and column-alias hints are resolved.
4. **Graph Traversal** — candidate tables (from step 3) are expanded and combined into multiple candidate subgraphs using the weighted adjacency graph.
5. **Subgraph Extraction** — each candidate subgraph is scored on edge weight, keyword coverage, master-target coverage, join compactness, and strong-edge ratio; the highest scorer is selected. If confidence is low, traversal is relaxed and retried.
6. **LLM-Based SQL Generation** — the selected subgraph's exact tables, columns, and FK join paths are assembled into a strict prompt and sent to Groq's LLM, which returns SQL only.
7. **SQL Execution** — generated SQL is validated against the actual schema, then (if the user has enabled and tested a DB connection) executed read-only against MySQL with a row cap.
8. **Result Visualization** — results are rendered as a Streamlit dataframe with row count, execution time, and a CSV download button.

```text
┌──────────────┐     ┌───────────────────┐     ┌─────────────────────┐
│ schema.json  │────▶│   Graph Builder    │────▶│  Weighted Schema     │
│ (505 tables) │     │ (graph_builder.py) │     │  Graph (adjacency,   │
└──────────────┘     └───────────────────┘     │  strength, join_map) │
                                                 └──────────┬───────────┘
                                                            │
 ┌───────────────────────┐                                 │
 │  User NL Question     │                                 │
 └───────────┬────────────┘                                │
             ▼                                              │
 ┌─────────────────────────┐                                │
 │  Query Understanding    │  master targets, intent,       │
 │ (query_understanding.py)│  keyword/column hints          │
 └───────────┬─────────────┘                                │
             ▼                                              ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │              Subgraph Traversal (subgraph_traversal.py)         │
 │   candidate tables → multiple subgraphs → scored → best picked  │
 └───────────────────────────────┬───────────────────────────────┘
                                  │  (optional) LLM Edge Agent
                                  │  re-scores weak edges
                                  │  (llm_graph_agent.py via Groq)
                                  ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │     SQL Agent — Prompt Builder + Groq LLM call (APP.py)         │
 │     strict tables/columns + exact joins + intent rules          │
 └───────────────────────────────┬───────────────────────────────┘
                                  ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │   SQL Validator (schema check) → retry loop (max 2 retries)     │
 └───────────────────────────────┬───────────────────────────────┘
                                  ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │  SQL Executor (sql_executor.py / APP.py) — read-only, row-capped │
 │  → MySQL (db_connector.py)                                       │
 └───────────────────────────────┬───────────────────────────────┘
                                  ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │         Streamlit Result Table + CSV Download                  │
 └─────────────────────────────────────────────────────────────────┘
```

## Folder Structure

```
queryagent/
├── APP.py                 # Streamlit app — orchestrates all 5 agents, prompt building,
│                           # validation, retries, and result rendering
├── graph_builder.py        # Schema loader + weighted graph construction (Agent 1)
├── llm_graph_agent.py       # Groq-based edge re-scoring + rule-vs-LLM comparison CLI (Agent 2)
├── query_understanding.py   # NL query parsing: keywords, master targets, intent, column hints
├── subgraph_traversal.py    # Graph traversal + subgraph scoring (Agent 3)
├── sql_executor.py          # Standalone safe SQL execution module (read-only guard, row cap)
├── db_connector.py          # MySQL connection factory + connection test utility
├── schema.json              # Source-of-truth schema definition (tables, columns, FKs, domains)
├── llm_scores.json          # Sample output: LLM-vs-rule edge score comparisons for sanity-checking the graph

```

## Module Responsibilities

**`APP.py`**
The Streamlit entry point and orchestration layer. Loads and caches the schema/graph, runs weak-edge LLM enrichment, calls the subgraph traversal, builds the strict SQL-generation prompt (table/column lists, join paths, intent rules, SELECT-column hints, prior validation errors on retry), calls Groq for SQL, validates the SQL against the schema with `validate_sql_against_schema`, retries up to `MAX_SQL_RETRIES` times, and renders every stage of the pipeline plus the final results table with CSV export. Also contains its own `execute_sql`/`test_connection` helpers for the sidebar DB connection flow.

**`graph_builder.py`**
Loads `schema.json` and builds the weighted relationship graph. Computes table-name token similarity, column-name/Jaccard similarity, domain-group similarity, and structural (FK) scores; blends them into a final edge score; classifies each edge's strength; and extracts the exact FK-based join condition string for each edge. Exposes `get_table_schema_context()`, which strips a given table list down to its real columns, types, and join paths for safe prompt injection.

**`llm_graph_agent.py`**
A secondary scoring agent that asks Groq's LLM to rate how related two tables are, using a calibrated 0–1 rubric designed to avoid score collapse to 0 or 1. `score_pair_with_llm()` is called live from `APP.py` to re-score only "weak" edges (0.28–0.45) found by the rule-based graph, then blends the LLM score with the rule score (`blend_scores`) so the LLM can raise a score but never silently lower a rule-confirmed one. Also ships a standalone CLI (`run_agent` / `print_report`) for offline comparison of LLM scores against the rule-based formula across sampled table pairs, writing results to a JSON report — `llm_scores.json` is an example schema-graph node/edge export consistent with this comparison workflow.

**`query_understanding.py`**
Converts the raw natural-language question into structured signals: tokenized keywords (with a stop-word filter), column-name and table-name token hits, domain hints, **master-target pinning** (forces entity tables like `employees` or `customers` into the candidate set when mentioned), **action-intent detection** (aggregate count/sum/avg/max-min, comparison, filter, subquery, HAVING, NOT EXISTS/EXISTS), and **output-column hints** for the eventual `SELECT` clause. `resolve_column_hints()` maps natural-language terms (e.g. "salary", "department") to real `table.column` references using a keyword-to-column-fragment alias map. `find_candidate_tables()` scores every table against these signals and returns a ranked candidate list.

**`subgraph_traversal.py`**
Takes the candidate tables from `query_understanding.py` and the adjacency graph from `graph_builder.py`, and generates many possible subgraphs (single-seed expansion, seed-pair/triple combinations, shared-neighbor growth). Each subgraph is scored on a weighted formula combining average edge weight, keyword coverage, seed coverage, join compactness, master-target coverage, table-type quality (favoring master tables over junction/log tables), and strong-edge ratio, minus an irrelevance penalty for tables outside the seed neighborhood. If the best subgraph's score is below a confidence threshold, a second pass with relaxed edge thresholds is run automatically. `get_best_subgraph()` is the single entry point `APP.py` calls.

**`sql_executor.py`**
A standalone, reusable SQL execution module independent of Streamlit. `is_safe_query()` blocks `INSERT/UPDATE/DELETE/DROP/TRUNCATE/ALTER/CREATE/REPLACE/CALL/EXEC` statements via regex. `execute_sql()` connects via `db_connector.get_connection`, injects a `LIMIT` clause if the query doesn't already have one, executes, and returns a structured result dict (`success`, `columns`, `rows`, `row_count`, `truncated`, `elapsed_ms`, `error`).

**`db_connector.py`**
Thin wrapper around `mysql.connector.connect()`. `get_connection()` builds a connection from a config dict (host, port, database, user, password, timeout). `test_connection()` opens a connection, runs `SELECT 1`, fully drains the cursor (to avoid MySQL's "unread result" error), and closes the connection — used for the sidebar's "Test Connection" button.

**`schema.json`**
The structured schema definition consumed by `graph_builder.py`. For each of the 505 tables it specifies `columns` (name, type, nullability, description), `primary_key`, `foreign_keys` (column → `table(column)` reference), `domain` (a named business area like "HR Core" or "Finance & Accounting"), approximate `rows` count, and sample `dummy_data`.

**`llm_scores.json`**
A worked example of the schema graph's node list and a sample of scored edges (including their natural-language `reason`), useful for inspecting how the rule-based scoring formula explains its decisions on specific table pairs.

## Database Integration

The connection layer is intentionally minimal and explicit:

- `db_connector.get_connection(config)` opens a fresh `mysql.connector` connection per call (no persistent pool) using `host`, `port`, `database`, `user`, `password`, and a connection timeout.
- The Streamlit sidebar (`db_config_sidebar` in `APP.py`) collects these credentials interactively and provides a **Test Connection** button before execution is allowed.
- SQL execution always goes through a safety check first: `is_safe_query()` (in `sql_executor.py`) or the equivalent regex guard logic blocks any non-`SELECT` statement.
- Before running, the SQL is also re-validated against the selected subgraph's schema (`validate_sql_against_schema`) so a user-edited query can't silently reference a non-existent table/column.
- Execution always enforces a row cap (`MAX_ROWS`, default 500) — either via an injected `LIMIT` clause or by slicing the fetched result set.
- Every connection and cursor is explicitly closed in a `finally` block, and `cursor(buffered=True)` plus a full `fetchall()` drain is used to avoid MySQL's "unread result found" errors.

## Graph-Based Retrieval Approach

**Graph creation.** `build_graph()` evaluates every pair of tables in the schema (`itertools.combinations`) and computes a single blended score per pair from two independent signals: a **semantic score** (table-name token overlap, shared column names, business-domain match) and a **structural score** (explicit FK declarations, heuristic FK-style column naming, shared `_id` columns). Pairs with an explicit FK get the structural score weighted at 60% and semantic at 40%; pairs with no structural signal are scored on semantics alone. Edges below a fixed threshold (0.28) are discarded entirely, and additional dampening is applied to likely false positives such as two tables only sharing a generic suffix like `_categories`.

**Node and edge representation.** Each table is a node carrying its schema (columns, types, FKs, domain). Each edge stores a final score, a strength tier (`strong`/`medium`/`weak`), a relationship type (`explicit_fk`, `heuristic_fk`, `shared_fk_col`, or pure semantic), and — when derivable from FK declarations — the exact join condition string (e.g. `employees.dept_id = departments.id`).

**Traversal strategy.** Starting from the keyword-matched candidate tables, `subgraph_traversal.py` grows several candidate subgraphs in parallel: expanding outward from single seeds along the strongest-available edges, combining top seed tables directly, and growing any partial subgraph toward whichever neighboring table is most strongly connected to the group as a whole. Table type (master vs. detail vs. junction vs. log) influences which neighbors are preferred during expansion.

**Subgraph extraction.** Every candidate subgraph is scored on a weighted combination of average edge weight, keyword coverage, seed coverage, join compactness, pinned master-target coverage, table-type quality, and strong/FK-edge ratio, minus a penalty for tables outside the seed's neighborhood. The single highest-scoring subgraph (capped at `MAX_TABLES = 4` tables) is selected; if its score falls below a confidence threshold, the traversal is repeated with relaxed edge thresholds to try to find something better.

**Why this reduces irrelevant schema context.** Because only the 2–4 tables in the winning subgraph (plus their exact columns and join paths) are ever serialized into the LLM prompt, the model never sees the other 500 tables in the schema. This removes the opportunity for the LLM to pick a structurally similar but wrong table, invent a column that exists on a different table, or guess at a join path — the prompt states explicitly "ONLY use the tables/columns listed below" and "use the join conditions provided exactly," and a downstream validator double-checks compliance before any SQL is executed.

## End-to-End Workflow

1. The schema (`schema.json`) is loaded and the weighted relationship graph is built once and cached.
2. The user enters a natural-language question in the Streamlit text input and clicks "Generate SQL".
3. **Agent 1 (Graph Builder)**: the cached schema graph is reused (already built at startup).
4. Query understanding extracts keywords, pins master target tables, detects action intent (aggregation/subquery/HAVING/NOT EXISTS/etc.), and resolves column-alias hints.
5. A first pass of candidate tables and subgraphs is produced.
6. **Agent 2 (LLM Edge Agent)**: any edges among the candidate tables that fall in the "weak" score band are re-scored by Groq's LLM and blended back into the adjacency graph.
7. **Agent 3 (Subgraph Agent)**: traversal is re-run on the (now possibly enriched) graph; the best-scoring subgraph of up to 4 tables is selected, with automatic relaxed re-traversal if confidence is low.
8. The strict schema context (exact columns, types, FK join paths) for the selected subgraph is extracted.
9. **Agent 4 (SQL Agent)**: a prompt containing only those tables/columns/joins, plus intent-specific instructions (GROUP BY rules, subquery template, output-column constraints), is sent to Groq, which returns SQL only.
10. The generated SQL is validated against the real schema (unknown tables/columns, missing GROUP BY); if invalid, the errors are fed back into a new prompt and regeneration is retried (up to 2 retries).
11. The final SQL, the subgraph score breakdown, the query intent analysis, and the exact prompt sent to the LLM are all displayed in the UI.
12. If the user has enabled and tested a database connection, they can review/edit the SQL and click "Run Query".
13. **Agent 5 (Execution Agent)**: the SQL is re-validated against the schema, then executed read-only against MySQL with a row cap and forbidden-statement guard.
14. Results are rendered as a table with row count and execution time, with a CSV download option.

## Installation and Setup

**Prerequisites**
- Python 3.10+
- A running MySQL server (optional — only required if you want to execute generated SQL, not just generate it)
- A Groq API key ([console.groq.com](https://console.groq.com))

**Dependencies**

```bash

pip install -r requirements.txt
```
## API Key Configuration

The application uses an environment variable to access the Groq API securely.

1. Create a `.env` file in the project root.
2. Add your API key:

   ```env
   GROQ_API_KEY=your-groq-api-key-here
   ```

3. Never commit your `.env` file. It is excluded through `.gitignore`.
4. Use `.env.example` as a template.

## How to Run

```bash
streamlit run APP.py
```

(The file's own docstring also lists `py -m streamlit run APP.py` for Windows.)

This opens the QueryAgent UI in your browser. From the sidebar you can optionally toggle "Enable SQL Execution" and enter your MySQL credentials to allow live query execution; without it, the app will still generate and display validated SQL.

## Sample User Journey

1. User opens the app; the schema graph for the 505-table HRMS+CRM database has already been built and cached.
2. User types: *"Show employee name, department and leave balance"*.
3. Query understanding pins `employees` as a master target, detects a plain `lookup` intent (no aggregation), and resolves "leave balance" to a real column via the alias map.
4. The subgraph agent selects a small connected set of tables (e.g. `employees`, `departments`, `leave_balances`) joined on their real foreign keys.
5. The SQL Agent receives a prompt listing only those tables' exact columns and join conditions, and returns a SQL `SELECT` with explicit columns and joins — no `SELECT *`.
6. The validator confirms every referenced table/column exists in the subgraph schema.
7. The user enables SQL execution, enters their MySQL credentials, clicks "Test Connection", then "Run Query".
8. Results are shown as a table (row count, query time) with a "Download as CSV" button.

## Technical Challenges Solved

- **Flat, uninformative graph scoring** — an earlier version of the scoring formula gave nearly all table pairs a similar mid-range score (avg ≈ 0.34), giving traversal no real signal to follow. This was fixed by re-weighting the formula (FK-first scoring, lower table-name weight, higher column weight) so FK-backed pairs score meaningfully higher than coincidental name matches.
- **False positives from generic naming** — tables that only share a common suffix like `_categories` or `_logs` were being scored as related. A dedicated dampening rule detects when the only shared tokens are generic suffixes and reduces the score accordingly.
- **LLM score collapse** — when asked to rate table relatedness with an open scale, the LLM tended to default to 0.0 for anything uncertain, which would have poisoned the graph with false "unrelated" signals. The prompt was rewritten with an explicit calibrated rubric and an instruction to avoid defaulting to 0.0, and parser failures return `None` (skipped) rather than a fake 0.0.
- **LLM scores degrading a known-good rule edge** — `blend_scores()` takes the max of the raw rule score and the weighted blend, so an LLM re-score can only raise an edge's confidence, never lower one the rule-based graph already trusted.
- **Schema hallucination in SQL generation** — rather than trust the LLM to remember real column names across a long prompt, the system extracts the exact column list and FK join paths for only the selected subgraph and states them as hard constraints ("ONLY use the columns listed... do NOT invent joins"), then independently re-validates the LLM's output against that same schema.
- **Aggregation without GROUP BY** — a regex-based check (`_has_non_aggregated_select_cols`) detects when an aggregate function is combined with non-aggregated SELECT columns but no `GROUP BY`, a common MySQL `only_full_group_by` failure mode, and flags it for correction.
- **Low-confidence subgraph selection** — rather than always accepting whatever subgraph scores highest on the first pass, the traversal automatically re-runs with relaxed edge thresholds when the best score is below a confidence threshold, and the UI explicitly warns the user when a low-confidence subgraph is being used.
- **MySQL "unread result found" errors** — connection testing avoids `conn.ping()` and instead runs a buffered `SELECT 1` with a full `fetchall()` drain before closing the connection.

## Future Enhancements

- Move the Groq API key out of source code entirely and into environment-variable-based configuration (currently a hardcoded key exists in two files and should be rotated immediately).
- Persist and version the rule-vs-LLM edge comparison reports (`llm_graph_agent.py`'s CLI output) to track schema-graph quality over time as the schema evolves.
- Support additional SQL dialects (PostgreSQL, SQL Server) beyond MySQL.
- Add a feedback loop where a user can mark a generated SQL query as incorrect, feeding that signal back into future master-target pinning or column-alias resolution.
- Cache LLM edge re-scoring results across sessions instead of re-querying Groq for the same weak edge on every query.
- Expand the column-alias map and domain-keyword map to be schema-derived rather than hand-maintained, so the system generalizes to schemas beyond the bundled HRMS+CRM example.

## Resume Highlights

- Designed and built a graph-based schema-retrieval pipeline for text-to-SQL generation, reducing LLM schema context from 500+ tables to a relevant 2–4 table subgraph per query, directly reducing hallucinated table/column references.
- Implemented a hybrid table-relationship scoring system combining deterministic foreign-key/structural analysis with LLM-based re-scoring, using a max-blend strategy so LLM signal could only improve — never degrade — rule-based graph confidence.
- Built a multi-stage natural-language query understanding module performing intent classification (aggregation, subquery, HAVING, NOT EXISTS/EXISTS detection), master-entity pinning, and column-alias resolution using rule-based NLP, without relying on embeddings or a vector database.
- Engineered a self-correcting SQL generation loop: schema-aware validation of LLM output (unknown table/column detection, missing GROUP BY detection) with automatic retry-with-error-feedback, improving SQL correctness without manual intervention.
- Implemented database-safety guarantees for an LLM-driven SQL pipeline: read-only statement filtering, automatic row-limit injection, and pre-execution schema re-validation of user-edited queries.
- Delivered a transparent, multi-agent Streamlit interface exposing every pipeline stage (candidate tables, subgraph scoring breakdown, detected intent, injected schema context, exact LLM prompt) for debuggability and stakeholder trust in generated SQL.

## Repository Description

Graph-based Text-to-SQL agent for large MySQL schemas: builds a weighted schema relationship graph, retrieves only the relevant subgraph for a natural-language question, and generates schema-validated SQL via an LLM — keeping the full database schema out of the prompt.

## GitHub Topics

`text-to-sql` `nl2sql` `schema-graph` `llm-agents` `groq` `streamlit` `mysql` `query-understanding` `graph-traversal` `python` `multi-agent-system` `sql-generation`

## Author

## Author

**Varsha Dhandapani**
Student Developer | Python | DBMS | Machine Learning

[https://github.com/varsha495](https://github.com/varsha495)
