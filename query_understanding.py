"""
STEP 4-5: Query Understanding
==============================
FIXES in this version:
  1. WRONG TABLE SELECTION — master_targets enforced; if query mentions
     "customers/employees/products" the matching master table is pinned
     as a required candidate regardless of scoring order.
  2. SEMANTIC MISMATCH — output_hints extracted so SQL Agent picks only
     relevant columns instead of SELECT *.
  3. ACTION INTENT detection expanded — aggregation / comparison / filter
     signals passed to SQL Agent to trigger correct query patterns.
  4. COLUMN ALIAS HINTS — maps query words to likely column name fragments
     so Agent 4 searches schema for the right column instead of guessing.
  5. Improved stop-word list — removes false keyword hits.

  FIX A (v2): resolve_column_hints() is now called inside find_candidate_tables()
              and returned in the result dict so the SQL Agent can use it.
  FIX B (v2): detect_action_intent() now detects HAVING, NOT EXISTS, NOT IN,
              EXISTS, EXCEPT patterns and sets needs_having / needs_not_exists flags.
  FIX C (v2): Subquery intent now distinguishes self-join subqueries (same table)
              from cross-table subqueries so SQL Agent generates the correct pattern.
"""

import re
from graph_builder import load_schema, build_graph

# ─────────────────────────────────────────────
# Table type classification
# ─────────────────────────────────────────────

TABLE_TYPE_WEIGHTS = {
    "master":   1.6,
    "detail":   1.2,
    "junction": 0.8,
    "log":      0.5,
}


def get_table_type(table_name: str) -> str:
    t = table_name.lower()
    if any(x in t for x in ["log", "history", "audit"]):
        return "log"
    if any(x in t for x in ["mapping", "map", "link", "junction"]):
        return "junction"
    if any(x in t for x in ["details", "items", "lines"]):
        return "detail"
    return "master"


# ─────────────────────────────────────────────
# FIX 3 + FIX B: Action intent + aggregation + complex condition detection
# ─────────────────────────────────────────────

ACTION_PATTERNS = {
    "aggregate_count": [
        r"\bhow many\b", r"\bcount\b", r"\bnumber of\b",
    ],
    "aggregate_sum": [
        r"\btotal\b", r"\bsum\b", r"\bsum of\b",
    ],
    "aggregate_avg": [
        r"\baverage\b", r"\bavg\b", r"\bmean\b",
    ],
    "aggregate_max_min": [
        r"\bhighest\b", r"\blowest\b", r"\bmax\b", r"\bmin\b",
        r"\btop\b", r"\bbottom\b",
    ],
    "comparison": [
        r"\babove average\b", r"\bbelow average\b", r"\bmore than\b",
        r"\bless than\b", r"\bgreater than\b", r"\bexceeds\b",
        r"\bhigher than\b", r"\blower than\b",
    ],
    "filter": [
        r"\bwhere\b", r"\bonly\b", r"\bactive\b", r"\bpending\b",
        r"\bopen\b", r"\bclosed\b", r"\bthis month\b", r"\bthis year\b",
        r"\btoday\b", r"\bcurrent\b",
    ],
}

SUBQUERY_TRIGGERS = [
    r"\babove average\b", r"\bbelow average\b",
    r"\bmore than.{0,20}average\b", r"\bless than.{0,20}average\b",
    r"\bexceeds.{0,20}average\b", r"\bhigher than.{0,20}average\b",
]

GROUP_BY_TRIGGERS = [
    r"\bper\b", r"\bfor each\b", r"\bby\b", r"\bgroup\b",
    r"\beach\b", r"\bevery\b", r"\bbreakdown\b",
]

# FIX B: HAVING clause triggers
HAVING_TRIGGERS = [
    r"\bhaving\b",
    r"\bwith more than\b", r"\bwith at least\b", r"\bwith less than\b",
    r"\bwith total\b", r"\bwith count\b", r"\bwith average\b",
    r"\bwhere count\b", r"\bwhere total\b", r"\bwhere sum\b",
    r"\bat least \d+\b", r"\bmore than \d+ .{0,20}(order|item|record|sale|ticket|invoice)\b",
    r"\bgreater than \d+\b",
]

# FIX B: NOT EXISTS / NOT IN triggers  (detect exclusion patterns)
NOT_EXISTS_TRIGGERS = [
    r"\bnot.{0,10}exist\b", r"\bnever\b", r"\bnot in\b",
    r"\bno .{0,15}(order|invoice|payment|purchase|ticket|record)\b",
    r"\bwithout (any |a )?(order|invoice|payment|purchase|ticket|record|sale)\b",
    r"\bwho (have|has) not\b", r"\bwho (do|does)n.t\b",
    r"\bemployees? (who|that) (have|has) not\b",
    r"\bcustomers? (who|that) (have|has) not\b",
    r"\bnever (ordered|purchased|paid|submitted|raised)\b",
]

# FIX B: EXISTS (positive existence check)
EXISTS_TRIGGERS = [
    r"\bwho (have|has) (any|at least one)\b",
    r"\bthat (have|has) (any|at least one)\b",
    r"\bwith (at least one|any) .{0,20}(order|invoice|ticket|record)\b",
]


def detect_action_intent(query: str) -> dict:
    q = query.lower()
    actions = []
    for action, patterns in ACTION_PATTERNS.items():
        if any(re.search(p, q) for p in patterns):
            actions.append(action)

    needs_subquery   = any(re.search(p, q) for p in SUBQUERY_TRIGGERS)
    needs_group_by   = any(re.search(p, q) for p in GROUP_BY_TRIGGERS)
    # FIX B: new complex condition flags
    needs_having     = any(re.search(p, q) for p in HAVING_TRIGGERS)
    needs_not_exists = any(re.search(p, q) for p in NOT_EXISTS_TRIGGERS)
    needs_exists     = any(re.search(p, q) for p in EXISTS_TRIGGERS)

    # FIX C: for AVG subqueries, flag whether it's a self-table comparison
    # (salary above average → same table) vs cross-table
    # SQL Agent uses this to know whether to add a subquery on the same table
    # or reference another table's aggregate
    self_subquery = needs_subquery and any(
        kw in q for kw in ["salary", "price", "amount", "cost", "score",
                            "balance", "quantity", "rating", "age"]
    )

    if needs_not_exists:
        primary = "not_exists"
    elif needs_subquery:
        primary = "subquery_comparison"
    elif needs_having:
        primary = "having_filter"
    elif needs_exists:
        primary = "exists_check"
    elif "aggregate_count" in actions:
        primary = "aggregate_count"
    elif "aggregate_avg" in actions:
        primary = "aggregate_avg"
    elif "aggregate_sum" in actions:
        primary = "aggregate_sum"
    elif "aggregate_max_min" in actions:
        primary = "aggregate_max_min"
    elif "comparison" in actions:
        primary = "comparison"
    elif "filter" in actions:
        primary = "filter"
    else:
        primary = "lookup"

    return {
        "primary":          primary,
        "all":              actions,
        "needs_group_by":   needs_group_by or any(
            a.startswith("aggregate") for a in actions
        ),
        "needs_subquery":   needs_subquery,
        "needs_having":     needs_having,       # FIX B
        "needs_not_exists": needs_not_exists,   # FIX B
        "needs_exists":     needs_exists,       # FIX B
        "self_subquery":    self_subquery,       # FIX C
    }


# ─────────────────────────────────────────────
# FIX 4: Column alias hints
# ─────────────────────────────────────────────

COLUMN_ALIAS_MAP = {
    "salary":       ["salary", "basic_salary", "gross_salary", "net_salary", "ctc"],
    "name":         ["name", "full_name", "first_name", "employee_name"],
    "department":   ["department", "dept_name", "department_name"],
    "balance":      ["balance", "leave_balance", "remaining_days", "available_days"],
    "status":       ["status", "approval_status", "payment_status", "is_active"],
    "date":         ["date", "created_at", "invoice_date", "order_date"],
    "amount":       ["amount", "total_amount", "net_amount", "invoice_amount"],
    "attendance":   ["attendance", "present_days", "absent_days", "working_days"],
    "email":        ["email", "email_address"],
    "phone":        ["phone", "mobile", "contact_number"],
    "description":  ["description", "remarks", "notes", "comments"],
    "category":     ["category", "category_name", "type", "item_type"],
    "price":        ["price", "unit_price", "selling_price", "cost_price"],
    "quantity":     ["quantity", "qty", "stock_quantity"],
    "assigned":     ["assigned_to", "assignee_id", "technician_id"],
    "driver":       ["driver_id", "driver_name", "assigned_driver"],
    "vehicle":      ["vehicle_id", "vehicle_number", "registration_number"],
    "vendor":       ["vendor_id", "vendor_name", "supplier_name"],
    "customer":     ["customer_id", "customer_name", "client_name"],
    "product":      ["product_id", "product_name", "item_name"],
    "employee":     ["employee_id", "emp_id", "employee_name"],
    "manager":      ["manager_id", "reporting_to", "supervisor_id"],
    "leave":        ["leave_type", "leave_days", "leave_balance", "leave_status"],
    "ticket":       ["ticket_id", "ticket_number", "issue_title", "subject"],
    "invoice":      ["invoice_id", "invoice_number", "invoice_date", "invoice_amount"],
    "payment":      ["payment_id", "payment_status", "payment_date", "amount_paid"],
    "city":         ["city", "city_name", "location", "region"],
    "address":      ["address", "street", "locality", "pincode", "zip_code"],
    "age":          ["age", "date_of_birth", "dob"],
    "gender":       ["gender", "sex"],
    "joining":      ["joining_date", "date_of_joining", "hire_date", "start_date"],
    "experience":   ["experience", "years_of_experience", "tenure"],
    "rating":       ["rating", "performance_score", "score", "grade"],
    "stock":        ["stock", "stock_quantity", "reorder_level", "min_stock"],
    "discount":     ["discount", "discount_percent", "discount_amount"],
    "tax":          ["tax", "tax_amount", "gst", "vat"],
    "order":        ["order_id", "order_number", "order_date", "order_status"],
    "shipment":     ["shipment_id", "tracking_number", "shipped_date"],
    "priority":     ["priority", "priority_level", "urgency"],
    "cost":         ["cost", "cost_price", "purchase_price", "landed_cost"],
}


def resolve_column_hints(keywords, schema, table_names):
    """
    For each keyword, find actual matching columns in the selected tables.
    Returns { keyword: [table.column, ...] }

    FIX A: this is now called inside find_candidate_tables() and returned
    in the result so the SQL agent can use strict table.column references
    instead of guessing column names.
    """
    resolved = {}
    for kw in keywords:
        candidates = COLUMN_ALIAS_MAP.get(kw, [kw])
        matches = []
        for tname in table_names:
            cols = [c["name"] for c in schema.get(tname, {}).get("columns", [])]
            for col in cols:
                if any(cand in col.lower() for cand in candidates):
                    matches.append(f"{tname}.{col}")
        if matches:
            resolved[kw] = matches
    return resolved


# ─────────────────────────────────────────────
# FIX 1: Master table pinning
# ─────────────────────────────────────────────

MASTER_ENTITY_MAP = {
    "employee":   ["employee", "emp", "staff"],
    "customer":   ["customer", "client"],
    "product":    ["product", "item", "goods"],
    "vendor":     ["vendor", "supplier"],
    "department": ["department", "dept"],
    "vehicle":    ["vehicle", "car", "fleet"],
    "project":    ["project"],
    "invoice":    ["invoice", "bill"],
    "ticket":     ["ticket", "issue", "helpdesk"],
    "asset":      ["asset"],
    "user":       ["user", "account"],
    "order":      ["order"],
    "lead":       ["lead"],
}


def find_master_targets(query, schema):
    """
    FIX 1: Find master/entity tables explicitly referenced in query.
    Returns ordered list of table names that MUST be in the subgraph.
    """
    q = query.lower()
    pinned = []

    for entity, keywords in MASTER_ENTITY_MAP.items():
        if not any(kw in q for kw in keywords):
            continue

        best_table = None
        best_score = 0

        for tname in schema:
            t_lower = tname.lower()
            for kw in keywords:
                if kw == t_lower or t_lower.startswith(kw) or t_lower.endswith(kw):
                    score = 3 + (1 if get_table_type(tname) == "master" else 0)
                    if score > best_score:
                        best_score = score
                        best_table = tname
                elif kw in t_lower:
                    score = 1 + (1 if get_table_type(tname) == "master" else 0)
                    if score > best_score:
                        best_score = score
                        best_table = tname

        if best_table and best_table not in pinned:
            pinned.append(best_table)

    return pinned


# ─────────────────────────────────────────────
# STEP 4 helper: text normalization
# ─────────────────────────────────────────────

STOP_WORDS = {
    "show", "me", "get", "find", "list", "give", "fetch", "what", "which",
    "all", "the", "a", "an", "of", "for", "in", "on", "at", "to", "with",
    "and", "or", "is", "are", "was", "were", "has", "have", "had",
    "their", "its", "by", "from", "that", "this", "each", "per",
    "how", "many", "much", "who", "where", "when",
    "number", "info", "information", "data", "report",
    "using", "based", "having", "between", "into", "about",
    "can", "could", "would", "should", "please", "just",
    "total", "count", "details",
}


def tokenize_query(query):
    query = query.lower()
    query = re.sub(r"[^\w\s]", " ", query)
    tokens = query.split()
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 2]


# ─────────────────────────────────────────────
# STEP 4: Entity extraction
# ─────────────────────────────────────────────

def extract_entities(query, schema):
    keywords = tokenize_query(query)

    all_col_tokens = set()
    for tinfo in schema.values():
        for col in tinfo.get("columns", []):
            for part in col["name"].split("_"):
                if len(part) > 2:
                    all_col_tokens.add(part.lower())

    all_table_tokens = set()
    for tname in schema:
        for part in tname.split("_"):
            if len(part) > 2:
                all_table_tokens.add(part.lower())

    column_hints = [k for k in keywords if k in all_col_tokens]
    table_hints  = [k for k in keywords if k in all_table_tokens]

    DOMAIN_KEYWORD_MAP = {
        "employee":   ["HR Core", "Payroll & Compensation", "Leave Management"],
        "salary":     ["Payroll & Compensation", "HR Core"],
        "payroll":    ["Payroll & Compensation"],
        "leave":      ["Leave Management"],
        "attendance": ["Attendance & Time"],
        "department": ["Company & Organisation", "HR Core"],
        "invoice":    ["Finance & Accounting", "Sales & Products"],
        "payment":    ["Finance & Accounting", "Sales & Products"],
        "vendor":     ["Procurement & Vendor"],
        "purchase":   ["Procurement & Vendor"],
        "inventory":  ["Inventory & Warehouse"],
        "stock":      ["Inventory & Warehouse"],
        "customer":   ["CRM", "Customer Success"],
        "lead":       ["CRM"],
        "ticket":     ["Support & Helpdesk", "IT & Infrastructure"],
        "training":   ["Training & LMS"],
        "project":    ["Project Management"],
        "asset":      ["Finance & Accounting", "IT & Infrastructure"],
        "vehicle":    ["Workshop & Fleet"],
        "expense":    ["Expenses & Travel"],
        "loan":       ["Loans"],
        "tax":        ["Finance & Accounting", "Benefits & Insurance"],
        "recruit":    ["Recruitment"],
        "candidate":  ["Recruitment"],
        "job":        ["Recruitment", "Company & Organisation"],
        "role":       ["User Access & Security", "Company & Organisation"],
        "permission": ["User Access & Security"],
        "compliance": ["Compliance & Legal"],
        "audit":      ["Compliance & Legal", "Analytics & Reporting"],
        "kpi":        ["Analytics & Reporting", "Performance & Goals"],
        "goal":       ["Performance & Goals"],
        "review":     ["Performance & Goals"],
        "bonus":      ["Benefits & Insurance", "Payroll & Compensation"],
        "insurance":  ["Benefits & Insurance"],
        "order":      ["Sales & Products", "CRM"],
        "product":    ["Sales & Products", "Inventory & Warehouse"],
        "city":       ["CRM", "HR Core", "Company & Organisation"],
    }

    domain_hints = []
    for kw in keywords:
        for key, domains in DOMAIN_KEYWORD_MAP.items():
            if key in kw or kw in key:
                domain_hints.extend(domains)
    domain_hints = list(dict.fromkeys(domain_hints))

    master_targets = find_master_targets(query, schema)
    action_intent  = detect_action_intent(query)
    output_hints   = _extract_output_hints(query, keywords)

    return {
        "raw_query":      query,
        "keywords":       keywords,
        "column_hints":   column_hints,
        "table_hints":    table_hints,
        "domain_hints":   domain_hints,
        "master_targets": master_targets,
        "action_intent":  action_intent,
        "output_hints":   output_hints,
    }


def _extract_output_hints(query, keywords):
    """FIX 2: Extract what columns the user wants to SELECT."""
    q = query.lower()
    hints = []
    SELECT_SIGNALS = [
        "show", "list", "display", "get", "fetch", "return",
        "give", "find", "what", "which", "details",
    ]
    if any(w in q for w in SELECT_SIGNALS):
        for kw in keywords:
            if kw in COLUMN_ALIAS_MAP:
                hints.append(kw)
    return hints


# ─────────────────────────────────────────────
# STEP 5: Score and rank candidate tables
# ─────────────────────────────────────────────

def score_table(tname, tinfo, entities):
    score = 0.0
    keywords       = set(entities["keywords"])
    col_hints      = set(entities["column_hints"])
    table_hints    = set(entities["table_hints"])
    domain_hints   = entities["domain_hints"]
    master_targets = entities.get("master_targets", [])

    table_tokens = set(tname.split("_"))
    col_names    = {c["name"] for c in tinfo.get("columns", [])}
    col_tokens   = set()
    for cn in col_names:
        col_tokens |= set(cn.split("_"))
    domain = tinfo.get("domain", "")

    score += len(table_tokens & keywords)  * 2.0
    score += len(table_tokens & table_hints) * 1.5
    score += len(col_tokens & col_hints) * 1.0

    if domain in domain_hints:
        idx = domain_hints.index(domain)
        score += max(0.5, 2.0 - idx * 0.3)

    exact_col_matches = sum(1 for k in keywords if k in col_names)
    score += exact_col_matches * 2.5

    if tname in entities["raw_query"].lower().replace(" ", "_"):
        score += 3.0

    # FIX 1: pinned master table gets large boost
    if tname in master_targets:
        score += 5.0

    ttype = get_table_type(tname)
    score += TABLE_TYPE_WEIGHTS.get(ttype, 1.0) * 0.3

    return round(score, 3)


def find_candidate_tables(query, schema, top_k=5):
    entities = extract_entities(query, schema)

    scored = []
    for tname, tinfo in schema.items():
        s = score_table(tname, tinfo, entities)
        if s > 0:
            scored.append((tname, s))

    scored.sort(key=lambda x: x[1], reverse=True)

    # FIX 1: ensure master_targets are always included
    master_targets  = entities.get("master_targets", [])
    candidate_names = [c[0] for c in scored[:top_k]]

    extra = []
    for mt in master_targets:
        if mt not in candidate_names:
            mt_score = next((s for t, s in scored if t == mt), 0.1)
            extra.append((mt, mt_score))

    combined = scored[:top_k] + extra
    seen, unique = set(), []
    for item in combined:
        if item[0] not in seen:
            seen.add(item[0])
            unique.append(item)

    # FIX A: resolve actual table.column paths for the selected candidates
    # so the SQL Agent can use strict column references instead of guessing
    candidate_table_names = [c[0] for c in unique]
    resolved_columns = resolve_column_hints(
        entities.get("output_hints", []) + entities.get("column_hints", []),
        schema,
        candidate_table_names,
    )
    entities["resolved_columns"] = resolved_columns   # attach to entities

    return {
        "query":            query,
        "entities":         entities,
        "candidates":       unique,
        "resolved_columns": resolved_columns,          # FIX A: top-level key too
    }


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    SCHEMA_PATH = "schema.json"
    print("Loading schema...")
    schema = load_schema(SCHEMA_PATH)

    TEST_QUERIES = [
        "Show employee name, department name and leave balance",
        "List all vendor invoices with payment status",
        "Get attendance summary for each employee this month",
        "Show open IT tickets with assigned technician",
        "Find all active vehicle assignments and driver details",
        "Show employees with salary above average",
        "Count customers per city",
        "List products with quantity below minimum stock",
        # FIX B test cases
        "Find customers who have never placed an order",
        "List departments having more than 10 employees",
        "Show employees who have not submitted their timesheet",
        "Get vendors with at least 3 unpaid invoices",
    ]

    for query in TEST_QUERIES:
        print("\n" + "=" * 60)
        print(f"QUERY : {query}")
        result = find_candidate_tables(query, schema, top_k=5)
        ent = result["entities"]
        print(f"KEYWORDS          : {ent['keywords']}")
        print(f"MASTER TARGETS    : {ent['master_targets']}")
        print(f"ACTION INTENT     : {ent['action_intent']['primary']}")
        print(f"NEEDS GROUP BY    : {ent['action_intent']['needs_group_by']}")
        print(f"NEEDS SUBQUERY    : {ent['action_intent']['needs_subquery']}")
        print(f"NEEDS HAVING      : {ent['action_intent']['needs_having']}")
        print(f"NEEDS NOT EXISTS  : {ent['action_intent']['needs_not_exists']}")
        print(f"SELF SUBQUERY     : {ent['action_intent']['self_subquery']}")
        print(f"OUTPUT HINTS      : {ent['output_hints']}")
        print(f"RESOLVED COLUMNS  : {result['resolved_columns']}")
        print(f"\nTOP CANDIDATE TABLES:")
        for tname, score in result["candidates"]:
            domain = schema[tname].get("domain", "?")
            ttype  = get_table_type(tname)
            pinned = " PINNED" if tname in ent["master_targets"] else ""
            print(f"  {tname:40s}  score={score:<7}  [{ttype}]  {domain}{pinned}")