"""
STEP 6-7: Graph Traversal + Subgraph Scoring
=============================================
FIXES over previous version:
  1. TABLE_TYPE_WEIGHTS applied during traversal — junction tables
     can't be picked as seed expanders over master tables
  2. CONFIDENCE THRESHOLD (0.55) — low-scoring subgraphs trigger
     a re-traversal with relaxed edges before giving up
  3. master_target_coverage — new scoring component that rewards
     subgraphs containing the directly mapped master tables
  4. get_best_subgraph() returns a confidence flag so app.py
     can warn the user when score is low
"""

from itertools import combinations
from graph_builder import load_schema, build_graph
from query_understanding import find_candidate_tables, get_table_type, TABLE_TYPE_WEIGHTS


MAX_TABLES = 4
MIN_EDGE = 0.28
MIN_EDGE_RELAXED = 0.20
CONFIDENCE_THRESHOLD = 0.50

STRENGTH_MIN = {
    "strong": 0.70,
    "medium": 0.50,
    "weak": 0.28,
}

# ─────────────────────────────────────────────
# Traversal helpers
# ─────────────────────────────────────────────

def get_neighbors(table, adjacency, strength_map=None,
                  min_edge_score=MIN_EDGE, prefer_strength=None):

    raw = [
        (n, s)
        for n, s in adjacency.get(table, {}).items()
        if s >= min_edge_score
    ]

    def sort_key(item):
        n, s = item
        strength = (strength_map or {}).get(table, {}).get(n, "weak")
        strength_order = {"strong": 3, "medium": 2, "weak": 1}.get(strength, 0)
        ttype = get_table_type(n)
        type_weight = TABLE_TYPE_WEIGHTS.get(ttype, 1.0)
        return (strength_order, s * type_weight)

    sorted_raw = sorted(raw, key=sort_key, reverse=True)

    if prefer_strength and strength_map:
        min_score = STRENGTH_MIN.get(prefer_strength, MIN_EDGE)
        filtered = [(n, s) for n, s in sorted_raw if s >= min_score]
        if filtered:
            return filtered

    return sorted_raw


def traverse_subgraph(seed_tables, adjacency, strength_map=None,
                      max_tables=MAX_TABLES, min_edge=MIN_EDGE):

    subgraphs = set()
    seed_set = set(seed_tables)

    # single seeds
    for t in seed_tables:
        subgraphs.add(frozenset([t]))

    # grow seeds
    for seed in seed_tables:
        current = frozenset([seed])

        for _ in range(max_tables - 1):
            nbrs = get_neighbors(
                list(current)[-1], adjacency, strength_map,
                min_edge, prefer_strength="medium"
            )
            for nbr, _ in nbrs[:2]:
                if nbr not in current:
                    current = frozenset(current | {nbr})
                    subgraphs.add(current)
                    break

        if len(current) < 3:
            current2 = frozenset([seed])
            for _ in range(max_tables - 1):
                nbrs = get_neighbors(
                    list(current2)[-1], adjacency, strength_map, min_edge
                )
                for nbr, _ in nbrs[:3]:
                    if nbr not in current2:
                        current2 = frozenset(current2 | {nbr})
                        subgraphs.add(current2)
                        break

    # seed combinations
    top_seeds = seed_tables[:4]
    for r in range(2, min(max_tables + 1, len(top_seeds) + 1)):
        for combo in combinations(top_seeds, r):
            subgraphs.add(frozenset(combo))

    # expand combos
    for combo in list(subgraphs):
        if len(combo) >= max_tables:
            continue

        shared_score = {}

        for t in combo:
            for nbr, score in get_neighbors(t, adjacency, strength_map, min_edge):
                if nbr not in combo:
                    ttype = get_table_type(nbr)
                    type_w = TABLE_TYPE_WEIGHTS.get(ttype, 1.0)
                    shared_score[nbr] = shared_score.get(nbr, 0) + score * type_w

        if shared_score:
            best_nbr = max(shared_score, key=shared_score.get)
            grown = frozenset(combo | {best_nbr})
            if len(grown) <= max_tables:
                subgraphs.add(grown)

    subgraphs = [
        sg for sg in subgraphs
        if len(sg) <= max_tables and sg & seed_set
    ]

    return [set(sg) for sg in subgraphs]
# ─────────────────────────────────────────────
# Scoring components
# ─────────────────────────────────────────────
 
def subgraph_edge_weight(subgraph, adjacency):
    tables = list(subgraph)
    if len(tables) < 2:
        return 0.0
    total, count = 0.0, 0
    for i in range(len(tables)):
        for j in range(i + 1, len(tables)):
            s = adjacency.get(tables[i], {}).get(tables[j], 0.0)
            if s > 0:
                total += s
                count += 1
    return round(total / count, 4) if count else 0.0
 
 
def keyword_coverage(subgraph, schema, keywords):
    if not keywords:
        return 0.0
    covered = set()
    for tname in subgraph:
        col_tokens = set()
        for col in schema.get(tname, {}).get("columns", []):
            col_tokens.add(col["name"].lower())
            for part in col["name"].split("_"):
                col_tokens.add(part.lower())
        for kw in keywords:
            if kw in col_tokens or any(kw in ct for ct in col_tokens):
                covered.add(kw)
    return round(len(covered) / len(keywords), 4)
 
 
def join_compactness(subgraph, adjacency):
    if len(subgraph) <= 1:
        return 1.0
    tables = list(subgraph)
    connected = sum(
        1 for t in tables
        if any(
            n in subgraph and adjacency.get(t, {}).get(n, 0) > 0
            for n in adjacency.get(t, {})
        )
    )
    return round(connected / len(tables), 4)
 
 
def seed_coverage(subgraph, candidate_scores):
    if not candidate_scores:
        return 0.0
    total_possible = sum(candidate_scores.values())
    covered        = sum(candidate_scores.get(t, 0) for t in subgraph)
    return round(min(covered / total_possible, 1.0), 4)
 
 
def irrelevance_penalty(subgraph, seed_set, adjacency):
    if not subgraph:
        return 0.0
    seed_neighbors = set()
    for s in seed_set:
        seed_neighbors |= set(adjacency.get(s, {}).keys())
    allowed  = seed_set | seed_neighbors
    outsiders = [t for t in subgraph if t not in allowed]
    return round(len(outsiders) / len(subgraph), 4)
 
 
# NEW: reward subgraphs that contain master_targets directly
def master_target_coverage(subgraph, master_targets):
    """
    Fraction of master_targets that appear in the subgraph.
    Returns 0 if no master_targets defined.
    """
    if not master_targets:
        return 0.0
    hit = sum(1 for t in master_targets[:3] if t in subgraph)
    return round(hit / min(len(master_targets), 3), 4)
 
 
# NEW: penalise subgraphs dominated by junction/log tables
def type_quality_score(subgraph):
    """
    Average TABLE_TYPE_WEIGHTS across subgraph tables.
    Master-heavy subgraphs score ~1.6, junction-heavy ~0.5
    Normalised to [0, 1] range for use in final formula.
    """
    if not subgraph:
        return 0.0
    weights = [TABLE_TYPE_WEIGHTS.get(get_table_type(t), 1.0) for t in subgraph]
    avg = sum(weights) / len(weights)
    # normalise: min possible=0.4 (all logs), max=1.6 (all masters)
    return round((avg - 0.4) / 1.2, 4)
 
 
def strong_edge_ratio(subgraph, strength_map):
    """
    Fraction of internal edges that are strong/medium.
    Rewards subgraphs connected by real FK relationships.
    """
    tables = list(subgraph)
    if len(tables) < 2:
        return 1.0
    total, strong = 0, 0
    for i in range(len(tables)):
        for j in range(i + 1, len(tables)):
            t1, t2 = tables[i], tables[j]
            strength = (strength_map or {}).get(t1, {}).get(t2, "none")
            if strength != "none":
                total += 1
                if strength in ("strong", "medium"):
                    strong += 1
    return round(strong / total, 4) if total else 0.0
 
 
def score_subgraph(subgraph, adjacency, schema,
                   keywords, candidate_scores,
                   master_targets=None, strength_map=None):
    seed_set     = set(candidate_scores.keys())
    avg_edge     = subgraph_edge_weight(subgraph, adjacency)
    kw_cov       = keyword_coverage(subgraph, schema, keywords)
    seed_cov     = seed_coverage(subgraph, candidate_scores)
    compactness  = join_compactness(subgraph, adjacency)
    penalty      = irrelevance_penalty(subgraph, seed_set, adjacency)
    master_cov   = master_target_coverage(subgraph, master_targets or [])
    type_quality = type_quality_score(subgraph)
    str_ratio    = strong_edge_ratio(subgraph, strength_map)   # NEW
 
    final = round(
        0.20 * avg_edge
      + 0.18 * kw_cov
      + 0.12 * seed_cov
      + 0.08 * compactness
      + 0.20 * master_cov
      + 0.10 * type_quality
      + 0.12 * str_ratio       # NEW — FK-connected subgraphs score higher
      - 0.20 * penalty,
        4
    )
    return {
        "tables":  sorted(subgraph),
        "score":   final,
        "breakdown": {
            "avg_edge_weight":     avg_edge,
            "keyword_coverage":    kw_cov,
            "seed_coverage":       seed_cov,
            "join_compactness":    compactness,
            "master_target_cov":   master_cov,
            "type_quality":        type_quality,
            "strong_edge_ratio":   str_ratio,    # NEW
            "irrelevance_penalty": penalty,
        }
    }
 
 
# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────
 
def get_best_subgraph(query, schema, graph,
                      top_k_candidates=5,
                      max_subgraph_tables=MAX_TABLES):
    adjacency        = graph["adjacency"]
    strength_map     = graph.get("strength_map", {})   # NEW
    result           = find_candidate_tables(query, schema, top_k=top_k_candidates)
    entities         = result["entities"]
    candidates       = result["candidates"]
    keywords         = entities["keywords"]
    master_targets   = entities.get("master_targets", [])
    candidate_names  = [c[0] for c in candidates]
    candidate_scores = {c[0]: c[1] for c in candidates}
 
    # ── First traversal (strength-aware) ─────────────────────────────
    scored = []   # initialise so it's always defined
    subgraphs = traverse_subgraph(
        candidate_names, adjacency, strength_map,
        max_tables=max_subgraph_tables, min_edge=MIN_EDGE
    )
    if subgraphs:
        scored = [
            score_subgraph(sg, adjacency, schema, keywords,
                           candidate_scores, master_targets, strength_map)
            for sg in subgraphs
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
    best = scored[0] if scored else None
 
    # ── Re-traversal if confidence is low ────────────────────────────
    low_confidence = best is None or best["score"] < CONFIDENCE_THRESHOLD
 
    if low_confidence:
        subgraphs2 = traverse_subgraph(
            candidate_names, adjacency, strength_map,
            max_tables=max_subgraph_tables, min_edge=MIN_EDGE_RELAXED
        )
        if subgraphs2:
            scored2 = [
                score_subgraph(sg, adjacency, schema, keywords,
                               candidate_scores, master_targets, strength_map)
                for sg in subgraphs2
            ]
            scored2.sort(key=lambda x: x["score"], reverse=True)
            if scored2 and (best is None or scored2[0]["score"] > best["score"]):
                best   = scored2[0]
                scored = scored2
 
    # ── SQL validation hint ───────────────────────────────────────────
    # Tell app.py which tables were direct master targets so it can
    # warn if the SQL generator ignored them
    if best:
        best["master_targets"]  = master_targets
        best["low_confidence"]  = best["score"] < CONFIDENCE_THRESHOLD
        best["action_intent"]   = entities.get("action_intent", "lookup")
 
    return {
        "query":         query,
        "entities":      entities,
        "candidates":    candidates,
        "best_subgraph": best,
        "all_subgraphs": scored[:5],
    }
 
 
# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
 
if __name__ == "__main__":
    SCHEMA_PATH = "schema.json"
    print("Loading schema and building graph...")
    schema = load_schema(SCHEMA_PATH)
    graph  = build_graph(schema)
 
    TEST_QUERIES = [
        "Get all vendors",
        "Show employee name, department name and leave balance",
        "List all vendor invoices with payment status",
        "Get attendance summary for each employee this month",
        "Show open IT tickets with assigned technician",
        "Find all active vehicle assignments and driver details",
        "List all products with their categories",
    ]
 
    for query in TEST_QUERIES:
        print("\n" + "=" * 65)
        print(f"QUERY: {query}")
        result = get_best_subgraph(query, schema, graph)
 
        print(f"  Action intent  : {result['entities'].get('action_intent')}")
        print(f"  Master targets : {result['entities'].get('master_targets')}")
        print(f"\n  CANDIDATE TABLES:")
        for tname, score in result["candidates"]:
            ttype = get_table_type(tname)
            print(f"    {tname:40s}  score={score:<7}  [{ttype}]")
 
        best = result["best_subgraph"]
        if not best:
            print("  No subgraph found!")
            continue
 
        flag = "⚠️  LOW CONFIDENCE" if best.get("low_confidence") else "✅"
        print(f"\n  ★ BEST SUBGRAPH  score={best['score']}  {flag}")
        for t in best["tables"]:
            ttype  = get_table_type(t)
            domain = schema[t].get("domain", "?")
            print(f"    → {t:40s} [{ttype}]  {domain}")
 
        bd = best["breakdown"]
        print(f"\n  avg_edge_weight    = {bd['avg_edge_weight']}")
        print(f"  keyword_coverage   = {bd['keyword_coverage']}")
        print(f"  master_target_cov  = {bd['master_target_cov']}")
        print(f"  type_quality       = {bd['type_quality']}")
        print(f"  seed_coverage      = {bd['seed_coverage']}")
        print(f"  irrelevance_penalty= {bd['irrelevance_penalty']}")
 