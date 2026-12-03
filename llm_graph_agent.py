"""
LLM Graph Scoring Agent — Groq xAI
====================================
Scores table pairs using Groq, compares vs rule-based graph_builder.py scores.

FIXES over previous version:
  1. CALIBRATED PROMPT — rubric forces mid-range scores (0.3–0.7),
     stops LLM collapsing everything to 0.0 or 1.0
  2. NONE FALLBACK — API failures return None, not 0.0
     (0.0 was poisoning the graph with fake "unrelated" signals)
  3. SCORE BLENDING in score_pair_with_llm —
     final = max(rule_score, llm_score) with weighted blend
     so rule graph stays strong and LLM only improves it

Usage:
    py llm_graph_agent.py                        # 20 pairs, mixed
    py llm_graph_agent.py --pairs 50             # 50 pairs
    py llm_graph_agent.py --sample fk_heavy      # oversample FK pairs
    py llm_graph_agent.py --sample cross_domain  # stress test false positives
"""

import json
import re
import time
import argparse
import random
import requests
from itertools import combinations
from graph_builder import load_schema, build_graph

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
import os
from dotenv import load_dotenv

load_dotenv()

XAI_KEY = os.getenv("GROQ_API_KEY")
if not XAI_KEY:
    raise ValueError("GROQ_API_KEY not found. Please check your .env file.")
MODEL_ID = "llama-3.3-70b-versatile"
API_URL  = "https://api.groq.com/openai/v1/chat/completions"
SCHEMA_PATH      = "schema.json"
DEFAULT_PAIRS    = 20
RATE_LIMIT_DELAY = 1.5
MAX_RETRIES      = 3
RETRY_DELAY      = 10

# Blend weight: how much LLM score influences final score
# 0.4 = LLM contributes 40%, rule graph stays dominant at 60%
LLM_BLEND_WEIGHT = 0.4


# ─────────────────────────────────────────────
# FIX 1: CALIBRATED PROMPT
# ─────────────────────────────────────────────
# OLD problem: LLM gave 0.0 for anything uncertain → graph collapsed
# FIX: explicit rubric with mid-range bands + instruction to avoid 0.0

def build_pair_prompt(t1: str, info1: dict, t2: str, info2: dict) -> str:
    def fmt_table(name, info):
        cols    = info.get("columns", [])
        col_str = ", ".join(f"{c['name']}({c['type']})" for c in cols[:20])
        if len(cols) > 20:
            col_str += f" ... +{len(cols)-20} more"
        fks    = info.get("foreign_keys", [])
        fk_str = (
            "; ".join(f"{fk['column']} -> {fk['references']}" for fk in fks)
            if fks else "none"
        )
        return (
            f"Table: {name}\n"
            f"Domain: {info.get('domain', 'unknown')}\n"
            f"Columns: {col_str}\n"
            f"Foreign keys declared: {fk_str}"
        )

    # CHANGED: calibrated rubric instead of vague scale
    # Each band has a clear description so LLM distributes scores properly
    return f"""You are a database schema analyst. Score how strongly these two tables are related for JOIN purposes.

Use this rubric — pick the band that best fits, then fine-tune within it:
  0.85–1.0  : Direct FK declared in schema (one table explicitly references the other)
  0.65–0.84 : Strong implied FK (one table has an _id column matching the other table's name)
  0.45–0.64 : Same business domain, shared FK-style columns, likely joinable
  0.25–0.44 : Indirect relationship — same high-level area, some shared signals, useful for traversal
  0.10–0.24 : Weak connection — different domains, minimal overlap
  0.0       : ONLY use this if the tables are completely unrelated with zero shared context

IMPORTANT:
- Do NOT default to 0.0 when uncertain. Use 0.2–0.4 for uncertain cases.
- Prefer mid-range scores (0.3–0.6) when there is any plausible connection.
- Only give 0.85+ if you can see an actual FK relationship.

--- TABLE 1 ---
{fmt_table(t1, info1)}

--- TABLE 2 ---
{fmt_table(t2, info2)}

Respond in EXACTLY this format (two lines only, nothing else):
SCORE: <number 0.0 to 1.0>
REASON: <one sentence explaining the main signal>"""


# ─────────────────────────────────────────────
# API CALL
# ─────────────────────────────────────────────

def call_grok(prompt: str) -> dict:
    headers = {
        "Authorization": f"Bearer {XAI_KEY}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":       MODEL_ID,
        "messages":    [
            {
                "role":    "system",
                "content": (
                    "You are a database schema expert. "
                    "Always respond in exactly the format requested. "
                    "SCORE must be a decimal between 0.0 and 1.0. "
                    "REASON must be a single sentence. "
                    "Never give 0.0 unless the tables are completely unrelated."
                )
            },
            {"role": "user", "content": prompt}
        ],
        "max_tokens":  80,
        "temperature": 0.1,
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(API_URL, headers=headers,
                                 json=payload, timeout=45)

            if resp.status_code == 401:
                return {"score": None, "reason": "invalid API key",
                        "raw": "", "error": "401"}
            if resp.status_code == 402:
                return {"score": None, "reason": "quota exceeded",
                        "raw": "", "error": "402"}
            if resp.status_code == 429:
                wait = RETRY_DELAY * (attempt + 1)
                print(f"    [rate limit] waiting {wait}s...")
                time.sleep(wait)
                continue

            resp.raise_for_status()

            data = resp.json()
            raw  = (data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                        .strip())

            if not raw:
                return {"score": None, "reason": "empty response",
                        "raw": "", "error": "empty"}

            return _parse_response(raw)

        except requests.exceptions.Timeout:
            print(f"    [timeout] attempt {attempt+1}/{MAX_RETRIES}")
            time.sleep(5)
        except Exception as e:
            print(f"    [error] {e}")
            time.sleep(3)

    # FIX 2: all retries failed → return None, NOT 0.0
    # Returning 0.0 would add fake "unrelated" signal to the graph
    return {"score": None, "reason": "all retries failed",
            "raw": "", "error": "max_retries"}


def _parse_response(raw: str) -> dict:
    score_match  = re.search(r"SCORE:\s*([0-9]*\.?[0-9]+)", raw, re.IGNORECASE)
    reason_match = re.search(r"REASON:\s*(.+)",              raw, re.IGNORECASE)
    score  = float(score_match.group(1))   if score_match  else None
    reason = reason_match.group(1).strip() if reason_match else "format error"
    if score is not None:
        score = round(max(0.0, min(1.0, score)), 4)
    return {
        "score":  score,
        "reason": reason,
        "raw":    raw,
        "error":  None if score is not None else "parse_failed"
    }


# ─────────────────────────────────────────────
# PAIR SAMPLING
# ─────────────────────────────────────────────

def sample_pairs(schema: dict, n: int, strategy: str = "mixed") -> list:
    table_names = list(schema.keys())
    all_pairs   = list(combinations(table_names, 2))

    if strategy == "fk_heavy":
        fk_tables   = {t for t, info in schema.items() if info.get("foreign_keys")}
        fk_pairs    = [(a, b) for a, b in all_pairs if a in fk_tables or b in fk_tables]
        other_pairs = [(a, b) for a, b in all_pairs if a not in fk_tables and b not in fk_tables]
        n_fk    = min(int(n * 0.6), len(fk_pairs))
        n_other = min(n - n_fk, len(other_pairs))
        chosen  = random.sample(fk_pairs, n_fk) + random.sample(other_pairs, n_other)
    elif strategy == "cross_domain":
        cross  = [(a, b) for a, b in all_pairs
                  if schema[a].get("domain") != schema[b].get("domain")]
        chosen = random.sample(cross, min(n, len(cross)))
    else:
        chosen = random.sample(all_pairs, min(n, len(all_pairs)))

    random.shuffle(chosen)
    return chosen


# ─────────────────────────────────────────────
# FORMULA SCORE HELPERS
# ─────────────────────────────────────────────

def get_formula_score(t1, t2, graph):
    adj = graph.get("adjacency", {})
    return adj.get(t1, {}).get(t2) or adj.get(t2, {}).get(t1)

def get_formula_strength(t1, t2, graph):
    sm = graph.get("strength_map", {})
    return sm.get(t1, {}).get(t2) or sm.get(t2, {}).get(t1) or "not_in_graph"

def get_rel_type(t1, t2, graph):
    for e in graph.get("edges", []):
        a, b = e["tables"]
        if {a, b} == {t1, t2}:
            return e.get("relationship_type", "none")
    return "none"

def classify_agreement(llm_score, formula_score):
    if formula_score is None:
        return "LLM_SAYS_RELATED_FORMULA_MISSED" if llm_score >= 0.5 else "both_say_unrelated"
    diff = abs(llm_score - formula_score)
    if diff <= 0.10: return "strong_agreement"
    if diff <= 0.25: return "moderate_agreement"
    return "LLM_HIGHER" if llm_score > formula_score else "FORMULA_HIGHER"


# ─────────────────────────────────────────────
# MAIN AGENT LOOP
# ─────────────────────────────────────────────

def run_agent(schema, graph, n_pairs, sample_strategy):
    pairs   = sample_pairs(schema, n_pairs, strategy=sample_strategy)
    results = []
    skipped = 0

    print(f"\n[agent] Scoring {len(pairs)} pairs via Groq ({MODEL_ID})...\n")

    for i, (t1, t2) in enumerate(pairs, 1):
        print(f"  [{i:>3}/{len(pairs)}] {t1}  <->  {t2}")

        prompt   = build_pair_prompt(t1, schema[t1], t2, schema[t2])
        llm_resp = call_grok(prompt)

        if llm_resp.get("error") in ("402", "401"):
            print(f"    [skipped — {llm_resp['reason']}]")
            skipped += 1
            continue

        llm_score  = llm_resp["score"]
        llm_reason = llm_resp["reason"]

        # FIX 2: parse failure → skip edge, don't assign 0.0
        if llm_score is None:
            print(f"    [parse failed / API error — skipping edge]")
            skipped += 1
            continue

        formula_score    = get_formula_score(t1, t2, graph)
        formula_strength = get_formula_strength(t1, t2, graph)
        rel_type         = get_rel_type(t1, t2, graph)
        agreement        = classify_agreement(llm_score, formula_score)
        delta            = round(llm_score - formula_score, 4) if formula_score else None

        f_str = f"{formula_score:.3f}" if formula_score else "  N/A "
        flag  = " <-- DISAGREE" if agreement in (
            "LLM_HIGHER", "FORMULA_HIGHER", "LLM_SAYS_RELATED_FORMULA_MISSED"
        ) else ""
        print(f"    LLM={llm_score:.3f}  Formula={f_str}  [{agreement}]{flag}")
        print(f"    Reason: {llm_reason[:90]}")

        results.append({
            "table1":            t1,
            "table2":            t2,
            "domain1":           schema[t1].get("domain", "?"),
            "domain2":           schema[t2].get("domain", "?"),
            "llm_score":         llm_score,
            "llm_reason":        llm_reason,
            "formula_score":     formula_score,
            "formula_strength":  formula_strength,
            "relationship_type": rel_type,
            "agreement":         agreement,
            "delta":             delta,
        })

        time.sleep(RATE_LIMIT_DELAY)

    return results, skipped


# ─────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────

def print_report(results, skipped):
    print("\n" + "=" * 65)
    print("COMPARISON REPORT — LLM vs Formula")
    print("=" * 65)

    total = len(results)
    if total == 0:
        print("No results to report.")
        return

    agreement_counts = {}
    for r in results:
        a = r["agreement"]
        agreement_counts[a] = agreement_counts.get(a, 0) + 1

    print(f"\nTotal pairs scored : {total}")
    print(f"Skipped (quota/err): {skipped}")
    print(f"\nAgreement breakdown:")
    for a, count in sorted(agreement_counts.items(), key=lambda x: -x[1]):
        print(f"  {a:45s}  {count:3d}  ({count/total*100:.0f}%)")

    deltas = [r["delta"] for r in results if r["delta"] is not None]
    if deltas:
        avg_d  = sum(abs(d) for d in deltas) / len(deltas)
        max_d  = max(abs(d) for d in deltas)
        agree  = sum(1 for d in deltas if abs(d) <= 0.10)
        print(f"\nDelta stats (|LLM - Formula|):")
        print(f"  Avg delta    : {avg_d:.3f}")
        print(f"  Max delta    : {max_d:.3f}")
        print(f"  Strong agree : {agree}/{len(deltas)} pairs (delta <= 0.10)")

    disagree = [r for r in results if r["agreement"] in
                ("LLM_HIGHER", "FORMULA_HIGHER", "LLM_SAYS_RELATED_FORMULA_MISSED")]
    if disagree:
        print(f"\n{'─'*65}")
        print(f"STRONG DISAGREEMENTS ({len(disagree)}):")
        print(f"{'─'*65}")
        for r in sorted(disagree, key=lambda x: abs(x["delta"] or 0), reverse=True)[:10]:
            f_str = f"{r['formula_score']:.3f}" if r["formula_score"] else "N/A"
            print(f"\n  {r['table1']}  <->  {r['table2']}")
            print(f"  LLM={r['llm_score']:.3f}  Formula={f_str}  Type={r['relationship_type']}")
            print(f"  {r['agreement']}")
            print(f"  LLM says: {r['llm_reason'][:100]}")

    missed = [r for r in results if r["agreement"] == "LLM_SAYS_RELATED_FORMULA_MISSED"]
    if missed:
        print(f"\n{'─'*65}")
        print(f"FORMULA MISSED — LLM found these ({len(missed)}):")
        print(f"{'─'*65}")
        for r in sorted(missed, key=lambda x: -x["llm_score"]):
            print(f"  {r['table1']:35s} <->  {r['table2']:35s}  LLM={r['llm_score']:.3f}")
            print(f"    {r['llm_reason'][:100]}")


# ─────────────────────────────────────────────
# FIX 3: SCORE BLENDING in score_pair_with_llm
# ─────────────────────────────────────────────
# OLD: returned raw llm_score, which could be lower than rule score
#      and would silently downgrade an edge the rule graph already found
# FIX: blend LLM score with rule score so rule graph is never degraded
#      None fallback → return rule_score as-is (don't drop the edge)

def blend_scores(rule_score: float | None, llm_score: float | None,
                 llm_weight: float = LLM_BLEND_WEIGHT) -> float | None:
    """
    Combine rule-based score and LLM score into a final edge score.

    Logic:
      - If both exist:  max(rule, weighted_blend) — LLM can only improve, never hurt
      - If only rule:   return rule_score unchanged
      - If only LLM:    return llm_score (new edge discovered by LLM)
      - If neither:     return None (skip edge)
    """
    if rule_score is not None and llm_score is not None:
        blended = (1 - llm_weight) * rule_score + llm_weight * llm_score
        # take max so LLM never pulls a strong rule edge DOWN
        return round(max(rule_score, blended), 4)
    if rule_score is not None:
        return rule_score   # API failed — preserve rule score
    if llm_score is not None:
        return llm_score    # new edge found by LLM only
    return None             # both missing — skip


def score_pair_with_llm(t1: str, t2: str,
                        schema: dict = None,
                        rule_score: float = None) -> float | None:
    """
    Score a single table pair using Groq, blended with the rule score.
    Used by app.py to enrich weak edges at query time.

    Args:
        t1, t2      : table names
        schema      : full schema dict (for rich prompt)
        rule_score  : existing score from graph_builder (if available)

    Returns:
        blended final score, or None if both LLM and rule failed
    """
    if schema and t1 in schema and t2 in schema:
        prompt = build_pair_prompt(t1, schema[t1], t2, schema[t2])
    else:
        prompt = f"""You are a database schema analyst. Rate how related these two database tables are.

Table 1: {t1}
Table 2: {t2}

Use this rubric:
  0.85+ : Direct FK relationship
  0.65  : Strong implied relationship
  0.45  : Same domain, likely joinable
  0.25  : Indirect but useful for traversal
  0.0   : Only if completely unrelated

IMPORTANT: Prefer 0.25–0.45 over 0.0 when uncertain.

Respond in EXACTLY this format (two lines only):
SCORE: <number 0.0 to 1.0>
REASON: <one sentence>"""

    resp = call_grok(prompt)

    if resp.get("error") in ("401", "402"):
        print(f"    [score_pair] skipped — {resp['reason']}")
        # FIX 2: don't return 0.0, return rule_score or None
        return rule_score  # preserve existing rule graph signal

    llm_score = resp["score"]  # None if parse failed

    # FIX 3: blend instead of raw return
    return blend_scores(rule_score, llm_score)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Graph Scoring Agent")
    parser.add_argument("--schema",  default="schema.json")
    parser.add_argument("--pairs",   type=int, default=DEFAULT_PAIRS)
    parser.add_argument("--sample",  default="mixed",
                        choices=["mixed", "fk_heavy", "cross_domain"])
    parser.add_argument("--out",     default="llm_vs_formula.json")
    parser.add_argument("--seed",    type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    print("[agent] Building rule-based graph for comparison...")
    schema = load_schema(args.schema)
    graph  = build_graph(schema)

    results, skipped = run_agent(
        schema=schema, graph=graph,
        n_pairs=args.pairs, sample_strategy=args.sample,
    )

    print_report(results, skipped)

    output = {
        "config":  {"model": MODEL_ID, "pairs": args.pairs,
                    "strategy": args.sample, "seed": args.seed},
        "summary": {"total_scored": len(results), "skipped": skipped},
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[agent] Results saved -> {args.out}")