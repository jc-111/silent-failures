"""Retrieval release gate (prototype CLI).

Compares a current and a candidate retrieval run on labeled canary queries and applies the frozen
point-estimate rule from the regression-gate study: block iff mean paired delta nDCG@10 <= -0.02.

The paired t interval and the review advisory are descriptive only. They were not part of the evaluated
rule and were not tuned. The held-out evaluation of the rule was INCONCLUSIVE
(experiments/final_gate_evaluation/FINAL_RESULTS.md); a PASS does not guarantee quality on unseen queries.

Usage:
    python -m sfrd.release_gate --current current.trec --candidate candidate.trec --qrels qrels.tsv \
        [--canaries canaries.txt] [--config gate.json] [--json report.json]

Exit codes: 0 = PASS, 1 = BLOCK, 2 = input or configuration error (including a JSON report that cannot be
written). Malformed inputs are rejected rather than skipped: non-finite scores, malformed qrels rows, and config
files with unknown keys or values of the wrong type or range.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from scipy.stats import t as student_t

from sfrd.metrics import ndcg_at_k, rank

FROZEN = {"delta": 0.02, "k": 10}
DEFAULTS = {**FROZEN, "interval_confidence": 0.95, "show_queries": 10}
DISCLAIMER = ("A PASS does not guarantee quality on unseen queries. The frozen rule's held-out evaluation was "
              "INCONCLUSIVE: it caught clear regressions but missed a full re-index regression and erred near "
              "the threshold. The interval and advisory are descriptive and were not validated.")


class GateInputError(ValueError):
    pass


def _number(x):
    """True for JSON numbers (int or float), excluding booleans."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _parse_score(path, n, score):
    try:
        value = float(score)
    except ValueError:
        raise GateInputError(f"{path}:{n}: score {score!r} is not a number") from None
    if not math.isfinite(value):
        raise GateInputError(f"{path}:{n}: score {score!r} is not finite")
    return value


def _parse_rel(path, n, rel):
    try:
        return int(rel)
    except ValueError:
        raise GateInputError(f"{path}:{n}: relevance {rel!r} is not an integer") from None


def read_run(path):
    """TREC run file (qid Q0 docid rank score tag) -> {qid: {docid: score}}."""
    run = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise GateInputError(f"{path}:{n}: expected 6 columns (qid Q0 docid rank score tag)")
        qid, _, doc, _, score, _ = parts
        if doc in run.setdefault(qid, {}):
            raise GateInputError(f"{path}:{n}: duplicate document {doc} for query {qid}")
        run[qid][doc] = _parse_score(path, n, score)
    return run


def read_qrels(path):
    """TREC qrels (qid 0 docid rel) or BEIR TSV with header (query-id corpus-id score) -> {qid: {docid: rel}}."""
    qrels = {}
    lines = [(n, l) for n, l in enumerate(Path(path).read_text().splitlines(), 1) if l.strip()]
    if lines and lines[0][1].split("\t")[0] == "query-id":
        rows = []
        for n, l in lines[1:]:
            p = l.split("\t")
            if len(p) != 3 or not p[0] or not p[1]:
                raise GateInputError(f"{path}:{n}: expected 3 tab-separated fields (query-id corpus-id score)")
            rows.append((n, p[0], p[1], p[2]))
    else:
        rows = []
        for n, l in lines:
            p = l.split()
            if len(p) != 4:
                raise GateInputError(f"{path}:{n}: expected TREC qrels (qid 0 docid rel) or a BEIR TSV header")
            rows.append((n, p[0], p[2], p[3]))
    for n, q, d, r in rows:
        qrels.setdefault(q, {})[d] = _parse_rel(path, n, r)
    return qrels


def read_canaries(path):
    ids = [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]
    if len(set(ids)) != len(ids):
        raise GateInputError(f"{path}: duplicate canary ids")
    return ids


def load_config(path=None):
    cfg = dict(DEFAULTS)
    if path:
        try:
            user = json.loads(Path(path).read_text())
        except json.JSONDecodeError as e:
            raise GateInputError(f"{path}: invalid JSON ({e})") from None
        if not isinstance(user, dict):
            raise GateInputError(f"{path}: config must be a JSON object")
        unknown = sorted(set(user) - set(DEFAULTS))
        if unknown:
            raise GateInputError(f"{path}: unsupported config keys {unknown}; supported: {sorted(DEFAULTS)}")
        cfg.update(user)
    for key, value in FROZEN.items():
        if not _number(cfg[key]) or cfg[key] != value or (key == "k" and not isinstance(cfg[key], int)):
            raise GateInputError(f"config sets {key}={cfg[key]!r}; the prototype only applies the evaluated rule ({key}={value})")
    ic = cfg["interval_confidence"]
    if not _number(ic) or not 0 < ic < 1:
        raise GateInputError(f"interval_confidence must be a number in (0, 1), got {ic!r}")
    sq = cfg["show_queries"]
    if not isinstance(sq, int) or isinstance(sq, bool) or sq < 0:
        raise GateInputError(f"show_queries must be a non-negative integer, got {sq!r}")
    return cfg


def evaluate_gate(current, candidate, qrels, canaries=None, cfg=None):
    """Apply the frozen rule to the canaries; return a report dict."""
    cfg = cfg or dict(DEFAULTS)
    k, delta = cfg["k"], cfg["delta"]
    ids = list(canaries) if canaries is not None else sorted(qrels)
    if len(ids) < 2:
        raise GateInputError("need at least 2 canary queries")
    for name, source in (("qrels", qrels), ("current run", current), ("candidate run", candidate)):
        missing = [q for q in ids if q not in source]
        if missing:
            raise GateInputError(f"{len(missing)} canaries missing from {name} (first: {missing[0]}); "
                                 "the gate fails closed on incomplete inputs")
    per_query = []
    for q in ids:
        if not any(r > 0 for r in qrels[q].values()):
            raise GateInputError(f"canary {q} has no relevant documents")
        cur, cand = rank(current[q])[:k], rank(candidate[q])[:k]
        a, b = ndcg_at_k(cur, qrels[q], k), ndcg_at_k(cand, qrels[q], k)
        per_query.append({"query_id": q, "ndcg_current": a, "ndcg_candidate": b, "delta": b - a,
                          "topk_changed": cur != cand})
    deltas = [p["delta"] for p in per_query]
    n = len(deltas)
    mean = sum(deltas) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in deltas) / (n - 1))
    half = float(student_t.ppf(0.5 + cfg["interval_confidence"] / 2, n - 1)) * sd / math.sqrt(n)
    lo, hi = mean - half, mean + half
    decision = "BLOCK" if mean <= -delta else "PASS"
    advisory = lo <= -delta <= hi
    worst = sorted((p for p in per_query if p["delta"] < 0), key=lambda p: (p["delta"], p["query_id"]))
    return {
        "decision": decision,
        "rule": f"block iff mean delta nDCG@{k} <= -{delta} (frozen point-estimate rule)",
        "n_canaries": n,
        "mean_ndcg_current": sum(p["ndcg_current"] for p in per_query) / n,
        "mean_ndcg_candidate": sum(p["ndcg_candidate"] for p in per_query) / n,
        "mean_delta": mean,
        "descriptive_interval": {"method": "paired t", "confidence": cfg["interval_confidence"],
                                 "low": lo, "high": hi, "part_of_rule": False},
        "review_advisory": advisory,
        "counts": {"harmed": sum(d < 0 for d in deltas), "unchanged": sum(d == 0 for d in deltas),
                   "improved": sum(d > 0 for d in deltas),
                   "topk_changed": sum(p["topk_changed"] for p in per_query)},
        "most_harmed": [{"query_id": p["query_id"], "delta": p["delta"]} for p in worst[:cfg["show_queries"]]],
        "per_query": per_query,
        "disclaimer": DISCLAIMER,
    }


def format_report(r):
    iv = r["descriptive_interval"]
    c = r["counts"]
    lines = [
        "Retrieval release gate (prototype)",
        f"  canaries                 {r['n_canaries']}",
        f"  mean nDCG@10             current {r['mean_ndcg_current']:.4f}  candidate {r['mean_ndcg_candidate']:.4f}",
        f"  mean delta nDCG@10       {r['mean_delta']:+.4f}",
        f"  rule                     {r['rule']}",
        f"  DECISION                 {r['decision']}",
        f"  {iv['confidence']:.0%} interval (descriptive) [{iv['low']:+.4f}, {iv['high']:+.4f}]",
    ]
    if r["review_advisory"]:
        lines.append("  ADVISORY                 the descriptive interval includes the threshold, so this canary sample does "
                     "not settle which side of it the true change lies on. Consider manual review or more canaries. "
                     "The decision above is unchanged.")
    lines.append(f"  per query                harmed {c['harmed']}, unchanged {c['unchanged']}, improved {c['improved']}; "
                 f"top-10 changed {c['topk_changed']}/{r['n_canaries']}")
    if r["most_harmed"]:
        lines.append("  most harmed              " + ", ".join(f"{p['query_id']} ({p['delta']:+.3f})" for p in r["most_harmed"]))
    lines.append("  note                     " + r["disclaimer"])
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="release_gate", description="Retrieval release gate (prototype).")
    ap.add_argument("--current", required=True, help="TREC run of the current system")
    ap.add_argument("--candidate", required=True, help="TREC run of the candidate system")
    ap.add_argument("--qrels", required=True, help="relevance judgments (TREC qrels or BEIR TSV)")
    ap.add_argument("--canaries", help="file with one canary query id per line (default: all qrels queries)")
    ap.add_argument("--config", help="JSON config (interval_confidence, show_queries; delta/k are fixed)")
    ap.add_argument("--json", help="write the full report as JSON")
    args = ap.parse_args(argv)
    try:
        t0 = time.perf_counter()
        cfg = load_config(args.config)
        current, candidate, qrels = read_run(args.current), read_run(args.candidate), read_qrels(args.qrels)
        canaries = read_canaries(args.canaries) if args.canaries else None
        t1 = time.perf_counter()
        report = evaluate_gate(current, candidate, qrels, canaries, cfg)
        t2 = time.perf_counter()
    except (GateInputError, OSError, ValueError) as e:
        print(f"release_gate: error: {e}", file=sys.stderr)
        return 2
    report["timing_seconds"] = {"read_inputs": t1 - t0, "evaluate": t2 - t1,
                                "note": "gate overhead only; retrieval to produce the runs is not included"}
    print(format_report(report))
    if args.json:
        try:
            Path(args.json).write_text(json.dumps(report, indent=1) + "\n")
        except OSError as e:
            print(f"release_gate: error: could not write JSON report: {e}", file=sys.stderr)
            return 2
    return 1 if report["decision"] == "BLOCK" else 0


if __name__ == "__main__":
    sys.exit(main())
