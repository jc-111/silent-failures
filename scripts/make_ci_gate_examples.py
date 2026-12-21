"""Write the synthetic CI quality-gate example to examples/ci_gate/.

The example is a deterministic toy, not research data. It gives the CI workflows a current run and two
candidate runs on 40 labeled canary queries:

* candidate_safe.trec      a harmless update: scores rescaled, and a few rank swaps that help some canaries
                           and hurt others (net mean delta nDCG@10 near zero)
* candidate_degraded.trec  a deliberately harmful update that imitates a truncated re-index: for about 40%
                           of canaries the relevant documents fall out of the top 10

The frozen rule (block iff mean delta nDCG@10 <= -0.02) is applied by sfrd.release_gate; this script only checks
that each candidate lands far from the threshold, so the demo does not depend on a near-threshold case.

Usage: python scripts/make_ci_gate_examples.py [--out examples/ci_gate] [--check]
  --check  regenerate in memory and exit 1 if the committed files differ (used by the tests)
"""

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sfrd import release_gate as rg  # noqa: E402

SEED = 20261220
N_QUERIES = 40
DEPTH = 20
CORPUS = 2000


def build():
    rng = random.Random(SEED)
    queries = [f"c{i:03d}" for i in range(1, N_QUERIES + 1)]
    qrels, current = {}, {}
    for q in queries:
        docs = rng.sample(range(1, CORPUS + 1), DEPTH + 10)
        ids = [f"d{d:05d}" for d in docs]
        n_rel = rng.choice([1, 1, 2, 2, 3])
        # relevant docs sit at realistic, imperfect ranks in the current system
        positions = sorted(rng.sample(range(0, 8), n_rel))
        ranked = ids[n_rel:n_rel + DEPTH]
        rel_docs = ids[:n_rel]
        for pos, d in zip(positions, rel_docs):
            ranked.insert(pos, d)
        ranked = ranked[:DEPTH]
        qrels[q] = {d: 1 for d in rel_docs}
        current[q] = ranked

    safe = {}
    for q in queries:
        r = list(current[q])
        # a few adjacent swaps in the top 10: some help, some hurt, most change nothing
        for _ in range(rng.choice([0, 0, 1, 2])):
            i = rng.randrange(0, 9)
            r[i], r[i + 1] = r[i + 1], r[i]
        safe[q] = r

    degraded = {}
    harmed = set(rng.sample(queries, int(0.4 * N_QUERIES)))
    for q in queries:
        r = list(current[q])
        if q in harmed:
            rel = [d for d in r if d in qrels[q]]
            rest = [d for d in r if d not in qrels[q]]
            # relevant documents drop to ranks 11-20, as if their indexed text had been truncated
            r = rest[:10] + rel + rest[10:]
            r = r[:DEPTH]
        degraded[q] = r
    return queries, qrels, current, safe, degraded


def trec(run, tag, scale=1.0):
    lines = []
    for q in sorted(run):
        for i, d in enumerate(run[q]):
            lines.append(f"{q} Q0 {d} {i + 1} {scale * (DEPTH - i):.4f} {tag}")
    return "\n".join(lines) + "\n"


def render():
    queries, qrels, current, safe, degraded = build()
    files = {
        "qrels.txt": "".join(f"{q} 0 {d} {r}\n" for q in queries for d, r in sorted(qrels[q].items())),
        "canaries.txt": "".join(f"{q}\n" for q in queries),
        "current.trec": trec(current, "current"),
        "candidate_safe.trec": trec(safe, "candidate_safe", scale=0.05),
        "candidate_degraded.trec": trec(degraded, "candidate_degraded"),
    }
    return files


def check_margins(files, tmp):
    for name, f in files.items():
        (tmp / name).write_text(f, newline="\n")
    cur, qrels = rg.read_run(tmp / "current.trec"), rg.read_qrels(tmp / "qrels.txt")
    canaries = rg.read_canaries(tmp / "canaries.txt")
    safe = rg.evaluate_gate(cur, rg.read_run(tmp / "candidate_safe.trec"), qrels, canaries)
    bad = rg.evaluate_gate(cur, rg.read_run(tmp / "candidate_degraded.trec"), qrels, canaries)
    assert safe["decision"] == "PASS" and abs(safe["mean_delta"]) < 0.01, safe["mean_delta"]
    assert bad["decision"] == "BLOCK" and bad["mean_delta"] < -0.08, bad["mean_delta"]
    return safe["mean_delta"], bad["mean_delta"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "examples/ci_gate"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    files = render()
    if args.check:
        stale = [n for n, f in files.items()
                 if not (out / n).exists() or (out / n).read_text().splitlines() != f.splitlines()]
        if stale:
            print(f"stale or missing example files: {stale}", file=sys.stderr)
            return 1
        print("examples up to date")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    s, b = check_margins(files, out)
    print(f"wrote {sorted(files)} to {out}; safe mean delta {s:+.4f}, degraded mean delta {b:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
