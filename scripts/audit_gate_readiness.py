"""Readiness audit for the regression gate (saved artifacts only; no retrieval, no test data).

Usage:
    .venv/bin/python scripts/audit_gate_readiness.py

1. Re-derives the 79 update states and the harmful counts by family from gate_results.json.
2. Describes dependence: nesting of doc subsets across severities within a seed, shared queries,
   and the number of genuinely independent fault realisations behind the harmful states.
3. Freezes one primary 160-query canary set by a fixed, outcome-independent rule (the next seeded draw
   in the pre-registered sequence, index 10, never evaluated).
"""

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("rrg", ROOT / "scripts" / "run_regression_gate.py")
rrg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rrg)
from run_phase2_label_only import subset  # noqa: E402

OUT = ROOT / "experiments/final_gate_evaluation"
N_DOCS = 57638


def main():
    res = json.loads((ROOT / "experiments/exp9_regression_gate/gate_results.json").read_text())
    names = [n for n, _, _ in rrg.states()]
    assert len(names) == 79 and set(names) == set(res["truth"])
    family = lambda n: n.split("_")[0]
    harmful = [n for n in names if res["truth"][n]["mean"] <= -0.02]
    assert harmful == res["by_delta"]["0.02"]["harmful_states"]
    report = {
        "n_states": len(names),
        "states_by_family": dict(Counter(family(n) for n in names)),
        "harmful_by_family": dict(Counter(family(n) for n in harmful)),
        "harmful_by_cell": dict(Counter(rrg.cell(n) for n in harmful)),
        "harmful_states": harmful,
        "near_threshold_harmful": {n: round(res["truth"][n]["mean"], 4) for n in harmful
                                   if res["truth"][n]["mean"] > -0.025},
    }

    # Dependence: nesting of affected docs across severities within one seed.
    nesting = {}
    for fam, base, grid in (("R128", 1000, [0.10, 0.25, 0.50]), ("IDM", 2000, [0.02, 0.05, 0.10, 0.25])):
        ok = all(set(subset(N_DOCS, a, base, s)) <= set(subset(N_DOCS, b, base, s))
                 for s in range(10) for a, b in zip(grid, grid[1:]))
        overlap = np.mean([len(set(subset(N_DOCS, grid[0], base, s)) & set(subset(N_DOCS, grid[0], base, s + 1)))
                           / len(subset(N_DOCS, grid[0], base, s)) for s in range(9)])
        nesting[fam] = {"affected_docs_nested_across_severities_within_seed": bool(ok),
                        "mean_overlap_between_seeds_at_lowest_f": round(float(overlap), 4)}
    m1 = [rrg.routed([str(i) for i in range(5000)], p) for p in rrg.P_GRID]
    nesting["M1"] = {"routing_nested_across_p": bool(all((a <= b).all() for a, b in zip(m1, m1[1:]))),
                     "routing_realisations": 1}

    units = defaultdict(set)
    for n in harmful:
        fam = family(n)
        units[fam].add(n.rsplit("_s", 1)[1] if fam in ("R128", "IDM") and "_s" in n else "single")
    report["dependence"] = {
        "shared_across_all_states": ["same 1,250 development truth queries", "same canary samples",
                                     "same healthy index and encoder"],
        "nesting": nesting,
        "independent_fault_realisations": {
            "R128": "10 seeds (each seed's f = .10/.25/.50 states are nested) + 1 deterministic full re-index",
            "IDM": "10 seeds (each seed's 4 severities are nested prefixes of one permutation)",
            "M1": "1 mechanism, 1 routing realisation (5 nested prevalences)",
            "NOOP/C1/ANN": "1 deterministic state each",
            "total": "about 25 independent realisations behind 79 states",
        },
        "harmful_independent_units": {fam: sorted(v) for fam, v in units.items()},
        "n_harmful_independent_units": sum(len(v) for v in units.values()),
    }

    # Primary 160-query canary set: next draw in the pre-registered sequence (index 10), never evaluated.
    manifest = json.loads((ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json").read_text())["partitions"]
    cal = manifest["calibration"]
    rows = sorted(np.random.default_rng(90000 + 100 * 160 + 10).choice(len(cal), 160, replace=False).tolist())
    existing = json.loads((ROOT / "data/splits/regression_gate_canary_samples.json").read_text())["samples"]["160"]
    assert rows not in existing
    primary = {"rule": "default_rng(90000 + 100*160 + 10).choice(1250 calibration queries, 160, replace=False); "
                       "index 10 = next draw after the 10 development samples; selected by rule, never evaluated",
               "rows": rows, "query_ids": [cal[i] for i in rows],
               "overlap_with_dev_samples": [len(set(rows) & set(s)) for s in existing]}
    path = ROOT / "data/splits/regression_gate_primary_canaries_160.json"
    if path.exists():
        assert json.loads(path.read_text()) == primary
    else:
        path.write_text(json.dumps(primary, indent=1) + "\n")
    report["primary_canary_set"] = {k: primary[k] for k in ("rule", "overlap_with_dev_samples")}
    output_path(OUT / "readiness_audit.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
