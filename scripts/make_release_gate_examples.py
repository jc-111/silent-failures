"""Regenerate the FiQA release-gate examples from frozen artifacts and check them against saved evidence.

Usage (needs data/fiqa, the frozen corpus embeddings and the pinned TAS-B model):
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/make_release_gate_examples.py

Writes examples/release_gate/fiqa/ (git-ignored: FiQA-derived ids and labels are not redistributed):
the current (healthy) run and seven candidate runs for the 160 primary canaries, their qrels and the
canary list. Rankings are produced exactly as in the held-out stage A (same encodings, states and
seeds). For every candidate, the CLI's mean delta and decision must equal the saved stage-A values in
experiments/final_gate_evaluation/test_final/stage_a_decisions.json. No test-query data is used.
"""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from sfrd import release_gate  # noqa: E402
from sfrd.data import load_corpus, load_qrels, load_queries  # noqa: E402
from sfrd.encoding import encode, load_tasb  # noqa: E402

spec = importlib.util.spec_from_file_location("fge", ROOT / "scripts" / "run_final_gate_evaluation.py")
fge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fge)

OUT = ROOT / "examples/release_gate/fiqa"
EXAMPLES = {
    "NOOP": "no-op re-encode (expected PASS)",
    "C1": "harmless score rescale (expected PASS)",
    "M1_p1.0": "query pooling bug, full rollout (detected on held-out)",
    "IDM_f0.25_s0": "ID misalignment, 25% of docs, held-out seed (detected)",
    "SHARD_m5_s0": "unseen shard loss, 5 of 20 shards (detected)",
    "R128_f1.0": "full 128-token re-index (MISSED on held-out: truth -0.0245)",
    "ANN": "approximate search (false block on held-out: truth -0.003)",
}


def write_run(path, ids, top, scores, doc_ids, tag):
    with open(path, "w") as f:
        for q, row, sc in zip(ids, top, scores):
            for r, (j, s) in enumerate(zip(row, sc), 1):
                f.write(f"{q} Q0 {doc_ids[j]} {r} {float(s)!r} {tag}\n")


def main():
    cfg = json.loads((ROOT / "configs/final_gate_evaluation.json").read_text())
    parts = json.loads((ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json").read_text())["partitions"]
    primary = json.loads((ROOT / cfg["primary_canaries"]).read_text())
    saved = json.loads((ROOT / "experiments/final_gate_evaluation/test_final/stage_a_decisions.json").read_text())
    base = json.loads((ROOT / "configs/exp1_baseline.json").read_text())
    cal = parts["calibration"]
    queries = load_queries(ROOT / "data/fiqa")
    doc_ids = sorted(load_corpus(ROOT / "data/fiqa"), key=int)
    healthy = np.load(ROOT / "experiments/exp7_label_only_harm/embeddings/corpus_512.npy")
    short = np.load(ROOT / "experiments/exp7_label_only_harm/embeddings/corpus_128.npy")
    bs = base["encoding"]["batch_size"]
    # Encode all calibration queries in one call, as stage A did, then keep the canaries.
    cal_cls = encode(load_tasb(base["model"], "cls"), [queries[q] for q in cal], bs)
    cal_mean = encode(load_tasb(base["model"], "mean"), [queries[q] for q in cal], bs)
    rows = np.array(primary["rows"])
    ids = [cal[i] for i in rows]
    states = [s for s in fge.update_states(cfg) if s[0] in EXAMPLES]
    top, sc = fge.Retriever(cfg, healthy, short, doc_ids).run_all(states, cal_cls[rows], cal_mean[rows], ids)

    OUT.mkdir(parents=True, exist_ok=True)
    write_run(OUT / "current.trec", ids, top["H"], sc["H"], doc_ids, "current")
    for name in EXAMPLES:
        write_run(OUT / f"candidate_{name}.trec", ids, top[name], sc[name], doc_ids, name)
    train = load_qrels(ROOT / "data/fiqa", "train")
    with open(OUT / "qrels.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for q in ids:
            for d, r in sorted(train[q].items()):
                f.write(f"{q}\t{d}\t{r}\n")
    (OUT / "canaries.txt").write_text("\n".join(ids) + "\n")

    check = {}
    qrels = release_gate.read_qrels(OUT / "qrels.tsv")
    current = release_gate.read_run(OUT / "current.trec")
    for name, desc in EXAMPLES.items():
        rep = release_gate.evaluate_gate(current, release_gate.read_run(OUT / f"candidate_{name}.trec"), qrels, ids)
        ref = saved[f"primary_160|{name}"]
        assert abs(rep["mean_delta"] - ref["mean_delta"]) < 1e-12, (name, rep["mean_delta"], ref["mean_delta"])
        assert (rep["decision"] == "BLOCK") == ref["gate@0.02"], name
        check[name] = {"description": desc, "decision": rep["decision"], "mean_delta": rep["mean_delta"],
                       "review_advisory": rep["review_advisory"], "matches_saved_stage_a": True}
    (OUT / "expected.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
