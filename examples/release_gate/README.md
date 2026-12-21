# Retrieval release gate (prototype)

A small CLI that compares a current and a candidate retrieval run on labeled canary queries before an update ships. It applies the frozen rule from the regression-gate study:

> block iff the mean paired ΔnDCG@10 (candidate − current) over the canaries is ≤ −0.02

The rule, δ and k are fixed; the config file cannot change them. This is a research prototype, not a production tool.

## What the evidence supports
* On held-out FiQA queries the rule was evaluated once, and the pre-registered verdict was **INCONCLUSIVE** (`experiments/final_gate_evaluation/FINAL_RESULTS.md`)
* It blocked every clearly harmful update and false-blocked 1 of 49 clearly harmless ones
* With all updates counted, it missed 6 of 37 harmful updates, including the full 128-token re-index, and false-blocked 4 of 72
* **A PASS does not guarantee quality on unseen queries.**
* The paired-t interval and the review advisory are descriptive. They were not part of the evaluated rule, were not tuned, and change nothing about the decision

## Usage
```bash
python -m sfrd.release_gate \
    --current current.trec --candidate candidate.trec --qrels qrels.tsv \
    [--canaries canaries.txt] [--config gate.json] [--json report.json]
```

**Inputs**
* **Runs:** TREC format (`qid Q0 docid rank score tag`). Ranking uses score descending, then doc id descending, as trec_eval does
* **Qrels:** TREC (`qid 0 docid rel`) or BEIR TSV with a `query-id corpus-id score` header
* **Canaries:** optional, one query id per line; the default is every query in the qrels
* **Config:** optional JSON; only `interval_confidence` (default 0.95) and `show_queries` (default 10) may be set

**Outputs**
* A text report: mean nDCG@10 for both runs, mean Δ, the decision, the descriptive interval, an advisory when that interval contains −0.02, harmed / unchanged / improved counts, how many canaries changed their top-10, and the most harmed queries
* `--json` writes the same report plus per-query values and timings

**Exit codes:** 0 = PASS, 1 = BLOCK, 2 = input or configuration error. The gate fails closed: a canary missing from either run or from the qrels is an error, not a skip.

## Examples
**Synthetic** (committed, no data needed):
```bash
python -m sfrd.release_gate --current examples/release_gate/synthetic/current.trec \
    --candidate examples/release_gate/synthetic/candidate_regressed.trec \
    --qrels examples/release_gate/synthetic/qrels.txt
```
`candidate_regressed` blocks (exit 1); `candidate_rescaled` passes (exit 0).

**FiQA** (regenerated locally; the example runs and canary relevance labels are not distributed, though the repository tracks FiQA query ids and derived metrics, see the main README):
```bash
HF_HOME=.hf_cache HF_HUB_OFFLINE=1 python scripts/make_release_gate_examples.py
```
This writes `examples/release_gate/fiqa/`, which contains the 160 primary canaries, the current run and 7 candidate runs, produced exactly as in the held-out stage A. The script checks that every CLI result equals the saved stage-A decision (`experiments/final_gate_evaluation/test_final/stage_a_decisions.json`).

| Candidate | Canary mean Δ | Decision | Held-out outcome | Advisory |
|---|---|---|---|---|
| no-op re-encode | 0.0000 | PASS | correct | no |
| score rescale (C1) | 0.0000 | PASS | correct | no |
| query pooling bug (M1, full) | −0.0230 | BLOCK | correct (truth −0.034) | yes |
| ID misalignment 25% (seed 4000) | −0.0767 | BLOCK | correct (truth −0.071) | no |
| shard loss 5/20 (unseen family) | −0.0458 | BLOCK | correct (truth −0.048) | yes |
| full 128-token re-index | −0.0001 | PASS | **missed** (truth −0.0245) | yes |
| approximate search (ANN) | −0.0201 | BLOCK | **false block** (truth −0.003) | yes |

In the missed re-index case, 37 canaries got worse and 33 got better, so the mean hid the damage. The advisory fired, but it also fired on two correct detections. At 160 canaries the interval half-width (about 0.024) exceeds δ, so the advisory says "uncertain" for most non-trivial changes. It does not separate right from wrong decisions.

## Overhead
On an M1 Pro, for 160 canaries:
* reading inputs takes about 2 ms and evaluating the gate about 1 ms;
* a full process run takes about 0.6 s, mostly Python and SciPy import

Producing the runs (encoding and searching the canaries on both systems) is separate. The feasibility study measured about 0.43 s for 160 canaries on CPU.

## Limitations
* The rule is validated only as far as an INCONCLUSIVE held-out result goes: one dataset (FiQA), one retriever (TAS-B), simulated faults, one unseen fault family
* Canary choice matters. One of 10 robustness canary sets at 160 queries missed most known-family harm
* Errors concentrate where the true change is near −0.02, and in faults whose effects cancel across queries
* No account of query drift between labelling the canaries and the release
* No production hardening: no run validation beyond format checks and no logging. A GitHub Actions wrapper (`sfrd/ci_gate.py`, `docs/CI_QUALITY_GATE.md`) demonstrates CI integration on synthetic inputs only

Tests: `tests/test_release_gate.py`.
