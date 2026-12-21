# Retrieval quality gate in CI

This shows how the retrieval release gate (`sfrd/release_gate.py`) can run as a blocking check in a RAG deployment workflow. It is a **demonstration of CI integration for a research prototype**. It is not a production-validated quality gate.

## What it does

1. The team's pipeline produces two TREC run files on a fixed set of labeled canary queries: one from the current retriever and one from the candidate (new index, embedding model, chunking, ANN setting and so on). The gate takes them from a pull request or from a calling workflow (see [Supplying retrieval artifacts](#supplying-retrieval-artifacts))
2. `python -m sfrd.ci_gate` applies the unchanged release-gate rule: **block iff the mean paired ΔnDCG@10 (candidate − current) over the canaries is ≤ −0.02**
3. The job passes on PASS (exit 0) and fails on BLOCK (exit 1) or invalid input (exit 2). Missing canaries, non-finite scores and malformed files fail closed
4. A short report is uploaded as a CI artifact and shown in the job summary

The threshold, cutoff and decision rule are those evaluated in `experiments/final_gate_evaluation/`. The config file cannot change them, and the CI wrapper adds no logic to the decision. A test checks that the wrapper returns the same decision and exit code as the evaluated CLI.

## Files

| File | Role |
|---|---|
| `sfrd/ci_gate.py` | CI wrapper: runs the gate, writes `gate_report.{md,txt,json}`, adds GitHub annotations, job summary and step outputs |
| `.github/workflows/retrieval-quality-gate.yml` | **The blocking quality gate.** Runs on pull requests and as a reusable workflow (`workflow_call`). Make this job a required status check |
| `.github/retrieval-gate-inputs.json` | Which run files the gate evaluates on a pull request. In this repository it points at the demo runs |
| `.github/workflows/retrieval-gate-example-caller.yml` | Example deployment workflow: a job produces the runs as an artifact, calls the gate, and deploys only on PASS |
| `.github/workflows/gate-self-test.yml` | **Self-test, not a gate.** Unit tests, plus checks that the safe demo update passes and the degraded one is blocked |
| `examples/ci_gate/` | Synthetic demo: 40 canaries, a current run, a safe and a deliberately degraded candidate |
| `scripts/make_ci_gate_examples.py` | Deterministic generator for `examples/ci_gate/` (`--check` verifies the committed files) |
| `tests/test_ci_gate.py` | Tests for the wrapper, the examples and the workflow separation |
| `requirements-ci.txt` | SciPy and pytest only. No model, dataset, GPU, network or external API |

### Why two workflows

* **Retrieval quality gate** evaluates whatever run files it is given and is red only when that candidate is blocked or its inputs are invalid. It never evaluates the degraded demo on its own. In this repository the inputs file points at `candidate_safe.trec`, so pull requests that do not touch it pass
* **Gate self-test** proves the gate still blocks a known regression. The degraded case is an intentional failure: the job succeeds when the gate blocks it and fails if the gate lets it through. Its GitHub annotations are switched off so an expected BLOCK is never shown as an error

## Reproduce locally

```bash
pip install -r requirements-ci.txt
```

```bash
python -m sfrd.ci_gate --current examples/ci_gate/current.trec --candidate examples/ci_gate/candidate_safe.trec --qrels examples/ci_gate/qrels.txt --canaries examples/ci_gate/canaries.txt --out-dir gate-report
```

Exit code 0, PASS, mean ΔnDCG@10 +0.0051 (2 canaries harmed, 3 improved).

```bash
python -m sfrd.ci_gate --current examples/ci_gate/current.trec --candidate examples/ci_gate/candidate_degraded.trec --qrels examples/ci_gate/qrels.txt --canaries examples/ci_gate/canaries.txt --out-dir gate-report
```

Exit code 1, BLOCK, mean ΔnDCG@10 −0.2611 (16 of 40 canaries lose their relevant documents from the top 10, as in a truncated re-index).

```bash
python -m pytest -q tests/test_release_gate.py tests/test_ci_gate.py
```

The demo runs are toy data, chosen far from the threshold so the demo is stable. They do not show the hard cases. For realistic behaviour, including the missed full re-index and a false block, see the FiQA examples in `examples/release_gate/README.md`.

## Supplying retrieval artifacts

**From a pull request.** The gate reads `.github/retrieval-gate-inputs.json` at the PR's head:

```json
{
 "current_run": "retrieval/runs/current.trec",
 "candidate_run": "retrieval/runs/candidate.trec",
 "qrels": "retrieval/canaries/qrels.txt",
 "canaries": "retrieval/canaries/canaries.txt",
 "label": "new chunking, 512 tokens"
}
```

A PR that changes retrieval commits the candidate run, and the current run if it changed, and points this file at them. Paths are relative to the repository root. Only `current_run`, `candidate_run` and `qrels` are required; `config` and `label` are optional. Unknown keys are rejected.

**From a calling workflow.** Upload the runs as an artifact earlier in the same workflow run, then call the gate:

```yaml
jobs:
  gate:
    needs: produce-runs
    uses: ./.github/workflows/retrieval-quality-gate.yml   # or <owner>/<repo>/.github/workflows/retrieval-quality-gate.yml@<ref>
    with:
      runs_artifact: retrieval-runs          # downloaded into gate-inputs/
      current_run: gate-inputs/current.trec
      candidate_run: gate-inputs/candidate.trec
      qrels: gate-inputs/qrels.txt
      canaries: gate-inputs/canaries.txt
  deploy:
    needs: gate
    if: needs.gate.outputs.decision == 'PASS'
```

Paths given here override the inputs file. The full example is `.github/workflows/retrieval-gate-example-caller.yml`. When called from another repository, the gate checks out the caller's repository, so the run files and this repository's `sfrd/` code must both be available there (copy the three modules, or add a checkout of this repository).

**From the command line.** `python -m sfrd.ci_gate --inputs .github/retrieval-gate-inputs.json`, or pass `--current`, `--candidate`, `--qrels` and `--canaries` directly. Flags override the file.

## Report

`gate-report/` contains:

* `gate_report.md`: decision, rule, canary count, mean nDCG@10 before and after, mean Δ, the descriptive interval, harmed / unchanged / improved counts, the most harmed canaries, an advisory when the interval contains −0.02, and the known limitations
* `gate_report.txt`: the CLI's text report
* `gate_report.json`: the full report with per-canary values, SHA-256 of every input file, and the commit, ref and run URL when run on GitHub Actions

The per-canary deltas and the list of most harmed canaries are the observability part: they show which queries an update broke, not just whether it crossed the threshold.

## Adopting it in your own RAG workflow

1. **Build a canary set.** Pick queries that represent your traffic, by a fixed rule chosen before you look at any candidate, and label their relevant documents. The research used 160 canaries (about 380 judgments). Fewer canaries make the mean noisier; at 160 the descriptive interval was still about ±0.024
2. **Commit the canaries and qrels** (TREC `qid 0 docid rel` or BEIR TSV), or fetch them from versioned storage in the job
3. **Produce the runs.** Run the current and the candidate retriever on the canary queries and write TREC run files (`qid Q0 docid rank score tag`, top 10 or more per query). Either commit them in the PR and update `.github/retrieval-gate-inputs.json`, or produce them in a CI job and pass them to the gate with `workflow_call` as in the example caller. Keep the "current" run tied to what is actually deployed
4. **Copy `sfrd/release_gate.py`, `sfrd/ci_gate.py` and `sfrd/metrics.py`** and the workflow, or install this repository
5. **Make the job a required status check** in branch protection for the branches that deploy retrieval changes
6. **Treat BLOCK as "investigate", not as proof of harm**, and PASS as "no regression detected on these canaries", not as proof of quality. Look at the most harmed canaries and the advisory
7. **Re-validate before relying on it.** The −0.02 threshold was evaluated on FiQA with one retriever. Check it on your own data, ideally with a few known-bad and known-harmless updates, before treating the gate as a release criterion. Changing the threshold is a new rule that needs its own evaluation; this repository's code deliberately refuses it

## Known limitations

* **The rule's held-out verdict is INCONCLUSIVE** (`experiments/final_gate_evaluation/FINAL_RESULTS.md`). It caught every clearly harmful update but missed 6 of 37 harmful updates and blocked 4 of 72 harmless ones when near-threshold cases are counted
* It **missed a full 128-token re-index** (true ΔnDCG@10 −0.0245) because gains and losses cancelled on the canaries. A mean over canaries cannot see harm that is offset elsewhere
* Errors concentrate near the threshold. The advisory flags uncertainty, but in the study it fired on correct decisions as well as wrong ones
* One dataset (FiQA), one retriever (TAS-B), simulated faults, one unseen fault family. No production traffic
* Canary choice matters: one of 10 alternative 160-query sets missed most known-family harm
* Canaries go stale as query traffic drifts; the gate does not detect drift
* It checks retrieval only, not generation, latency or cost
* The CI integration itself has been tested on synthetic inputs only
