# Silent Failures: a retrieval release gate for RAG systems

## Problem and solution

Retrieval updates can make a RAG system worse without any error. A re-index with the wrong token limit, a changed pooling layer or a new ANN setting still returns plausible results with plausible scores.

I first tested whether label-free monitoring could catch this. Score and ranking signals detected that the system had changed, but they could not tell harmful changes from harmless ones.

So I built a **retrieval release gate**: a check that runs before an update ships.

* Run the current and the candidate system on a small set of labeled canary queries
* Compute the paired change in nDCG@10 for each canary
* Block the release if the mean change is −0.02 or worse

The gate ships as a small CLI. I evaluated it on FiQA-2018 with a TAS-B dense retriever and 109 simulated system updates, under a protocol frozen before the held-out run. The held-out set was used once.

## Key results

The held-out evaluation used 648 FiQA test queries that the gate never saw and 160 labeled canaries. An update counts as harmful if its true mean ΔnDCG@10 on the test queries is −0.02 or worse.

| All 109 updates | Gate | S2 | A3 | S1 |
|---|---|---|---|---|
| Harmful updates missed | 6 of 37 | 36 of 37 | 0 of 37 | 27 of 37 |
| Harmless updates blocked | 4 of 72 | 1 of 72 | 70 of 72 | 5 of 72 |
| Balanced error (fault families weighted equally) | 0.22 | 0.37 | 0.42 | 0.50 |

* **Verdict: INCONCLUSIVE** under the pre-registered rules
* S1, S2 and A3 are label-free checks from the earlier research, run on the same canaries (see [How it works](#how-it-works)). The gate had the lowest balanced error
* 35 of 109 updates were **ambiguous**: the 95% bootstrap interval of their true effect contained −0.02, so the test set cannot say which side of the threshold they fall on
* Excluding those 35, the gate missed 0 of 25 harmful updates and blocked 1 of 49 harmless ones
* The protocol required the pass conditions to hold both with and without the ambiguous updates. They held only without them, which is why the verdict is INCONCLUSIVE. The filtered numbers are not the headline result
* On a fault family never used during development (index shard loss), the gate missed 4 of 15 harmful updates and blocked 3 of 15 harmless ones. All 7 errors were at the middle severity, where the true effect sits close to −0.02

**The missed full re-index.** Re-indexing the whole corpus with a 128-token limit lowered test nDCG@10 by 0.0245 (95% interval −0.038 to −0.012). On the canaries the change was −0.0001: 37 canaries got worse and 33 got better, so the mean hid the damage and the gate passed the update.

* Because its interval crosses −0.02, this update is one of the 35 ambiguous ones
* The miss is still a real failure. The development queries showed the same drop (−0.022)
* It was the only harmful update in the re-index family, so the gate's reliability for that family is not established
* **Post-hoc analysis (exploratory):** the selected canary set was unusually optimistic. Eight of the ten alternative 160-query sets defined before the run would have blocked this update. In the selected set, gains on queries with zero baseline nDCG@10 offset losses elsewhere. This does not change the INCONCLUSIVE verdict. See [`experiments/r128_posthoc_analysis/R128_FAILURE_ANALYSIS.md`](experiments/r128_posthoc_analysis/R128_FAILURE_ANALYSIS.md)

![R128 canary estimate across the 160-query canary sets](experiments/r128_posthoc_analysis/fig_r128_canary_sensitivity.svg)

*Saved canary estimates for the full re-index on the primary set and the 10 robustness sets, against the −0.02 threshold and the held-out test mean. The sets overlap, so this is an exploratory view, not independent confirmation. Full analysis: [R128_FAILURE_ANALYSIS.md](experiments/r128_posthoc_analysis/R128_FAILURE_ANALYSIS.md).*

Full held-out report: [`experiments/final_gate_evaluation/FINAL_RESULTS.md`](experiments/final_gate_evaluation/FINAL_RESULTS.md)

## Quick Start

The CLI only needs Python 3.12 and SciPy. The full research environment is pinned in `requirements.lock`.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install scipy==1.18.1
```

```bash
.venv/bin/python -m sfrd.release_gate --current examples/release_gate/synthetic/current.trec --candidate examples/release_gate/synthetic/candidate_regressed.trec --qrels examples/release_gate/synthetic/qrels.txt
```

This blocks the candidate and exits with code 1. The first lines of the report:

```
Retrieval release gate (prototype)
  canaries                 4
  mean nDCG@10             current 1.0000  candidate 0.5967
  mean delta nDCG@10       -0.4033
  rule                     block iff mean delta nDCG@10 <= -0.02 (frozen point-estimate rule)
  DECISION                 BLOCK
```

The rest of the report shows the descriptive interval, the harmed and improved query counts and the most harmed canaries. Use `candidate_rescaled.trec` to see a PASS (exit code 0). Add `--json report.json` for machine-readable output.

## CI quality gate

The gate can run as a blocking GitHub Actions check before a retrieval update ships. `python -m sfrd.ci_gate` wraps the same CLI and rule, fails the job on BLOCK, and uploads a short report (decision, mean ΔnDCG@10, most harmed canaries, input hashes, known limitations) as an artifact.

* `.github/workflows/retrieval-quality-gate.yml` is the blocking gate. It evaluates the run files a pull request names in `.github/retrieval-gate-inputs.json`, or the runs a calling workflow passes in as an artifact (`workflow_call`)
* `.github/workflows/gate-self-test.yml` is a separate self-test. It checks that a safe synthetic update passes and a deliberately degraded one is blocked
* No model, dataset or network access is needed in CI: only SciPy and pytest

This is a demonstration of CI integration, not a production-validated gate. The rule's held-out verdict remains INCONCLUSIVE. Integration guide and limitations: [`docs/CI_QUALITY_GATE.md`](docs/CI_QUALITY_GATE.md)

## How it works

**The gate**

* Inputs are two TREC run files (current and candidate), relevance judgments for the canaries (TREC qrels or BEIR TSV) and an optional canary list
* Each run is ranked by score, with ties broken by document id as trec_eval does
* For each canary the gate computes nDCG@10 under both systems and takes the difference
* The decision is BLOCK if the mean difference is −0.02 or worse. The threshold and cutoff are fixed to the evaluated rule and cannot be changed in the config
* A canary missing from either run or the qrels is an error, not a skip
* Exit codes are 0 for PASS, 1 for BLOCK and 2 for invalid input

**The uncertainty advisory**

* The report also shows a paired t-interval for the mean change, and an advisory when that interval contains −0.02
* Neither is part of the evaluated rule. They do not change the decision and were not tuned
* At 160 canaries the interval half-width (about 0.024) is larger than the threshold. On the seven FiQA examples the advisory fired five times, including on the missed re-index and on two correct detections. It signals uncertainty, not whether the decision is wrong

**Cost**

* Reading inputs and computing the gate takes about 3 ms for 160 canaries on an M1 Pro. This excludes retrieval
* Producing the two runs (encoding and searching 160 canaries on CPU) took about 0.43 s in the development study
* The main cost is labeling: 160 canary queries, which needed about 380 relevance judgments in one sample

**The evaluation**

* The 160 canaries come from a calibration partition and were chosen by a fixed seeded rule before any held-out result was seen
* System updates come from four fault families plus three controls
  * M1: queries encoded with mean pooling instead of CLS, applied to 5% to 100% of queries
  * R128: documents re-indexed with a 128-token limit, 10% to 100% of the corpus
  * IDM: document embeddings attached to the wrong ids, 2% to 25% of the corpus
  * Shard loss: 1, 2 or 5 of 20 index shards removed, used only in the held-out run
  * Controls: a no-op re-encode, a score rescale that keeps rankings, and approximate (IVF) search
* An update's truth is its mean paired ΔnDCG@10 on queries the gate never saw. A fault is never assumed to be harmful
* Baselines on the same canaries: S1 and S2 flag a shift in the mean top-1 score or in the relative score margin, and A3 flags any change in a canary's top-10

## Experiments and findings

**Release gate, development study** (1,250 unseen development queries, 79 updates, 23 harmful)

* At 160 canaries the gate blocked 20.1 harmful updates on average over 10 canary samples, blocked 5.2 harmless ones and missed 2.9
* Spearman correlation between canary and true change rose from 0.59 at 20 canaries to 0.84 at 160
* Only 12 independent fault realizations sit behind the 23 harmful updates
* Report: [`experiments/exp9_regression_gate/README.md`](experiments/exp9_regression_gate/README.md)

**Label-free monitoring on SciFact** (Phase 1, 300 held-out queries, run once)

* Both injected faults reduced quality: ΔnDCG@10 −0.069 for the pooling mismatch and −0.067 for the full re-index
* At a fixed share of affected traffic, the score detectors were only weakly associated with actual damage (|Spearman ρ| ≤ 0.13)
* S1 alarmed on 100% of windows after a harmless score rescale
* Reliable 5% false-positive control was not demonstrated
* Report: [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md)

**Label-free monitoring on FiQA** (Phase 2 pilot, development data only)

* No label-free signal or combination separated harmful from harmless windows at a fixed fault severity (AUROC 0.50 to 0.53)
* A3 flagged every index-side change, harmful or not. It works as a change check, not a harm detector
* A cross-encoder signal and logistic regression did not improve on the simple baselines
* Report: [`experiments/exp8_detection_pilot/README.md`](experiments/exp8_detection_pilot/README.md)

**Method**

* Protocols were frozen and hashed before each held-out run, and each held-out set was used once
* Detectors never saw relevance labels at monitoring time. The release gate uses labels on canaries only
* Development, calibration and test queries are kept apart, with near-duplicate queries in the same partition
* Negative results, superseded analyses and errata are kept in place
* Decision history: [`RESEARCH_LOG.md`](RESEARCH_LOG.md). Scope and decision rules: [`PROJECT_CHARTER.md`](PROJECT_CHARTER.md)

## Reproducibility

Tested on macOS arm64 with Python 3.12.10, CPU only. Bitwise determinism was checked only on this platform.

**Full environment and tests**

```bash
.venv/bin/pip install -r requirements.lock
```

```bash
.venv/bin/python -m pytest -q
```

Tests that need the datasets or the model are skipped when those are missing.

Verified results, with neither the datasets nor the model present:

* Gate tests only (`tests/test_release_gate.py` and `tests/test_ci_gate.py`, which need only SciPy and pytest): 56 passed, 1 skipped (Windows 11, Python 3.13.15)
* All other tests on the same machine, without `pytrec_eval` installed (`pytest -q --ignore=tests/test_metrics.py`): 104 passed, 9 skipped, 1 failed. The failure is the line-ending issue below
* The earlier full-suite result (81 passed, 12 skipped, macOS, Python 3.12.10) was recorded before the CI gate tests were added. It has not been re-run since

Known test-environment issues:

* `tests/test_metrics.py` imports `pytrec_eval` (package `pytrec_eval-terrier`, pinned in `requirements.lock`). Without it, pytest stops at collection. Install the lock file, or pass `--ignore=tests/test_metrics.py`
* On Windows with `core.autocrlf=true`, Git converts tracked files to CRLF line endings on checkout. That changes the bytes of hashed frozen files, so `tests/test_fiqa_partitions.py::test_manifest_hash_frozen` fails although the repository content is unchanged. Clone with `git clone -c core.autocrlf=false` to keep the original bytes

**Model** (pinned TAS-B revision, about 253 MB)

```bash
HF_HOME=.hf_cache .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/msmarco-distilbert-base-tas-b', revision='b12d9352e776979147078a8975a4885042984fd1', allow_patterns=['*.json','model.safetensors','vocab.txt','1_Pooling/*'])"
```

The pooling tests look for the model in this repository's `.hf_cache/`. The Phase 2 pilot also used `cross-encoder/ms-marco-MiniLM-L-6-v2` at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` (file hashes in `configs/phase2_prep.json`).

**FiQA release-gate examples**

These seven examples reproduce held-out gate decisions, including the missed re-index. FiQA data is not included, so they are generated locally.

1. Download `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip` (md5 `17918ed23cd04fb15047f73e6c3bd9d9`) and unzip it into `data/` so that `data/fiqa/corpus.jsonl` exists
2. Check the files

    ```bash
    .venv/bin/python scripts/verify_data.py --dataset fiqa
    ```

3. Encode the corpus at 512 and 128 tokens (about 30 minutes on an M1 Pro CPU)

    ```bash
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/prepare_phase2_label_only.py
    ```

4. Write the examples to `examples/release_gate/fiqa/`. The script checks each result against the saved held-out decisions

    ```bash
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/make_release_gate_examples.py
    ```

Usage notes and the example table: [`examples/release_gate/README.md`](examples/release_gate/README.md)

**SciFact (Phase 1)**

* Download `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip` (md5 `5f7d1de60b170fc8027bb7898e2efca1`) into `data/scifact/` and run `scripts/verify_data.py`
* The experiment scripts are listed in the report and research log. Later steps reuse embeddings from earlier steps, which are not tracked

**Rerun outputs**

* Scripts do not overwrite tracked result files. If a result file already exists, the new run writes to a `reruns/` folder next to it, so the two can be compared
* Set `SFRD_OVERWRITE_FROZEN=1` to overwrite on purpose

**Held-out runs**

* Both held-out evaluations ran once. Their scripts refuse a second run unless an approval flag and an environment variable are set and no marker file exists
* Any rerun would be a replication, not part of the pre-registered study

**Repository layout**

```
sfrd/                      library code, including the release gate CLI (release_gate.py) and its CI wrapper (ci_gate.py)
scripts/                   one script per experiment step, audits and figure generation
tests/                     unit tests
configs/                   frozen configurations with pinned hashes
data/splits/               frozen partitions and canary sets (query ids only)
examples/release_gate/     CLI usage notes and the synthetic example
examples/ci_gate/          synthetic safe and degraded updates for the CI workflows
.github/workflows/         blocking quality gate and gate self-test
docs/                      CI integration guide
experiments/exp0-exp4      Phase 1 (SciFact) pilots
experiments/final_evaluation/       Phase 1 frozen protocol and single test run
experiments/exp5-exp8      Phase 2 FiQA audit, preparation, label-only harm stage, detection pilot
experiments/exp9_regression_gate/   release gate development study
experiments/final_gate_evaluation/  release gate frozen protocol and single test run
experiments/r128_posthoc_analysis/  exploratory post-hoc analysis of the missed full re-index
reports/                   Phase 1 technical report and figures
```

## Limitations

* One retriever (TAS-B), two datasets and two held-out tests (SciFact for Phase 1, FiQA for the release gate)
* All faults are simulated. There is no production traffic or deployment
* Few independent fault realizations: M1 and R128 each have one harmful update in the held-out run
* Errors concentrate near the threshold and in faults whose gains and losses cancel across queries
* Canary choice matters. One of 10 alternative canary sets at 160 queries missed most known-family harm
* Query drift between labeling the canaries and a release is not modeled
* A PASS does not guarantee quality on unseen queries

## Data and references

**What is and is not distributed**

* Not included: the SciFact and FiQA corpora and query sets, their full relevance judgments, all embeddings and all model weights
* Included: dataset-derived research artifacts needed to reproduce the analyses. These are query ids, document ids and corpus row indices, partition and canary lists, per-query metric values, relevant-document counts and aggregate results
* Also included: a small number of SciFact excerpts and labels, listed below
* No code licence is included. The repository is shared for review; all rights are reserved unless stated otherwise

**SciFact excerpts**

SciFact claims and annotations are from Wadden et al. (2020), [allenai/scifact](https://github.com/allenai/scifact), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The abstracts (not included here) are ODC-By 1.0. The BEIR paper lists SciFact as CC BY-NC 2.0.

* `experiments/exp0_dataset_validation/label_overlap_audit.json`: the text of 4 claims shared by 8 duplicate queries (ids 85, 86, 89, 90, 870, 871, 1291, 1292), unmodified. For the same 8 queries it lists the relevant and evidence document ids, 11 unique query-document pairs, including 2 test queries (870, 1292). Evidence rationales and labels are not included
* `experiments/exp0_dataset_validation/design_review.md`: the text of 1 claim (queries 1291 and 1292), unmodified
* `tests/test_pooling.py`: claims 0 and 52 unmodified, and claim 36 modified (final period removed and four words appended) for use as test input
* All excerpts were checked against the BEIR copy of SciFact, not against the original SciFact release files

**FiQA-derived files**

* The FiQA-2018 challenge (Maia et al. 2018) states that its question-answering data is for non-commercial use only. It does not state terms for redistributing derived artifacts, and the BEIR distribution states no licence
* Tracked FiQA-derived files contain ids and numbers, not FiQA text: `data/splits/fiqa_phase2_*.json`, `data/splits/regression_gate_*.json`, `experiments/exp7_label_only_harm/per_query_dev.csv` (per-query relevant-document counts and nDCG@10 changes) , `experiments/exp8_detection_pilot/c1_near_tie_audit.json` and `experiments/r128_posthoc_analysis/analysis.json` (10 canary query ids with their nDCG@10 values, plus aggregate statistics)
* They are shared as non-commercial research artifacts. Their redistribution status is not settled

**Models**

* TAS-B and the MiniLM cross-encoder were trained on MS MARCO, whose dataset terms are non-commercial research only

**References**

* Wadden et al. Fact or Fiction: Verifying Scientific Claims. EMNLP 2020
* Maia et al. WWW'18 Open Challenge: Financial Opinion Mining and Question Answering. WWW 2018
* Thakur et al. BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS 2021 Datasets and Benchmarks
* Hofstätter et al. Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling. SIGIR 2021
* Van Gysel and de Rijke. Pytrec_eval: An Extremely Fast Python Interface to trec_eval. SIGIR 2018
