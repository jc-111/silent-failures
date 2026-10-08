# Final evaluation: development dry run (plumbing only)

Date: 2026-10-07. Script: `scripts/run_final_evaluation.py`. Runs: `dev_dryrun1/`, `dev_dryrun2/` (about 31 s each). **Dev numbers are not findings**; they were used only to verify the implementation. Test files weren't read: the dev branch never opens test qrels.

## Safeguards

- Test execution requires `--split test`, the `--i-have-explicit-approval` flag, **and** `SFRD_FINAL_TEST_APPROVED=YES`.
- A one-shot marker file blocks a second test run, and the output directory must not already exist.
- Frozen-file hashes are asserted at start: protocol, config, `sfrd/{monitoring,encoding,metrics,retrieval}.py`, retrieval config, split, doc subsets, corpus, 128-token corpus, control index, and calibration embeddings.
- Tests (`tests/test_final_evaluation_guards.py`) cover:
  - refusal under every incomplete-approval combination and after a prior run;
  - no label parameters in stage 1, and no label-loading calls in stage-1 source;
  - AUROC equal to the brute-force Mann–Whitney value;
  - Clopper–Pearson known value.
- **Full suite: 56/56 pass.**

## Verification

| Check | Result |
|---|---|
| Denominator = evaluated queries in every condition (323) | PASS |
| Stage-1 outputs written and hashed before labels load; stage 1 reads no qrels or evidence | PASS |
| Reference = 484 calibration queries (μ, σ match the calibration check); Option B = 317 | PASS (calibration embedding hash matches) |
| C0 bitwise = healthy; C0 quality Δ = 0 | PASS |
| C1 top-10 identical for all queries; Δ = 0; S2 feature diff ≤ 2.6e-6 | PASS |
| R128 control: all 323 top-100 identical; Δ = 0 | PASS |
| Only selected rows change in every R128 state | PASS (asserted) |
| Quality reproduces earlier dev results: M1 Δ −0.0771, 84/224/15; R128 f = 1.0 −0.0708; f = 0.5 seed 0 −0.0274; subgroups match Exp 2 | PASS |
| R3 subset rebuilt from the healthy run = frozen dev subset (261) | PASS |
| pytrec_eval agreement < 1e-9 on identical query sets | PASS |
| Disjoint windows 8 (w = 40) / 16 (w = 20); exact CIs | PASS |
| Determinism: stage-1 npz hash and all results (excluding timings) identical across two runs | PASS |

## Methodological issue found (escalated; protocol not changed)

**The exposure AUROC on two-sided |z_adj| isn't monotone in the shift when the evaluated population is offset from the reference.**
- In the dry run, healthy dev windows sit at mean z ≈ +0.5 (S1) and +0.6 (S2) relative to the calibration reference (sample-to-sample offset; see the Exp 3/4 audit).
- A downward fault shift first moves |z| *toward 0*. For example, S2 under M1 at p = .25 has a mean z shift of −0.88 but an exposure AUROC of 0.43; R128 f = 1.0 under S1 has a shift of −0.79 but an AUROC of 0.47.
- The frozen AUROC correctly describes the *frozen two-sided alarm score*, but on its own it would understate (or invert) discrimination of a real shift. The test-set offset is unknown in advance.
- Options:
  - **(a)** keep the frozen |z| AUROC and report it next to the paired mean-z shift (already primary), with an interpretation note;
  - **(b)** additionally report a signed-shift AUROC (a protocol amendment, disclosed as motivated by the dry run's structural finding, not by detector performance).
