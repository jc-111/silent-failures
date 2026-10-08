# Protocol amendment 1: signed-shift exposure AUROC (secondary diagnostic)

Approved by the user 2026-10-07, **before any test-split access.** `PROTOCOL_FROZEN.md` and `configs/final_evaluation.json` are unchanged; their hashes are still asserted.

**Motivation (disclosed):** the dev dry run showed that the frozen primary exposure AUROC, computed on two-sided |z_adj|, isn't monotone in a downward shift when evaluated windows are offset from the calibration reference (dev offset about +0.5 to +0.6 SE). This was a structural property of the score. It wasn't a choice made to improve detector performance.

**Change (additive only):**
- For every exposure/benign AUROC already reported (M1, C1, R128 states, R128 control; S1 and S2; w = 40 and 20; point estimates for both references; test-group bootstrap for the primary reference), **also** report the AUROC of the directional score **−z_adj**, with healthy windows as negatives, under keys suffixed `_signed_amendment1`.
- −z_adj is applied identically to S1 and S2 and to every scenario.
- **The primary |z_adj| AUROC, alarm rule, thresholds, references, scenarios, windows, seeds and all other metrics are unchanged.**

**Interpretation rules:**
- Both AUROCs measure discrimination of *injected exposure*, never harmful degradation.
- Neither is chosen post hoc as "the" result. Both are always reported side by side with the paired mean-z shift.
- **Disagreement is expected when:**
  - (i) the evaluated set is offset from the reference: |z| folds the shift, so the absolute AUROC can fall below 0.5 while the signed AUROC is above 0.5;
  - (ii) a fault shifts z *upward* (e.g. S2 under R128): the signed AUROC is then below 0.5 by construction, while the absolute AUROC may exceed 0.5.
- The signed AUROC is invariant to a constant reference offset; the absolute AUROC isn't (unit-tested).

**Verification (dev, plumbing only):**
- All pre-amendment metrics are byte-identical to `dev_dryrun1` (excluding timing), and the stage-1 hash is unchanged.
- The amended runs (`dev_dryrun3_amend1`, `dev_dryrun4_amend1`) are deterministic.
- 59/59 tests pass, including 3 new ones: definition, offset invariance, and upward-shift complement.
- C1 results are preserved: S1 benign AUROC 0.999 (abs) / 1.0 (signed); S2 0.5 / 0.5.
