# Project Charter

## Project

**Title:** Silent Failures: Detecting Retrieval Degradation in RAG Systems

**Purpose:** Build a technically credible research project that demonstrates applied machine learning, RAG evaluation, experimental design, and engineering judgment for Data Scientist, Applied AI Engineer, and AI Product Engineer roles.

## 1. Core Research Question

Can we detect meaningful retrieval quality degradation in RAG systems without relying on continuous ground-truth relevance labels during monitoring?

The research should investigate not only whether degradation can be detected, but also when detection works, when it fails, and what it costs.

The focus is on **retrieval quality and reliability**, not general LLM answer quality or building another RAG chatbot.

## 2. Research Objectives

- Establish a reproducible healthy retrieval baseline
- Design controlled degradation scenarios that represent meaningful retrieval failures
- Evaluate whether label-free monitoring signals can distinguish healthy and degraded retrieval behavior
- Compare detection methods across multiple failure scenarios
- Measure detection accuracy, false alarms, and monitoring overhead
- Identify which approaches are useful under practical operating constraints
- Explain negative findings and important limitations

The project should prioritize trustworthy experimental findings over achieving a particular performance target.

## 3. Evaluation Framework

### Retrieval Quality

Use ground-truth relevance judgments offline to establish whether retrieval quality actually decreased.

Candidate metrics:

- nDCG@10 — primary retrieval quality metric
- Recall@10 — supporting retrieval coverage metric
- Change in retrieval quality relative to a healthy baseline

Injected faults must not automatically be treated as proof of retrieval degradation.

### Detection Quality

Evaluate how well monitoring methods distinguish meaningful degradation from healthy behavior.

Candidate metrics:

- AUROC
- True Positive Rate and False Positive Rate at a fixed threshold
- Detection delay, when sequential monitoring is implemented
- Performance by failure type and degradation severity

Injected-fault labels and measured quality-damage labels must be distinguished.

A detector should not be considered successful merely because it identifies an artificial experimental condition.

### Operational Feasibility

Evaluate the overhead of monitoring.

Candidate measurements:

- Additional latency
- Computational or API cost
- Resource usage when relevant
- Monitoring frequency or sampling overhead

Compare detection performance against operational cost rather than optimizing accuracy alone.

### Experimental Validity

- Separate development, threshold selection, and final evaluation data as appropriate
- Avoid leakage between training, calibration, and evaluation
- Compare methods under consistent conditions
- Include healthy and benign-shift controls
- Report uncertainty and limitations
- Preserve unsuccessful experiments and negative results
- Avoid extrapolating beyond the evaluated datasets and failure scenarios

The final metric definitions, monitoring units, and aggregation methods must be approved before definitive benchmarking.

## 4. Research Scope

**In scope**

- Dense or other justified retrieval baselines
- Controlled retrieval degradation
- Label-free retrieval monitoring
- Detector comparisons
- Offline retrieval quality evaluation
- Reliability and cost trade-offs

**Out of scope unless explicitly approved**

- Training a general-purpose LLM
- Building a production-scale RAG platform
- General chatbot UI development
- Large-scale infrastructure unrelated to the research question
- Optimizing answer generation instead of retrieval degradation detection
- Adding models, datasets, or methods solely to make the project look more complex

## 5. Current Design Status

The following are candidates, not final decisions.

**Dataset:** TBD — SciFact has been considered

**Retrieval architecture:** TBD — dense embeddings and FAISS have been considered

**Degradation scenarios:** TBD — candidates include embedding mismatch, stale or changed documents, and query distribution shift

**Detection methods:** TBD — candidates include retrieval-score statistics, PSI, KS, MMD, and canary queries

**Baselines:** TBD

**Experimental unit / monitoring window:** TBD

**Detection thresholds and calibration:** TBD

**Cost budget and resource constraints:** TBD

**Final success criteria:** TBD after baseline feasibility and experimental design review

A method should only be included if it helps answer a specific research question. The project does not need to implement every candidate.

## 6. Three-Level Decision Hierarchy

### Project Level — Stable

Includes the core question, research objectives, approved scope, evaluation principles, and major constraints.

Neither AI may independently change these.

### Decision Level — User Approval Required

Includes material changes to experimental design, dataset selection, degradation definitions, baselines, evaluation criteria, and important quality-cost trade-offs.

AI assistants should identify options and recommend a direction, but the user makes the final decision.

### Execution Level — Delegated to Claude Code

Includes implementation, debugging, minor refactoring, routine testing, and other changes that preserve experimental validity.

Claude Code should handle these independently and keep a concise record.

## 7. Career and Portfolio Objectives

The project should produce evidence of:

- Designing and implementing an ML evaluation pipeline
- Understanding retrieval algorithms and RAG failure modes
- Running controlled and reproducible experiments
- Making justified technical decisions
- Evaluating reliability, accuracy, and operational costs
- Communicating technical findings and product implications

Expected deliverables include:

- A reproducible GitHub repository
- Documented experiment configurations and results
- Clear performance comparisons and visualizations
- A concise technical report explaining findings and limitations
- A demonstrable workflow or minimal example, where useful
- Evidence-backed resume bullets and interview talking points

Career value should influence documentation and communication, not the experimental conclusions.

Do not fabricate metrics, imply production deployment without evidence, or describe simulated experiments as real-world validation.

## 8. Success Definition

Scientific success means producing reproducible, valid, and clearly explained evidence about retrieval degradation detection.

Portfolio success means making the implementation, research reasoning, findings, and trade-offs understandable to a technical reviewer.

**Strong negative findings are acceptable. Unreliable positive findings are not.**

The project's direction should not change merely to obtain stronger-looking resume metrics.

---

## Addendum (2026-10-08): Phase 2 scope — pre-deployment regression gate

*Approved by the user. This addendum adds a direction; it does not change sections 1–8, the Phase 1 results, or the Phase 2 label-free monitoring results.*

**Original direction (unchanged):** label-free detection of retrieval degradation at monitoring time. Phase 1 (SciFact) and the Phase 2 FiQA pilot found that the evaluated label-free signals track exposure or ranking change, not window-level harm. Those findings stand.

**New, separately scoped direction:** a **pre-deployment retrieval-quality regression gate**. Before releasing a system update, the candidate is run on a small set of **previously labeled canary queries**, and the release is blocked if the mean paired ΔnDCG@10 against the current system is ≤ −δ.
- Uses relevance labels on canaries; it is **not** label-free and **not** a live monitor.
- Success means its decisions predict quality change on **independent, unseen queries**, evaluated per system-update realisation.
- Evidence so far is development-only (`experiments/exp9_regression_gate/`). Held-out confirmation requires a separately approved frozen protocol (`experiments/final_gate_evaluation/`).

The decision hierarchy, validity rules and the scope limits in sections 3–8 apply unchanged to this direction.
