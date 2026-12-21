"""CI wrapper around the retrieval release gate.

Runs the unchanged release gate (sfrd.release_gate: frozen rule, block iff mean paired delta nDCG@10 <= -0.02)
and adds what a CI job needs:

* report files in --out-dir: gate_report.md (short, for reviewers), gate_report.txt (the CLI text report) and
  gate_report.json (full report plus input hashes and CI metadata, for traceability)
* on GitHub Actions: the Markdown report in the job summary, an error/warning/notice annotation, and
  `decision` / `mean_delta` step outputs

The decision, threshold and exit codes are exactly those of sfrd.release_gate: 0 = PASS, 1 = BLOCK,
2 = invalid input or configuration. Nothing here changes or tunes the rule. The held-out evaluation of the rule was
INCONCLUSIVE (experiments/final_gate_evaluation/FINAL_RESULTS.md), and this wrapper is a demonstration of CI
integration, not a production-validated quality gate.

Usage:
    python -m sfrd.ci_gate --current current.trec --candidate candidate.trec --qrels qrels.txt \
        [--canaries canaries.txt] [--config gate.json] [--label NAME] [--out-dir gate-report]
    python -m sfrd.ci_gate --inputs gate_inputs.json [--candidate other.trec ...]

--inputs names a JSON file with keys current_run, candidate_run, qrels and optionally canaries, config, label. This
lets a pull request supply its own retrieval artifacts by editing one committed file. Command-line flags override
the file. Relative paths are resolved against the current directory.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from sfrd import release_gate as rg

RESULTS_DOC = "experiments/final_gate_evaluation/FINAL_RESULTS.md"
LIMITATIONS = [
    "Held-out verdict for the frozen rule: INCONCLUSIVE (one dataset, one retriever, simulated faults).",
    "It missed a full 128-token re-index whose gains and losses cancelled on the canaries.",
    "Errors concentrate where the true change is near -0.02; canary choice matters.",
    "A PASS does not guarantee quality on unseen queries or after query drift.",
]


INPUT_KEYS = {"current_run": "current", "candidate_run": "candidate", "qrels": "qrels", "canaries": "canaries",
              "config": "config", "label": "label"}


def resolve_inputs(args):
    """Merge an --inputs JSON file with command-line flags (flags win); return a dict of argument values."""
    merged = {}
    if args.inputs:
        try:
            spec = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise rg.GateInputError(f"{args.inputs}: invalid JSON ({e})") from None
        if not isinstance(spec, dict):
            raise rg.GateInputError(f"{args.inputs}: inputs file must be a JSON object")
        unknown = sorted(set(spec) - set(INPUT_KEYS))
        if unknown:
            raise rg.GateInputError(f"{args.inputs}: unsupported keys {unknown}; supported: {sorted(INPUT_KEYS)}")
        for key, value in spec.items():
            if not isinstance(value, str):
                raise rg.GateInputError(f"{args.inputs}: {key} must be a string")
            merged[INPUT_KEYS[key]] = value
    for name in INPUT_KEYS.values():
        value = getattr(args, name)
        if value:
            merged[name] = value
    missing = [n for n in ("current", "candidate", "qrels") if not merged.get(n)]
    if missing:
        raise rg.GateInputError(f"missing required inputs {missing} (give them as flags or in --inputs)")
    return merged


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ci_metadata():
    env = os.environ
    meta = {k.lower(): env[k] for k in ("GITHUB_SHA", "GITHUB_REF", "GITHUB_RUN_ID", "GITHUB_WORKFLOW") if env.get(k)}
    if env.get("GITHUB_SERVER_URL") and env.get("GITHUB_REPOSITORY") and env.get("GITHUB_RUN_ID"):
        meta["run_url"] = f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"
    return meta


def format_markdown(r, label):
    iv, c = r["descriptive_interval"], r["counts"]
    lines = [
        f"## Retrieval quality gate: **{r['decision']}**" + (f" ({label})" if label else ""),
        "",
        "| | |",
        "|---|---|",
        f"| Decision | **{r['decision']}** |",
        f"| Rule | {r['rule']} |",
        f"| Canaries | {r['n_canaries']} |",
        f"| Mean nDCG@10 (current to candidate) | {r['mean_ndcg_current']:.4f} to {r['mean_ndcg_candidate']:.4f} |",
        f"| Mean delta nDCG@10 | {r['mean_delta']:+.4f} |",
        f"| {iv['confidence']:.0%} paired-t interval (descriptive, not part of the rule) | "
        f"[{iv['low']:+.4f}, {iv['high']:+.4f}] |",
        f"| Canaries harmed / unchanged / improved | {c['harmed']} / {c['unchanged']} / {c['improved']} |",
        f"| Canaries whose top-10 changed | {c['topk_changed']} / {r['n_canaries']} |",
    ]
    if r["most_harmed"]:
        lines.append("| Most harmed canaries | " + ", ".join(f"`{p['query_id']}` ({p['delta']:+.3f})"
                                                       for p in r["most_harmed"][:5]) + " |")
    lines.append("")
    if r["review_advisory"]:
        lines += ["> **Advisory:** the descriptive interval contains the threshold, so this canary sample does not "
                  "settle which side of -0.02 the true change lies on. Consider manual review or more canaries. "
                  "The decision is unchanged.", ""]
    lines += ["**Known limitations** (details: `" + RESULTS_DOC + "`)", ""]
    lines += [f"- {x}" for x in LIMITATIONS]
    return "\n".join(lines) + "\n"


def _append(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ci_gate", description="Retrieval release gate for CI (prototype).")
    ap.add_argument("--inputs", help="JSON file naming current_run, candidate_run, qrels[, canaries, config, label]")
    ap.add_argument("--current", help="TREC run of the current (deployed) system")
    ap.add_argument("--candidate", help="TREC run of the candidate system")
    ap.add_argument("--qrels", help="canary relevance judgments (TREC qrels or BEIR TSV)")
    ap.add_argument("--canaries", help="one canary query id per line (default: all qrels queries)")
    ap.add_argument("--config", help="JSON config (interval_confidence, show_queries; delta/k are fixed)")
    ap.add_argument("--label", help="name of the candidate shown in the report")
    ap.add_argument("--out-dir", default="gate-report", help="directory for gate_report.{md,txt,json}")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    on_gha = os.environ.get("GITHUB_ACTIONS") == "true"
    label = args.label or ""
    try:
        out.mkdir(parents=True, exist_ok=True)
        a = resolve_inputs(args)
        label = a.get("label", "")
        cfg = rg.load_config(a.get("config"))
        inputs = {k: a[k] for k in ("current", "candidate", "qrels", "canaries", "config") if a.get(k)}
        current, candidate, qrels = rg.read_run(a["current"]), rg.read_run(a["candidate"]), rg.read_qrels(a["qrels"])
        canaries = rg.read_canaries(a["canaries"]) if a.get("canaries") else None
        report = rg.evaluate_gate(current, candidate, qrels, canaries, cfg)
        hashes = {k: {"path": v, "sha256": sha256(v)} for k, v in inputs.items()}
    except (rg.GateInputError, OSError, ValueError) as e:
        msg = f"release gate input error: {e}"
        print(f"ci_gate: error: {e}", file=sys.stderr)
        if on_gha:
            print(f"::error title=Retrieval quality gate::{msg}")
        try:
            (out / "gate_report.md").write_text(f"## Retrieval quality gate: **ERROR**\n\n{msg}\n", encoding="utf-8")
        except OSError:
            pass
        return 2

    report["label"] = label
    report["inputs"] = hashes
    report["ci"] = ci_metadata()
    report["known_limitations"] = LIMITATIONS
    text, md = rg.format_report(report), format_markdown(report, label)
    print(text)
    try:
        (out / "gate_report.txt").write_text(text + "\n", encoding="utf-8")
        (out / "gate_report.md").write_text(md, encoding="utf-8")
        (out / "gate_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            _append(os.environ["GITHUB_STEP_SUMMARY"], md + "\n")
        if os.environ.get("GITHUB_OUTPUT"):
            _append(os.environ["GITHUB_OUTPUT"], f"decision={report['decision']}\nmean_delta={report['mean_delta']:.6f}\n")
    except OSError as e:
        print(f"ci_gate: error: could not write report: {e}", file=sys.stderr)
        return 2

    if on_gha:
        name = f" ({label})" if label else ""
        summary = f"mean delta nDCG@10 {report['mean_delta']:+.4f} on {report['n_canaries']} canaries"
        if report["decision"] == "BLOCK":
            print(f"::error title=Retrieval quality gate: BLOCK{name}::{summary}; threshold -0.02")
        else:
            print(f"::notice title=Retrieval quality gate: PASS{name}::{summary}")
        if report["review_advisory"]:
            print(f"::warning title=Retrieval quality gate advisory{name}::interval contains the threshold; "
                  "consider manual review")
    return 1 if report["decision"] == "BLOCK" else 0


if __name__ == "__main__":
    sys.exit(main())
