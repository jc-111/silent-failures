"""Verify a local BEIR dataset copy against the checksums recorded in the project.

Usage:
    python3 scripts/verify_data.py [--dataset scifact|fiqa] [--data-dir DIR]

SciFact checksums come from Experiment 0, FiQA checksums from Experiment 5.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["scifact", "fiqa"], default="scifact")
    ap.add_argument("--data-dir")
    args = ap.parse_args()
    data_dir = args.data_dir or f"data/{args.dataset}"
    if args.dataset == "scifact":
        report = ROOT / "experiments/exp0_dataset_validation/validation_report.json"
        expected = {rel: m["sha256"] for rel, m in json.loads(report.read_text())["files"].items()}
    else:
        expected = json.loads((ROOT / "experiments/exp5_fiqa_audit/audit_report.json").read_text())["files_sha256"]
    ok = True
    for rel, sha in expected.items():
        p = ROOT / data_dir / rel
        if not p.exists():
            print(f"MISSING  {rel}")
            ok = False
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        match = h == sha
        ok &= match
        print(f"{'OK      ' if match else 'MISMATCH'} {rel}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
