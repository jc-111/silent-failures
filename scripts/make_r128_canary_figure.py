"""Static SVG: R128 full re-index canary estimates across the existing 160-query canary sets (exploratory).

Usage:
    .venv/bin/python scripts/make_r128_canary_figure.py

Writes experiments/r128_posthoc_analysis/fig_r128_canary_sensitivity.svg (or reruns/ if it already exists).
Every plotted value is read from saved results; no canaries are selected and no retrieval is run:
  experiments/final_gate_evaluation/test_final/stage_a_decisions.json  (canary-set means)
  experiments/final_gate_evaluation/test_final/results.json            (held-out test mean)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_report_figures import STYLE, svg, text  # noqa: E402,F401  (shared figure style)
from sfrd.outputs import output_path  # noqa: E402

FGE = ROOT / "experiments/final_gate_evaluation/test_final"
OUT = ROOT / "experiments/r128_posthoc_analysis/fig_r128_canary_sensitivity.svg"
STATE, DELTA = "R128_f1.0", 0.02
MINUS = "-"


def fmt(v, digits=4):
    return f"{MINUS}{abs(v):.{digits}f}" if v < 0 else f"{v:.{digits}f}" if v > 0 else "0"


def main():
    stage_a = json.loads((FGE / "stage_a_decisions.json").read_text())
    test_mean = json.loads((FGE / "results.json").read_text())["truth"][STATE]["mean"]
    rows = [(f"Robustness set {i}", stage_a[f"k160_s{i}|{STATE}"]) for i in range(10)]
    rows.append(("Primary set (used by the gate)", stage_a[f"primary_160|{STATE}"]))
    for _, r in rows:
        assert r["gate@0.02"] == (r["mean_delta"] <= -DELTA)  # plotted decision equals the saved decision

    W, L, R, top, rh = 860, 250, 150, 92, 26
    plot_h = rh * len(rows) + 14
    H = top + plot_h + 180
    x0, x1 = -0.05, 0.01
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    y_end = top + plot_h
    b = [text(20, 28, "Full 128-token re-index: canary estimate by 160-query canary set", "t1", 15, weight=600),
         text(20, 48, "Mean paired delta nDCG@10 on each set's canaries (stage A, saved before test labels were read)",
              "t2", 12)]
    b.append(f'<rect x="{X(x0):.1f}" y="{top - 8}" width="{X(-DELTA) - X(x0):.1f}" height="{plot_h + 8}" '
             f'class="grid" style="fill:#eb6834;fill-opacity:0.07;stroke:none"/>')
    b.append(text(X(x0) + 6, top - 14, "BLOCK region", "t2", 11))
    b.append(text(X(-DELTA) + 6, top - 14, "PASS region", "t2", 11))
    b.append(text(W - R + 24, top - 14, "Estimate, decision", "t2", 11))
    for t in (-0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01):
        b.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 8}" y2="{y_end}" stroke-width="1"/>')
        b.append(text(X(t), y_end + 18, fmt(t, 2), "t2", 11, "middle"))
    b.append(text((L + W - R) / 2, y_end + 40, "Mean delta nDCG@10 (candidate " + MINUS + " current)", "t1", 12, "middle"))
    b.append(f'<line class="s2" x1="{X(-DELTA):.1f}" x2="{X(-DELTA):.1f}" y1="{top - 8}" y2="{y_end}" '
             f'stroke-width="1.5" stroke-dasharray="5 4"/>')
    b.append(f'<line class="s1" x1="{X(test_mean):.1f}" x2="{X(test_mean):.1f}" y1="{top - 8}" y2="{y_end}" '
             f'stroke-width="1.5" stroke-dasharray="1 3"/>')
    for i, (label, r) in enumerate(rows):
        y = top + rh * i + rh / 2 + (14 if i == len(rows) - 1 else 0)
        primary = i == len(rows) - 1
        b.append(text(L - 12, y + 4, label, "t1", 12, "end", 600 if primary else 400))
        if primary:
            b.append(f'<line class="axis" x1="{L - 230}" x2="{W - R}" y1="{y - rh / 2 - 6}" y2="{y - rh / 2 - 6}" stroke-width="1"/>')
            b.append(f'<circle cx="{X(r["mean_delta"]):.1f}" cy="{y:.1f}" r="6.5" class="s2"/>')
        else:
            b.append(f'<circle cx="{X(r["mean_delta"]):.1f}" cy="{y:.1f}" r="4.5" class="dev" stroke-width="1.5"/>')
        b.append(text(W - R + 24, y + 4,
                      f'{fmt(r["mean_delta"])}  {"BLOCK" if r["gate@0.02"] else "PASS"}', "t2", 11))
    ly = y_end + 66
    b += [f'<line class="s2" x1="{L}" x2="{L + 26}" y1="{ly}" y2="{ly}" stroke-width="1.5" stroke-dasharray="5 4"/>',
          text(L + 32, ly + 4, f"BLOCK threshold ({MINUS}0.02; block iff mean &lt;= {MINUS}0.02)", "t2", 12),
          f'<line class="s1" x1="{L}" x2="{L + 26}" y1="{ly + 20}" y2="{ly + 20}" stroke-width="1.5" stroke-dasharray="1 3"/>',
          text(L + 32, ly + 24, f"Held-out test mean ({fmt(test_mean)}, 648 test queries; separate reference)", "t2", 12)]
    for j, note in enumerate((
            "Exploratory, post-hoc view of existing results; not independent confirmatory evidence.",
            "All 11 sets were drawn from the same 1,250 calibration queries and overlap (the primary set shares",
            "20-26 queries with each robustness set). The held-out verdict remains INCONCLUSIVE.")):
        b.append(text(20, ly + 54 + 16 * j, note, "t2", 11))
    desc = ("Dot plot of the mean paired delta nDCG@10 for the full 128-token re-index on 10 robustness canary sets "
            "and the primary canary set, each of 160 queries, with the -0.02 block threshold and the held-out test "
            "mean of -0.0245. Eight of ten robustness sets fall at or below the threshold; the primary set is near 0.")
    page = svg(W, H, "R128 canary sensitivity", desc, "".join(b))
    assert page.isascii(), "non-ASCII glyph in figure"
    path = output_path(OUT)
    path.write_text(page)
    print(path)


if __name__ == "__main__":
    main()
