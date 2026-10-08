"""Static SVG figures for the final report, generated only from saved result files (no plotting deps).

Usage:
    .venv/bin/python scripts/make_report_figures.py

Writes reports/figures/fig{1..4}_*.svg. Every plotted value is read from:
  experiments/final_evaluation/test_final/results.json
  experiments/final_evaluation/dev_dryrun5_amend1_final/results.json
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures"
T = json.loads((ROOT / "experiments/final_evaluation/test_final/results.json").read_text())["stage2"]
D = json.loads((ROOT / "experiments/final_evaluation/dev_dryrun5_amend1_final/results.json").read_text())["stage2"]

STYLE = """<style>
  .bg{fill:#fcfcfb} .t1{fill:#0b0b0b} .t2{fill:#52514e} .grid{stroke:#e6e5e0} .axis{stroke:#9b9a95}
  .s1{stroke:#2a78d6;fill:#2a78d6} .s2{stroke:#eb6834;fill:#eb6834} .ref{stroke:#9b9a95} .dev{stroke:#8a8984;fill:#fcfcfb}
  text{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif}
  @media (prefers-color-scheme: dark){
    .bg{fill:#1a1a19} .t1{fill:#ffffff} .t2{fill:#c3c2b7} .grid{stroke:#34332f} .axis{stroke:#6d6c66}
    .s1{stroke:#3987e5;fill:#3987e5} .s2{stroke:#d95926;fill:#d95926} .dev{stroke:#a3a29c;fill:#1a1a19}
  }
</style>"""


def svg(w, h, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-labelledby="t d"><title id="t">{title}</title><desc id="d">{desc}</desc>{STYLE}'
            f'<rect class="bg" width="{w}" height="{h}"/>{body}</svg>')


def text(x, y, s, cls="t2", size=12, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


# ---------- Fig 1: quality damage by condition (dev vs test, 95% CI) ----------
def fig1():
    rows = [("Pooling mismatch (M1), 100%", lambda S: (S["quality"]["M1"]["ndcg@10"]["delta_mean"], S["quality"]["M1"]["ndcg@10"]["delta_ci95"])),
            ("Re-index 128 tok, f = 1.0", lambda S: (S["quality"]["R128_f1.0"]["ndcg@10"]["delta_mean"], S["quality"]["R128_f1.0"]["ndcg@10"]["delta_ci95"]))]
    for f in ("0.5", "0.25", "0.1"):
        rows.append((f"Re-index 128 tok, f = {f}", lambda S, f=f: (S["r128_realisations"][f]["mean_over_subsets"], S["r128_realisations"][f]["across_realisations_ci95"])))
    rows += [("C1 benign rescale (control)", lambda S: (0.0, [0.0, 0.0])), ("Re-index, unchanged settings (control)", lambda S: (0.0, [0.0, 0.0]))]
    W, H, L, R, top, rh = 820, 120 + 46 * len(rows), 270, 100, 56, 46
    x0, x1 = -0.12, 0.02
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    b = [text(20, 28, "Retrieval quality change vs frozen healthy baseline (delta nDCG@10, 95% CI)", "t1", 15, weight=600)]
    for t in (-0.12, -0.10, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02):
        b.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 8}" y2="{top + rh * len(rows)}" stroke-width="1"/>')
        b.append(text(X(t), top + rh * len(rows) + 18, f"{t:+.2f}" if t else "0", "t2", 11, "middle"))
    b.append(f'<line class="axis" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{top - 8}" y2="{top + rh * len(rows)}" stroke-width="1.5"/>')
    for i, (label, fn) in enumerate(rows):
        y = top + rh * i + rh / 2
        b.append(text(L - 12, y + 4, label, "t1", 12, "end"))
        for S, dy, cls, name in ((D, -8, "dev", "dev"), (T, 8, "s1", "test")):
            m, ci = fn(S)
            b.append(f'<line class="{cls}" x1="{X(ci[0]):.1f}" x2="{X(ci[1]):.1f}" y1="{y + dy}" y2="{y + dy}" stroke-width="2"/>')
            b.append(f'<circle class="{cls}" cx="{X(m):.1f}" cy="{y + dy}" r="5" stroke-width="2"><title>{name}: {m:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]</title></circle>')
        m, _ = fn(T)
        b.append(text(W - R + 4, y + 12, f"{m:+.3f}", "t2", 11))
    ly = H - 14
    b += [f'<circle class="dev" cx="{L}" cy="{ly - 4}" r="5" stroke-width="2"/>', text(L + 10, ly, "Development (n = 323)", "t2", 12),
          f'<circle class="s1" cx="{L + 190}" cy="{ly - 4}" r="5"/>', text(L + 200, ly, "Held-out test (n = 300); value shown at right", "t2", 12)]
    desc = "; ".join(f"{lab}: test {fn(T)[0]:+.4f}, dev {fn(D)[0]:+.4f}" for lab, fn in rows)
    assert desc.isascii()
    (OUT / "fig1_quality_damage.svg").write_text(svg(W, H, "Quality damage by condition", desc, "".join(b)))


# ---------- Fig 2: alarm rate vs M1 exposure, with C1 benign control (test) ----------
def fig2():
    prev = ["0.05", "0.1", "0.25", "0.5", "1.0"]
    W, H = 830, 340
    H_SVG = H + 14
    panels = [("S1: mean top-1 score", "S1", "s1"), ("S2: relative margin (s1-s10)/s1", "S2", "s2")]
    b = [text(20, 28, "Alarm rate vs injected exposure, held-out test (w = 40, |z_adj| > 1.96)", "t1", 15, weight=600)]
    pw, ph, py = 320, 200, 64
    for k, (title, dn, cls) in enumerate(panels):
        px = 60 + k * 370
        X = lambda i: px + i * pw / (len(prev) - 1)
        Y = lambda v: py + ph - v * ph
        node = T["detectors"]["primary"]["w40"][dn]
        b.append(text(px, py - 14, title, "t1", 13, weight=600))
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            b.append(f'<line class="grid" x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
            b.append(text(px - 8, Y(v) + 4, f"{v:.2f}", "t2", 10, "end"))
        for i, p in enumerate(prev):
            b.append(text(X(i), py + ph + 18, f"{float(p) * 100:g}%", "t2", 11, "middle"))
        hr = node["healthy"]["alarm_rate_conditional"]
        b.append(f'<line class="ref" x1="{px}" x2="{px + pw}" y1="{Y(hr):.1f}" y2="{Y(hr):.1f}" stroke-dasharray="4 3" stroke-width="1.5"/>')
        b.append(text(px + pw, Y(hr) - 6, f"healthy {hr:.3f}", "t2", 10, "end"))
        for cond, dash, lab in (("M1", "", "M1 pooling mismatch (injected)"), ("C1", "6 4", "C1 benign rescale (no damage)")):
            pts = [(X(i), Y(node[cond][p]["alarm_rate"])) for i, p in enumerate(prev)]
            b.append(f'<polyline class="{cls}" style="fill:none" stroke-width="2" {"stroke-dasharray=" + chr(34) + dash + chr(34) if dash else ""} points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
            for (x, y), p in zip(pts, prev):
                fill = "" if cond == "M1" else ' style="fill:#fcfcfb"'
                b.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="4.5" stroke-width="2"{fill}><title>{dn} {cond} {p}: alarm {node[cond][p]["alarm_rate"]:.3f}</title></circle>')
        b.append(text(px + pw / 2, py + ph + 36, "share of window queries exposed", "t2", 11, "middle"))
    b += [f'<line class="ref" x1="60" x2="90" y1="{H - 22}" y2="{H - 22}" stroke-width="2"/>', text(96, H - 18, "solid = M1 pooling mismatch (injected)", "t2", 12),
          f'<line class="ref" x1="330" x2="360" y1="{H - 22}" y2="{H - 22}" stroke-width="2" stroke-dasharray="6 4"/>', text(366, H - 18, "dashed, hollow = C1 benign rescale (zero damage)", "t2", 12),
          text(60, H + 2, "dotted grey = healthy alarm rate under the same reference", "t2", 12)]
    desc = "; ".join(f"{dn} {c} {p}: {T['detectors']['primary']['w40'][dn][c][p]['alarm_rate']:.3f}" for dn in ("S1", "S2") for c in ("M1", "C1") for p in prev)
    (OUT / "fig2_alarm_vs_exposure.svg").write_text(svg(W, H_SVG, "Alarm rate vs exposure", desc, "".join(b)))


# ---------- Fig 3: sensitivity vs specificity summary (test alarm rates) ----------
def fig3():
    cats = [("Healthy", lambda n: n["healthy"]["alarm_rate_conditional"]),
            ("C1 benign, 5%", lambda n: n["C1"]["0.05"]["alarm_rate"]),
            ("M1 injected, 25%", lambda n: n["M1"]["0.25"]["alarm_rate"]),
            ("Re-index, f = 1.0", lambda n: n["R128"]["R128_f1.0"]["alarm_rate"])]
    W, H, L, top, ph = 800, 360, 60, 90, 210
    Y = lambda v: top + ph - v * ph
    b = [text(20, 28, "Who alarms on what? Held-out test alarm rates (w = 40)", "t1", 15, weight=600),
         text(20, 48, f"Mean window damage (delta nDCG@10): healthy 0, C1 0, M1 25% {T['detectors']['primary']['w40']['S1']['M1']['0.25']['mean_window_damage']:+.3f}, re-index f = 1.0 {T['detectors']['primary']['w40']['S1']['R128']['R128_f1.0']['mean_window_damage']:+.3f}", "t2", 12),
         text(20, 64, "Injected exposure does not imply damage in every window; alarm rates are at the frozen threshold only.", "t2", 12)]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        b.append(f'<line class="grid" x1="{L}" x2="{W - 30}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        b.append(text(L - 8, Y(v) + 4, f"{v:.2f}", "t2", 10, "end"))
    gw = (W - 30 - L) / len(cats)
    for i, (lab, fn) in enumerate(cats):
        gx = L + i * gw + gw / 2
        for j, (dn, cls) in enumerate((("S1", "s1"), ("S2", "s2"))):
            v = fn(T["detectors"]["primary"]["w40"][dn])
            x = gx - 30 + j * 32
            h = max(v * ph, 1)
            b.append(f'<path class="{cls}" d="M{x:.1f},{top + ph} v{-(h - 4):.1f} q0,-4 4,-4 h20 q4,0 4,4 v{h - 4:.1f} z"><title>{dn} {lab}: {v:.3f}</title></path>')
            b.append(text(x + 14, Y(v) - 6, f"{v:.2f}", "t1", 11, "middle"))
        b.append(text(gx, top + ph + 20, lab, "t1", 12, "middle"))
    b += [f'<rect class="s1" x="{L}" y="{H - 30}" width="12" height="12" rx="2"/>', text(L + 18, H - 20, "S1 mean top-1 score", "t2", 12),
          f'<rect class="s2" x="{L + 180}" y="{H - 30}" width="12" height="12" rx="2"/>', text(L + 198, H - 20, "S2 relative margin", "t2", 12)]
    (OUT / "fig3_alarm_summary.svg").write_text(svg(W, H, "Alarm rates by condition", "Bars: S1 and S2 alarm rates for healthy, C1, M1 25%, re-index f=1.0 on test.", "".join(b)))


# ---------- Fig 4: reference-dependence of healthy alarm rate ----------
def fig4():
    rows = [("Dev, primary ref (484)", D, "primary"), ("Test, primary ref (484)", T, "primary"), ("Test, Option B ref (317)", T, "option_b")]
    W, H, L, R, top, rh = 760, 300, 210, 40, 70, 60
    X = lambda v: L + v / 0.32 * (W - L - R)
    b = [text(20, 28, "Healthy alarm rate depends on the reference sample (w = 40)", "t1", 15, weight=600),
         text(20, 48, "Calibration-group bootstrap of the reference (B = 1,000), test windows fixed: line p10-p90, dot median, open diamond mean", "t2", 12)]
    for t in (0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        b.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 6}" y2="{top + rh * len(rows)}"/>')
        b.append(text(X(t), top + rh * len(rows) + 18, f"{t:.2f}", "t2", 11, "middle"))
    b.append(f'<line class="ref" x1="{X(0.05):.1f}" x2="{X(0.05):.1f}" y1="{top - 6}" y2="{top + rh * len(rows)}" stroke-dasharray="4 3" stroke-width="1.5"/>')
    b.append(text(X(0.05) + 4, top - 10, "nominal 0.05 (not achieved/validated)", "t2", 10))
    for i, (lab, S, ref) in enumerate(rows):
        y = top + rh * i + rh / 2
        b.append(text(L - 12, y + 4, lab, "t1", 12, "end"))
        for dn, cls, dy in (("S1", "s1", -9), ("S2", "s2", 9)):
            u = S["detectors"][ref]["w40"][dn]["healthy"]["alarm_rate_unconditional_over_reference"]
            lo, hi = u["p10_p90"]
            b.append(f'<line class="{cls}" x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y + dy}" y2="{y + dy}" stroke-width="2"/>')
            b.append(f'<circle class="{cls}" cx="{X(u["median"]):.1f}" cy="{y + dy}" r="4.5"><title>{dn} {lab}: median {u["median"]:.3f}, mean {u["mean"]:.3f}, p10-p90 {lo:.3f} to {hi:.3f}</title></circle>')
            mx = X(u["mean"])
            b.append(f'<path class="{cls}" d="M{mx:.1f},{y + dy - 6} l5,6 l-5,6 l-5,-6 z" style="fill:none" stroke-width="1.5"/>')
    b += [f'<line class="s1" x1="{L}" x2="{L + 24}" y1="{H - 24}" y2="{H - 24}" stroke-width="2"/>', text(L + 30, H - 20, "S1", "t2", 12),
          f'<line class="s2" x1="{L + 70}" x2="{L + 94}" y1="{H - 24}" y2="{H - 24}" stroke-width="2"/>', text(L + 100, H - 20, "S2", "t2", 12)]
    (OUT / "fig4_fpr_reference_dependence.svg").write_text(svg(W, H, "Reference-dependent healthy alarm rate", "Healthy alarm rate p10/median/p90 across reference bootstrap draws for dev and test.", "".join(b)))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1(); fig2(); fig3(); fig4()
    for p in OUT.glob("*.svg"):
        assert p.read_text().isascii(), f"non-ASCII glyph in {p.name}"
    print(sorted(p.name for p in OUT.iterdir()))
