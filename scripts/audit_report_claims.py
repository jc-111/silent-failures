"""Trace every number quoted in the final report to a saved artifact (read-only; no experiments).

Usage:
    .venv/bin/python scripts/audit_report_claims.py

Each claim = (id, artifact, accessor, value quoted in the report, tolerance). Writes
experiments/final_evaluation/claims_audit.json and exits non-zero on any mismatch.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401
FE = ROOT / "experiments/final_evaluation"


def load(p):
    return json.loads((ROOT / p).read_text())


T = "experiments/final_evaluation/test_final/results.json"
D = "experiments/final_evaluation/dev_dryrun5_amend1_final/results.json"


def q(cond, m="ndcg@10", key="delta_mean"):
    return lambda r: r["stage2"]["quality"][cond][m][key]


def det(ref, w, dn, *path):
    def f(r):
        node = r["stage2"]["detectors"][ref][w][dn]
        for p in path:
            node = node[p]
        return node
    return f


def boot(key):
    return lambda r: r["stage2"]["detector_bootstrap_ci95"][key]


CLAIMS = []
for split, path in (("dev", D), ("test", T)):
    v = (lambda dv, tv: dv if split == "dev" else tv)
    CLAIMS += [
        (f"{split}_n", path, lambda r: r["n_eval"], v(323, 300), 0),
        (f"{split}_groups", path, lambda r: r["stage2"]["groups"], v(212, 247), 0),
        (f"{split}_healthy_ndcg", path, q("M1", key="healthy_mean"), v(0.6825, 0.6428), 1e-4),
        (f"{split}_healthy_recall", path, q("M1", "recall@10", "healthy_mean"), v(0.7862, 0.7615), 1e-4),
        (f"{split}_M1_dndcg", path, q("M1"), v(-0.0771, -0.0687), 1e-4),
        (f"{split}_M1_dndcg_ci", path, q("M1", key="delta_ci95"), v([-0.1077, -0.0509], [-0.094, -0.0441]), 1e-4),
        (f"{split}_M1_drecall", path, q("M1", "recall@10"), v(-0.0753, -0.0881), 1e-4),
        (f"{split}_M1_harmed", path, q("M1", key="harmed"), v(84, 71), 0),
        (f"{split}_M1_unchanged", path, q("M1", key="unchanged"), v(224, 211), 0),
        (f"{split}_M1_improved", path, q("M1", key="improved"), v(15, 18), 0),
        (f"{split}_R128_f1_dndcg", path, q("R128_f1.0"), v(-0.0708, -0.0674), 1e-4),
        (f"{split}_R128_f1_ci", path, q("R128_f1.0", key="delta_ci95"), v([-0.1064, -0.0378], [-0.098, -0.0391]), 1e-4),
        (f"{split}_R128_f1_harmed", path, q("R128_f1.0", key="harmed"), v(74, 66), 0),
        (f"{split}_R128_f1_improved", path, q("R128_f1.0", key="improved"), v(36, 24), 0),
        (f"{split}_R128_f0.1", path, lambda r: r["stage2"]["r128_realisations"]["0.1"]["mean_over_subsets"], v(-0.009, -0.0069), 1e-4),
        (f"{split}_R128_f0.1_ci", path, lambda r: r["stage2"]["r128_realisations"]["0.1"]["across_realisations_ci95"], v([-0.0177, -0.0017], [-0.0161, 0.0011]), 1e-4),
        (f"{split}_R128_f0.25", path, lambda r: r["stage2"]["r128_realisations"]["0.25"]["mean_over_subsets"], v(-0.0225, -0.0188), 1e-4),
        (f"{split}_R128_f0.5", path, lambda r: r["stage2"]["r128_realisations"]["0.5"]["mean_over_subsets"], v(-0.0309, -0.0359), 1e-4),
        (f"{split}_C1_dndcg", path, q("C1"), 0.0, 0),
        (f"{split}_checks_C1_top10", path, lambda r: r["stage2"]["checks"]["C1_top10_identical_all_queries"], True, 0),
        (f"{split}_S1_healthy_cond", path, det("primary", "w40", "S1", "healthy", "alarm_rate_conditional"), v(0.081, 0.042), 1e-4),
        (f"{split}_S1_healthy_uncond", path, det("primary", "w40", "S1", "healthy", "alarm_rate_unconditional_over_reference", "mean"), v(0.0998, 0.0585), 1e-4),
        (f"{split}_S1_healthy_uncond_p10p90", path, det("primary", "w40", "S1", "healthy", "alarm_rate_unconditional_over_reference", "p10_p90"), v([0.046, 0.1851], [0.03, 0.105]), 1e-4),
        (f"{split}_S2_healthy_uncond", path, det("primary", "w40", "S2", "healthy", "alarm_rate_unconditional_over_reference", "mean"), v(0.0929, 0.0543), 1e-4),
        (f"{split}_S2_healthy_uncond_p10p90", path, det("primary", "w40", "S2", "healthy", "alarm_rate_unconditional_over_reference", "p10_p90"), v([0.03, 0.187], [0.027, 0.107]), 1e-4),
        (f"{split}_S1_disjoint", path, det("primary", "w40", "S1", "healthy", "disjoint_alarms"), v(0, 0), 0),
        (f"{split}_S1_M1_.25_shift", path, det("primary", "w40", "S1", "M1", "0.25", "mean_z_shift"), v(-2.5477, -2.6166), 1e-4),
        (f"{split}_S1_M1_.25_alarm", path, det("primary", "w40", "S1", "M1", "0.25", "alarm_rate"), v(0.524, 0.702), 1e-4),
        (f"{split}_S1_M1_.25_abs", path, det("primary", "w40", "S1", "M1", "0.25", "exposure_auroc"), v(0.8358, 0.937), 1e-4),
        (f"{split}_S1_M1_.25_signed", path, det("primary", "w40", "S1", "M1", "0.25", "exposure_auroc_signed_amendment1"), v(0.9688, 0.9796), 1e-4),
        (f"{split}_S2_M1_.25_shift", path, det("primary", "w40", "S2", "M1", "0.25", "mean_z_shift"), v(-0.8752, -0.8557), 1e-4),
        (f"{split}_S2_M1_.25_alarm", path, det("primary", "w40", "S2", "M1", "0.25", "alarm_rate"), v(0.026, 0.057), 1e-4),
        (f"{split}_S2_M1_.25_abs", path, det("primary", "w40", "S2", "M1", "0.25", "exposure_auroc"), v(0.4268, 0.5596), 1e-4),
        (f"{split}_S2_M1_.25_signed", path, det("primary", "w40", "S2", "M1", "0.25", "exposure_auroc_signed_amendment1"), v(0.7559, 0.7462), 1e-4),
        (f"{split}_S2_M1_.5_alarm", path, det("primary", "w40", "S2", "M1", "0.5", "alarm_rate"), v(0.169, 0.299), 1e-4),
        (f"{split}_S1_C1_.05_alarm", path, det("primary", "w40", "S1", "C1", "0.05", "alarm_rate"), v(0.998, 1.0), 1e-4),
        (f"{split}_S1_C1_.05_auroc", path, det("primary", "w40", "S1", "C1", "0.05", "benign_change_auroc"), v(0.9993, 1.0), 1e-4),
        (f"{split}_S2_C1_.05_alarm", path, det("primary", "w40", "S2", "C1", "0.05", "alarm_rate"), v(0.077, 0.035), 1e-4),
        (f"{split}_S1_R128_f1_shift", path, det("primary", "w40", "S1", "R128", "R128_f1.0", "mean_z_shift"), v(-0.7874, -0.7576), 1e-4),
        (f"{split}_S1_R128_f1_alarm", path, det("primary", "w40", "S1", "R128", "R128_f1.0", "alarm_rate"), v(0.066, 0.073), 1e-4),
        (f"{split}_S1_R128_f1_signed", path, det("primary", "w40", "S1", "R128", "R128_f1.0", "exposure_auroc_signed_amendment1"), v(0.7059, 0.7166), 1e-4),
        (f"{split}_S1_R128_f1_abs", path, det("primary", "w40", "S1", "R128", "R128_f1.0", "exposure_auroc"), v(0.4688, 0.5573), 1e-4),
        (f"{split}_S2_R128_f1_shift", path, det("primary", "w40", "S2", "R128", "R128_f1.0", "mean_z_shift"), v(0.0647, 0.1531), 1e-4),
        (f"{split}_S2_R128_f1_signed", path, det("primary", "w40", "S2", "R128", "R128_f1.0", "exposure_auroc_signed_amendment1"), v(0.4815, 0.4593), 1e-4),
        (f"{split}_optB_S1_uncond", path, det("option_b", "w40", "S1", "healthy", "alarm_rate_unconditional_over_reference", "mean"), v(0.1489, 0.0852), 1e-4),
        (f"{split}_optB_S2_uncond", path, det("option_b", "w40", "S2", "healthy", "alarm_rate_unconditional_over_reference", "mean"), v(0.1156, 0.0679), 1e-4),
        (f"{split}_detector_us", path, lambda r: r["stage1"]["cost"]["detector_overhead_us_per_40q_window"], v(8.72, 8.73), 0.2),
        (f"{split}_encode_ms", path, lambda r: r["stage1"]["cost"]["healthy_query_encode_latency_ms"]["median"], v(25.75, 26.3), 1.0),
        (f"{split}_search_ms", path, lambda r: r["stage1"]["cost"]["search_latency_ms"]["median"], v(1.787, 1.808), 0.1),
    ]
CLAIMS += [
    ("test_S1_R128_f1_signed_ci", T, boot("primary|40|S1|R128_f1.0|auroc_signed_amendment1"), [0.6433, 0.7792], 1e-4),
    ("test_S1_M1_.25_signed_ci", T, boot("primary|40|S1|M1|0.25|auroc_signed_amendment1"), [0.9675, 0.9907], 1e-4),
    ("test_S2_M1_.25_signed_ci", T, boot("primary|40|S2|M1|0.25|auroc_signed_amendment1"), [0.7264, 0.7929], 1e-4),
    ("test_r3_n", T, lambda r: r["stage2"]["r3_n"], 232, 0),
    ("test_secondary_n", T, lambda r: r["stage2"]["secondary_subset_n"], 104, 0),
    ("test_M1_noinfo", T, lambda r: r["stage2"]["quality"]["M1"]["subgroups_delta_ndcg"]["noinfo"]["delta_mean"], -0.0707, 1e-4),
    ("test_M1_evidence", T, lambda r: r["stage2"]["quality"]["M1"]["subgroups_delta_ndcg"]["evidence"]["delta_mean"], -0.0687, 1e-4),
    ("test_M1_nosibling", T, lambda r: r["stage2"]["quality"]["M1"]["subgroups_delta_ndcg"]["secondary_subset"]["delta_mean"], -0.0802, 1e-4),
    ("test_R128_f1_nosibling", T, lambda r: r["stage2"]["quality"]["R128_f1.0"]["subgroups_delta_ndcg"]["secondary_subset"]["delta_mean"], -0.042, 1e-4),
    ("dev_M1_evidence", D, lambda r: r["stage2"]["quality"]["M1"]["subgroups_delta_ndcg"]["evidence"]["delta_mean"], -0.0882, 1e-4),
    ("dev_M1_noinfo", D, lambda r: r["stage2"]["quality"]["M1"]["subgroups_delta_ndcg"]["noinfo"]["delta_mean"], -0.0634, 1e-4),
    ("dev_max_abs_rho_M1_p_le_.5", D, lambda r: round(max(abs(r["stage2"]["detectors"]["primary"]["w40"][d]["M1"][p]["spearman_absz_vs_damage"]) for d in ("S1", "S2") for p in ("0.05", "0.1", "0.25", "0.5")), 4), 0.1763, 1e-4),
    ("test_max_abs_rho_M1_p_le_.5", T, lambda r: round(max(abs(r["stage2"]["detectors"]["primary"]["w40"][d]["M1"][p]["spearman_absz_vs_damage"]) for d in ("S1", "S2") for p in ("0.05", "0.1", "0.25", "0.5")), 4), 0.1312, 1e-4),
    ("test_max_abs_rho_R128_f1", T, lambda r: round(max(abs(r["stage2"]["detectors"]["primary"]["w40"][d]["R128"]["R128_f1.0"]["spearman_absz_vs_damage"]) for d in ("S1", "S2")), 4), 0.051, 1e-4),
    ("exp0_queries", "experiments/exp0_dataset_validation/validation_report.json", lambda r: r["queries"]["n_records"], 1109, 0),
    ("exp0_train_q_j", "experiments/exp0_dataset_validation/validation_report.json", lambda r: [r["qrels"]["train"]["n_queries"], r["qrels"]["train"]["n_judgments"]], [809, 919], 0),
    ("exp0_test_q_j", "experiments/exp0_dataset_validation/validation_report.json", lambda r: [r["qrels"]["test"]["n_queries"], r["qrels"]["test"]["n_judgments"]], [300, 339], 0),
    ("exp0_test_single_rel_share", "experiments/exp0_dataset_validation/validation_report.json", lambda r: round(r["qrels"]["test"]["relevant_docs_per_query"]["1"] / 300, 2), 0.92, 0),
    ("test_S1_max_abs_rho_M1", T, lambda r: round(max(abs(r["stage2"]["detectors"]["primary"]["w40"]["S1"]["M1"][p]["spearman_absz_vs_damage"]) for p in ("0.05", "0.1", "0.25", "0.5")), 2), 0.07, 0),
    ("test_M1_.05_window_damage", T, det("primary", "w40", "S1", "M1", "0.05", "mean_window_damage"), -0.0032, 1e-4),
    ("test_S1_pooled_rho", T, det("primary", "w40", "S1", "M1_pooled_spearman_confounded_by_severity"), -0.7231, 1e-4),
    ("dev_R128_f0.5_ci", D, lambda r: r["stage2"]["r128_realisations"]["0.5"]["across_realisations_ci95"], [-0.0503, -0.0125], 1e-4),
    ("test_S2_R128_f1_alarm", T, det("primary", "w40", "S2", "R128", "R128_f1.0", "alarm_rate"), 0.076, 1e-4),
    ("test_S2_R128_f1_abs", T, det("primary", "w40", "S2", "R128", "R128_f1.0", "exposure_auroc"), 0.5335, 1e-4),
    ("test_S1_M1_.5_alarm", T, det("primary", "w40", "S1", "M1", "0.5", "alarm_rate"), 1.0, 0),
    ("test_R128_between_sd", T, lambda r: [r["stage2"]["r128_realisations"][f]["between_subset_sd"] for f in ("0.1", "0.25", "0.5")], [0.0081, 0.0066, 0.0119], 1e-4),
    ("dev_R128_f0.1_fixed_excl0", D, lambda r: sum(1 for ci in r["stage2"]["r128_realisations"]["0.1"]["conditional_per_subset"].values() if ci[1] < 0), 1, 0),
    ("test_S2_C1_benign_auroc", T, det("primary", "w40", "S2", "C1", "0.05", "benign_change_auroc"), 0.5, 1e-4),
    ("test_S2_disjoint", T, det("primary", "w40", "S2", "healthy", "disjoint_alarms"), 1, 0),
    ("test_S1_C1_.05_shift", T, det("primary", "w40", "S1", "C1", "0.05", "mean_z_shift"), -5.697, 1e-3),
    # earlier experiments
    ("exp0_corpus", "experiments/exp0_dataset_validation/validation_report.json", lambda r: r["corpus"]["n_records"], 5183, 0),
    ("exp0_noinfo_pairs", "experiments/exp0_dataset_validation/label_overlap_audit.json",
     lambda r: r["evidence_breakdown"]["train"]["pairs"]["cited_no_evidence"] + r["evidence_breakdown"]["test"]["pairs"]["cited_no_evidence"], 485, 0),
    ("exp0_test_with_sibling", "experiments/exp0_dataset_validation/label_overlap_audit.json", lambda r: r["train_test_doc_sharing"]["test_queries_with_train_sibling"], 196, 0),
    ("exp1_trunc_corpus", "experiments/exp1_healthy_baseline/truncation_report.json", lambda r: round(r["corpus"]["truncated_share"], 3), 0.088, 0),
    ("exp1_trunc_rel", "experiments/exp1_healthy_baseline/truncation_report.json", lambda r: round(r["option_a_pool"]["relevant_docs_truncated_share"], 3), 0.175, 0),
    ("exp3_design_effect_S1", "experiments/exp3_monitoring_design/rule_assumption_check_dev.json", lambda r: r["w40"]["S1"]["design_effect_ref_minus_eval_mean"], 1.503, 1e-3),
    ("exp3_design_effect_S2", "experiments/exp3_monitoring_design/rule_assumption_check_dev.json", lambda r: r["w40"]["S2"]["design_effect_ref_minus_eval_mean"], 1.686, 1e-3),
    ("exp3_cal_disjoint_windows", "experiments/exp3_monitoring_design/calibration_check/results.json", lambda r: r["directions"]["w40_dir0"]["S1"]["disjoint_windows"], 6, 0),
    ("exp4_changed_f1", "experiments/exp4_second_scenario/frozen/preparation_report.json", lambda r: r["f1.0"]["changed_fraction_of_corpus"], 0.9788, 1e-4),
    ("exp4_construct_128_s", "experiments/exp4_second_scenario/frozen/preparation_report.json", lambda r: r["construction_cost_s"]["encode_full_corpus_128"], 47.6, 0.05),
    ("exp1_corpus_encode_s", "experiments/exp1_healthy_baseline/run1/manifest.json", lambda r: r["timings"]["corpus_encode_s"], 181.5, 0.1),
]


def close(a, b, tol):
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(b, bool):
        return a is b
    return abs(a - b) <= tol


def main():
    cache, out, bad = {}, [], 0
    for cid, path, fn, expected, tol in CLAIMS:
        r = cache.setdefault(path, load(path))
        actual = fn(r)
        ok = close(actual, expected, tol)
        bad += not ok
        out.append({"id": cid, "artifact": path, "quoted": expected, "actual": actual, "ok": ok})
    output_path(FE / "claims_audit.json").write_text(json.dumps({"n_claims": len(out), "mismatches": bad, "claims": out}, indent=1))
    for c in out:
        if not c["ok"]:
            print("MISMATCH", c)
    print(f"{len(out)} claims checked, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
