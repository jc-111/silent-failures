"""Experiment 4 preparation: freeze doc subsets, build 128-token embeddings, run the controls.

Usage:
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/prepare_exp4_reindex.py

No retrieval quality is computed here. Steps:
  1. Freeze nested doc subsets (5 seeds) and write them with a checksum.
  2. Encode the full corpus at max_seq_length=128 (degraded representation).
  3. Unchanged-settings control: re-encode a selected subset alone at 512 and compare with the
     frozen corpus embeddings (bitwise, then max abs diff).
  4. Subset-batch check at 128: re-encode a selected subset alone at 128 and compare with the
     rows of the full-corpus 128 encoding (validates building index states by row replacement).
  5. Per-doc token lengths -> which docs actually change at 128 (natural null subset).
"""

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

import numpy as np  # noqa: E402

from sfrd.data import doc_text, load_corpus  # noqa: E402
from sfrd.encoding import encode, load_tasb  # noqa: E402

OUT = ROOT / "experiments/exp4_second_scenario/frozen"
SEEDS = [0, 1, 2, 3, 4]
FRACTIONS = [0.10, 0.25, 0.50]
SHORT_LIMIT = 128


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    base = json.loads((ROOT / "configs/exp1_baseline.json").read_text())
    corpus = load_corpus(ROOT / base["data"]["data_dir"])
    doc_ids = sorted(corpus, key=int)
    n = len(doc_ids)
    texts = [doc_text(corpus[d]) for d in doc_ids]
    frozen = np.load(ROOT / "experiments/exp1_healthy_baseline/run1/embeddings/corpus.npy")
    run1 = json.loads((ROOT / "experiments/exp1_healthy_baseline/run1/manifest.json").read_text())
    assert sha_arr(frozen) == run1["outputs_sha256"]["corpus_embeddings"]
    (OUT / "embeddings").mkdir(parents=True, exist_ok=True)
    bs = base["encoding"]["batch_size"]

    # 1. nested subsets: subset(f, seed) = first round(f*n) docs of a seeded permutation
    subsets = {"n_docs": n, "doc_order": "doc ids sorted numerically (same as frozen corpus.npy rows)",
               "rule": "rows = permutation(seed)[:round(f*n)]; nested across f within a seed", "seeds": {}}
    for s in SEEDS:
        perm = np.random.default_rng(s).permutation(n)
        subsets["seeds"][str(s)] = {str(f): sorted(int(i) for i in perm[: int(round(f * n))]) for f in FRACTIONS}
        for a, b in zip(FRACTIONS, FRACTIONS[1:]):
            assert set(subsets["seeds"][str(s)][str(a)]) <= set(subsets["seeds"][str(s)][str(b)])
    p = OUT / "doc_subsets.json"
    output_path(p).write_text(json.dumps(subsets))

    # 5. token lengths (with special tokens) -> docs whose input actually changes at 128
    model = load_tasb(base["model"], "cls")
    tok = model.tokenizer
    lengths = np.array([len(x) for x in tok(texts, add_special_tokens=True, truncation=False)["input_ids"]])
    changes_at_short = lengths > SHORT_LIMIT

    # 2. full corpus at 128
    model.max_seq_length = SHORT_LIMIT
    t = time.perf_counter()
    short = encode(model, texts, bs)
    short_s = time.perf_counter() - t
    np.save(OUT / "embeddings/corpus_maxlen128.npy", short)
    model.max_seq_length = base["model"]["max_seq_length"]

    # 3. unchanged-settings control: re-index seed-0 f=0.5 subset alone at 512
    sel = np.array(subsets["seeds"]["0"]["0.5"])
    t = time.perf_counter()
    ctrl = encode(model, [texts[i] for i in sel], bs)
    ctrl_s = time.perf_counter() - t
    ctrl_index = frozen.copy()
    ctrl_index[sel] = ctrl
    np.save(OUT / "embeddings/control_unchanged_seed0_f0.5.npy", ctrl_index)

    # 4. subset-alone encoding at 128 vs rows of the full-corpus 128 encoding
    model.max_seq_length = SHORT_LIMIT
    sub128 = encode(model, [texts[i] for i in sel], bs)
    model.max_seq_length = base["model"]["max_seq_length"]

    diff_short = np.abs(short - frozen).max(axis=1)
    report = {
        "short_limit": SHORT_LIMIT,
        "doc_subsets_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "corpus_maxlen128_sha256": sha_arr(short),
        "docs_longer_than_128_tokens": int(changes_at_short.sum()), "share_longer_than_128": round(float(changes_at_short.mean()), 4),
        "row_change_vs_frozen": {
            "bitwise_changed_rows": int((diff_short > 0).sum()),
            "rows_changed_above_1e-4": int((diff_short > 1e-4).sum()),
            "max_abs_diff_rows_not_truncated": float(diff_short[~changes_at_short].max()),
            "min_max_abs_diff_rows_truncated": float(diff_short[changes_at_short].min()),
        },
        "selected_vs_changed_fraction": {
            f"seed{s}_f{f}": {"selected_fraction": round(len(subsets['seeds'][str(s)][str(f)]) / n, 4),
                              "changed_fraction_of_corpus": round(float(changes_at_short[subsets['seeds'][str(s)][str(f)]].sum()) / n, 4)}
            for s in SEEDS for f in FRACTIONS},
        "f1.0": {"selected_fraction": 1.0, "changed_fraction_of_corpus": round(float(changes_at_short.mean()), 4)},
        "control_unchanged_settings_seed0_f0.5": {
            "bitwise_identical_to_frozen": bool(np.array_equal(ctrl_index, frozen)),
            "max_abs_diff": float(np.abs(ctrl_index - frozen).max()),
            "unselected_rows_bitwise_identical": bool(np.array_equal(np.delete(ctrl_index, sel, 0), np.delete(frozen, sel, 0))),
        },
        "subset_alone_vs_fullcorpus_128_rows_seed0_f0.5": {
            "bitwise_identical": bool(np.array_equal(sub128, short[sel])), "max_abs_diff": float(np.abs(sub128 - short[sel]).max())},
        "construction_cost_s": {"encode_full_corpus_128": round(short_s, 1), "encode_control_subset_512_f0.5": round(ctrl_s, 1)},
    }
    output_path(OUT / "preparation_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "selected_vs_changed_fraction"}, indent=1))


if __name__ == "__main__":
    main()
