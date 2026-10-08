"""Phase 2 label-only stage, step 1: encodings and canary sets (no retrieval, no labels).

Usage:
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/prepare_phase2_label_only.py

Writes (git-ignored) embeddings to experiments/exp7_label_only_harm/embeddings/:
  corpus_512.npy, corpus_128.npy (rows = doc ids sorted numerically),
  dev_cls.npy, dev_cls_repeat.npy, dev_mean.npy (rows = development partition order),
  calpool_cls.npy (calibration window pool, for the label-free ANN nprobe rule).
Also freezes the canary-set file named in the config.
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

from sfrd.data import doc_text, load_corpus, load_queries  # noqa: E402
from sfrd.encoding import encode, load_tasb  # noqa: E402

CFG_PATH = ROOT / "configs/phase2_label_only.json"
OUT = ROOT / "experiments/exp7_label_only_harm"


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    cfg = json.loads(CFG_PATH.read_text())
    inp = cfg["inputs"]
    assert sha_file(ROOT / inp["partition_manifest"]) == inp["partition_manifest_sha256"]
    manifest = json.loads((ROOT / inp["partition_manifest"]).read_text())
    base = json.loads((ROOT / inp["retrieval_config"]).read_text())
    bs = base["encoding"]["batch_size"]
    (OUT / "embeddings").mkdir(parents=True, exist_ok=True)

    # Canary sets: primary unchanged; 29 disjoint sensitivity sets from the calibration window pool.
    canary_path = ROOT / cfg["canary_sets"]["output"]
    pool = manifest["partitions"]["calibration_window_pool"]
    perm = np.random.default_rng(70003).permutation(len(pool))
    sets = [sorted(pool[i] for i in perm[j * 40:(j + 1) * 40]) for j in range(29)]
    canaries = {"config": str(CFG_PATH.relative_to(ROOT)), "rule": cfg["canary_sets"]["sensitivity"],
                "primary": manifest["partitions"]["calibration_canaries"], "sensitivity_sets": sets}
    if canary_path.exists():
        assert json.loads(canary_path.read_text()) == canaries, "canary file differs from rule"
    else:
        canary_path.write_text(json.dumps(canaries, indent=1) + "\n")

    corpus = load_corpus(ROOT / inp["data_dir"])
    queries = load_queries(ROOT / inp["data_dir"])
    doc_ids = sorted(corpus, key=int)
    texts = [doc_text(corpus[d]) for d in doc_ids]
    dev = manifest["partitions"]["development"]
    calpool = manifest["partitions"]["calibration_window_pool"]
    report = {"prereg_sha256": sha_file(CFG_PATH), "canary_sets_sha256": sha_file(canary_path),
              "n_docs": len(doc_ids), "n_dev": len(dev), "n_calpool": len(calpool), "timing_s": {}, "sha256": {}}

    model = load_tasb(base["model"], "cls")
    jobs = [("dev_cls", [queries[q] for q in dev]), ("dev_cls_repeat", [queries[q] for q in dev]),
            ("calpool_cls", [queries[q] for q in calpool]), ("corpus_512", texts)]
    for name, items in jobs:
        t = time.perf_counter()
        emb = encode(model, items, bs)
        report["timing_s"][name] = round(time.perf_counter() - t, 1)
        np.save(OUT / "embeddings" / f"{name}.npy", emb)
        report["sha256"][name] = sha_arr(emb)
        print(name, emb.shape, report["timing_s"][name], flush=True)

    model.max_seq_length = 128
    t = time.perf_counter()
    short = encode(model, texts, bs)
    report["timing_s"]["corpus_128"] = round(time.perf_counter() - t, 1)
    np.save(OUT / "embeddings/corpus_128.npy", short)
    report["sha256"]["corpus_128"] = sha_arr(short)
    model.max_seq_length = base["model"]["max_seq_length"]

    mean_model = load_tasb(base["model"], "mean")
    t = time.perf_counter()
    m = encode(mean_model, [queries[q] for q in dev], bs)
    report["timing_s"]["dev_mean"] = round(time.perf_counter() - t, 1)
    np.save(OUT / "embeddings/dev_mean.npy", m)
    report["sha256"]["dev_mean"] = sha_arr(m)

    output_path(OUT / "prepare_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
