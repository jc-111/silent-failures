"""Phase 2 detection pilot, stage 1: label-free monitoring features (no qrels are read here).

Usage:
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_phase2_pilot_features.py

Follows configs/phase2_pilot.json (hash asserted). Computes, for every system state and query set,
top-10 dense scores and indices (S1, S2), cross-encoder logits of the dense top-10 (A4), and canary
rank changes against frozen healthy canary lists (A3). Writes experiments/exp8_detection_pilot/
stage1_features.npz and logs its SHA-256 before stage 2 may load labels. Healthy-validation and
official-test queries are never touched.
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
from sfrd.encoding import encode, l2_normalize_rows, load_tasb  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_phase2_label_only import IVF, idm_index, r128_index  # noqa: E402

CFG_PATH = ROOT / "configs/phase2_pilot.json"
PILOT_SHA256 = "7dae4146272d821efa272d4d3920e91ef8adbb34e0519a208f6593b018f34056"
E7 = ROOT / "experiments/exp7_label_only_harm"
OUT = ROOT / "experiments/exp8_detection_pilot"
R128_GRID, IDM_GRID = [0.10, 0.25, 0.50], [0.02, 0.05, 0.10, 0.25]
DEV_SEEDS, R128_TRAIN_SEEDS, IDM_TRAIN_SEEDS = range(10), [100, 101, 102], [200, 201, 202]
RBO_P = 0.9


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fast_exact_search(queries, docs, desc_pos, top_k=100, margin=64):
    """Same ranking as sfrd.retrieval.exact_search (score desc, then doc id desc), computed on candidates.

    Every doc scoring >= the top_k-th largest score is kept, so ties at the boundary are resolved
    exactly as in the full sort.
    """
    scores = queries @ docs.T
    idx = np.empty((len(queries), top_k), dtype=np.int64)
    for i, row in enumerate(scores):
        part = np.argpartition(-row, top_k + margin)[: top_k + margin]
        kth = np.partition(row[part], -top_k)[-top_k]
        cand = np.flatnonzero(row >= kth)
        order = np.lexsort((desc_pos[cand], -row[cand]))[:top_k]
        idx[i] = cand[order]
    return idx, np.take_along_axis(scores, idx, axis=1)


def rbo_change(state_top10, healthy_top10, p=RBO_P):
    """1 - normalised truncated RBO@10 per row (0 = identical lists)."""
    k = healthy_top10.shape[1]
    out = np.empty(len(state_top10))
    weights = p ** np.arange(k)
    for i, (a, b) in enumerate(zip(state_top10, healthy_top10)):
        overlaps = np.array([len(set(a[: d + 1]) & set(b[: d + 1])) / (d + 1) for d in range(k)])
        out[i] = 1.0 - (weights * overlaps).sum() / weights.sum()
    return out


def main():
    assert sha_file(CFG_PATH) == PILOT_SHA256, "pilot pre-registration changed"
    cfg = json.loads(CFG_PATH.read_text())
    assert sha_file(ROOT / cfg["inputs"]["label_only_config"]) == cfg["inputs"]["label_only_config_sha256"]
    manifest_path = ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json"
    assert sha_file(manifest_path) == cfg["inputs"]["partition_manifest_sha256"]
    manifest = json.loads(manifest_path.read_text())["partitions"]
    canary_file = json.loads((ROOT / cfg["inputs"]["canary_sets"]).read_text())
    prep = json.loads((ROOT / cfg["inputs"]["prep_config"]).read_text())
    base = json.loads((ROOT / "configs/exp1_baseline.json").read_text())
    forbidden = set(manifest["healthy_validation"])

    dev, calpool, lr = manifest["development"], manifest["calibration_window_pool"], manifest["lr_train"]
    canary_ids = canary_file["primary"] + [q for s in canary_file["sensitivity_sets"] for q in s]
    for ids in (dev, calpool, lr, canary_ids):
        assert not forbidden & set(ids)
    corpus = load_corpus(ROOT / "data/fiqa")
    queries = load_queries(ROOT / "data/fiqa")
    doc_ids = sorted(corpus, key=int)
    doc_texts = [doc_text(corpus[d]) for d in doc_ids]
    desc_pos = np.empty(len(doc_ids), dtype=np.int64)
    desc_pos[np.argsort(np.array(doc_ids, dtype=object))[::-1]] = np.arange(len(doc_ids))

    healthy = np.load(E7 / "embeddings/corpus_512.npy")
    short = np.load(E7 / "embeddings/corpus_128.npy")
    emb = {"dev_cls": np.load(E7 / "embeddings/dev_cls.npy"), "dev_mean": np.load(E7 / "embeddings/dev_mean.npy"),
           "calpool_cls": np.load(E7 / "embeddings/calpool_cls.npy")}
    (OUT / "embeddings").mkdir(parents=True, exist_ok=True)
    tasb, tasb_mean = load_tasb(base["model"], "cls"), load_tasb(base["model"], "mean")
    bs = base["encoding"]["batch_size"]
    for name, ids in (("lr", lr), ("canary", canary_ids)):
        for pool, model in (("cls", tasb), ("mean", tasb_mean)):
            path = OUT / "embeddings" / f"{name}_{pool}.npy"
            if not path.exists():
                np.save(path, encode(model, [queries[q] for q in ids], bs))
            emb[f"{name}_{pool}"] = np.load(path)

    # System states: (index builder, query-embedding variant). Query-side states use the healthy index.
    ivf = IVF(healthy, doc_ids, 256, 0)
    dev_states = ["H", "M1", "C1", "R128_f1.0", "ANN"]
    dev_states += [f"R128_f{f}_s{s}" for f in R128_GRID for s in DEV_SEEDS]
    dev_states += [f"IDM_f{f}_s{s}" for f in IDM_GRID for s in DEV_SEEDS]
    train_states = ["H", "M1", "C1", "R128_f1.0", "ANN"]
    train_states += [f"R128_f{f}_s{s}" for f in R128_GRID for s in R128_TRAIN_SEEDS]
    train_states += [f"IDM_f{f}_s{s}" for f in IDM_GRID for s in IDM_TRAIN_SEEDS]

    def index_for(state):
        if state in ("H", "M1", "C1", "ANN"):
            return healthy
        if state == "R128_f1.0":
            return short
        fam, f, s = state.split("_")
        f, s = float(f[1:]), int(s[1:])
        return r128_index(healthy, short, f, s) if fam == "R128" else idm_index(healthy, f, s)

    def queries_for(state, prefix):
        if state == "M1":
            return emb[f"{prefix}_mean"]
        q = emb[f"{prefix}_cls"]
        return l2_normalize_rows(q) if state == "C1" else q

    def retrieve(state, q, index):
        if state == "ANN":
            idx = ivf.search(q, 64)
            return idx, np.stack([healthy[idx[i]] @ q[i] for i in range(len(q))])
        return fast_exact_search(q, index, desc_pos)

    n_primary = len(canary_file["primary"])
    jobs = {}
    for state in dev_states:
        jobs.setdefault(state, []).extend(["dev", "canary"])
    for state in train_states:
        jobs.setdefault(state, []).extend(["lr"] + ([] if state in dev_states else ["canaryprimary"]))
    jobs["H"].append("calpool")

    # Consistency check: development top-100 equals the stored label-only run for every state.
    stored = np.load(E7 / "runs_top100_indices.npz")
    top10, scores10 = {}, {}
    t0 = time.perf_counter()
    for state, prefixes in jobs.items():
        index = index_for(state)
        for prefix in prefixes:
            if prefix == "calpool":
                q = emb["calpool_cls"]
            elif prefix == "canaryprimary":
                q = queries_for(state, "canary")[:n_primary]
            else:
                q = queries_for(state, prefix)
            idx, sc = retrieve(state, q, index)
            if prefix == "dev":
                assert np.array_equal(idx, stored[state]), f"dev {state} differs from label-only run"
            top10[f"{prefix}|{state}"] = idx[:, :10]
            scores10[f"{prefix}|{state}"] = sc[:, :10].astype(np.float32)
        print(state, prefixes, round(time.perf_counter() - t0), flush=True)

    # A4: cross-encoder logits for every unique (query, doc) pair in the dense top-10 (canaries excluded).
    from huggingface_hub import snapshot_download
    from sentence_transformers import CrossEncoder
    ce_cfg = prep["cross_encoder"]
    ce_dir = snapshot_download(ce_cfg["name"], revision=ce_cfg["revision"], local_files_only=True,
                               allow_patterns=list(ce_cfg["sha256"]))
    for name, sha in ce_cfg["sha256"].items():
        assert sha_file(Path(ce_dir) / name) == sha
    ce = CrossEncoder(ce_dir, max_length=ce_cfg["max_length"], device=ce_cfg["device"])
    ids_of = {"dev": dev, "lr": lr, "calpool": calpool}
    pairs = set()
    for key, idx in top10.items():
        prefix = key.split("|")[0]
        if prefix in ("canary", "canaryprimary"):
            continue
        for qid, row in zip(ids_of[prefix], idx):
            pairs.update((qid, int(d)) for d in row)
    pairs = sorted(pairs, key=lambda x: (len(doc_texts[x[1]]) + len(queries[x[0]]), x))
    cache_path = OUT / "ce_pair_cache.npz"
    done = {}
    if cache_path.exists():
        c = np.load(cache_path, allow_pickle=False)
        done = {(q, int(d)): float(v) for q, d, v in zip(c["qids"], c["docs"], c["logits"])}
    todo = [p for p in pairs if p not in done]
    print(f"cross-encoder pairs: {len(pairs)} unique, {len(todo)} to score", flush=True)
    t_ce = time.perf_counter()
    chunk = 4096
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        logits = ce.predict([(queries[q], doc_texts[d]) for q, d in part], batch_size=32, show_progress_bar=False)
        done.update({p: float(v) for p, v in zip(part, logits)})
        keys = list(done)
        np.savez(cache_path, qids=np.array([k[0] for k in keys]), docs=np.array([k[1] for k in keys]),
                 logits=np.array([done[k] for k in keys], dtype=np.float64))
        print(f"  scored {start + len(part)}/{len(todo)} in {round(time.perf_counter() - t_ce)} s", flush=True)
    ce_seconds = time.perf_counter() - t_ce

    feats = {}
    for key, idx in top10.items():
        prefix = key.split("|")[0]
        s = scores10[key]
        assert (s[:, 0] > 0).all()
        feats[f"{key}|top10"] = idx
        feats[f"{key}|S1"] = s[:, 0].astype(np.float64)
        feats[f"{key}|S2"] = ((s[:, 0] - s[:, 9]) / s[:, 0]).astype(np.float64)
        if prefix not in ("canary", "canaryprimary"):
            feats[f"{key}|A4"] = np.array([np.mean([done[(qid, int(d))] for d in row])
                                           for qid, row in zip(ids_of[prefix], idx)])
    for state in dev_states:
        feats[f"canary|{state}|A3"] = rbo_change(top10[f"canary|{state}"], top10["canary|H"])
    for state in train_states:
        if state in dev_states:
            feats[f"canaryprimary|{state}|A3"] = feats[f"canary|{state}|A3"][:n_primary]
        else:
            feats[f"canaryprimary|{state}|A3"] = rbo_change(top10[f"canaryprimary|{state}"],
                                                            top10["canary|H"][:n_primary])
    assert not feats["canary|H|A3"].any(), "healthy canaries must be unchanged"

    path = OUT / "stage1_features.npz"
    np.savez_compressed(path, **feats)
    meta = {"pilot_sha256": PILOT_SHA256, "stage1_sha256": sha_file(path), "dev_states": dev_states,
            "train_states": train_states, "n_canaries_total": len(canary_ids), "n_primary_canaries": n_primary,
            "ce_unique_pairs": len(pairs), "ce_scored_this_run": len(todo),
            "ce_seconds_this_run": round(ce_seconds, 1),
            "ce_pairs_per_second": round(len(todo) / ce_seconds, 1) if todo else None,
            "total_seconds": round(time.perf_counter() - t0, 1)}
    output_path(OUT / "stage1_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
