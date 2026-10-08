"""Pooling correctness for the Exp 2 mismatch, checked against an independent transformers path."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "exp1_baseline.json").read_text())["model"]
CACHE = ROOT / ".hf_cache" / "hub" / "models--sentence-transformers--msmarco-distilbert-base-tas-b"
pytestmark = pytest.mark.skipif(not CACHE.exists(), reason="pinned model not cached")

TEXTS = [
    "0-dimensional biomaterials lack inductive properties.",
    "ALDH1 expression is associated with poorer prognosis for breast cancer primary tumors.",
    "A deficiency of vitamin B12 increases blood levels of homocysteine in elderly patients with "
    "chronic kidney disease who are not receiving dialysis treatment.",
]


@pytest.fixture(scope="module")
def models():
    from sfrd.encoding import load_tasb

    return load_tasb(CFG, "cls"), load_tasb(CFG, "mean")


@pytest.fixture(scope="module")
def raw_hidden():
    """Token states from plain transformers (independent of sentence-transformers pooling)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CFG["name"], revision=CFG["revision"])
    model = AutoModel.from_pretrained(CFG["name"], revision=CFG["revision"]).eval()
    enc = tok(TEXTS, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**enc).last_hidden_state
    return hidden.numpy(), enc["attention_mask"].numpy()


def test_mean_pooling_matches_manual_masked_mean(models, raw_hidden):
    from sfrd.encoding import encode

    hidden, mask = raw_hidden
    assert (mask == 0).any(), "test batch must contain padding"
    manual = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    unmasked = hidden.mean(1)
    ours = encode(models[1], TEXTS, batch_size=32)
    np.testing.assert_allclose(ours, manual, rtol=1e-4, atol=1e-4)
    # The short query differs materially if padding were (wrongly) included.
    assert np.abs(ours[0] - unmasked[0]).max() > 1e-2


def test_cls_path_matches_first_token(models, raw_hidden):
    from sfrd.encoding import encode

    hidden, _ = raw_hidden
    np.testing.assert_allclose(encode(models[0], TEXTS, batch_size=32), hidden[:, 0], rtol=1e-4, atol=1e-4)


def test_mean_pooling_invariant_to_batch_padding(models):
    from sfrd.encoding import encode

    alone = encode(models[1], TEXTS[:1], batch_size=1)
    padded = encode(models[1], TEXTS, batch_size=32)[:1]
    np.testing.assert_allclose(alone, padded, rtol=1e-4, atol=1e-4)


def test_mismatch_changes_only_pooling(models):
    cls_model, mean_model = models
    sa, sb = cls_model[0].state_dict(), mean_model[0].state_dict()
    assert sa.keys() == sb.keys()
    assert all(np.array_equal(sa[k].numpy(), sb[k].numpy()) for k in sa), "transformer weights differ"
    assert mean_model[1].get_config_dict()["pooling_mode"] == "mean"
    assert cls_model[1].get_config_dict()["pooling_mode"] == "cls"
    assert mean_model.max_seq_length == cls_model.max_seq_length == 512


def test_l2_normalize_is_positive_rescaling():
    from sfrd.encoding import l2_normalize_rows

    x = np.array([[3.0, 4.0], [-1.0, 0.0]], dtype=np.float32)
    y = l2_normalize_rows(x)
    np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(y * np.linalg.norm(x, axis=1, keepdims=True), x, rtol=1e-6)
