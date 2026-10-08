"""TAS-B encoders: the approved CLS-pooled model and the query-side mean-pooling mismatch."""

import numpy as np
from sentence_transformers import SentenceTransformer, models


def load_tasb(model_cfg, pooling="cls"):
    """Load the pinned TAS-B checkpoint with the given pooling ('cls' = approved, 'mean' = mismatch).

    Mean pooling uses sentence-transformers' Pooling module, which averages token embeddings
    weighted by the attention mask, so padding tokens are excluded.
    """
    base = SentenceTransformer(model_cfg["name"], revision=model_cfg["revision"], device=model_cfg["device"])
    assert base.max_seq_length == model_cfg["max_seq_length"]
    shipped = base[1].get_config_dict()["pooling_mode"]
    assert shipped == "cls", f"unexpected shipped pooling: {shipped}"
    if pooling == "cls":
        return base
    if pooling == "mean":
        dim = base[1].get_config_dict()["embedding_dimension"]
        return SentenceTransformer(modules=[base[0], models.Pooling(dim, pooling_mode="mean")], device=model_cfg["device"])
    raise ValueError(pooling)


def encode(model, texts, batch_size):
    return model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=False,
                        show_progress_bar=False).astype(np.float32, copy=False)


def l2_normalize_rows(x):
    """C1 control: positive per-query rescaling (divide by L2 norm)."""
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
