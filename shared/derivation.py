"""Numbers behind the scaled-dot-product attention derivation (numpy only, no torch).

The Concepts tab, docs/DERIVATION.md and the unit tests all call these functions, so
the worked example on screen is the same arithmetic the tests check.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def softmax(s: np.ndarray, axis: int = -1) -> np.ndarray:
    z = s - s.max(axis=axis, keepdims=True)      # subtract the max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def worked_example() -> Dict[str, np.ndarray]:
    """Three hours, d_k = 2. Identity projections (W_Q = W_K = I) keep the arithmetic visible.

    X = [[1,0],[0,1],[1,1]] so Q = K = X, and V is chosen so each row of the output is
    easy to check by hand.
    """
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    q, k = x.copy(), x.copy()
    v = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    d_k = q.shape[1]
    raw = q @ k.T                       # QK^T
    scaled = raw / np.sqrt(d_k)         # divide by sqrt(d_k)
    weights = softmax(scaled)           # row-wise softmax
    out = weights @ v
    return {"Q": q, "K": k, "V": v, "d_k": np.array(d_k), "raw": raw,
            "scaled": scaled, "weights": weights, "output": out}


def saturation_demo(d_k: int, n_keys: int = 48, trials: int = 300, seed: int = 0) -> Dict[str, float]:
    """Why divide by sqrt(d_k)?

    With q, k entries ~ N(0, 1), q.k is a sum of d_k products, each with variance 1, so
    Var(q.k) = d_k and the raw scores have standard deviation sqrt(d_k). Large scores push
    softmax toward one-hot. In that regime the softmax Jacobian diag(p) - p p^T is almost
    zero, so almost no gradient flows back to Q and K (saturation).

    Returns, for ``n_keys`` keys averaged over ``trials`` random queries:
      score_std_*   standard deviation of the scores
      max_weight_*  largest softmax weight in the row (1.0 = completely one-hot)
      jac_norm_*    Frobenius norm of the softmax Jacobian (about 0 = no gradient)
    """
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(trials, d_k))
    k = rng.normal(size=(trials, n_keys, d_k))
    raw = np.einsum("td,tnd->tn", q, k)
    out: Dict[str, float] = {"d_k": float(d_k)}
    for tag, s in (("unscaled", raw), ("scaled", raw / np.sqrt(d_k))):
        p = softmax(s, axis=-1)
        jac = np.einsum("tn,nm->tnm", p, np.eye(n_keys)) - np.einsum("tn,tm->tnm", p, p)
        out[f"score_std_{tag}"] = float(s.std())
        out[f"max_weight_{tag}"] = float(p.max(axis=-1).mean())
        out[f"jac_norm_{tag}"] = float(np.linalg.norm(jac, axis=(1, 2)).mean())
    return out
