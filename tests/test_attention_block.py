"""The hand-written attention block: formula, scaling, masking, and the derivation numbers."""
from __future__ import annotations

import math

import numpy as np
import torch

from api.models import AttentionForecaster, ScaledDotProductSelfAttention
from shared.data import WINDOW
from shared.derivation import saturation_demo, softmax, worked_example


def test_block_matches_formula_by_hand():
    torch.manual_seed(0)
    m = ScaledDotProductSelfAttention(8)
    x = torch.randn(2, 5, 8)
    out, w = m(x)
    q, k, v = m.w_q(x), m.w_k(x), m.w_v(x)
    expected = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(8), dim=-1)
    assert torch.allclose(w, expected, atol=1e-6)
    assert torch.allclose(out, expected @ v, atol=1e-6)


def test_gradients_reach_all_three_projections():
    m = ScaledDotProductSelfAttention(8)
    out, _ = m(torch.randn(2, 5, 8))
    out.sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in (m.w_q.weight, m.w_k.weight, m.w_v.weight))


def test_padding_mask_gives_zero_weight_and_rows_still_sum_to_one():
    torch.manual_seed(1)
    m = ScaledDotProductSelfAttention(8)
    x = torch.randn(1, 6, 8)
    mask = torch.tensor([[False, False, True, True, True, True]])
    _, w = m(x, mask)
    assert torch.all(w[0, :, :2] == 0)
    assert torch.allclose(w.sum(-1), torch.ones(1, 6), atol=1e-6)


def test_masked_padding_content_cannot_change_the_output():
    """Whatever sits in the padded slots, the real hours' attention output is identical."""
    torch.manual_seed(2)
    m = ScaledDotProductSelfAttention(8)
    x = torch.randn(1, 6, 8)
    mask = torch.tensor([[False, False, True, True, True, True]])
    x2 = x.clone()
    x2[0, :2] = torch.randn(2, 8) * 100          # corrupt the padding
    o1, _ = m(x, mask)
    o2, _ = m(x2, mask)
    assert torch.allclose(o1[0, 2:], o2[0, 2:], atol=1e-5)


def test_forecaster_mask_none_is_the_unmasked_path():
    torch.manual_seed(3)
    m = AttentionForecaster(16, WINDOW)
    x = torch.randn(3, WINDOW)
    p1, w1 = m(x)
    p2, w2 = m(x, torch.ones(3, WINDOW, dtype=torch.bool))
    assert torch.allclose(p1, p2, atol=1e-6) and torch.allclose(w1, w2, atol=1e-6)


def test_position_encoding_makes_the_model_order_sensitive():
    torch.manual_seed(4)
    m = AttentionForecaster(16, WINDOW).eval()
    x = torch.randn(1, WINDOW)
    assert not torch.allclose(m(x)[0], m(x.flip(-1))[0])


# ---- the worked example shown in the Concepts tab -------------------------------------
def test_worked_example_numbers():
    ex = worked_example()
    assert np.allclose(ex["raw"], [[1, 0, 1], [0, 1, 1], [1, 1, 2]])
    assert np.allclose(ex["scaled"], ex["raw"] / math.sqrt(2))
    assert np.allclose(ex["weights"].sum(axis=1), 1.0)
    assert np.allclose(ex["weights"][0], [0.4011, 0.1978, 0.4011], atol=1e-4)
    assert np.allclose(ex["output"][0], [3.0, 4.0], atol=1e-4)
    assert np.allclose(ex["weights"], softmax(ex["scaled"]))


def test_without_scaling_softmax_saturates_and_gradient_shrinks():
    big, small = saturation_demo(512), saturation_demo(4)
    assert big["score_std_unscaled"] > 10 * big["score_std_scaled"]       # std grows like sqrt(d_k)
    assert abs(big["score_std_scaled"] - 1) < 0.1                         # scaled scores stay ~unit variance
    assert big["max_weight_unscaled"] > 0.9 > big["max_weight_scaled"]    # near one-hot vs. spread out
    assert big["jac_norm_unscaled"] < 0.5 * big["jac_norm_scaled"]        # gradient starved
    assert small["max_weight_unscaled"] < big["max_weight_unscaled"]
