"""Both models train through the SAME function and produce sane, comparable metrics."""
from __future__ import annotations

import numpy as np

from api.training import predict_windows, train_model
from shared.data import WINDOW


def _train(small_corpus, model_type, **kw):
    return train_model(small_corpus["train"], small_corpus["val"], small_corpus["test"],
                       model_type, epochs=3, hidden_dim=16, **kw)


def test_both_models_train_and_report_metrics(small_corpus):
    for mt in ("lstm", "attention"):
        out = _train(small_corpus, mt)
        m = out["metrics"]
        assert all(np.isfinite(v) for v in m.values())
        assert m["test_mae"] > 0 and m["persistence_mae"] > 0 and m["resid_q90"] > 0
        assert out["loss_history"][-1] < out["loss_history"][0]       # it learned something
        assert len(out["examples"]["illustrative"]) == 3
        assert predict_windows(out["model_b64"], [[10.0] * WINDOW])[0]["model_type"] == mt


def test_same_seed_is_reproducible(small_corpus):
    a = _train(small_corpus, "attention", seed=7)["metrics"]["test_mae"]
    b = _train(small_corpus, "attention", seed=7)["metrics"]["test_mae"]
    assert a == b


def test_matched_conditions_use_identical_test_windows(small_corpus):
    """The comparison is only fair if both models are scored on the same test windows."""
    lstm, attn = _train(small_corpus, "lstm"), _train(small_corpus, "attention")
    assert len(lstm["test_predictions"]) == len(attn["test_predictions"])
    la, aa = lstm["examples"]["illustrative"], attn["examples"]["illustrative"]
    assert [e["test_index"] for e in la] == [e["test_index"] for e in aa]
    assert [e["target"] for e in la] == [e["target"] for e in aa]


def test_failure_gallery_examples_are_confident_and_wrong(small_corpus):
    out = _train(small_corpus, "attention")
    fails = out["examples"]["failures"]
    assert 1 <= len(fails) <= 3
    assert all(len(f["attention"]) == WINDOW and f["attention_entropy"] >= 0 for f in fails)
    assert [f["abs_error"] for f in fails] == sorted((f["abs_error"] for f in fails), reverse=True)
    assert "failures" not in _train(small_corpus, "lstm")["examples"]      # LSTM has no attention
