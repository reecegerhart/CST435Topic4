"""Unit tests for shared/: windowing, chronological split, scaler and padding."""
from __future__ import annotations

import numpy as np
import pytest

from shared.data import (HORIZON, WINDOW, Scaler, chronological_split_labels, make_synthetic_series,
                         make_windows, pad_window)


def test_window_and_target_alignment():
    s = np.arange(200, dtype=np.float32)
    x, y = make_windows(s)
    assert x.shape == (200 - WINDOW - HORIZON + 1, WINDOW)
    assert list(x[0][[0, -1]]) == [0, WINDOW - 1]
    assert y[0] == WINDOW - 1 + HORIZON                  # 24 h after the last input hour
    assert np.all(y - x[:, -1] == HORIZON)               # holds for every row of a ramp


def test_short_series_raises():
    with pytest.raises(ValueError):
        make_windows(np.zeros(WINDOW + HORIZON - 1))


def test_split_is_chronological_and_70_15_15():
    labels = chronological_split_labels(1000)
    assert (labels == "train").sum() == 700 and (labels == "val").sum() == 150 and (labels == "test").sum() == 150
    order = {"train": 0, "val": 1, "test": 2}
    ranks = [order[l] for l in labels]
    assert ranks == sorted(ranks)                                  # train, then val, then test
    assert labels[0] == "train" and labels[-1] == "test"          # never shuffled across time


def test_scaler_fits_on_train_only_and_round_trips():
    train, test = np.array([0.0, 10.0, 20.0]), np.array([100.0, 200.0])
    sc = Scaler.fit(train)
    assert sc.mean == pytest.approx(10.0)                          # unaffected by the test values
    assert np.allclose(sc.inverse(sc.transform(test)), test, atol=1e-3)
    assert Scaler.from_dict(sc.to_dict()) == sc


def test_synthetic_series_is_deterministic():
    assert np.array_equal(make_synthetic_series(500, seed=3), make_synthetic_series(500, seed=3))


def test_pad_window_keeps_newest_reading_last():
    padded, mask = pad_window([1.0, 2.0, 3.0])
    assert len(padded) == len(mask) == WINDOW
    assert padded[-1] == 3.0 and list(padded[-3:]) == [1.0, 2.0, 3.0]
    assert mask.sum() == 3 and not mask[: WINDOW - 3].any() and mask[-3:].all()


def test_pad_window_full_and_invalid():
    padded, mask = pad_window(np.arange(WINDOW))
    assert mask.all() and len(padded) == WINDOW
    with pytest.raises(ValueError):
        pad_window(np.arange(WINDOW + 1))
    with pytest.raises(ValueError):
        pad_window([])
