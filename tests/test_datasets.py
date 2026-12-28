"""Tests for the reference datasets (ported from the R ``data.R``)."""
from __future__ import annotations

import pandas as pd

from pyharbinger import datasets


def test_examples_anomalies_structure():
    data = datasets.examples_anomalies()
    expected = [
        "point_anomaly",
        "contextual",
        "trend",
        "multiple",
        "sequence",
        "train_test",
        "train_test_warped",
        "increasing_amplitude",
        "decreasing_amplitude",
        "volatile",
    ]
    assert list(data) == expected
    for df in data.values():
        assert list(df.columns) == ["serie", "event"]
        assert pd.api.types.is_numeric_dtype(df["serie"])
        assert df["event"].dtype == bool


def test_examples_changepoints_structure():
    data = datasets.examples_changepoints()
    expected = [
        "mean_shift",
        "sinusoidal",
        "incremental",
        "abrupt",
        "volatility",
        "increasing_amplitude",
        "multiregime",
    ]
    assert list(data) == expected
    for df in data.values():
        assert list(df.columns) == ["serie", "event"]


def test_anomalies_simple_matches_r():
    # Values extracted from the original R examples_anomalies$point_anomaly.
    simple = datasets.examples_anomalies()["point_anomaly"]
    assert simple.shape == (101, 2)
    assert simple["serie"].iloc[0] == 1.0
    assert abs(simple["serie"].iloc[1] - 0.9689124217106447) < 1e-12
    # The simple series carries a single injected anomaly.
    assert int(simple["event"].sum()) == 1


def test_changepoints_simple_matches_r():
    simple = datasets.examples_changepoints()["mean_shift"]
    assert simple.shape == (101, 2)
    assert simple["serie"].iloc[0] == 0.0
    assert simple["serie"].iloc[1] == 0.25
