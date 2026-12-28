"""Tests for clustering-based detectors (HanctKmeans and native DTW+DBA HanctDtw)."""
from __future__ import annotations

import numpy as np
import pytest

from pyharbinger import HanctDtw, HanctKmeans, datasets

ANOMALIES = datasets.examples_anomalies()
SIMPLE = ANOMALIES["point_anomaly"]["serie"].to_numpy()


def _events(detection):
    return (np.where(detection["event"].to_numpy())[0] + 1).tolist()


def _events0(detection):
    return detection.loc[detection["event"], "idx"].tolist()


def test_kmeans_default_centers():
    model = HanctKmeans(random_state=0).fit(SIMPLE)
    # ceil(log10(101)) = 3
    assert model.centers == 3


def test_kmeans_flags_anomaly_like_r():
    # Matches R hanct_kmeans on examples_anomalies$point_anomaly (anomaly at 50).
    det = HanctKmeans(random_state=0).fit(SIMPLE).detect(SIMPLE)
    assert _events(det) == [50]


def test_kmeans_reproducible_with_seed():
    a = _events(HanctKmeans(random_state=1).fit(SIMPLE).detect(SIMPLE))
    b = _events(HanctKmeans(random_state=1).fit(SIMPLE).detect(SIMPLE))
    assert a == b


def test_kmeans_discord_columns_for_seq_gt_1():
    det = HanctKmeans(seq=4, random_state=0).fit(SIMPLE).detect(SIMPLE)
    assert "seq" in det.columns and "seqlen" in det.columns
    # Any flagged subsequence is a discord, not an anomaly.
    assert (det["type"][det["event"]] == "discord").all()


def test_kmeans_warmup_not_flagged_for_seq_gt_1():
    det = HanctKmeans(seq=5, random_state=0).fit(SIMPLE).detect(SIMPLE)
    assert not det["event"].to_numpy()[:4].any()


# --- HanctDtw (native DTW + DBA, exact parity with R dtw_native.R) ----------

R_DTW_SEQ1 = {
    "point_anomaly": [49],
    "contextual": [],
    "trend": [],
    "multiple": [49],
    "sequence": [49],
    "train_test": [11, 37, 49, 89, 100],
    "train_test_warped": [11, 23, 37, 49],
    "increasing_amplitude": [878, 939, 971, 1000],
    "decreasing_amplitude": [209, 391],
}

R_DTW_SEQ4 = {
    "point_anomaly": [],
    "multiple": [69],
    "sequence": [51],
    "train_test_warped": [96],
    "increasing_amplitude": [709, 880, 940, 973],
    "decreasing_amplitude": [209, 394, 479],
}


@pytest.mark.parametrize("name", list(R_DTW_SEQ1))
def test_dtw_seq1_matches_r(name):
    serie = ANOMALIES[name]["serie"].to_numpy()
    det = HanctDtw(seq=1).fit(serie).detect(serie)
    assert _events0(det) == R_DTW_SEQ1[name]
    if det["event"].any():
        assert set(det.loc[det["event"], "type"]) == {"anomaly"}


@pytest.mark.parametrize("name", list(R_DTW_SEQ4))
def test_dtw_seq4_matches_r(name):
    serie = ANOMALIES[name]["serie"].to_numpy()
    det = HanctDtw(seq=4).fit(serie).detect(serie)
    assert _events0(det) == R_DTW_SEQ4[name]
    if det["event"].any():
        assert set(det.loc[det["event"], "type"]) == {"discord"}
        assert set(det.loc[det["event"], "seqlen"]) == {4}


def test_dtw_sakoe_chiba_window_and_na_handling():
    serie = SIMPLE.copy()
    serie[3] = np.nan
    det = HanctDtw(seq=4, window=1).fit(serie).detect(serie)
    assert len(det) == len(serie)
    assert not det.loc[3, "event"]


def test_dtw_validation_errors():
    with pytest.raises(ValueError, match="seq must be an integer >= 1"):
        HanctDtw(seq=0)
    with pytest.raises(ValueError, match="No data"):
        HanctDtw().detect(None)
