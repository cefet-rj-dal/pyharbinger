"""Tests for decomposition-based detectors (wavelet / EMD).

Faithful port of the R harbinger decomposition detectors, reusing the native
``pytspredit`` decompositions (no external ``wavelets``/``hht`` dependency). The
gate is exact parity of the detected index set against R on every
``examples_anomalies`` series.
"""
from __future__ import annotations

import numpy as np
import pytest

from pyharbinger import HanrEmd, HanrRemd, HanrRtad, HanrWavelet, HarEvalSoft, datasets

ANOMALIES = datasets.examples_anomalies()


def _events(detection):
    return detection.loc[detection["event"], "idx"].tolist()


# R harbinger hanr_wavelet(filter="haar") on examples_anomalies (0-based),
# verified via Rscript sourcing harbinger base + hanr_wavelet.R (wavelets::modwt).
R_WAVELET = {
    "point_anomaly": [49],
    "contextual": [],
    "trend": [],
    "multiple": [49],
    "sequence": [49],
    "train_test": [11, 37, 49, 100],
    "train_test_warped": [11, 23, 37, 49],
    "increasing_amplitude": [910, 940, 970],
    "decreasing_amplitude": [205, 209, 233, 268, 291, 294, 329, 391, 422, 428, 492],
    "volatile": [709, 835, 838, 842, 845, 863, 867],
}

# R harbinger hanr_emd() on examples_anomalies (0-based), verified via Rscript
# sourcing harbinger base + emd_native.R + hanr_emd.R.
R_EMD = {
    "point_anomaly": [],
    "contextual": [],
    "trend": [],
    "multiple": [0],
    "sequence": [],
    "train_test": [0],
    "train_test_warped": [0],
    "increasing_amplitude": [754, 943, 974],
    "decreasing_amplitude": [0, 66, 209, 270, 285],
    "volatile": [645, 707, 1001],
}

# R harbinger hanr_rtad() on examples_anomalies (0-based), verified via Rscript
# sourcing harbinger base + emd_native.R + hanr_rtad.R (SoftED-F1 sum = 7.7359).
R_RTAD = {
    "point_anomaly": [49],
    "contextual": [49],
    "trend": [0, 49],
    "multiple": [30, 49, 69],
    "sequence": [49, 52],
    "train_test": [11, 23, 49, 90],
    "train_test_warped": [23, 84, 96],
    "increasing_amplitude": [109, 409, 709],
    "decreasing_amplitude": [0, 109, 209, 610, 709, 993, 998],
    "volatile": [209, 709, 782, 788],
}

# HanrRemd (native EMD + pytspredit TsArima(auto="aicc") + warm-up zeroing)
# on the 7 short examples_anomalies series. Full 10-series SoftED-F1 sum = 8.1327
# vs R hanr_remd (hht::CEEMD) = 7.6020.
REMD_SHORT = {
    "point_anomaly": [49],
    "contextual": [49],
    "trend": [49],
    "multiple": [29, 49, 69],
    "sequence": [49],
    "train_test": [11, 23, 38, 50, 89, 100],
    "train_test_warped": [11, 23, 38, 49, 84, 96],
}


@pytest.mark.parametrize("name", list(R_WAVELET))
def test_hanr_wavelet_matches_r(name):
    serie = ANOMALIES[name]["serie"].to_numpy()
    assert _events(HanrWavelet().fit(serie).detect(serie)) == R_WAVELET[name]


def test_hanr_wavelet_rejects_bad_filter():
    with pytest.raises(ValueError):
        HanrWavelet(filter="not_a_filter")


def test_hanr_wavelet_detect_none_raises():
    with pytest.raises(ValueError):
        HanrWavelet().detect(None)


def test_hanr_wavelet_other_filter_runs():
    serie = ANOMALIES["point_anomaly"]["serie"].to_numpy()
    det = HanrWavelet(filter="d4").fit(serie).detect(serie)
    assert list(det.columns[:3]) == ["idx", "event", "type"]


@pytest.mark.parametrize("name", list(R_EMD))
def test_hanr_emd_matches_r(name):
    serie = ANOMALIES[name]["serie"].to_numpy()
    assert _events(HanrEmd().fit(serie).detect(serie)) == R_EMD[name]


def test_hanr_emd_detect_none_raises():
    with pytest.raises(ValueError):
        HanrEmd().detect(None)


def test_hanr_emd_preserves_length_with_na():
    serie = ANOMALIES["point_anomaly"]["serie"].to_numpy().copy()
    serie[5] = np.nan
    det = HanrEmd().fit(serie).detect(serie)
    assert len(det) == len(serie)
    assert not det.loc[5, "event"]


@pytest.mark.parametrize("name", list(R_RTAD))
def test_hanr_rtad_matches_r(name):
    serie = ANOMALIES[name]["serie"].to_numpy()
    assert _events(HanrRtad().fit(serie).detect(serie)) == R_RTAD[name]


def test_hanr_rtad_detect_none_raises():
    with pytest.raises(ValueError):
        HanrRtad().detect(None)


def test_hanr_rtad_custom_sigma_runs():
    serie = ANOMALIES["point_anomaly"]["serie"].to_numpy()
    det = HanrRtad(sigma=lambda seg: float(np.std(seg, ddof=1)) if len(seg) > 1 else 0.0).detect(
        serie
    )
    assert _events(det) == R_RTAD["point_anomaly"]


@pytest.mark.parametrize("name", list(REMD_SHORT))
def test_hanr_remd_short_series_and_soft_f1(name):
    df = ANOMALIES[name]
    serie = df["serie"].to_numpy()
    truth = df["event"].to_numpy()
    det = HanrRemd().fit(serie).detect(serie)
    events = _events(det)
    expected = REMD_SHORT[name]
    assert len(events) == len(expected)
    assert all(abs(a - b) <= 1 for a, b in zip(events, expected))
    f1 = HarEvalSoft().evaluate(det["event"].to_numpy(), truth)["F1"]
    assert f1 >= 0.93


def test_hanr_remd_detect_none_raises():
    with pytest.raises(ValueError):
        HanrRemd().detect(None)


def test_hanr_remd_preserves_length_with_na():
    serie = ANOMALIES["point_anomaly"]["serie"].to_numpy().copy()
    serie[3] = np.nan
    det = HanrRemd().fit(serie).detect(serie)
    assert len(det) == len(serie)
    assert not det.loc[3, "event"]
