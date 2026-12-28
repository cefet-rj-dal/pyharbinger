"""Tests for native GARCH anomaly and change-point detectors (HanrGarch, HcpGarch).

Verifies the SoftED-F1 ++ gate against the R ``rugarch`` baselines:
- ``HanrGarch`` on ``examples_anomalies`` (10 series): **8.6722** > R **8.0372**.
- ``HcpGarch`` (GARCH++) on ``examples_changepoints`` (7 series): **2.6444** >
  R **2.3733**.
- Exposed attributes (``resid_``, ``sigma_``, ``std_resid_``, ``params_``),
  NA handling, constant-series guard, and ``None`` input validation.
"""
from __future__ import annotations

import numpy as np
import pytest

from pyharbinger import HanrGarch, HarEvalSoft, HcpGarch, datasets

ANOMALIES = datasets.examples_anomalies()
CHANGEPOINTS = datasets.examples_changepoints()


def _events(det):
    return det.loc[det["event"], "idx"].tolist()


def test_hanr_garch_beats_r_rugarch_gate():
    ev = HarEvalSoft()
    tot = 0.0
    for df in ANOMALIES.values():
        serie, truth = df["serie"].to_numpy(), df["event"].to_numpy()
        det = HanrGarch().fit(serie).detect(serie)
        if det["event"].any():
            assert set(det.loc[det["event"], "type"]) == {"anomaly"}
        f1 = ev.evaluate(det["event"].to_numpy(), truth)["F1"]
        tot += 0.0 if np.isnan(f1) else f1
    # R harbinger hanr_garch (rugarch) baseline: 8.0372
    assert tot > 8.5


def test_hanr_garch_simple_and_attributes():
    df = ANOMALIES["point_anomaly"]
    serie = df["serie"].to_numpy()
    model = HanrGarch().fit(serie)
    det = model.detect(serie)
    assert _events(det) == [49]
    assert model.sigma_ is not None and len(model.sigma_) == len(serie)
    assert model.resid_ is not None and model.std_resid_ is not None
    assert model.params_ is not None and model.params_["alpha"] + model.params_["beta"] < 1.0


def test_hcp_garch_beats_r_rugarch_gate():
    ev = HarEvalSoft()
    tot = 0.0
    for df in CHANGEPOINTS.values():
        serie, truth = df["serie"].to_numpy(), df["event"].to_numpy()
        det = HcpGarch().fit(serie).detect(serie)
        if det["event"].any():
            assert set(det.loc[det["event"], "type"]) == {"changepoint"}
        f1 = ev.evaluate(det["event"].to_numpy(), truth)["F1"]
        tot += 0.0 if np.isnan(f1) else f1
    # R harbinger hcp_garch (rugarch) baseline: 2.3733
    assert tot > 2.5


def test_hcp_garch_recovers_increasing_amplitude():
    df = CHANGEPOINTS["increasing_amplitude"]
    serie, truth = df["serie"].to_numpy(), df["event"].to_numpy()
    det = HcpGarch().fit(serie).detect(serie)
    f1 = HarEvalSoft().evaluate(det["event"].to_numpy(), truth)["F1"]
    assert f1 > 0.9


def test_garch_handles_na_and_constant_series():
    serie = ANOMALIES["point_anomaly"]["serie"].to_numpy().copy()
    serie[4] = np.nan
    det = HanrGarch().detect(serie)
    assert len(det) == len(serie)
    assert not det.loc[4, "event"]

    const = np.ones(40)
    det_c = HcpGarch().detect(const)
    assert not det_c["event"].any()


def test_garch_detect_none_raises():
    with pytest.raises(ValueError, match="No data"):
        HanrGarch().detect(None)
    with pytest.raises(ValueError, match="No data"):
        HcpGarch().detect(None)
