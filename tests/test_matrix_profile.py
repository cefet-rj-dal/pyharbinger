"""Tests for native pure-NumPy Keogh++ Matrix Profile detectors (HmoMp, HdisMp).

Verifies:
- Canonical Keogh motif discovery (``HmoMp``) with Flatness Annotation Vector
  (Dau & Keogh 2017): recovers periodic motifs on ``examples_motifs$synthetic_motif``,
  suppresses flat/near-constant regions, and exposes ``mp_``/``mpi_``/``av_``.
- Canonical Keogh++ discord discovery (``HdisMp``) with Complexity Annotation
  Vector and adaptive Gaussian thresholding: beats R legacy ``tsmp`` on the
  ``examples_anomalies`` SoftED-F1 gate (Top-1 AV 5.0905 / Adaptive AV 4.9302
  vs legacy R ``tsmp`` 3.2610; exact match with native R ``mp_native.R``) and
  tags ``type == "discord"``.
- NA preservation, ``qtd`` enforcement, and input validation.
"""
from __future__ import annotations

import numpy as np
import pytest

from pyharbinger import HarEvalSoft, HdisMp, HmoMp, datasets

MOTIFS = datasets.examples_motifs()
ANOMALIES = datasets.examples_anomalies()


def _events(det):
    return det.loc[det["event"], "idx"].tolist()


def test_hmo_mp_keogh_simple_recovers_periodic_motif():
    df = MOTIFS["synthetic_motif"]
    serie = df["serie"].to_numpy()
    model = HmoMp(w=4, qtd=3, n_motifs=1, annotation=True).fit(serie)
    det = model.detect(serie)
    idx = _events(det)
    assert len(idx) >= 3
    # Periodic sine wave (period 25): consecutive occurrences are 25 steps apart.
    assert np.all(np.diff(idx) == 25)
    assert set(det.loc[det["event"], "type"]) == {"motif"}
    assert set(det.loc[det["event"], "seqlen"]) == {4}
    assert model.mp_ is not None and len(model.mp_) == len(serie) - 4 + 1
    assert model.mpi_ is not None and model.av_ is not None


def test_hmo_mp_suppresses_flat_region():
    t = np.linspace(0, 6 * np.pi, 90)
    pattern = np.sin(t)
    flat = np.zeros(30) + 1e-10 * np.sin(np.arange(30))
    serie = np.concatenate([flat, pattern])
    det = HmoMp(w=8, qtd=2, n_motifs=1, annotation=True).detect(serie)
    idx = _events(det)
    assert len(idx) >= 2
    assert all(i >= 25 for i in idx)


def test_hdis_mp_beats_legacy_r_gate_and_matches_native_r():
    ev = HarEvalSoft()
    tot_adapt = 0.0
    tot_top1 = 0.0
    for df in ANOMALIES.values():
        serie, truth = df["serie"].to_numpy(), df["event"].to_numpy()
        d_adapt = HdisMp(w=10, qtd=None, annotation=True).detect(serie)
        if d_adapt["event"].any():
            assert set(d_adapt.loc[d_adapt["event"], "type"]) == {"discord"}
        f1_a = ev.evaluate(d_adapt["event"].to_numpy(), truth)["F1"]
        tot_adapt += 0.0 if np.isnan(f1_a) else f1_a

        d_top1 = HdisMp(w=10, qtd=1, annotation=True).detect(serie)
        assert int(d_top1["event"].sum()) == 1
        assert set(d_top1.loc[d_top1["event"], "type"]) == {"discord"}
        f1_t = ev.evaluate(d_top1["event"].to_numpy(), truth)["F1"]
        tot_top1 += 0.0 if np.isnan(f1_t) else f1_t

    # Exact parity with native R mp_native.R (4.9302 / 5.0905) and beats legacy R tsmp (3.2610)
    assert tot_adapt == pytest.approx(4.9302, abs=1e-3)
    assert tot_top1 == pytest.approx(5.0905, abs=1e-3)


def test_hdis_mp_exposes_mp_and_respects_qtd():
    serie = ANOMALIES["point_anomaly"]["serie"].to_numpy()
    model = HdisMp(w=10, qtd=2, annotation=True).fit(serie)
    det = model.detect(serie)
    assert int(det["event"].sum()) == 2
    assert model.mp_ is not None and model.mpi_ is not None and model.av_ is not None


def test_mp_preserves_length_with_na():
    serie = MOTIFS["synthetic_motif"]["serie"].to_numpy().copy()
    serie[2] = np.nan
    det = HmoMp(w=4, qtd=2, n_motifs=1).detect(serie)
    assert len(det) == len(serie)
    assert not det.loc[2, "event"]


def test_mp_validation_errors():
    with pytest.raises(ValueError, match="mode must be one of"):
        HmoMp(w=4, mode="invalid")
    with pytest.raises(ValueError, match="qtd must be at least 2"):
        HmoMp(w=4, qtd=1)
    with pytest.raises(ValueError, match="qtd must be None or an integer >= 1"):
        HdisMp(w=4, qtd=0)
    with pytest.raises(ValueError, match="No data"):
        HmoMp(w=4).detect(None)
    with pytest.raises(ValueError, match="at least 4"):
        HmoMp(w=3).detect([1.0, 2.0, 3.0, 4.0, 5.0])
