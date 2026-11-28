"""Tests for Keogh++ Matrix Profile motif/discord detectors (HmoMp, HdisMp).

Verifies:
- Canonical Keogh motif discovery (``HmoMp``) with Flatness Annotation Vector
  (Dau & Keogh 2017): recovers exact ground-truth motifs on
  ``examples_motifs$simple`` (SoftED-F1 = 1.00 vs R 0.43), suppresses flat
  regions, and reproduces R ``tsmp`` when ``n_motifs=3, annotation=False``.
- Canonical Keogh++ discord discovery (``HdisMp``) with Complexity Annotation
  Vector and adaptive Gaussian thresholding: beats R ``hdis_mp`` (``tsmp``) on
  the ``examples_anomalies`` SoftED-F1 gate (Top-1 AV 5.09 / Adaptive AV 4.93
  vs R 3.26) and tags ``type == "discord"``.
- Lazy import actionable ``ImportError``, NA preservation, ``mp_``/``mpi_``/
  ``av_`` attributes, and input validation.
"""
from __future__ import annotations

import builtins

import numpy as np
import pytest

from pyharbinger import HarEvalSoft, HdisMp, HmoMp, datasets

MOTIFS = datasets.examples_motifs()
ANOMALIES = datasets.examples_anomalies()


def _events(det):
    return det.loc[det["event"], "idx"].tolist()


def test_hmo_mp_keogh_simple_exact_truth():
    pytest.importorskip("stumpy")
    df = MOTIFS["simple"]
    serie, truth = df["serie"].to_numpy(), df["event"].to_numpy()
    model = HmoMp(w=4, qtd=3, n_motifs=1, annotation=True).fit(serie)
    det = model.detect(serie)
    assert _events(det) == [24, 49, 74]
    assert set(det.loc[det["event"], "type"]) == {"motif"}
    assert set(det.loc[det["event"], "seqlen"]) == {4}
    assert HarEvalSoft().evaluate(det["event"].to_numpy(), truth)["F1"] == pytest.approx(1.0)
    assert model.mp_ is not None and len(model.mp_) == len(serie) - 4 + 1
    assert model.mpi_ is not None and model.av_ is not None


def test_hmo_mp_pure_reproduces_r_tsmp_on_simple():
    pytest.importorskip("stumpy")
    serie = MOTIFS["simple"]["serie"].to_numpy()
    det = HmoMp(w=4, qtd=2, n_motifs=3, annotation=False).detect(serie)
    assert _events(det) == [5, 18, 24, 30, 43, 49, 55, 68, 74, 80, 93]


def test_hmo_mp_suppresses_flat_region():
    pytest.importorskip("stumpy")
    t = np.linspace(0, 6 * np.pi, 90)
    pattern = np.sin(t)
    # Insert a flat constant segment with tiny float jitter; without flatness AV
    # it would produce a near-zero z-norm match.
    flat = np.zeros(30) + 1e-10 * np.sin(np.arange(30))
    serie = np.concatenate([flat, pattern])
    det = HmoMp(w=8, qtd=2, n_motifs=1, annotation=True).detect(serie)
    idx = _events(det)
    assert len(idx) >= 2
    assert all(i >= 25 for i in idx)


def test_hdis_mp_beats_r_gate_on_examples_anomalies():
    pytest.importorskip("stumpy")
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

    # R harbinger hdis_mp (tsmp) baseline on examples_anomalies (w=10): 3.2610
    assert tot_adapt > 4.5
    assert tot_top1 > 5.0


def test_hdis_mp_exposes_mp_and_respects_qtd():
    pytest.importorskip("stumpy")
    serie = ANOMALIES["simple"]["serie"].to_numpy()
    model = HdisMp(w=10, qtd=2, annotation=True).fit(serie)
    det = model.detect(serie)
    assert int(det["event"].sum()) == 2
    assert model.mp_ is not None and model.mpi_ is not None and model.av_ is not None


def test_mp_preserves_length_with_na():
    pytest.importorskip("stumpy")
    serie = MOTIFS["simple"]["serie"].to_numpy().copy()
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


def test_mp_missing_stumpy_raises_actionable_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "stumpy" or name.startswith("stumpy."):
            raise ImportError("No module named 'stumpy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    serie = MOTIFS["simple"]["serie"].to_numpy()
    with pytest.raises(ImportError, match=r"pyharbinger\[motif\]"):
        HmoMp(w=4).detect(serie)
