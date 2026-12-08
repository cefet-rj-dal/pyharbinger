"""Decomposition-based anomaly detectors (wavelet / EMD).

Python port of the R harbinger decomposition detectors. Reuses the native
multiresolution (MODWT) and empirical-mode decompositions (EMD) implemented in
``pytspredit``.

Provides :class:`HanrWavelet` (MODWT), :class:`HanrEmd` (EMD),
:class:`HanrRemd` (REMD -- EMD + ARIMA), and :class:`HanrRtad` (Resilient
Transformation Anomaly Detector).

References
----------
- Mallat S (1989). A theory for multiresolution signal decomposition: the
  wavelet representation. IEEE TPAMI 11(7):674-693.
- Huang NE et al. (1998). The empirical mode decomposition and the Hilbert
  spectrum for nonlinear and non-stationary time series analysis. Proc. R. Soc. A.
- Souza J, Paixão E, Fraga F, Baroni L, Alves RFS, Belloze K, Dos Santos J,
  Bezerra E, Porto F, Ogasawara E (2024). REMD: A Novel Hybrid Anomaly Detection
  Method Based on EMD and ARIMA. IJCNN 2024. doi:10.1109/IJCNN60899.2024.10651192
- Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
  Series. 1st ed. Cham: Springer Nature Switzerland.
  doi:10.1007/978-3-031-75941-3

Porting
-------
Mirrors ``hanr_wavelet.R`` / ``hanr_emd.R`` / ``hanr_remd.R`` / ``hanr_rtad.R``.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from pydaltoolbox import FitCurvatureMax, FitCurvatureMin
from pytspredit import TsArima, ts_data
from pytspredit import emd as _emd
from pytspredit import wavelet as _wavelet

from .harbinger import Harbinger
from .utils import (
    har_candidate_selection_highgroup,
    har_deviation_l1,
    har_filter_ratio,
)

__all__ = ["HanrEmd", "HanrRemd", "HanrRtad", "HanrWavelet"]


def _imf_roughness(x: np.ndarray) -> float:
    """Mean squared curvature of the normalized first difference (R ``fc_rug``)."""
    fd = np.diff(x)
    sd = np.std(fd, ddof=1)
    if sd == 0.0:
        return 0.0
    nfd = (fd - fd.mean()) / sd
    return float(np.mean((np.diff(nfd) ** 2) / 4))


def _rolling_sigma(
    x: np.ndarray,
    window: int,
    sigma: Callable[[np.ndarray], float] | None = None,
) -> np.ndarray:
    """Centered partial rolling dispersion (mirrors R ``zoo::rollapply(..., partial=TRUE)``)."""
    n = len(x)
    lo, hi = (window - 1) // 2, window // 2
    out = np.empty(n, dtype=float)
    for i in range(n):
        seg = x[max(0, i - lo) : min(n, i + hi + 1)]
        if sigma is None:
            out[i] = float(np.std(seg, ddof=1)) if len(seg) > 1 else 0.0
        else:
            out[i] = float(sigma(seg))
    return out


def _emd_decompose(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run native deterministic EMD and return ``(imfs, residue)``."""
    modes = _emd.emd(values)
    return modes[:-1], modes[-1]


class HanrWavelet(Harbinger):
    """Anomaly detector using a wavelet (MODWT) multiresolution decomposition.

    The series is decomposed with the MODWT and the detail bands are summed into
    a magnitude signal; large deviations of that signal are flagged. Reuses the
    ``pytspredit`` MODWT decomposition.

    Parameters
    ----------
    filter:
        Wavelet filter: ``"haar"`` (default), ``"d4"``, ``"la8"``, ``"bl14"``,
        or ``"c6"``.
    n_levels:
        Number of decomposition levels. ``None`` uses ``floor(log2(n))``,
        matching R ``wavelets::modwt``.

    References
    ----------
    - Mallat S (1989). A theory for multiresolution signal decomposition: the
      wavelet representation. IEEE TPAMI 11(7):674-693.
    - Percival DB, Walden AT (2000). Wavelet Methods for Time Series Analysis.
      Cambridge University Press.
    - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
      Series. 1st ed. Cham: Springer Nature Switzerland.
      doi:10.1007/978-3-031-75941-3

    Porting
    -------
    Mirrors ``hanr_wavelet.R``. Fidelity: exact.
    """

    def __init__(self, filter: str = "haar", n_levels: int | None = None):
        super().__init__()
        if filter not in _wavelet.modwt_filters():
            raise ValueError(f"filter must be one of {_wavelet.modwt_filters()}")
        self.filter = filter
        self.n_levels = n_levels

    def detect(self, serie, **kwargs):
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)
        values = self.serie

        levels = self.n_levels if self.n_levels is not None else math.floor(math.log2(len(values)))
        details, _smooth = _wavelet.modwt(values, self.filter, levels)
        w_component = np.sum(np.column_stack(details), axis=1)

        res = self.har_distance(w_component)
        outliers = self.har_outliers(res)
        selection = self.har_outliers_check(outliers, res, values)

        return self._restore_refs(anomalies=selection.mask, res=res, threshold=selection.threshold)


class HanrEmd(Harbinger):
    """Anomaly detector using Empirical Mode Decomposition (EMD).

    Theory:
        Empirical Mode Decomposition adaptively decomposes a non-linear,
        non-stationary series into intrinsic mode functions (IMFs) ordered from
        highest to lowest local frequency, plus a monotone residual trend.
        The first (highest-frequency) IMF captures transient spikes and sharp
        irregularities; large deviations of that component are flagged as
        anomalies using the shared Harbinger distance and outlier hooks.

    References:
        - Huang NE, Shen Z, Long SR, Wu MC, Shih HH, Zheng Q, Yen N-C, Tung CC,
          Liu HH (1998). The empirical mode decomposition and the Hilbert
          spectrum for nonlinear and non-stationary time series analysis.
          Proc. R. Soc. Lond. A, 454(1971):903-995.

    Porting:
        Mirrors ``hanr_emd.R``. Fidelity: exact (both R and Python use the
        shared native deterministic EMD; identical detected index sets on
        ``examples_anomalies``).

    Parameters
    ----------
    noise:
        Noise amplitude retained for API compatibility with R ``hanr_emd``.
    trials:
        Number of trials retained for API compatibility with R ``hanr_emd``.
    """

    def __init__(self, noise: float = 0.1, trials: int = 5):
        super().__init__()
        self.noise = noise
        self.trials = trials
        self.har_outliers_check = har_candidate_selection_highgroup
        self.model: dict | None = None

    def detect(self, serie, **kwargs):
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)
        values = self.serie

        imfs, residue = _emd_decompose(values)
        self.model = {
            "imf": imfs.T,
            "residue": residue,
            "nimf": len(imfs),
            "original_signal": values,
        }

        sum_high_freq = imfs[0]
        res = self.har_distance(sum_high_freq)
        outliers = self.har_outliers(res)
        selection = self.har_outliers_check(outliers, res, values)

        return self._restore_refs(anomalies=selection.mask, res=res, threshold=selection.threshold)


class HanrRemd(HanrEmd):
    """Hybrid anomaly detector combining EMD and ARIMA (REMD).

    Theory:
        REMD decomposes the series into intrinsic mode functions via EMD,
        computes the roughness (mean squared curvature of the normalized first
        difference) of each IMF, and locates the minimum-curvature elbow of
        the cumulative roughness curve to select the high-frequency IMF block.
        An ARIMA model is fitted to the reconstructed high-frequency signal,
        and large L1 residuals filtered by the ratio criterion are flagged as
        anomalies.

    References:
        - Souza J, Paixão E, Fraga F, Baroni L, Alves RFS, Belloze K,
          Dos Santos J, Bezerra E, Porto F, Ogasawara E (2024). REMD: A Novel
          Hybrid Anomaly Detection Method Based on EMD and ARIMA. Proceedings
          of the International Joint Conference on Neural Networks (IJCNN),
          2024. doi:10.1109/IJCNN60899.2024.10651192
        - Huang NE et al. (1998). The empirical mode decomposition and the
          Hilbert spectrum for nonlinear and non-stationary time series
          analysis. Proc. R. Soc. Lond. A, 454(1971):903-995.

    Porting:
        Mirrors ``hanr_remd.R``. Fidelity: adapted (uses the shared native
        deterministic EMD and ``pytspredit.TsArima`` with ``auto="aicc"``).

    Parameters
    ----------
    noise:
        Noise amplitude retained for API compatibility with R ``hanr_remd``.
    trials:
        Number of trials retained for API compatibility with R ``hanr_remd``.
    auto:
        Order-selection mode forwarded to :class:`pytspredit.TsArima`
        (``"aicc"`` default, or ``"cv"``).
    """

    def __init__(self, noise: float = 0.1, trials: int = 5, auto: str = "aicc"):
        super().__init__(noise=noise, trials=trials)
        self.auto = auto
        self.har_distance = har_deviation_l1
        self.har_outliers = har_filter_ratio

    def detect(self, serie, **kwargs):
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)
        values = self.serie
        self.sw_size = len(values)

        imfs, residue = _emd_decompose(values)
        nimf = len(imfs)
        self.model = {
            "imf": imfs.T,
            "residue": residue,
            "nimf": nimf,
            "original_signal": values,
        }

        vec = np.array([_imf_roughness(imfs[k]) for k in range(nimf)], dtype=float)
        vec = np.cumsum(vec)

        div = int(FitCurvatureMin().transform(vec)["x"].iloc[0])
        div = max(1, min(div, nimf))
        sum_high_freq = np.sum(imfs[:div], axis=0)

        ts = ts_data(sum_high_freq, 1)
        arima = TsArima(auto=self.auto).fit(ts)
        adjust = np.asarray(arima.predict(ts), dtype=float).ravel()

        resid = adjust - sum_high_freq
        warm = min(max(arima.p, arima.d + 1, arima.q), len(resid))
        resid[:warm] = 0.0

        res = self.har_distance(resid)
        outliers = self.har_outliers(res)
        selection = self.har_outliers_check(outliers, res, values)

        mask = np.asarray(selection.mask, dtype=bool).copy()
        mask[:warm] = False

        return self._restore_refs(anomalies=mask, res=res, threshold=selection.threshold)


class HanrRtad(Harbinger):
    """Resilient Transformation Anomaly Detector (RTAD).

    Theory:
        RTAD decomposes the series with EMD and selects the high-frequency
        block of IMFs via maximum curvature of the IMF roughness profile (or
        the full detrended signal when fewer than 4 IMFs are extracted). The
        reconstructed signal is first-differenced and normalized by the local
        dispersion (centered partial rolling standard deviation) of the
        detrended series, yielding a scale-resilient score fed into the
        standard Harbinger outlier pipeline.

    References:
        - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in
          Time Series. 1st ed. Cham: Springer Nature Switzerland.
          doi:10.1007/978-3-031-75941-3
        - Huang NE et al. (1998). The empirical mode decomposition and the
          Hilbert spectrum for nonlinear and non-stationary time series
          analysis. Proc. R. Soc. Lond. A, 454(1971):903-995.

    Porting:
        Mirrors ``hanr_rtad.R``. Fidelity: exact (both R and Python use the
        shared native deterministic EMD; identical detected index sets on
        ``examples_anomalies``).

    Parameters
    ----------
    sw_size:
        Sliding window size for local dispersion normalization (default 30).
    noise:
        Noise amplitude retained for API compatibility with R ``hanr_rtad``.
    trials:
        Number of trials retained for API compatibility with R ``hanr_rtad``.
    sigma:
        Callable computing local dispersion on each window, or ``None``
        (default) to use the sample standard deviation (``ddof=1``).
    """

    def __init__(
        self,
        sw_size: int = 30,
        noise: float = 0.001,
        trials: int = 5,
        sigma: Callable[[np.ndarray], float] | None = None,
    ):
        super().__init__()
        self.sw_size = sw_size
        self.noise = noise
        self.trials = trials
        self.sigma = sigma

    def detect(self, serie, **kwargs):
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)
        values = self.serie

        imfs, residue = _emd_decompose(values)
        nimf = len(imfs)

        if nimf < 4:
            soma_an = values - residue
        else:
            vec = np.array([_imf_roughness(imfs[k]) for k in range(nimf)], dtype=float)
            div = int(FitCurvatureMax().transform(vec)["x"].iloc[0])
            div = max(1, min(div, nimf))
            soma_an = np.sum(imfs[:div], axis=0)

        diff_soma = np.empty(len(soma_an), dtype=float)
        if len(soma_an) > 1:
            diff_soma[1:] = np.diff(soma_an)
            diff_soma[0] = diff_soma[1]
        else:
            diff_soma[:] = 0.0

        d_serie = values if len(residue) == 0 else values - residue
        dm = _rolling_sigma(d_serie, self.sw_size, self.sigma)
        rtad_transform = diff_soma / dm

        res = self.har_distance(rtad_transform)
        outliers = self.har_outliers(res)
        selection = self.har_outliers_check(outliers, res, values)

        return self._restore_refs(anomalies=selection.mask, res=res, threshold=selection.threshold)
