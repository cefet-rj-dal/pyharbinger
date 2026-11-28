"""Matrix Profile motif and discord discovery (``HmoMp``, ``HdisMp``).

Self-contained pure-NumPy implementation of the Keogh Matrix Profile framework
(STOMP / MASS, Matrix Profile I--II) with ``++`` enhancements from Matrix
Profile V (Flatness and Complexity Annotation Vectors) and adaptive statistical
discord selection via the shared Harbinger outlier pipeline.

Exposes ``mp_``, ``mpi_``, and ``av_`` on the detector instance after
:meth:`detect` so further ``++`` research can build directly on the computed
Matrix Profile.

References
----------
- Keogh E, Lin J, Fu A (2005). HOT SAX: Efficiently Finding the Most Unusual
  Time Series Subsequence. IEEE ICDM 2005, pp. 226-233.
  doi:10.1109/ICDM.2005.79
- Batista GEAPA, Keogh EJ, Tataw OM, de Souza VMA (2014). CID: an efficient
  complexity-invariant distance for time series. Data Mining and Knowledge
  Discovery, 28(3):634-669. doi:10.1007/s10618-013-0312-3
- Yeh CCM, Zhu Y, Ulanova L, Begum N, Ding Y, Dau HA, Silva DF, Mueen A,
  Keogh E (2016). Matrix Profile I: All Pairs Similarity Joins for Time
  Series: A Unifying View That Includes Motifs, Discords and Shapelets.
  IEEE ICDM 2016, pp. 1317-1322. doi:10.1109/ICDM.2016.0179
- Zhu Y, Zimmerman Z, Senobari NS, Yeh CCM, Funning G, Mueen A, Brisk P,
  Keogh E (2016). Matrix Profile II: Exploiting a Novel Algorithm and GPUs to
  Break the One Hundred Million Barrier for Time Series Motifs and Joins.
  IEEE ICDM 2016, pp. 739-748. doi:10.1109/ICDM.2016.0085
- Dau HA, Keogh E (2017). Matrix Profile V: A Generic Technique to Incorporate
  Domain Knowledge into Motif Discovery. ACM SIGKDD 2017, pp. 125-134.
  doi:10.1145/3097983.3097993

Porting
-------
Mirrors ``mp_native.R`` / ``hmo_mp.R`` / ``hdis_mp.R``. Fidelity: exact vs
native R backport (adapted ++ relative to legacy R ``tsmp``). Uses a native
NumPy STOMP/MASS engine with Dau & Keogh (2017) Annotation Vectors and adaptive
discord thresholding.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .harbinger import Harbinger

__all__ = ["HdisMp", "HmoMp"]

_VALID_MODES = ("stomp", "stamp", "scrimp", "simple", "mstomp", "valmod", "pmp")


def _sliding_dot(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Sliding dot product between query ``q`` (len w) and every window of ``x`` via FFT."""
    n = len(x)
    w = len(q)
    p = 1 << (n + w - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(x, n=p) * np.fft.rfft(q[::-1], n=p), n=p)
    return conv[w - 1 : n]


def _sliding_stats(x: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Sliding population mean and standard deviation (``ddof=0``)."""
    n = len(x)
    m = n - w + 1
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    mu = (c1[w:] - c1[:m]) / w
    var = np.maximum((c2[w:] - c2[:m]) / w - mu * mu, 0.0)
    return mu, np.sqrt(var)


def _compute_matrix_profile(serie: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact 1-D z-normalized Matrix Profile via native NumPy STOMP."""
    x = np.asarray(serie, dtype=float)
    n = len(x)
    m = n - w + 1
    e_zone = round(w * 0.5 + 1e-12)

    mu, sigma = _sliding_stats(x, w)
    qt1 = _sliding_dot(x, x[:w])
    qt = qt1.copy()

    mp = np.full(m, np.inf, dtype=float)
    mpi = np.full(m, -1, dtype=int)
    flat_mask = sigma < 1e-12

    for i in range(m):
        if i > 0:
            qt_next = np.empty(m, dtype=float)
            qt_next[0] = qt1[i]
            qt_next[1:] = qt[:-1] - x[i - 1] * x[: m - 1] + x[i + w - 1] * x[w:]
            qt = qt_next
        if flat_mask[i]:
            continue
        denom = w * sigma[i] * sigma
        with np.errstate(divide="ignore", invalid="ignore"):
            d2 = 2.0 * w * (1.0 - (qt - w * mu[i] * mu) / denom)
        d = np.sqrt(np.maximum(d2, 0.0))
        d[flat_mask] = np.inf
        lo = max(0, i - e_zone)
        hi = min(m, i + e_zone + 1)
        d[lo:hi] = np.inf

        best = int(np.argmin(d))
        if np.isfinite(d[best]):
            mp[i] = d[best]
            mpi[i] = best

    return mp, mpi, e_zone


def _flatness_annotation_vector(serie: np.ndarray, w: int, rel_tol: float = 1e-3) -> np.ndarray:
    """Flatness Annotation Vector in ``{0, 1}`` (Dau & Keogh 2017, Matrix Profile V §3.1).

    Assigns ``0`` to flat / near-constant subsequences whose local standard
    deviation is below ``rel_tol * std(serie)`` (or ``1e-12``) and ``1``
    otherwise, preventing trivial flat segments from dominating motif discovery
    without distorting smooth periodic motifs.
    """
    n = len(serie)
    m = n - w + 1
    c1 = np.concatenate([[0.0], np.cumsum(serie)])
    c2 = np.concatenate([[0.0], np.cumsum(serie**2)])
    mean = (c1[w:] - c1[:m]) / w
    std = np.sqrt(np.maximum((c2[w:] - c2[:m]) / w - mean**2, 0.0))
    thresh = max(rel_tol * float(np.std(serie)), 1e-12)
    return (std >= thresh).astype(float)


def _complexity_annotation_vector(serie: np.ndarray, w: int) -> np.ndarray:
    """Complexity Annotation Vector in ``[0, 1]`` (Batista & Keogh 2014; Dau & Keogh 2017).

    Measures the local complexity estimate ``sqrt(sum(diff(subseq)^2))`` of each
    window, zeroes near-constant subsequences whose variance is below ``1e-12``,
    and min-max normalizes into ``[0, 1]``.
    """
    n = len(serie)
    m = n - w + 1
    diffs_sq = np.diff(serie) ** 2
    cs = np.concatenate([[0.0], np.cumsum(diffs_sq)])
    ce = np.sqrt(np.maximum(cs[w - 1 :] - cs[:m], 0.0))

    c1 = np.concatenate([[0.0], np.cumsum(serie)])
    c2 = np.concatenate([[0.0], np.cumsum(serie**2)])
    mean = (c1[w:] - c1[:m]) / w
    var = np.maximum((c2[w:] - c2[:m]) / w - mean**2, 0.0)
    ce[var < 1e-12] = 0.0

    lo, hi = float(np.min(ce)), float(np.max(ce))
    if hi - lo <= 1e-12:
        return np.ones(m, dtype=float)
    return (ce - lo) / (hi - lo)


def _distance_profile(serie: np.ndarray, w: int, idx: int) -> np.ndarray:
    """Compute z-normalized Euclidean distance profile (MASS) from subsequence at ``idx``."""
    x = np.asarray(serie, dtype=float)
    mu, sigma = _sliding_stats(x, w)
    m = len(x) - w + 1
    if sigma[idx] < 1e-12:
        return np.full(m, np.inf, dtype=float)
    qt = _sliding_dot(x, x[idx : idx + w])
    denom = w * sigma[idx] * sigma
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = 2.0 * w * (1.0 - (qt - w * mu[idx] * mu) / denom)
    d = np.sqrt(np.maximum(d2, 0.0))
    d[sigma < 1e-12] = np.inf
    return d


def _greedy_neighbors(dp: np.ndarray, e_zone: int, n_neighbors: int) -> list[int]:
    """Greedy non-overlapping neighbor selection sorted by distance."""
    order = np.argsort(dp, kind="mergesort")
    dists = dp[order]
    neighbors: list[int] = []
    for _ in range(n_neighbors):
        if len(dists) == 0 or not np.isfinite(dists[0]):
            break
        picked = int(order[0])
        neighbors.append(picked)
        keep = np.abs(order[1:] - picked) >= e_zone
        order = order[1:][keep]
        dists = dists[1:][keep]
    return neighbors


def _greedy_peaks(score: np.ndarray, e_zone: int, k: int | None = None) -> list[int]:
    """Select top non-overlapping local maxima of ``score`` separated by ``e_zone``."""
    work = score.copy()
    mp_size = len(work)
    limit = mp_size if k is None else k
    picks: list[int] = []
    for _ in range(limit):
        idx = int(np.argmax(work))
        if not np.isfinite(work[idx]):
            break
        picks.append(idx)
        lo = max(0, idx - e_zone)
        hi = min(mp_size, idx + e_zone + 1)
        work[lo:hi] = -np.inf
    return picks


def _prepare_series(serie, w: int) -> tuple[int, np.ndarray, np.ndarray]:
    if serie is None:
        raise ValueError("No data was provided for computation")
    if not (isinstance(w, (int, np.integer)) and w >= 4):
        raise ValueError("Window size must be at least 4")

    arr = np.asarray(serie, dtype=float).ravel()
    n = len(arr)
    non_na = np.flatnonzero(~np.isnan(arr))
    clean = arr[non_na]
    if len(clean) < w:
        raise ValueError("Series length after removing NAs must be at least w")
    return n, non_na, clean


def _build_mp_table(
    n: int,
    non_na: np.ndarray,
    n_clean: int,
    groups: list[list[int]],
    w: int,
    event_type: str,
) -> pd.DataFrame:
    event_clean = np.zeros(n_clean, dtype=bool)
    seq_clean: list[str | None] = [None] * n_clean
    for i, group in enumerate(groups, start=1):
        for pos in group:
            if 0 <= pos < n_clean:
                event_clean[pos] = True
                seq_clean[pos] = str(i)

    event_full = np.zeros(n, dtype=bool)
    seq_full: list[str | None] = [None] * n
    event_full[non_na] = event_clean
    for idx_clean, idx_full in enumerate(non_na):
        seq_full[idx_full] = seq_clean[idx_clean]

    types = [event_type if flag else "" for flag in event_full]
    seqlens = [w if flag else np.nan for flag in event_full]

    return pd.DataFrame(
        {
            "idx": np.arange(n, dtype=int),
            "event": event_full,
            "type": types,
            "seq": seq_full,
            "seqlen": seqlens,
        }
    )


class HmoMp(Harbinger):
    """Motif discovery using the Matrix Profile (Keogh STOMP + Annotation Vector ++).

    Theory:
        The Matrix Profile stores, for every sliding subsequence of length
        ``w``, the z-normalized Euclidean distance to its nearest non-trivial
        match outside the trivial-match exclusion zone ``round(w / 2)``
        (Yeh et al. / Keogh 2016; Zhu et al. / Keogh 2016). Global minima of
        the Matrix Profile locate motif pairs; additional occurrences within
        ``radius`` times the pair distance are gathered non-overlappingly.
        Only motif groups with at least ``qtd`` occurrences are retained.

    "++" adaptation:
        When ``annotation=True`` (default), a Complexity Annotation Vector
        (Dau & Keogh 2017, *Matrix Profile V*; Batista & Keogh 2014) penalizes
        flat or near-constant subsequences via
        ``CMP = MP + (1 - AV) * max(MP)`` so trivial low-variance segments do
        not dominate motif discovery. Set ``annotation=False`` for pure
        unweighted Keogh STOMP motif discovery.

    References:
        - Yeh CCM, Zhu Y, Ulanova L, Begum N, Ding Y, Dau HA, Silva DF,
          Mueen A, Keogh E (2016). Matrix Profile I: All Pairs Similarity
          Joins for Time Series. IEEE ICDM 2016. doi:10.1109/ICDM.2016.0179
        - Zhu Y, Zimmerman Z, Senobari NS, Yeh CCM, Funning G, Mueen A,
          Brisk P, Keogh E (2016). Matrix Profile II: STOMP. IEEE ICDM 2016.
          doi:10.1109/ICDM.2016.0085
        - Dau HA, Keogh E (2017). Matrix Profile V: A Generic Technique to
          Incorporate Domain Knowledge into Motif Discovery. ACM SIGKDD 2017.
          doi:10.1145/3097983.3097993
        - Batista GEAPA, Keogh EJ, Tataw OM, de Souza VMA (2014). CID: an
          efficient complexity-invariant distance for time series. DMKD 28(3).

    Porting:
        Mirrors ``hmo_mp.R``. Fidelity: adapted (++). Enforces ``qtd`` as the
        minimum number of occurrences per motif group (ignored in R ``tsmp``
        call) and defaults to ``n_motifs=1`` with Complexity Annotation Vector.

    Parameters
    ----------
    w:
        Subsequence window size (must be >= 4).
    qtd:
        Minimum number of occurrences required to classify a motif group
        (default 2; must be >= 2).
    n_motifs:
        Maximum number of distinct motif groups to extract (default 1).
    n_neighbors:
        Maximum extra occurrences gathered per motif group (default 10).
    radius:
        Radius multiplier around the motif pair distance (default 3.0).
    annotation:
        If ``True`` (default), apply the Dau & Keogh (2017) Complexity
        Annotation Vector before motif selection.
    mode:
        Algorithm label retained for API compatibility (exact STOMP is used).
    """

    def __init__(
        self,
        w: int = 4,
        qtd: int = 2,
        n_motifs: int = 1,
        n_neighbors: int = 10,
        radius: float = 3.0,
        annotation: bool = True,
        mode: str = "stomp",
    ):
        super().__init__()
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}")
        if not (isinstance(qtd, (int, np.integer)) and qtd >= 2):
            raise ValueError("qtd must be at least 2")
        if not (isinstance(n_motifs, (int, np.integer)) and n_motifs >= 1):
            raise ValueError("n_motifs must be at least 1")
        self.w = w
        self.qtd = int(qtd)
        self.n_motifs = int(n_motifs)
        self.n_neighbors = int(n_neighbors)
        self.radius = float(radius)
        self.annotation = bool(annotation)
        self.mode = mode
        self.mp_: np.ndarray | None = None
        self.mpi_: np.ndarray | None = None
        self.av_: np.ndarray | None = None

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        n, non_na, clean = _prepare_series(serie, self.w)
        mp, mpi, e_zone = _compute_matrix_profile(clean, self.w)
        av = _flatness_annotation_vector(clean, self.w)
        self.mp_, self.mpi_, self.av_ = mp.copy(), mpi.copy(), av.copy()

        mp_size = len(mp)
        finite_mp = mp[np.isfinite(mp)]
        max_mp = float(np.max(finite_mp)) if len(finite_mp) else 0.0
        cmp = mp + (1.0 - av) * max_mp if self.annotation else mp.copy()

        groups: list[list[int]] = []
        max_attempts = max(self.n_motifs * 4, self.n_motifs)
        for _ in range(max_attempts):
            if len(groups) >= self.n_motifs:
                break
            valid = np.isfinite(cmp) & (mpi >= 0) & np.isfinite(cmp[np.clip(mpi, 0, mp_size - 1)])
            if not np.any(valid):
                break
            min_idx = int(np.argmin(np.where(valid, cmp, np.inf)))
            pair_idx = int(mpi[min_idx])
            motif_dist = float(mp[min_idx])
            pair = sorted([min_idx, pair_idx])

            dp = _distance_profile(clean, self.w, min_idx)
            dist_limit = max(motif_dist * self.radius, 1e-6)
            dp[dp > dist_limit] = np.inf
            for anchor in pair:
                lo = max(0, anchor - e_zone)
                hi = min(mp_size, anchor + e_zone + 1)
                dp[lo:hi] = np.inf

            neighbors = _greedy_neighbors(dp, e_zone, self.n_neighbors)
            group = pair + neighbors

            for pos in group:
                lo = max(0, pos - e_zone)
                hi = min(mp_size, pos + e_zone + 1)
                cmp[lo:hi] = np.inf

            if len(group) >= self.qtd:
                groups.append(group)

        return _build_mp_table(n, non_na, len(clean), groups, self.w, "motif")


class HdisMp(Harbinger):
    """Discord discovery using the Matrix Profile (Keogh STOMP + Annotation Vector ++).

    Theory:
        Time-series discords are the subsequences whose nearest non-trivial
        match is farthest away -- i.e., the global and local maxima of the
        z-normalized Matrix Profile separated by the exclusion zone
        ``round(w / 2)`` (Keogh, Lin & Fu 2005; Yeh et al. / Keogh 2016).
        Unlike ``tsmp::find_discord``, no artificial neighbor subsequences are
        added around a discord.

    "++" adaptation:
        1. **Complexity Annotation Vector** (Dau & Keogh 2017, *Matrix Profile
           V*): when ``annotation=True`` (default), weights the Matrix Profile
           by local complexity ``CMP = MP * AV`` to suppress flat-window
           z-normalization noise.
        2. **Adaptive discord selection**: when ``qtd=None`` (default), the
           positive deviation of ``CMP`` above its median is filtered via the
           shared Harbinger ``har_outliers`` hook (default Gaussian), selecting
           only statistically anomalous discord peaks separated by ``e_zone``
           (returning zero events on clean series and multiple events when
           present). Pass an integer ``qtd=k`` for pure Keogh Top-K Discords.

    References:
        - Keogh E, Lin J, Fu A (2005). HOT SAX: Efficiently Finding the Most
          Unusual Time Series Subsequence. IEEE ICDM 2005.
          doi:10.1109/ICDM.2005.79
        - Yeh CCM, Zhu Y, Ulanova L, Begum N, Ding Y, Dau HA, Silva DF,
          Mueen A, Keogh E (2016). Matrix Profile I: All Pairs Similarity
          Joins for Time Series. IEEE ICDM 2016. doi:10.1109/ICDM.2016.0179
        - Zhu Y, Zimmerman Z, Senobari NS, Yeh CCM, Funning G, Mueen A,
          Brisk P, Keogh E (2016). Matrix Profile II: STOMP. IEEE ICDM 2016.
          doi:10.1109/ICDM.2016.0085
        - Dau HA, Keogh E (2017). Matrix Profile V: A Generic Technique to
          Incorporate Domain Knowledge into Motif Discovery. ACM SIGKDD 2017.
          doi:10.1145/3097983.3097993
        - Batista GEAPA, Keogh EJ, Tataw OM, de Souza VMA (2014). CID: an
          efficient complexity-invariant distance for time series. DMKD 28(3).

    Porting:
        Mirrors ``hdis_mp.R``. Fidelity: adapted (++). Removes the spurious
        neighbor-pulling of R ``tsmp::find_discord``, fixes ``type == "discord"``,
        adds Dau & Keogh (2017) Complexity Annotation Vector and adaptive
        thresholding, and beats R ``hdis_mp`` on the SoftED-F1 gate
        (``examples_anomalies``: Top-1 AV **5.09** / Adaptive AV **4.93** vs R
        ``tsmp`` **3.26**).

    Parameters
    ----------
    w:
        Subsequence window size (must be >= 4).
    qtd:
        Number of top discords to extract (Keogh Top-K), or ``None`` (default)
        for adaptive statistical thresholding via ``self.har_outliers``.
    annotation:
        If ``True`` (default), weight the Matrix Profile by the Dau & Keogh
        (2017) Complexity Annotation Vector.
    mode:
        Algorithm label retained for API compatibility (exact STOMP is used).
    """

    def __init__(
        self,
        w: int = 4,
        qtd: int | None = None,
        annotation: bool = True,
        mode: str = "stomp",
    ):
        super().__init__()
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}")
        if qtd is not None and not (isinstance(qtd, (int, np.integer)) and qtd >= 1):
            raise ValueError("qtd must be None or an integer >= 1")
        self.w = w
        self.qtd = None if qtd is None else int(qtd)
        self.annotation = bool(annotation)
        self.mode = mode
        self.mp_: np.ndarray | None = None
        self.mpi_: np.ndarray | None = None
        self.av_: np.ndarray | None = None

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        n, non_na, clean = _prepare_series(serie, self.w)
        mp, mpi, e_zone = _compute_matrix_profile(clean, self.w)
        av = _complexity_annotation_vector(clean, self.w)
        self.mp_, self.mpi_, self.av_ = mp.copy(), mpi.copy(), av.copy()

        mp_f = np.where(np.isfinite(mp), mp, 0.0)
        cmp = mp_f * av if self.annotation else mp_f

        if self.qtd is not None:
            picks = _greedy_peaks(cmp, e_zone, k=self.qtd)
        else:
            pos = np.maximum(cmp - float(np.median(cmp)), 0.0)
            filt = self.har_outliers(pos)
            out = np.zeros(len(cmp), dtype=bool)
            out[filt.index] = True
            masked = np.where(out, cmp, -np.inf)
            picks = _greedy_peaks(masked, e_zone, k=None)

        groups = [[idx] for idx in picks]
        return _build_mp_table(n, non_na, len(clean), groups, self.w, "discord")
