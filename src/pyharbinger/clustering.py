"""Clustering-based anomaly/discord detectors (``HanctKmeans``, ``HanctDtw``).

* :class:`HanctKmeans` -- clusters sliding-window subsequences with k-means
  and flags windows far from their nearest centroid.
* :class:`HanctDtw` -- self-contained native Dynamic Time Warping (DTW)
  clustering with DTW Barycenter Averaging (DBA) centroids (Sakoe & Chiba 1978;
  Berndt & Clifford 1994; Petitjean, Ketterlin & Gançarski 2011).

With ``seq == 1`` isolated observations are labeled as ``"anomaly"``; with
``seq > 1`` subsequences are labeled as ``"discord"``.
"""
from __future__ import annotations

import numpy as np
from pytspredit import ts_data
from sklearn.cluster import KMeans

from .harbinger import Harbinger, as_series_array

__all__ = ["HanctDtw", "HanctKmeans"]


class HanctKmeans(Harbinger):
    """k-means distance-based anomaly (``seq == 1``) / discord (``seq > 1``) detector.

    Theory
    ------
    Embeds the series into sliding windows of length ``seq``, clusters them
    with k-means, and scores each window by Euclidean distance to its nearest
    centroid before applying the shared outlier filter.

    Parameters
    ----------
    seq:
        Subsequence (sliding-window) size.
    centers:
        Number of centroids. When ``None`` it defaults to ``ceil(log10(n))``.
    random_state:
        Seed for the k-means initialization.

    References
    ----------
    - MacQueen J (1967). Some methods for classification and analysis of
      multivariate observations. Proc. 5th Berkeley Symp. Math. Statist. Prob.,
      1:281-297.
    - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
      Series. Springer. doi:10.1007/978-3-031-75941-3

    Porting
    -------
    Mirrors ``hanct_kmeans.R``. Fidelity: stochastic (k-means initialization
    RNG differs between scikit-learn and R ``stats::kmeans``).
    """

    def __init__(self, seq: int = 1, centers: int | None = None, random_state: int | None = None):
        super().__init__()
        self.seq = seq
        self.centers = centers
        self.random_state = random_state
        self.centroids: np.ndarray | None = None

    def fit(self, serie, **kwargs) -> HanctKmeans:
        arr = as_series_array(serie)
        arr = arr[~np.isnan(arr)]
        centers = self.centers
        if centers is None:
            centers = int(np.ceil(np.log10(len(arr))))
        data = np.asarray(ts_data(arr, self.seq))
        km = KMeans(n_clusters=centers, n_init=1, random_state=self.random_state).fit(data)
        self.centers = centers
        self.centroids = km.cluster_centers_
        return self

    def detect(self, serie, **kwargs):
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)

        sx = np.asarray(ts_data(self.serie, self.seq))
        values = sx[:, -1]

        # Distance from each window to its nearest centroid.
        d2 = ((sx[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        res = np.sqrt(d2.min(axis=1))

        res = self.har_distance(res)
        outliers = self.har_outliers(res)
        selection = self.har_outliers_check(outliers, res, values)
        threshold = selection.threshold

        pad = self.seq - 1
        res = np.concatenate([np.zeros(pad), res])
        anomalies = np.concatenate([np.zeros(pad, dtype=bool), selection.mask])

        detection = self._restore_refs(anomalies=anomalies, res=res, threshold=threshold)

        if self.seq != 1:
            mask = detection["type"] == "anomaly"
            detection.loc[mask, "type"] = "discord"
            detection["seq"] = np.where(mask, self.seq, np.nan)
            detection["seqlen"] = np.where(mask, self.seq, np.nan)

        return detection


# --- Native DTW + DBA (HanctDtw) --------------------------------------------


def _dtw_cost_matrix(a: np.ndarray, b: np.ndarray, window: int | None = None) -> np.ndarray:
    """Squared-error DTW DP table with optional Sakoe-Chiba band (Sakoe & Chiba 1978)."""
    length = len(a)
    band = length if window is None else max(int(window), 0)
    dp = np.full((length + 1, length + 1), np.inf, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, length + 1):
        j_lo = max(1, i - band)
        j_hi = min(length, i + band)
        ai = a[i - 1]
        for j in range(j_lo, j_hi + 1):
            diff = ai - b[j - 1]
            dp[i, j] = diff * diff + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return dp


def _dtw_distance(a: np.ndarray, b: np.ndarray, window: int | None = None) -> float:
    """DTW distance between equal-length 1-D arrays (Sakoe & Chiba 1978)."""
    if len(a) == 1:
        return float(abs(a[0] - b[0]))
    dp = _dtw_cost_matrix(a, b, window=window)
    return float(np.sqrt(dp[-1, -1]))


def _dtw_path(a: np.ndarray, b: np.ndarray, window: int | None = None) -> list[tuple[int, int]]:
    """Optimal DTW warping path from ``(0, 0)`` to ``(L-1, L-1)``."""
    length = len(a)
    if length == 1:
        return [(0, 0)]
    dp = _dtw_cost_matrix(a, b, window=window)
    i, j = length, length
    path: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        diag = dp[i - 1, j - 1]
        up = dp[i - 1, j]
        left = dp[i, j - 1]
        if diag <= up and diag <= left:
            i -= 1
            j -= 1
        elif up <= left:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return path


def _dtw_dba_fit(
    data: np.ndarray,
    centers: int,
    window: int | None = None,
    max_iter: int = 20,
) -> np.ndarray:
    """Deterministic partitional DTW clustering with DBA centroids (Petitjean et al. 2011)."""
    n_win, seq = data.shape
    k = max(1, min(int(centers), n_win))

    # Deterministic quantile initialization on window means (identical in R & Python).
    order = np.argsort(data.mean(axis=1), kind="mergesort")
    if k == 1:
        init_pos = [n_win // 2]
    else:
        init_pos = [round(j * (n_win - 1) / (k - 1)) for j in range(k)]
    centroids = data[order[init_pos]].copy()

    labels = np.full(n_win, -1, dtype=int)
    for _ in range(max_iter):
        if seq == 1:
            dists = np.abs(data[:, 0:1] - centroids[:, 0][None, :])
        else:
            dists = np.empty((n_win, k), dtype=float)
            for i in range(n_win):
                xi = data[i]
                for c in range(k):
                    dists[i, c] = _dtw_distance(xi, centroids[c], window=window)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        for c in range(k):
            members = data[labels == c]
            if len(members) == 0:
                continue
            if seq == 1:
                centroids[c, 0] = float(np.mean(members[:, 0]))
            else:
                acc = np.zeros(seq, dtype=float)
                cnt = np.zeros(seq, dtype=float)
                ref = centroids[c]
                for x in members:
                    for ti, si in _dtw_path(ref, x, window=window):
                        acc[ti] += x[si]
                        cnt[ti] += 1.0
                centroids[c] = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), ref)

    return centroids


class HanctDtw(Harbinger):
    """DTW clustering-based anomaly (``seq == 1``) / discord (``seq > 1``) detector.

    Theory:
        Partitions sliding-window subsequences of length ``seq`` into
        ``centers`` clusters using Dynamic Time Warping (DTW) with optional
        Sakoe-Chiba warping band (Sakoe & Chiba 1978; Berndt & Clifford 1994)
        and DTW Barycenter Averaging (DBA) centroids (Petitjean, Ketterlin &
        Gançarski 2011). Each subsequence is scored by its DTW distance to the
        nearest centroid and thresholded through the shared Harbinger outlier
        pipeline.

    "++" adaptation:
        Uses true DTW distance in both ``fit`` and ``detect`` (the original R
        ``hanct_dtw`` fell back to Euclidean distance during ``detect``) and
        deterministic quantile initialization with DBA centroid updates so
        results are reproducible and identical across R and Python.

    References:
        - Sakoe H, Chiba S (1978). Dynamic programming algorithm optimization
          for spoken word recognition. IEEE Trans. ASSP, 26(1):43-49.
          doi:10.1109/TASSP.1978.1163055
        - Berndt DJ, Clifford J (1994). Using Dynamic Time Warping to Find
          Patterns in Time Series. KDD-94 Workshop, pp. 359-370.
        - Petitjean F, Ketterlin A, Gançarski P (2011). A global averaging
          method for dynamic time warping, with applications to clustering.
          Pattern Recognition, 44(3):678-693. doi:10.1016/j.patcog.2010.09.013
        - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in
          Time Series. Springer. doi:10.1007/978-3-031-75941-3

    Porting:
        Mirrors ``dtw_native.R`` / ``hanct_dtw.R``. Fidelity: exact vs native R
        backport (adapted ++ relative to legacy R ``dtwclust``).

    Parameters
    ----------
    seq:
        Subsequence (sliding-window) size (default 1).
    centers:
        Number of centroids. When ``None`` it defaults to ``ceil(log10(n))``.
    window:
        Optional Sakoe-Chiba warping band width. ``None`` allows full warping.
    max_iter:
        Maximum DTW-DBA clustering iterations (default 20).
    """

    def __init__(
        self,
        seq: int = 1,
        centers: int | None = None,
        window: int | None = None,
        max_iter: int = 20,
    ):
        super().__init__()
        if not (isinstance(seq, (int, np.integer)) and seq >= 1):
            raise ValueError("seq must be an integer >= 1")
        self.seq = int(seq)
        self.centers = centers
        self.window = window
        self.max_iter = int(max_iter)
        self.centroids: np.ndarray | None = None

    def fit(self, serie, **kwargs) -> HanctDtw:
        if serie is None:
            raise ValueError("No data was provided for computation")
        arr = as_series_array(serie)
        arr = arr[~np.isnan(arr)]
        centers = self.centers
        if centers is None:
            centers = max(1, int(np.ceil(np.log10(len(arr)))))
        data = np.asarray(ts_data(arr, self.seq), dtype=float)
        self.centers = int(centers)
        self.centroids = _dtw_dba_fit(
            data,
            centers=self.centers,
            window=self.window,
            max_iter=self.max_iter,
        )
        return self

    def detect(self, serie, **kwargs):
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)
        if self.centroids is None:
            self.fit(self.serie)

        sx = np.asarray(ts_data(self.serie, self.seq), dtype=float)
        values = sx[:, -1]

        if self.seq == 1:
            dists = np.abs(sx[:, 0:1] - self.centroids[:, 0][None, :])
            res = dists.min(axis=1)
        else:
            n_win = len(sx)
            k = len(self.centroids)
            res = np.empty(n_win, dtype=float)
            for i in range(n_win):
                xi = sx[i]
                best = np.inf
                for c in range(k):
                    best = min(best, _dtw_distance(xi, self.centroids[c], window=self.window))
                res[i] = best

        res = self.har_distance(res)
        outliers = self.har_outliers(res)
        selection = self.har_outliers_check(outliers, res, values)
        threshold = selection.threshold

        pad = self.seq - 1
        res = np.concatenate([np.zeros(pad, dtype=float), res])
        anomalies = np.concatenate([np.zeros(pad, dtype=bool), selection.mask])

        detection = self._restore_refs(anomalies=anomalies, res=res, threshold=threshold)

        if self.seq != 1:
            mask = detection["type"] == "anomaly"
            detection.loc[mask, "type"] = "discord"
            detection["seq"] = np.where(mask, self.seq, np.nan)
            detection["seqlen"] = np.where(mask, self.seq, np.nan)

        return detection
