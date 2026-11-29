"""Native pure-NumPy offline change-point segmentation (AMOC, BinSeg, PELT).

Self-contained implementation of the three classic offline segmentation
algorithms using O(1) prefix-sum segment costs:

* **Gaussian mean+variance cost** (``cost="meanvar"``):
  ``C(s, e) = m * (log(max(var(s:e), eps)) + 1)``, twice the profile negative
  Gaussian log-likelihood up to an additive constant, with minimum segment
  length ``min_size >= 2``.
* **Gaussian mean-shift cost** (``cost="mean"``):
  ``C(s, e) = sum((x_i - mean(s:e))^2)``, the segment sum of squared errors,
  with minimum segment length ``min_size >= 1``.

Algorithms
----------
* :func:`cpt_amoc` -- At Most One Change (Hinkley, 1970): exact O(n) single-split
  scan.
* :func:`cpt_binseg` -- Binary Segmentation (Scott & Knott, 1974; Vostrikova,
  1981): greedy recursive splitting up to ``Q`` breaks with optional penalty
  threshold.
* :func:`cpt_pelt` -- Pruned Exact Linear Time (Killick, Fearnhead & Eckley,
  2012): exact dynamic programming with inequality-based pruning (``K = 0`` for
  superadditive Gaussian negative log-likelihood). Defaults to the conservative
  Liu-Wu-Zidek (LWZ) penalty ``2 * 0.299 * 3 * (log n)^2.1`` (Liu, Wu & Zidek,
  1997) with ``min_size = 5`` to prevent over-segmentation on smooth trends.

References
----------
- Hinkley DV (1970). Inference about the change-point in a sequence of random
  variables. Biometrika, 57(1):1-17. doi:10.1093/biomet/57.1.1
- Scott AJ, Knott M (1974). A cluster analysis method for grouping means in the
  analysis of variance. Biometrics, 30(3):507-512.
- Vostrikova L (1981). Detecting "disorder" in multidimensional random
  processes. Soviet Mathematics Doklady, 24:55-59.
- Liu J, Wu S, Zidek JV (1997). On segmented multivariate regression. Statistica
  Sinica, 7(2):497-525.
- Killick R, Fearnhead P, Eckley IA (2012). Optimal detection of changepoints
  with a linear computational cost. Journal of the American Statistical
  Association, 107(500):1590-1598. doi:10.1080/01621459.2012.737745
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["cpt_amoc", "cpt_binseg", "cpt_pelt"]

_EPS_VAR = 1e-10
_TIE_TOL = 1e-12


def _prefix_sums(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centered prefix sums ``(c1, c2)`` for numerically stable O(1) segment costs."""
    xc = np.asarray(x, dtype=float)
    xc = xc - float(np.mean(xc))
    c1 = np.empty(len(xc) + 1, dtype=float)
    c2 = np.empty(len(xc) + 1, dtype=float)
    c1[0] = 0.0
    c2[0] = 0.0
    np.cumsum(xc, out=c1[1:])
    np.cumsum(xc * xc, out=c2[1:])
    return c1, c2


def _seg_cost_meanvar(c1: np.ndarray, c2: np.ndarray, s: int, e: int) -> float:
    m = e - s
    ss = (c2[e] - c2[s]) - (c1[e] - c1[s]) ** 2 / m
    var = max(ss / m, _EPS_VAR)
    return m * (math.log(var) + 1.0)


def _seg_cost_mean(c1: np.ndarray, c2: np.ndarray, s: int, e: int) -> float:
    m = e - s
    ss = (c2[e] - c2[s]) - (c1[e] - c1[s]) ** 2 / m
    return max(ss, 0.0)


def _lwz_penalty(n: int, n_params: int = 3) -> float:
    """Liu-Wu-Zidek (1997) penalty for ``n_params`` per change point."""
    log_n = math.log(max(n, 2))
    return 2.0 * 0.299 * n_params * (log_n ** 2.1)


def cpt_amoc(
    x: np.ndarray,
    *,
    cost: str = "meanvar",
    min_size: int = 2,
    penalty: float | None = None,
) -> list[int]:
    """At Most One Change: return ``[tau]`` (1-based exclusive end) or ``[]``."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n < 2 * min_size:
        return []
    c1, c2 = _prefix_sums(arr)
    cfn = _seg_cost_meanvar if cost == "meanvar" else _seg_cost_mean
    base = cfn(c1, c2, 0, n)
    best_tau = -1
    best_cost = float("inf")
    for tau in range(min_size, n - min_size + 1):
        val = cfn(c1, c2, 0, tau) + cfn(c1, c2, tau, n)
        if val < best_cost - _TIE_TOL:
            best_cost = val
            best_tau = tau
    if best_tau < 0:
        return []
    if penalty is not None and (base - best_cost) <= penalty:
        return []
    return [best_tau]


def cpt_binseg(
    x: np.ndarray,
    *,
    Q: int = 2,
    cost: str = "meanvar",
    min_size: int = 2,
    penalty: float | None = None,
) -> list[int]:
    """Binary Segmentation: return sorted exclusive segment-end indices."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n < 2 * min_size or Q <= 0:
        return []
    c1, c2 = _prefix_sums(arr)
    cfn = _seg_cost_meanvar if cost == "meanvar" else _seg_cost_mean
    segments: list[tuple[int, int]] = [(0, n)]
    cpts: list[int] = []
    for _ in range(Q):
        best_gain = -float("inf")
        best_tau = -1
        best_seg_idx = -1
        for seg_idx, (s, e) in enumerate(segments):
            if e - s < 2 * min_size:
                continue
            base = cfn(c1, c2, s, e)
            for tau in range(s + min_size, e - min_size + 1):
                gain = base - (cfn(c1, c2, s, tau) + cfn(c1, c2, tau, e))
                if gain > best_gain + _TIE_TOL:
                    best_gain = gain
                    best_tau = tau
                    best_seg_idx = seg_idx
        if best_tau < 0:
            break
        if penalty is not None and best_gain <= penalty:
            break
        s, e = segments.pop(best_seg_idx)
        segments.append((s, best_tau))
        segments.append((best_tau, e))
        cpts.append(best_tau)
    return sorted(cpts)


def cpt_pelt(
    x: np.ndarray,
    *,
    cost: str = "meanvar",
    min_size: int = 5,
    penalty: float | None = None,
) -> list[int]:
    """Pruned Exact Linear Time (PELT): return sorted exclusive segment-end indices."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n < 2 * min_size:
        return []
    c1, c2 = _prefix_sums(arr)
    cfn = _seg_cost_meanvar if cost == "meanvar" else _seg_cost_mean
    pen = _lwz_penalty(n) if penalty is None else float(penalty)

    F = np.full(n + 1, np.inf, dtype=float)
    prev = np.full(n + 1, -1, dtype=int)
    F[0] = -pen
    candidates: list[int] = [0]

    for t in range(min_size, n + 1):
        best_val = float("inf")
        best_s = -1
        evaluated: list[tuple[int, float | None]] = []
        for s in candidates:
            if t - s >= min_size:
                fc = F[s] + cfn(c1, c2, s, t)
                val = fc + pen
                evaluated.append((s, fc))
                if val < best_val - _TIE_TOL:
                    best_val = val
                    best_s = s
            else:
                evaluated.append((s, None))
        F[t] = best_val
        prev[t] = best_s

        # Exact PELT pruning (K = 0 for Gaussian NLL / SSE).
        new_candidates = [
            s for s, fc in evaluated if fc is None or fc <= best_val + _TIE_TOL
        ]
        next_start = t - min_size + 1
        if next_start >= min_size:
            new_candidates.append(next_start)
        candidates = new_candidates

    cpts: list[int] = []
    cur = int(prev[n])
    while cur > 0:
        cpts.append(cur)
        cur = int(prev[cur])
    return sorted(cpts)
