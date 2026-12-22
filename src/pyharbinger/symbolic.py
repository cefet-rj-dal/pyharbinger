"""Symbolic (SAX/XSAX) representation and motif/discord discovery.

Python port of the R ``trans_sax`` / ``trans_xsax`` transformers and the
``hmo_sax`` / ``hmo_xsax`` (motif) and ``hdis_sax`` (discord) detectors.

The Symbolic Aggregate approXimation (SAX) discretizes a z-normalized series
into an alphabet of ``alpha`` symbols using quantile bins; XSAX extends the
alphabet to an alphanumeric base-36 code for finer resolution. Sliding windows
of symbols form *words*; frequently repeated words mark **motifs** while rare,
isolated words mark **discords**.

Theory
------
Each value is z-normalized and assigned to one of ``alpha`` equiprobable
quantile bins, then mapped to a symbol. A length-``w`` sliding window of symbols
is concatenated into a word. Motif discovery groups identical words and keeps
the ones occurring at least ``qtd`` times (greedily de-overlapped); discord
discovery keeps unique words that are not near any repeated pattern.

References
----------
- Lin J, Keogh E, Lonardi S, Chiu B (2007). A symbolic representation of time
  series, with implications for streaming algorithms. Data Mining and Knowledge
  Discovery 15, 107-144. doi:10.1007/s10618-007-0064-z
- Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
  Series. Springer. doi:10.1007/978-3-031-75941-3

Porting
-------
Mirrors ``trans_sax.R`` / ``trans_xsax.R`` / ``hmo_sax.R`` / ``hmo_xsax.R`` /
``hdis_sax.R``. Fidelity: exact (same detected-index sets on ``examples_motifs``).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from pydaltoolbox import DalTransform

from .adaptive_symbolic import (
    bins_from_mapper,
    calibrate_support,
    code_width,
    prepare_bin_mapper,
    prepare_breaks,
    rank_motifs,
    sliding_windows,
    symbols_from_bins,
    unique_row_count,
    validate_alphabet,
)
from .adaptive_symbolic import (
    words as adaptive_words,
)
from .harbinger import Harbinger, as_series_array

__all__ = ["HdisSax", "HmoSax", "HmoXsax", "TransSax", "TransXsax"]

_SAX_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_XSAX_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# --- symbolic encoding -------------------------------------------------------

def _code_width(alpha: int, base: int) -> int:
    """Number of characters per symbol: smallest ``i`` with ``base**i >= alpha``.

    Mirrors R ``ceiling(log(alpha, base))`` robustly (no float round-off).
    """
    i = 1
    while base ** i < alpha:
        i += 1
    return i


def _to_symbol(num: int, base: int, chars: str) -> str:
    """Convert ``num`` to its base-``base`` string using ``chars`` (R ``convert_to_sax``)."""
    out = ""
    while num >= base:
        r = num % base
        out = chars[r] + out
        num //= base
    return chars[num] + out


def _symbol_codes(alpha: int, base: int, chars: str) -> list[str]:
    """Zero-padded symbol codes for ``0 .. alpha-1`` (R ``mycode``)."""
    width = _code_width(alpha, base)
    return [_to_symbol(k, base, chars).rjust(width, "0") for k in range(alpha)]


def _sax_encode(data: np.ndarray, alpha: int, base: int, chars: str) -> np.ndarray:
    """Z-normalize and quantile-bin ``data`` into symbolic words.

    Mirrors ``transform.trans_sax`` / ``transform.trans_xsax``: z-normalize with
    the sample standard deviation (``ddof=1``), compute ``alpha`` quantile breaks
    (type-7), bin with ``cut(..., include.lowest=TRUE)`` semantics, and map each
    bin to its padded symbol code.
    """
    data = np.asarray(data, dtype=float)
    mean = np.nanmean(data)
    sd = np.nanstd(data, ddof=1)
    norm = (data - mean) / sd

    probs = np.arange(0, alpha + 1) / alpha
    q = np.nanquantile(norm, probs)  # type-7 (linear) == R stats::quantile
    breaks = np.unique(q)  # ascending, de-duplicated (R unique(q))

    # R cut(norm, breaks, labels=FALSE, include.lowest=TRUE, right=TRUE):
    # bin k == (breaks[k-1], breaks[k]] (1-based), with the minimum folded into
    # bin 1. searchsorted(..., side="left") gives exactly that index.
    bins = np.searchsorted(breaks, norm, side="left")
    bins[bins == 0] = 1  # include.lowest: norm == min -> bin 1

    codes = _symbol_codes(alpha, base, chars)
    return np.array([codes[b - 1] for b in bins], dtype=object)


class TransSax(DalTransform):
    """SAX discretization of a numeric series into an alphabet of size ``alpha`` (2-26).

    Parameters
    ----------
    alpha:
        Alphabet size (integer ``>= 2``, typically up to 26).

    References
    ----------
    - Lin J, Keogh E, Lonardi S, Chiu B (2007). A symbolic representation of
      time series, with implications for streaming algorithms. Data Mining and
      Knowledge Discovery 15, 107-144. doi:10.1007/s10618-007-0064-z
    - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
      Series. Springer. doi:10.1007/978-3-031-75941-3

    Porting
    -------
    Mirrors ``trans_sax.R``. Fidelity: exact.
    """

    def __init__(self, alpha: int):
        super().__init__()
        if not (isinstance(alpha, (int, np.integer)) and alpha >= 2):
            raise ValueError("alpha must be at least 2")
        self.alpha = int(alpha)

    def transform(self, data, **kwargs) -> np.ndarray:
        return _sax_encode(as_series_array(data), self.alpha, 26, _SAX_CHARS)


class TransXsax(DalTransform):
    """Extended SAX (XSAX) discretization using an alphanumeric base-36 alphabet (2-36).

    Parameters
    ----------
    alpha:
        Alphabet size (integer ``>= 2``, alphanumeric base-36 coding).

    References
    ----------
    - Lin J, Keogh E, Lonardi S, Chiu B (2007). A symbolic representation of
      time series, with implications for streaming algorithms. Data Mining and
      Knowledge Discovery 15, 107-144. doi:10.1007/s10618-007-0064-z
    - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
      Series. Springer. doi:10.1007/978-3-031-75941-3

    Porting
    -------
    Mirrors ``trans_xsax.R``. Fidelity: exact.
    """

    def __init__(self, alpha: int):
        super().__init__()
        if not (isinstance(alpha, (int, np.integer)) and alpha >= 2):
            raise ValueError("alpha must be at least 2")
        self.alpha = int(alpha)

    def transform(self, data, **kwargs) -> np.ndarray:
        return _sax_encode(as_series_array(data), self.alpha, 36, _XSAX_CHARS)


# --- word utilities ----------------------------------------------------------

def _word_entropy(word: str) -> float:
    """Shannon entropy (base 2) of the character distribution of ``word``.

    Mirrors ``comp_word_entropy`` (``strsplit(word, "^")`` splits per character).
    """
    chars = list(word)
    n = len(chars)
    _, counts = np.unique(np.array(chars), return_counts=True)
    p = counts / n
    return float(-np.sum(p * np.log2(p)))


def _words(symbols: np.ndarray, w: int) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build length-``w`` symbol words over every sliding window.

    Returns ``(i, seq, entropy)`` where ``i`` is the 0-based window-start index,
    ``seq`` the concatenated word, and ``entropy`` its character entropy. Mirrors
    ``tspredit::ts_data`` + ``paste(collapse="")`` + ``comp_word_entropy``.
    """
    n = len(symbols)
    nwin = n - w + 1
    idx = np.arange(nwin)
    seq = ["".join(symbols[i:i + w]) for i in idx]
    entropy = np.array([_word_entropy(word) for word in seq], dtype=float)
    return idx, seq, entropy


def _grouped(frame: pd.DataFrame) -> pd.DataFrame:
    """Group windows by word: ``total_count`` and (constant-per-group) ``entropy``.

    Mirrors ``group_by(seq) |> summarise(total_count=n(), entropy=mean(entropy))``
    whose output is ordered by ``seq`` ascending.
    """
    grouped = (
        frame.groupby("seq", sort=True)
        .agg(total_count=("seq", "size"), entropy=("entropy", "mean"))
        .reset_index()
    )
    return grouped


def _arrange(grouped: pd.DataFrame) -> pd.DataFrame:
    """R ``arrange(desc(total_count), desc(entropy))`` with ties broken by ``seq`` asc."""
    return grouped.sort_values(
        by=["total_count", "entropy", "seq"],
        ascending=[False, False, True],
        kind="mergesort",
    )


def _consecutive_firsts(refs: np.ndarray) -> np.ndarray:
    """First index of each run of consecutive integers (R ``split`` + ``sapply(min)``)."""
    refs = np.sort(refs)
    runs = np.split(refs, np.where(np.diff(refs) != 1)[0] + 1)
    return np.array([run[0] for run in runs])


def _rank_fixed_sax_motifs(encoded, support: int, exclusion_radius: int) -> pd.DataFrame:
    """Rank fixed SAX words with historical entropy ties and vectorized exclusion.

    The legacy detector evaluated entropy for every window and repeatedly
    filtered pandas frames.  Entropy is constant within an exact word, so only
    eligible unique words need that calculation.  Calling ``_word_entropy`` on
    those words preserves the legacy floating-point tie order exactly.
    """
    encoded = list(encoded)
    encoded_array = np.asarray(encoded, dtype=str)
    counts = Counter(encoded)
    eligible = sorted(word for word, count in counts.items() if count >= support)
    if not eligible:
        return pd.DataFrame(columns=["i", "seq", "entropy"])
    entropy_by_word = {word: _word_entropy(word) for word in eligible}
    ranking = pd.DataFrame({
        "seq": eligible,
        "total_count": [counts[word] for word in eligible],
        "entropy": [entropy_by_word[word] for word in eligible],
    }).sort_values(
        ["total_count", "entropy", "seq"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    positions = defaultdict(list)
    eligible_set = set(eligible)
    for index, word in enumerate(encoded):
        if word in eligible_set:
            positions[word].append(index)
    active = np.isin(encoded_array, eligible)
    motifs = []
    for word in ranking["seq"].to_numpy():
        refs = np.asarray(positions[word], dtype=int)
        refs = refs[active[refs]]
        if not len(refs):
            continue
        representatives = refs[np.r_[True, np.diff(refs) != 1]]
        if len(representatives) >= support:
            motifs.append(pd.DataFrame({
                "i": representatives,
                "seq": encoded_array[representatives],
                "entropy": entropy_by_word[word],
            }))
            for offset in range(-exclusion_radius, exclusion_radius + 1):
                excluded = refs + offset
                excluded = excluded[(excluded >= 0) & (excluded < len(active))]
                active[excluded] = False
    return (
        pd.concat(motifs, ignore_index=True)
        if motifs else pd.DataFrame(columns=["i", "seq", "entropy"])
    )


# --- motif / discord detectors ----------------------------------------------

class _HmoSaxBase(Harbinger):
    """Shared SAX/XSAX motif-discovery logic (``hmo_sax`` / ``hmo_xsax``)."""

    _transform_cls: type
    _max_alpha: int | None

    def __init__(self, a: int, w: int, qtd: int = 2):
        super().__init__()
        ok = isinstance(a, (int, np.integer)) and a >= 1
        if self._max_alpha is not None and a > self._max_alpha:
            ok = False
        if not ok:
            bound = self._max_alpha if self._max_alpha is not None else "inf"
            raise ValueError(f"alphabet must be between 1 and {bound}")
        self.a = int(a)
        self.w = int(w)
        self.qtd = int(qtd)

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        if serie is None:
            raise ValueError("No data was provided for computation")
        falsemotifs = int(np.round(self.w / 2))
        self._store_refs(serie)

        symbols = self._transform_cls(self.a).transform(self.serie)
        symbol_windows = sliding_windows(symbols, self.w)
        encoded = adaptive_words(symbol_windows)
        ranked = _rank_fixed_sax_motifs(
            encoded, self.qtd, exclusion_radius=falsemotifs
        )
        motifs = [] if ranked.empty else [ranked]
        return self._build_detection(symbols, motifs, kind="motif")

    def _build_detection(self, symbols, parts, kind):
        n_sub = len(self.serie)
        mots = np.zeros(n_sub, dtype=bool)
        seqs = np.full(n_sub, None, dtype=object)
        if parts:
            merged = pd.concat(parts)
            positions = merged["i"].to_numpy()
            mots[positions] = True
            seqs[positions] = merged["seq"].to_numpy()

        detection = self._restore_refs(anomalies=mots)
        detection["type"] = detection["type"].astype(object)
        detection.loc[detection["type"] == "anomaly", "type"] = kind

        seq_full = np.full(self._n, None, dtype=object)
        seqlen_full = np.full(self._n, np.nan)
        seq_full[self.non_na] = seqs
        seqlen_full[self.non_na] = self.w
        detection["seq"] = seq_full
        detection["seqlen"] = seqlen_full
        return detection


class HmoSax(_HmoSaxBase):
    """Motif discovery via SAX: repeated symbolic words mark recurring subsequences.

    Parameters
    ----------
    a:
        Alphabet size (1-26).
    w:
        Word/window size.
    qtd:
        Minimum number of occurrences to classify a word as a motif.

    References
    ----------
    - Lin J, Keogh E, Lonardi S, Chiu B (2007). A symbolic representation of
      time series, with implications for streaming algorithms. Data Mining and
      Knowledge Discovery 15, 107-144. doi:10.1007/s10618-007-0064-z
    - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
      Series. Springer. doi:10.1007/978-3-031-75941-3

    Porting
    -------
    Mirrors ``hmo_sax.R``. Fidelity: exact (identical detected-index sets on
    ``examples_motifs``).
    """

    _transform_cls = TransSax
    _max_alpha = 26


class HmoXsax(_HmoSaxBase):
    """Adaptive motif discovery via the extended XSAX alphabet.

    By default, XSAX fits preprocessing on an initial temporal prefix, selects
    the finest alphabet meeting an exact-word collision floor, and calibrates
    recurrence support with a vocabulary-occupancy model. Supplying both ``a``
    and ``qtd`` preserves the fixed legacy operating point.

    Parameters
    ----------
    a:
        Optional fixed alphabet size. ``None`` enables adaptive selection.
    w:
        Symbolic word/window size (default 12).
    qtd:
        Optional fixed support. ``None`` enables occupancy calibration.
    t:
        Initial temporal fraction used to fit preprocessing.
    alphabet_candidates:
        Candidate alphabet sizes evaluated from largest to smallest.
    collision_floor:
        Minimum exact-word collision rate.
    false_motif_budget:
        Maximum expected number of false recurrent words.
    exclusion_radius, nms_radius:
        Temporal exclusion and non-maximum-suppression radii.

    References
    ----------
    - Lin J, Keogh E, Lonardi S, Chiu B (2007). A symbolic representation of
      time series, with implications for streaming algorithms. Data Mining and
      Knowledge Discovery 15, 107-144. doi:10.1007/s10618-007-0064-z
    - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
      Series. Springer. doi:10.1007/978-3-031-75941-3
    - Chao A (1984). Nonparametric estimation of the number of classes in a
      population. Scandinavian Journal of Statistics 11(4), 265-270.

    Porting
    -------
    Mirrors ``hmo_xsax.R``. The fixed configuration has exact behavioral
    parity; the adaptive configuration follows the same selection equations.
    """

    _transform_cls = TransXsax
    _max_alpha = None

    def __init__(
        self,
        a: int | None = None,
        w: int = 12,
        qtd: int | None = None,
        t: float = 0.3,
        alphabet_candidates=range(40, 4, -1),
        collision_floor: float = 0.10,
        false_motif_budget: float = 10,
        exclusion_radius: int | None = None,
        nms_radius: int | None = None,
    ):
        if a is not None and qtd is not None:
            super().__init__(a=a, w=w, qtd=qtd)
            self._legacy = True
        else:
            Harbinger.__init__(self)
            self.a = None if a is None else validate_alphabet(a)
            self.w = int(w)
            self.qtd = None if qtd is None else int(qtd)
            self._legacy = False
        if self.w < 2 or not 0 < t <= 1:
            raise ValueError("w must be at least two and t must be in (0, 1]")
        self.t = float(t)
        self.alphabet_candidates = sorted(
            {validate_alphabet(value) for value in ([a] if a is not None else alphabet_candidates)},
            reverse=True,
        )
        if not 0 <= collision_floor < 1:
            raise ValueError("collision_floor must be in [0, 1)")
        self.collision_floor = float(collision_floor)
        self.false_motif_budget = float(false_motif_budget)
        self.exclusion_radius = self.w if exclusion_radius is None else int(exclusion_radius)
        self.nms_radius = self.w if nms_radius is None else int(nms_radius)

    def fit(self, serie, **kwargs):
        del kwargs
        if self._legacy:
            return self
        self._store_refs(serie)
        if len(self.serie) < self.w:
            raise ValueError("series length must be at least w")
        self.n_train_samples = min(
            len(self.serie), max(self.w, int(np.floor(len(self.serie) * self.t)))
        )
        training = self.serie[: self.n_train_samples]
        self.normalizer_mean_ = float(np.mean(training))
        self.normalizer_scale_ = float(np.std(training, ddof=1))
        if not np.isfinite(self.normalizer_scale_) or self.normalizer_scale_ < 1e-12:
            self.normalizer_scale_ = 1.0
        self.symbol_reference_ = (
            (training - self.normalizer_mean_) / self.normalizer_scale_
        )[:, None]
        return self

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        del kwargs
        if self._legacy:
            return super().detect(serie)
        if not hasattr(self, "symbol_reference_"):
            self.fit(serie)
        self._store_refs(serie)
        normalized = ((self.serie - self.normalizer_mean_) / self.normalizer_scale_)[:, None]
        trials, selected = [], None
        prepared_breaks = prepare_breaks(
            self.symbol_reference_, self.alphabet_candidates
        )
        mapper = prepare_bin_mapper(normalized, prepared_breaks)
        for index, alphabet_size in enumerate(self.alphabet_candidates):
            point_bins = bins_from_mapper(mapper, index, alphabet_size).ravel()
            bin_windows = sliding_windows(point_bins, self.w)
            unique_words = unique_row_count(bin_windows)
            collision_rate = 1 - unique_words / len(bin_windows)
            selected = {
                "alphabet_size": alphabet_size,
                "bins": bin_windows,
                "n_windows": len(bin_windows),
                "n_unique_words": unique_words,
                "collision_rate": collision_rate,
            }
            trials.append({
                "alphabet_size": alphabet_size,
                "n_windows": len(bin_windows),
                "n_unique_words": unique_words,
                "collision_rate": collision_rate,
            })
            if collision_rate >= self.collision_floor:
                break
        selected["symbols"] = symbols_from_bins(
            selected.pop("bins"), selected["alphabet_size"]
        )
        selected["words"] = adaptive_words(selected["symbols"])
        occupancy = None
        support = self.qtd
        if support is None:
            occupancy = calibrate_support(
                selected["words"], 2, self.false_motif_budget
            )
            support = occupancy["selected_qtd"]
        ranked = rank_motifs(
            selected["words"], selected["symbols"], support,
            self.exclusion_radius, self.nms_radius,
        )
        events = np.zeros(len(self.serie), dtype=bool)
        sequences = np.full(len(self.serie), None, dtype=object)
        entropies = np.full(len(self.serie), np.nan)
        if len(ranked["motifs"]):
            events[ranked["motifs"]["i"].astype(int)] = True
        sequences[: len(selected["words"])] = selected["words"]
        entropies[: len(ranked["entropy"])] = ranked["entropy"]
        detection = self._restore_refs(anomalies=events)
        detection.loc[detection["type"] == "anomaly", "type"] = "motif"
        seq_full = np.full(self._n, None, dtype=object)
        seqlen_full = np.full(self._n, np.nan)
        entropy_full = np.full(self._n, np.nan)
        seq_full[self.non_na] = sequences
        seqlen_full[detection["event"].to_numpy()] = self.w
        entropy_full[self.non_na] = entropies
        detection["seq"] = seq_full
        detection["seqlen"] = seqlen_full
        detection["entropy"] = entropy_full
        detection.attrs["xsax_diagnostics"] = {
            "method": "XSAX",
            "alphabet_mode": "adaptive_collision" if self.a is None else "fixed",
            "support_mode": "occupancy_budget" if self.qtd is None else "fixed",
            "training_fraction": self.t,
            "n_train_samples": self.n_train_samples,
            "alphabet_candidates": self.alphabet_candidates,
            "selected_alphabet": selected["alphabet_size"],
            "symbolic_code_width": code_width(selected["alphabet_size"]),
            "collision_floor": self.collision_floor,
            "collision_floor_reached": selected["collision_rate"] >= self.collision_floor,
            "collision_rate": selected["collision_rate"],
            "alphabet_trials": pd.DataFrame(trials),
            "minimum_qtd": 2 if self.qtd is None else self.qtd,
            "selected_qtd": support,
            "occupancy_model": occupancy,
            "n_windows": len(selected["words"]),
            "n_unique_words": selected["n_unique_words"],
            "eligible_words": len(ranked["ranking"]),
            "accepted_words": ranked["accepted_words"],
            "occurrences_before_nms": ranked["occurrences_before_nms"],
            "occurrences_after_nms": int(detection["event"].sum()),
        }
        return detection


class HdisSax(Harbinger):
    """Discord discovery via SAX: rare words far from any repeated pattern.

    Parameters
    ----------
    a:
        Alphabet size (1-26).
    w:
        Word/window size.
    qtd:
        Reserved for API parity with :class:`HmoSax` (unused by discord logic).

    References
    ----------
    - Lin J, Keogh E, Lonardi S, Chiu B (2007). A symbolic representation of
      time series, with implications for streaming algorithms. Data Mining and
      Knowledge Discovery 15, 107-144. doi:10.1007/s10618-007-0064-z
    - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
      Series. Springer. doi:10.1007/978-3-031-75941-3

    Porting
    -------
    Mirrors ``hdis_sax.R``. Fidelity: exact (identical detected-index sets on
    ``examples_motifs``). Note: R's ``hdis_sax`` tags the result ``type ==
    "motif"`` (a copy-paste slip); this port tags it ``type == "discord"``.
    """

    def __init__(self, a: int, w: int, qtd: int = 2):
        super().__init__()
        if not (isinstance(a, (int, np.integer)) and 1 <= a <= 26):
            raise ValueError("alphabet must be between 1 and 26")
        self.a = int(a)
        self.w = int(w)
        self.qtd = int(qtd)

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)

        symbols = TransSax(self.a).transform(self.serie)
        idx, seq, entropy = _words(symbols, self.w)
        full = pd.DataFrame({"i": idx, "seq": seq, "entropy": entropy})

        grouped = _grouped(full)
        discords_seq = grouped[grouped["total_count"] == 1].sort_values(
            by=["entropy", "seq"], ascending=[False, True], kind="mergesort"
        )
        result = grouped[grouped["total_count"] > 1]

        # Remove windows near any repeated ("common") pattern.
        common = full[full["seq"].isin(result["seq"])]
        pos = {i + k for i in common["i"].to_numpy() for k in range(-self.w, self.w + 1)}
        data = full[~full["i"].isin(pos)]

        discords = []
        for word in discords_seq["seq"].to_numpy():
            discord = data[data["seq"] == word]
            if len(discord) == 0:
                continue
            refs = discord["i"].to_numpy()
            discords.append(discord)
            drop = {r + k for r in refs for k in range(-self.w, self.w + 1)}
            data = data[~data["i"].isin(drop)]

        return self._build_detection(symbols, discords)

    def _build_detection(self, symbols, parts):
        n_sub = len(self.serie)
        mots = np.zeros(n_sub, dtype=bool)
        seqs = np.full(n_sub, None, dtype=object)
        if parts:
            merged = pd.concat(parts)
            positions = merged["i"].to_numpy()
            mots[positions] = True
            seqs[positions] = merged["seq"].to_numpy()

        detection = self._restore_refs(anomalies=mots)
        detection["type"] = detection["type"].astype(object)
        detection.loc[detection["type"] == "anomaly", "type"] = "discord"

        seq_full = np.full(self._n, None, dtype=object)
        seqlen_full = np.full(self._n, np.nan)
        seq_full[self.non_na] = seqs
        seqlen_full[self.non_na] = self.w
        detection["seq"] = seq_full
        detection["seqlen"] = seqlen_full
        return detection
