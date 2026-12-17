"""Shared adaptive symbolic backend for XSAX and LEMOD."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import poisson

_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def validate_alphabet(value: int) -> int:
    if not isinstance(value, (int, np.integer)) or int(value) < 2:
        raise ValueError("alphabet sizes must be integers of at least two")
    return int(value)


def code_width(alphabet_size: int) -> int:
    alphabet_size = validate_alphabet(alphabet_size)
    width, capacity = 1, len(_ALPHABET)
    while capacity < alphabet_size:
        width += 1
        capacity *= len(_ALPHABET)
    return width


def codebook(alphabet_size: int) -> list[str]:
    alphabet_size = validate_alphabet(alphabet_size)
    width = code_width(alphabet_size)
    result = []
    for index in range(alphabet_size):
        value, encoded = index, ["0"] * width
        for position in range(width - 1, -1, -1):
            encoded[position] = _ALPHABET[value % len(_ALPHABET)]
            value //= len(_ALPHABET)
        result.append("".join(encoded))
    return result


def sliding_windows(array, width: int) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 1:
        return np.lib.stride_tricks.sliding_window_view(array, width)
    if array.ndim == 2:
        return np.lib.stride_tricks.sliding_window_view(
            array, (width, array.shape[1])
        )[:, 0, :, :]
    raise ValueError("sliding-window input must be one- or two-dimensional")


def discretize(features, alphabet_size: int, reference) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if features.ndim == 1:
        features = features[:, None]
    if reference.ndim == 1:
        reference = reference[:, None]
    if features.ndim != 2 or reference.ndim != 2 or features.shape[1] != reference.shape[1]:
        raise ValueError("features and reference must be matrices with equal width")
    alphabet_size = validate_alphabet(alphabet_size)
    bins = np.empty(features.shape, dtype=int)
    probabilities = np.linspace(0, 1, alphabet_size + 1)[1:-1]
    for column in range(features.shape[1]):
        internal = np.quantile(
            reference[:, column], probabilities, method="median_unbiased"
        )
        breaks = np.concatenate(([-np.inf], np.unique(internal), [np.inf]))
        bins[:, column] = np.searchsorted(breaks, features[:, column], side="right") - 1
    symbols = np.asarray(codebook(alphabet_size), dtype=object)[bins]
    if pd.isna(symbols).any():
        raise ValueError("symbolic discretization produced undefined values")
    return symbols


def words(symbols) -> list[str]:
    symbols = np.asarray(symbols, dtype=object)
    if symbols.ndim == 1:
        return symbols.astype(str).tolist()
    return ["".join(row.astype(str)) for row in symbols]


def word_entropy(symbols) -> np.ndarray:
    symbols = np.asarray(symbols, dtype=object)
    if symbols.ndim == 1:
        symbols = symbols[:, None]
    result = []
    for row in symbols:
        counts = np.asarray(list(Counter(row.tolist()).values()), dtype=float)
        probabilities = counts / counts.sum()
        result.append(float(-(probabilities * np.log2(probabilities)).sum()))
    return np.asarray(result)


def select_alphabet(features, reference, candidates, collision_floor: float):
    candidates = sorted({validate_alphabet(value) for value in candidates}, reverse=True)
    if not 0 <= collision_floor < 1:
        raise ValueError("collision_floor must be in [0, 1)")
    trials, selected = [], None
    for alphabet_size in candidates:
        symbols = discretize(features, alphabet_size, reference)
        encoded = words(symbols)
        unique_words = len(set(encoded))
        collision_rate = 1 - unique_words / len(encoded)
        selected = {
            "alphabet_size": alphabet_size,
            "symbols": symbols,
            "words": encoded,
            "n_windows": len(encoded),
            "n_unique_words": unique_words,
            "collision_rate": collision_rate,
        }
        trials.append({
            "alphabet_size": alphabet_size,
            "n_windows": len(encoded),
            "n_unique_words": unique_words,
            "collision_rate": collision_rate,
        })
        if collision_rate >= collision_floor:
            break
    return selected, pd.DataFrame(trials), selected["collision_rate"] >= collision_floor


def calibrate_support(encoded, minimum_support: int = 2, false_motif_budget: float = 10):
    if int(minimum_support) < 2:
        raise ValueError("minimum support must be at least two")
    if not np.isfinite(false_motif_budget) or false_motif_budget < 0:
        raise ValueError("false_motif_budget must be non-negative")
    counts = Counter(encoded)
    singletons = sum(value == 1 for value in counts.values())
    doubletons = sum(value == 2 for value in counts.values())
    observed = len(counts)
    if doubletons > 0:
        effective = observed + singletons**2 / (2 * doubletons)
    elif singletons > 0:
        effective = observed + singletons * (singletons - 1) / 2
    else:
        effective = observed
    rate = len(encoded) / effective
    support, trials = int(minimum_support), []
    while True:
        expected = effective * poisson.sf(support - 1, rate)
        trials.append({"qtd": support, "expected_false_motifs": expected})
        if expected <= false_motif_budget:
            break
        support += 1
        if support > len(encoded) + 1:
            raise RuntimeError("the false-motif budget could not be satisfied")
    return {
        "observed_vocabulary": observed,
        "singletons": singletons,
        "doubletons": doubletons,
        "effective_vocabulary": effective,
        "lambda": rate,
        "false_motif_budget": false_motif_budget,
        "selected_qtd": support,
        "expected_false_motifs": expected,
        "trials": pd.DataFrame(trials),
    }


def rank_motifs(encoded, symbols, support: int, exclusion_radius: int, nms_radius: int):
    entropy = word_entropy(symbols)
    candidates = pd.DataFrame({
        "i": np.arange(len(encoded)), "seq": encoded, "entropy": entropy
    })
    ranking = (
        candidates.groupby("seq", sort=True)
        .agg(total_count=("seq", "size"), entropy=("entropy", "mean"))
        .reset_index()
    )
    ranking = ranking[ranking["total_count"] >= support].sort_values(
        ["total_count", "entropy", "seq"], ascending=[False, False, True], kind="mergesort"
    )
    candidates = candidates[candidates["seq"].isin(ranking["seq"])]
    motifs, accepted = [], 0
    for word in ranking["seq"].to_numpy():
        motif = candidates[candidates["seq"] == word]
        refs = motif["i"].to_numpy()
        if not len(refs):
            continue
        groups = np.split(refs, np.where(np.diff(refs) != 1)[0] + 1)
        representatives = np.asarray([group.min() for group in groups])
        motif = motif[motif["i"].isin(representatives)]
        if len(representatives) >= support:
            accepted += 1
            motifs.append(motif)
            excluded = {int(ref + offset) for ref in refs
                        for offset in range(-exclusion_radius, exclusion_radius + 1)}
            candidates = candidates[~candidates["i"].isin(excluded)]
    merged = pd.concat(motifs, ignore_index=True) if motifs else pd.DataFrame(columns=candidates.columns)
    before_nms = len(merged)
    if len(merged) and nms_radius > 0:
        keep, retained = [], []
        for position in merged["i"].astype(int):
            accepted_position = not retained or all(abs(position - prior) > nms_radius for prior in retained)
            keep.append(accepted_position)
            if accepted_position:
                retained.append(position)
        merged = merged[np.asarray(keep)]
    return {
        "motifs": merged,
        "entropy": entropy,
        "ranking": ranking,
        "accepted_words": accepted,
        "occurrences_before_nms": before_nms,
    }
