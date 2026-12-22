"""Shared adaptive symbolic backend for XSAX and LEMOD."""
from __future__ import annotations

from collections import Counter, defaultdict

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


def prepare_breaks(reference, candidates) -> list[list[np.ndarray]]:
    """Precompute type-8 quantile breaks with one sort per feature column."""
    reference = np.asarray(reference, dtype=float)
    if reference.ndim == 1:
        reference = reference[:, None]
    candidates = [validate_alphabet(value) for value in candidates]
    probability_blocks = [
        np.linspace(0, 1, alphabet_size + 1)[1:-1]
        for alphabet_size in candidates
    ]
    lengths = [len(block) for block in probability_blocks]
    probabilities = np.concatenate(probability_blocks)
    quantiles = np.quantile(
        reference, probabilities, axis=0, method="median_unbiased"
    )
    prepared = [[None] * reference.shape[1] for _ in candidates]
    start = 0
    for index, length in enumerate(lengths):
        finish = start + length
        for column in range(reference.shape[1]):
            prepared[index][column] = np.concatenate(
                ([-np.inf], np.unique(quantiles[start:finish, column]), [np.inf])
            )
        start = finish
    return prepared


def discretize_bins(
    features, alphabet_size: int, reference, breaks_by_column=None
) -> np.ndarray:
    """Return compact integer bin codes without materializing text symbols."""
    features = np.asarray(features, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if features.ndim == 1:
        features = features[:, None]
    if reference.ndim == 1:
        reference = reference[:, None]
    if features.ndim != 2 or reference.ndim != 2 or features.shape[1] != reference.shape[1]:
        raise ValueError("features and reference must be matrices with equal width")
    alphabet_size = validate_alphabet(alphabet_size)
    bins = np.empty(
        features.shape, dtype=np.min_scalar_type(max(0, alphabet_size - 1))
    )
    probabilities = np.linspace(0, 1, alphabet_size + 1)[1:-1]
    for column in range(features.shape[1]):
        if breaks_by_column is None:
            internal = np.quantile(
                reference[:, column], probabilities, method="median_unbiased"
            )
            breaks = np.concatenate(([-np.inf], np.unique(internal), [np.inf]))
        else:
            breaks = breaks_by_column[column]
        bins[:, column] = np.searchsorted(breaks, features[:, column], side="right") - 1
    return bins


def prepare_bin_mapper(features, prepared_breaks):
    """Locate values once on a master cut grid shared by all candidates."""
    features = np.asarray(features, dtype=float)
    if features.ndim == 1:
        features = features[:, None]
    if features.ndim != 2 or not prepared_breaks:
        raise ValueError("features must be a matrix and prepared breaks cannot be empty")
    width = features.shape[1]
    if any(len(candidate) != width for candidate in prepared_breaks):
        raise ValueError("prepared breaks must have the same width as features")

    master_codes = []
    candidate_lookups = [([None] * width) for _ in prepared_breaks]
    for column in range(width):
        internals = [
            np.asarray(candidate[column][1:-1], dtype=float)
            for candidate in prepared_breaks
        ]
        master = np.unique(np.concatenate(internals))
        codes = np.searchsorted(master, features[:, column], side="right")
        master_codes.append(codes)
        master_levels = np.arange(len(master) + 1)
        for index, internal in enumerate(internals):
            positions = np.searchsorted(master, internal)
            candidate_lookups[index][column] = np.searchsorted(
                positions, master_levels, side="left"
            )
    return master_codes, candidate_lookups


def bins_from_mapper(mapper, candidate_index: int, alphabet_size: int) -> np.ndarray:
    """Materialize one candidate's bins from a shared master-grid mapping."""
    master_codes, candidate_lookups = mapper
    dtype = np.min_scalar_type(max(0, validate_alphabet(alphabet_size) - 1))
    bins = np.empty((len(master_codes[0]), len(master_codes)), dtype=dtype)
    for column, codes in enumerate(master_codes):
        bins[:, column] = candidate_lookups[candidate_index][column][codes]
    return bins


def symbols_from_bins(bins, alphabet_size: int) -> np.ndarray:
    """Materialize fixed-width symbolic codes for already discretized bins."""
    bins = np.asarray(bins)
    alphabet_size = validate_alphabet(alphabet_size)
    if bins.size and (bins.min() < 0 or bins.max() >= alphabet_size):
        raise ValueError("symbolic discretization produced undefined values")
    width = code_width(alphabet_size)
    return np.asarray(codebook(alphabet_size), dtype=f"<U{width}")[bins]


def discretize(
    features, alphabet_size: int, reference, breaks_by_column=None
) -> np.ndarray:
    bins = discretize_bins(
        features, alphabet_size, reference, breaks_by_column
    )
    return symbols_from_bins(bins, alphabet_size)


def unique_row_count(values) -> int:
    """Count distinct fixed-width numeric rows without creating strings."""
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    if not len(values):
        return 0
    contiguous = np.ascontiguousarray(values)
    row_dtype = np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1]))
    keys = contiguous.view(row_dtype).reshape(-1)
    return int(np.unique(keys).size)


def words(symbols) -> list[str]:
    symbols = np.asarray(symbols)
    if symbols.ndim == 1:
        return symbols.astype(str).tolist()
    if not len(symbols):
        return []
    # Codes generated by ``symbols_from_bins`` have one exact fixed width.
    # A row can therefore be reinterpreted as one Unicode scalar sequence,
    # avoiding one full-array allocation per latent dimension. Arbitrary
    # caller-provided strings retain the general concatenation fallback.
    if symbols.dtype.kind == "U":
        width = symbols.dtype.itemsize // np.dtype("<U1").itemsize
        lengths = np.char.str_len(symbols)
        if lengths.size and lengths.min() == width and lengths.max() == width:
            contiguous = np.ascontiguousarray(symbols)
            joined = contiguous.view(f"<U{width * symbols.shape[1]}").reshape(-1)
            return joined.tolist()
    text = symbols.astype(str)
    encoded = text[:, 0]
    for column in range(1, text.shape[1]):
        encoded = np.char.add(encoded, text[:, column])
    return encoded.tolist()


def word_entropy(symbols) -> np.ndarray:
    symbols = np.asarray(symbols, dtype=object)
    if symbols.ndim == 1:
        symbols = symbols[:, None]
    rows, width = symbols.shape
    if not rows:
        return np.empty(0, dtype=float)
    if width == 1:
        return np.zeros(rows, dtype=float)
    counts = np.ones((rows, width), dtype=np.int16)
    for left in range(width - 1):
        for right in range(left + 1, width):
            equal = symbols[:, left] == symbols[:, right]
            counts[:, left] += equal
            counts[:, right] += equal
    return np.log2(width) - np.log2(counts).sum(axis=1) / width


def select_alphabet(features, reference, candidates, collision_floor: float):
    candidates = sorted({validate_alphabet(value) for value in candidates}, reverse=True)
    if not 0 <= collision_floor < 1:
        raise ValueError("collision_floor must be in [0, 1)")
    trials, selected = [], None
    prepared_breaks = prepare_breaks(reference, candidates)
    mapper = prepare_bin_mapper(features, prepared_breaks)
    for index, alphabet_size in enumerate(candidates):
        bins = bins_from_mapper(mapper, index, alphabet_size)
        unique_words = unique_row_count(bins)
        collision_rate = 1 - unique_words / len(bins)
        selected = {
            "alphabet_size": alphabet_size,
            "bins": bins,
            "n_windows": len(bins),
            "n_unique_words": unique_words,
            "collision_rate": collision_rate,
        }
        trials.append({
            "alphabet_size": alphabet_size,
            "n_windows": len(bins),
            "n_unique_words": unique_words,
            "collision_rate": collision_rate,
        })
        if collision_rate >= collision_floor:
            break
    selected["symbols"] = symbols_from_bins(
        selected.pop("bins"), selected["alphabet_size"]
    )
    selected["words"] = words(selected["symbols"])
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
    encoded_array = np.asarray(encoded, dtype=str)
    counts = Counter(encoded)
    eligible = sorted(word for word, count in counts.items() if count >= support)
    if eligible:
        first = {}
        for index, word in enumerate(encoded):
            first.setdefault(word, index)
        ranking = pd.DataFrame({
            "seq": eligible,
            "total_count": [counts[word] for word in eligible],
            "entropy": [entropy[first[word]] for word in eligible],
        }).sort_values(
            ["total_count", "entropy", "seq"],
            ascending=[False, False, True],
            kind="mergesort",
        )
    else:
        ranking = pd.DataFrame(columns=["seq", "total_count", "entropy"])

    positions = defaultdict(list)
    eligible_set = set(eligible)
    for index, word in enumerate(encoded):
        if word in eligible_set:
            positions[word].append(index)
    active = np.isin(encoded_array, eligible)
    motifs, accepted = [], 0
    for word in ranking["seq"].to_numpy():
        refs = np.asarray(positions[word], dtype=int)
        refs = refs[active[refs]]
        if not len(refs):
            continue
        representatives = refs[np.r_[True, np.diff(refs) != 1]]
        if len(representatives) >= support:
            accepted += 1
            motifs.append(pd.DataFrame({
                "i": representatives,
                "seq": encoded_array[representatives],
                "entropy": entropy[representatives],
            }))
            for offset in range(-exclusion_radius, exclusion_radius + 1):
                excluded = refs + offset
                excluded = excluded[(excluded >= 0) & (excluded < len(active))]
                active[excluded] = False
    merged = (
        pd.concat(motifs, ignore_index=True)
        if motifs
        else pd.DataFrame(columns=["i", "seq", "entropy"])
    )
    before_nms = len(merged)
    if len(merged) and nms_radius > 0:
        keep = np.zeros(len(merged), dtype=bool)
        blocked = np.zeros(len(encoded), dtype=bool)
        for index, position in enumerate(merged["i"].astype(int)):
            if not blocked[position]:
                keep[index] = True
                lower = max(0, position - nms_radius)
                upper = min(len(blocked), position + nms_radius + 1)
                blocked[lower:upper] = True
        merged = merged[keep]
    return {
        "motifs": merged,
        "entropy": entropy,
        "ranking": ranking,
        "accepted_words": accepted,
        "occurrences_before_nms": before_nms,
    }
