"""Adaptive XSAX and configurable LEMOD contracts."""

import numpy as np
from pydaltoolboxdp import AutoencPcaE

from pyharbinger import HmoLemod, HmoXsax
from pyharbinger.adaptive_symbolic import (
    bins_from_mapper,
    discretize,
    discretize_bins,
    prepare_bin_mapper,
    prepare_breaks,
    symbols_from_bins,
    unique_row_count,
    word_entropy,
    words,
)


def repeated_series():
    pattern = np.sin(np.linspace(0, 2 * np.pi, 30, endpoint=False))
    return np.tile(pattern, 10) + np.tile(np.linspace(0, 0.01, 30), 10)


def test_optimized_symbolic_primitives_preserve_reference_semantics():
    rng = np.random.default_rng(2027)
    symbols = rng.integers(0, 40, size=(200, 12)).astype(str)
    reference_words = ["".join(row) for row in symbols]
    reference_entropy = []
    for row in symbols:
        _, counts = np.unique(row, return_counts=True)
        probabilities = counts / counts.sum()
        reference_entropy.append(-(probabilities * np.log2(probabilities)).sum())
    assert words(symbols) == reference_words
    np.testing.assert_allclose(word_entropy(symbols), reference_entropy, atol=1e-12)

    reference = rng.normal(size=(500, 12))
    features = rng.normal(size=(200, 12))
    candidates = [40, 11, 5]
    prepared = prepare_breaks(reference, candidates)
    mapper = prepare_bin_mapper(features, prepared)
    for index, alphabet_size in enumerate(candidates):
        direct = discretize(features, alphabet_size, reference)
        cached = discretize(features, alphabet_size, reference, prepared[index])
        np.testing.assert_array_equal(cached, direct)
        bins = discretize_bins(features, alphabet_size, reference, prepared[index])
        mapped = bins_from_mapper(mapper, index, alphabet_size)
        np.testing.assert_array_equal(mapped, bins)
        np.testing.assert_array_equal(symbols_from_bins(bins, alphabet_size), direct)
        assert unique_row_count(bins) == len(set(words(direct)))


def test_xsax_adaptive_default_reports_selection():
    serie = repeated_series()
    detection = HmoXsax(w=12).fit(serie).detect(serie)
    diagnostics = detection.attrs["xsax_diagnostics"]
    assert diagnostics["alphabet_mode"] == "adaptive_collision"
    assert diagnostics["support_mode"] == "occupancy_budget"
    assert 5 <= diagnostics["selected_alphabet"] <= 40
    assert diagnostics["selected_qtd"] >= 2
    assert len(detection) == len(serie)


def test_xsax_fixed_api_remains_behaviorally_stable():
    serie = repeated_series()
    direct = HmoXsax(37, 3, 3).detect(serie)
    fitted = HmoXsax(a=37, w=3, qtd=3).fit(serie).detect(serie)
    assert direct["event"].tolist() == fitted["event"].tolist()


def test_lemod_has_one_class_and_pca_default():
    model = HmoLemod(sw=30, r=0.6)
    assert model.autoencoder_class is AutoencPcaE
    assert model.w == 12


def test_lemod_pca_is_deterministic_and_reports_configuration():
    serie = repeated_series()
    first = HmoLemod(sw=30, r=0.6).fit(serie).detect(serie)
    second = HmoLemod(sw=30, r=0.6).fit(serie).detect(serie)
    assert first["event"].tolist() == second["event"].tolist()
    diagnostics = first.attrs["lemod_diagnostics"]
    assert diagnostics["method"] == "LEMOD"
    assert diagnostics["representation"] == "PCA"
    assert diagnostics["autoencoder"] == "AutoencPcaE"
    assert diagnostics["selected_qtd"] >= 2
    assert len(first) == len(serie)
