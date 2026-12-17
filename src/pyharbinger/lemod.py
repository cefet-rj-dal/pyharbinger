"""Latent-encoding adaptive motif discovery (LEMOD)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .adaptive_symbolic import (
    calibrate_support,
    code_width,
    rank_motifs,
    select_alphabet,
    sliding_windows,
)
from .harbinger import Harbinger

__all__ = ["HmoLemod"]


def _default_autoencoder_class():
    """Lazily load the default PCA autoencoder to avoid circular imports."""
    from pydaltoolboxdp.pca_autoencoder import AutoencPcaE

    return AutoencPcaE


class HmoLemod(Harbinger):
    """Discover motifs through a configurable latent representation.

    LEMOD normalizes sliding windows, maps them into a latent space through one
    autoencoder, and applies collision-based symbolic resolution plus
    occupancy-calibrated recurrence support. It is one method with a pluggable
    representation. The recommended and default encoder is
    :class:`pydaltoolboxdp.AutoencPcaE`, an analytically fitted tied linear
    autoencoder whose frozen forward pass is executed by PyTorch.

    Parameters
    ----------
    sw:
        Input sliding-window length (default 30).
    r:
        Compression ratio in ``(0, 1)``. The latent width is
        ``round(sw * (1-r))``.
    t:
        Initial temporal fraction used for normalization and encoder fitting.
    autoencoder_class:
        DAL-compatible encoder class. Defaults to ``AutoencPcaE``.
    autoencoder_kwargs:
        Keyword arguments passed to the encoder, such as ``device="cuda"``.
    latent_adapter:
        Optional callable mapping the encoder output to a finite matrix with
        the configured latent width.
    alphabet_candidates:
        Candidate symbolic resolutions evaluated from largest to smallest.
    collision_floor:
        Minimum exact-word collision rate.
    qtd:
        Minimum recurrence support before occupancy calibration.
    false_motif_budget:
        Maximum expected number of false recurrent words.
    exclusion_radius, nms_radius:
        Temporal exclusion and non-maximum-suppression radii. ``None`` uses
        ``sw``.
    seed:
        Reproducibility seed forwarded to compatible iterative encoders.

    References
    ----------
    - Baldi P, Hornik K (1989). Neural networks and principal component
      analysis: Learning from examples without local minima. Neural Networks
      2(1), 53-58. doi:10.1016/0893-6080(89)90014-2
    - Lin J, Keogh E, Lonardi S, Chiu B (2007). A symbolic representation of
      time series, with implications for streaming algorithms. Data Mining and
      Knowledge Discovery 15, 107-144. doi:10.1007/s10618-007-0064-z
    - Chao A (1984). Nonparametric estimation of the number of classes in a
      population. Scandinavian Journal of Statistics 11(4), 265-270.
    - Ogasawara E, Salles R, Porto F, Pacitti E (2025). Event Detection in Time
      Series. Springer. doi:10.1007/978-3-031-75941-3

    Porting
    -------
    Mirrors ``hmo_lemod.R``. The default PCA configuration uses the same
    temporal fit split, type-8 empirical quantiles, collision rule, occupancy
    equation, ranking, exclusion, and non-maximum suppression.
    """

    def __init__(
        self,
        sw: int = 30,
        r: float = 0.6,
        t: float = 0.3,
        autoencoder_class: type | None = None,
        autoencoder_kwargs: dict | None = None,
        latent_adapter: Callable | None = None,
        alphabet_candidates=range(40, 4, -1),
        collision_floor: float = 0.10,
        qtd: int = 2,
        false_motif_budget: float = 10,
        exclusion_radius: int | None = None,
        nms_radius: int | None = None,
        seed: int = 42,
    ):
        super().__init__()
        if autoencoder_class is None:
            autoencoder_class = _default_autoencoder_class()
        if int(sw) < 2 or not 0 < r < 1 or not 0 < t <= 1:
            raise ValueError("sw must be at least two, r in (0,1), and t in (0,1]")
        if not callable(autoencoder_class) or (latent_adapter is not None and not callable(latent_adapter)):
            raise ValueError("autoencoder_class and latent_adapter must be callable")
        self.sw = int(sw)
        self.r = float(r)
        self.w = round(self.sw * (1 - self.r))
        self.t = float(t)
        self.autoencoder_class = autoencoder_class
        self.autoencoder_kwargs = dict(autoencoder_kwargs or {})
        self.latent_adapter = latent_adapter or (lambda value: value)
        self.alphabet_candidates = sorted({int(value) for value in alphabet_candidates}, reverse=True)
        self.collision_floor = float(collision_floor)
        self.qtd = int(qtd)
        self.false_motif_budget = float(false_motif_budget)
        self.exclusion_radius = self.sw if exclusion_radius is None else int(exclusion_radius)
        self.nms_radius = self.sw if nms_radius is None else int(nms_radius)
        self.seed = int(seed)

    def _adapt_latent(self, latent) -> np.ndarray:
        latent = np.asarray(self.latent_adapter(np.asarray(latent)), dtype=float)
        if latent.ndim != 2 or latent.shape[1] != self.w or not np.isfinite(latent).all():
            raise ValueError("the autoencoder returned an incompatible latent representation")
        return latent

    def fit(self, serie, **kwargs):
        del kwargs
        self._store_refs(serie)
        if len(self.serie) < self.sw:
            raise ValueError("series length must be at least sw")
        n_windows = len(self.serie) - self.sw + 1
        self.n_train_windows = max(2, min(n_windows, int(np.floor(n_windows * self.t))))
        self.n_train_samples = min(len(self.serie), self.n_train_windows + self.sw - 1)
        training_samples = self.serie[: self.n_train_samples]
        self.normalizer_mean_ = float(np.mean(training_samples))
        self.normalizer_scale_ = float(np.std(training_samples, ddof=1))
        if not np.isfinite(self.normalizer_scale_) or self.normalizer_scale_ < 1e-12:
            self.normalizer_scale_ = 1.0
        normalized = (self.serie - self.normalizer_mean_) / self.normalizer_scale_
        windows = sliding_windows(normalized, self.sw)
        training_windows = np.asarray(windows[: self.n_train_windows], dtype=float)
        np.random.seed(self.seed)
        parameters = {
            "input_size": self.sw,
            "encoding_size": self.w,
            **self.autoencoder_kwargs,
        }
        self.autoencoder_ = self.autoencoder_class(**parameters)
        self.autoencoder_.fit(training_windows)
        self.latent_reference_ = self._adapt_latent(
            self.autoencoder_.transform(training_windows)
        )
        return self

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        del kwargs
        if not hasattr(self, "autoencoder_"):
            self.fit(serie)
        self._store_refs(serie)
        normalized = (self.serie - self.normalizer_mean_) / self.normalizer_scale_
        windows = sliding_windows(normalized, self.sw)
        latent = self._adapt_latent(self.autoencoder_.transform(windows))
        selected, trials, floor_reached = select_alphabet(
            latent, self.latent_reference_, self.alphabet_candidates, self.collision_floor
        )
        occupancy = calibrate_support(
            selected["words"], self.qtd, self.false_motif_budget
        )
        ranked = rank_motifs(
            selected["words"], selected["symbols"], occupancy["selected_qtd"],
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
        seqlen_full[detection["event"].to_numpy()] = self.sw
        entropy_full[self.non_na] = entropies
        detection["seq"] = seq_full
        detection["seqlen"] = seqlen_full
        detection["entropy"] = entropy_full
        detection.attrs["lemod_diagnostics"] = {
            "method": "LEMOD",
            "autoencoder": self.autoencoder_class.__name__,
            "representation": (
                "PCA" if self.autoencoder_class.__name__ == "AutoencPcaE" else "latent"
            ),
            "input_window": self.sw,
            "latent_width": self.w,
            "training_fraction": self.t,
            "n_train_samples": self.n_train_samples,
            "n_train_windows": self.n_train_windows,
            "alphabet_candidates": self.alphabet_candidates,
            "selected_alphabet": selected["alphabet_size"],
            "symbolic_code_width": code_width(selected["alphabet_size"]),
            "collision_floor": self.collision_floor,
            "collision_floor_reached": floor_reached,
            "collision_rate": selected["collision_rate"],
            "alphabet_trials": trials,
            "minimum_qtd": self.qtd,
            "selected_qtd": occupancy["selected_qtd"],
            "occupancy_model": occupancy,
            "n_windows": len(selected["words"]),
            "n_unique_words": selected["n_unique_words"],
            "eligible_words": len(ranked["ranking"]),
            "accepted_words": ranked["accepted_words"],
            "occurrences_before_nms": ranked["occurrences_before_nms"],
            "occurrences_after_nms": int(detection["event"].sum()),
        }
        return detection
