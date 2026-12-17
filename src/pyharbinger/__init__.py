"""pyharbinger -- A unified time series event detection framework.

Python port of the R ``harbinger`` framework, the capstone of the DAL family.
It builds on ``pydaltoolbox`` (the Experiment Line foundation) and ``pytspredit``
(time series prediction) to unify many event-detection methods -- anomalies,
change points, and motifs/discords -- under one interface (``fit`` -> ``detect``
-> ``evaluate``) and a common evaluation protocol, wrapping numpy / pandas /
scikit-learn / scipy / ruptures with thin adapters.
"""
from __future__ import annotations

from . import datasets, utils
from .anomaly import (
    HanrArima,
    HanrFbiad,
    HanrFft,
    HanrFftAmoc,
    HanrFftAmocCusum,
    HanrFftBinseg,
    HanrFftBinsegCusum,
    HanrFftSma,
    HanrHistogram,
    HanrMl,
)
from .changepoint import (
    HcpAmoc,
    HcpBinseg,
    HcpBocpd,
    HcpCfArima,
    HcpCfEts,
    HcpCfLr,
    HcpChow,
    HcpGft,
    HcpJoinpoint,
    HcpKswin,
    HcpPageHinkley,
    HcpPelt,
    HcpScp,
)
from .classification import HancMl
from .clustering import HanctDtw, HanctKmeans
from .decomposition import HanrEmd, HanrRemd, HanrRtad, HanrWavelet
from .ensemble import HarEnsemble, HarEnsembleFuzzy
from .evaluation import HarEval, HarEvalSoft
from .garch import HanrGarch, HcpGarch
from .harbinger import Harbinger
from .lemod import HmoLemod
from .matrix_profile import HdisMp, HmoMp
from .multivariate import HmuPca
from .online import (
    HarMemoryFull,
    HarMemoryLastObservations,
    HarMemorySliding,
    HarOnlineDetectOnly,
    HarOnlineIncremental,
    HarOnlineRefitFull,
    HarOnlineSession,
    HarSimulatedCollector,
    HarSourceCallback,
    HarSourceDataframe,
    HarSourceKafka,
    HarSourceSimulated,
    HarStreamCollector,
    har_memory_label,
)
from .plots import har_ensemble_plot, har_ensemble_plot_models, har_plot
from .streaming import HarStreamEval, har_stream_experiment
from .symbolic import HdisSax, HmoSax, HmoXsax, TransSax, TransXsax
from .utils import (
    har_candidate_selection_firstgroup,
    har_candidate_selection_highgroup,
    har_candidate_selection_referencedistribution,
    har_deviation_huber,
    har_deviation_l1,
    har_deviation_l2,
    har_filter_boxplot,
    har_filter_gaussian,
    har_filter_grubbs,
    har_filter_mad,
    har_filter_none,
    har_filter_ratio,
    mas,
)

__version__ = "2.3.717"

__all__ = [
    "HancMl",
    "HanctDtw",
    "HanctKmeans",
    "HanrArima",
    "HanrEmd",
    "HanrFbiad",
    "HanrFft",
    "HanrFftAmoc",
    "HanrFftAmocCusum",
    "HanrFftBinseg",
    "HanrFftBinsegCusum",
    "HanrFftSma",
    "HanrGarch",
    "HanrHistogram",
    "HanrMl",
    "HanrRemd",
    "HanrRtad",
    "HanrWavelet",
    "HarEnsemble",
    "HarEnsembleFuzzy",
    "HarEval",
    "HarEvalSoft",
    "HarMemoryFull",
    "HarMemoryLastObservations",
    "HarMemorySliding",
    "HarOnlineDetectOnly",
    "HarOnlineIncremental",
    "HarOnlineRefitFull",
    "HarOnlineSession",
    "HarSimulatedCollector",
    "HarSourceCallback",
    "HarSourceDataframe",
    "HarSourceKafka",
    "HarSourceSimulated",
    "HarStreamCollector",
    "HarStreamEval",
    "Harbinger",
    "HcpAmoc",
    "HcpBinseg",
    "HcpBocpd",
    "HcpCfArima",
    "HcpCfEts",
    "HcpCfLr",
    "HcpChow",
    "HcpGarch",
    "HcpGft",
    "HcpJoinpoint",
    "HcpKswin",
    "HcpPageHinkley",
    "HcpPelt",
    "HcpScp",
    "HdisMp",
    "HdisSax",
    "HmoLemod",
    "HmoMp",
    "HmoSax",
    "HmoXsax",
    "HmuPca",
    "TransSax",
    "TransXsax",
    "datasets",
    "har_candidate_selection_firstgroup",
    "har_candidate_selection_highgroup",
    "har_candidate_selection_referencedistribution",
    "har_deviation_huber",
    "har_deviation_l1",
    "har_deviation_l2",
    "har_ensemble_plot",
    "har_ensemble_plot_models",
    "har_filter_boxplot",
    "har_filter_gaussian",
    "har_filter_grubbs",
    "har_filter_mad",
    "har_filter_none",
    "har_filter_ratio",
    "har_memory_label",
    "har_plot",
    "har_stream_experiment",
    "mas",
    "utils",
]
