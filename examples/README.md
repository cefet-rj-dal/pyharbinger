# pyharbinger Examples

This directory contains the rendered Markdown examples generated from the executable notebooks under `notebooks/`. The collection mirrors the R [harbinger](https://github.com/cefet-rj-dal/harbinger) documentation 1:1, organized into a guided tutorial track and thematic reference collections.

## Documentation structure

If you are new to `pyharbinger`, start with the tutorials. If you already know the basic `fit -> detect -> evaluate` workflow, jump directly to any thematic folder below.

### Guided tutorial track

- [Tutorials](tutorial/README.md) — a 10-part learning sequence covering first contact with the package, data inspection, plotting, baseline anomaly detection, model-based detection, evaluation, change points, smoothing, symbolic encodings, and motif discovery.

### Thematic example collections

- [General examples](general/README.md) — orientation datasets, deviation measures, filter criteria, candidate selection, and hard/soft evaluation.
- [Dataset examples](datasets/README.md) — benchmark archives (Yahoo, NAB, UCR) and domain collections (MIT-BIH, Oil 3W, GECCO).
- [Transformation examples](transformations/README.md) — moving-average smoothing (`mas`) and symbolic encodings (`TransSax`, `TransXsax`).
- [Anomaly examples](anomalies/README.md) — baseline, spectral, decomposition, statistical, ML regression, supervised classification, clustering, discord, ensemble, and multivariate anomaly detectors. Deep-learning detectors (`HanAutoencoder`) live in `pydaltoolboxdp`.
- [Change-point examples](change_point/README.md) — single-break, multiple-break, structural-break, ChangeFinder, volatility, window, BOCPD, ensemble, and streaming drift detectors. Deep-learning `HcpWaypoint` lives in `pydaltoolboxdp`.
- [Motif examples](motifs/README.md) — Matrix Profile (`HmoMp`, `HdisMp`) and symbolic (`HmoSax`, `HmoXsax`, `HdisSax`) motif and discord discovery.
- [Online examples](online/README.md) — streaming sources, online sessions, memory policies, execution strategies, stream evaluation, experiment grids, and the dependency-free Kafka collector seam.
- [Custom examples](custom/README.md) — extending `pyharbinger` with custom transformations, anomaly/sequence/change-point/motif detectors, and custom evaluators.
