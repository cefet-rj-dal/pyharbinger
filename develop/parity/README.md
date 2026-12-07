# R ↔ Python parity — `harbinger` → `pyharbinger`

Reproducible artifacts that verify, family by family, that `pyharbinger` reproduces the R
package `harbinger` (time-series event detection: anomalies, change points, motifs/discords).
Methodology and the authoritative verdict matrix: `../parity_result.md` (standard: `../parity.md`).
Canonical cross-port parity authority: `../../../pydaltoolbox/develop/parity.md` (§11).

**Profile:** R — *reimplementation* (R and Python are independent implementations; tolerance
is tied to the mechanism: exact ≤1e-9 for deterministic code, looser for stochastic/backend).

## How it works

Each family has an R generator `<family>.R` that `pkgload::load_all`s the R `harbinger`
checkout, runs the R side on a frozen input, and writes a committed JSON reference
`<family>_ref.json`. The Python guard `tests/test_quality_<family>.py` loads that JSON and
compares the Python output to it. The guards are **R-free at test time** (the JSON is
committed); R is needed only to *regenerate* a reference.

## Families

| Family | Generator | Reference | Guard |
|---|---|---|---|
| Core / evaluation | `core.R` | `core_ref.json` | `test_quality_core.py` |
| Anomaly detectors | `anomalies.R` | `anomalies_ref.json` | `test_quality_anomalies.py` |
| Change-point detectors | `changepoints.R` | `changepoints_ref.json` | `test_quality_changepoints.py` |
| Multivariate clustering | `clustering_mv.R` | `clustering_mv_ref.json` | `test_quality_clustering_mv.py` |
| Online ensemble | `ensemble_online.R` | `ensemble_online_ref.json` | `test_quality_ensemble_online.py` |
| Symbolic / matrix profile | `symbolic_mp.R` | `symbolic_mp_ref.json` | `test_quality_symbolic_mp.py` |
| Datasets | `datasets.R` | `datasets_ref.json` | `test_quality_datasets.py` |

## Regenerate a reference

Run the generator from the repo root with the R `harbinger` checkout available (each
generator's header states its exact command). Example:

```sh
/c/R/R-4.5.0/bin/Rscript.exe develop/parity/core.R   # writes core_ref.json
```
