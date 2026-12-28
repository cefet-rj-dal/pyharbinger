---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Change-Point Detection — Fuzzy Consensus Ensemble (`HarEnsembleFuzzy`)

## Objective

Combine multiple change-point detectors (`HcpAmoc`, `HcpBinseg`, `HcpPelt`) with fuzzy temporal consensus via `HarEnsembleFuzzy`.

```python
from pyharbinger import (
    HarEnsembleFuzzy,
    HcpAmoc,
    HcpBinseg,
    HcpPelt,
    datasets,
    har_plot,
)

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]

model = HarEnsembleFuzzy(HcpAmoc(), HcpBinseg(Q=4), HcpPelt()).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
_ = har_plot(model, serie, detection, event)
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
