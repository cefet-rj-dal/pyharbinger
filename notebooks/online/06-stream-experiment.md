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

# Online — Stream Experiment Grid (`har_stream_experiment`)

## Objective

Run a reproducible grid search over detectors, warmup sizes, batch sizes, and memory policies with `har_stream_experiment()`.

```python
from pyharbinger import (
    HanrFbiad,
    HanrFft,
    HarMemoryFull,
    HarMemoryLastObservations,
    HarSourceSimulated,
    datasets,
    har_stream_experiment,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

res = har_stream_experiment(
    detectors={"fft": HanrFft(), "fbiad": HanrFbiad()},
    source_factory=lambda: HarSourceSimulated(serie),
    warmup_grid=[30],
    batch_grid=[20, 30],
    memory_grid=[HarMemoryFull(), HarMemoryLastObservations(n=40)],
    reference=event,
)
res["summary"][["detector", "warmup_size", "batch_size", "memory", "F1"]]
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
