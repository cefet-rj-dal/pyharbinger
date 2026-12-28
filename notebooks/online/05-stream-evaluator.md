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

# Online — Stream Evaluator (`HarStreamEval`)

## Objective

Evaluate streaming detection quality and latency/cost metrics (Detection Proportion and Detection Latency) using `HarStreamEval`.

```python
from pyharbinger import (
    HanrFft,
    HarOnlineSession,
    HarSourceSimulated,
    HarStreamEval,
    datasets,
    har_plot,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

session = HarOnlineSession(
    source=HarSourceSimulated(serie),
    detector=HanrFft(),
    warmup_size=30,
    batch_size=20,
)
session.run()

ev = HarStreamEval().evaluate(session.collect_trace(), reference=event)
print(ev["summary"])
print(ev["hard_metrics"]["confMatrix"])
```

```python
_ = har_plot(session.detector, serie, session.collect_detection(), event)
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
