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

# Online — Simulated Online Session (`HarOnlineSession`)

## Objective

Run a full online detection session over `examples_anomalies["point_anomaly"]` using `HarOnlineSession` and visualize the streaming detections with `har_plot()`.

```python
from pyharbinger import (
    HanrFft,
    HarMemoryFull,
    HarOnlineRefitFull,
    HarOnlineSession,
    HarSourceSimulated,
    datasets,
    har_plot,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

session = HarOnlineSession(
    source=HarSourceSimulated(serie),
    detector=HanrFft(),
    executor=HarOnlineRefitFull(),
    warmup_size=30,
    batch_size=20,
    memory=HarMemoryFull(),
)
session.run()
detection = session.collect_detection()
print(detection[detection["event"]])
```

```python
_ = har_plot(session.detector, serie, detection, event)
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
