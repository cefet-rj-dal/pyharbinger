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

# Online — Execution Strategies

## Objective

Compare `HarOnlineRefitFull`, `HarOnlineDetectOnly`, and `HarOnlineIncremental` on a streaming anomaly detection session.

```python
from pyharbinger import (
    HanrFft,
    HarOnlineDetectOnly,
    HarOnlineIncremental,
    HarOnlineRefitFull,
    HarOnlineSession,
    HarSourceSimulated,
    datasets,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie = dataset["serie"]

for name, executor in [
    ("refit_full", HarOnlineRefitFull()),
    ("detect_only", HarOnlineDetectOnly()),
    ("incremental", HarOnlineIncremental()),
]:
    sess = HarOnlineSession(
        source=HarSourceSimulated(serie),
        detector=HanrFft(),
        executor=executor,
        warmup_size=30,
        batch_size=20,
    )
    sess.run()
    det = sess.collect_detection()
    print(f"{name:>12s} -> detected={det.index[det['event']].tolist()}")
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
