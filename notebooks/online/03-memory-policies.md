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

# Online — Memory Policies

## Objective

Compare the three online memory retention policies: `HarMemoryFull`, `HarMemorySliding`, and `HarMemoryLastObservations`.

```python
from pyharbinger import (
    HanrFft,
    HarMemoryFull,
    HarMemoryLastObservations,
    HarMemorySliding,
    HarOnlineSession,
    HarSourceSimulated,
    datasets,
    har_memory_label,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie = dataset["serie"]

for mem in (HarMemoryFull(), HarMemorySliding(batches=2), HarMemoryLastObservations(n=40)):
    sess = HarOnlineSession(
        source=HarSourceSimulated(serie),
        detector=HanrFft(),
        warmup_size=30,
        batch_size=20,
        memory=mem,
    )
    sess.run()
    det = sess.collect_detection()
    print(f"{har_memory_label(mem):>22s} -> detected={det.index[det['event']].tolist()}")
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
