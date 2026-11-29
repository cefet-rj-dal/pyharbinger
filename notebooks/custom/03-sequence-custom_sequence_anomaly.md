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

# Custom Extension — Sequence Anomaly Detector

## Objective

Subclass `Harbinger` to flag anomalous subsequences (`seq`, `seqlen`) based on sliding-window variance.

```python
import numpy as np
import pandas as pd
from pyharbinger import Harbinger, datasets, har_plot

class RollingVarDiscord(Harbinger):
    def __init__(self, seqlen: int = 8):
        super().__init__()
        self.seqlen = seqlen

    def detect(self, serie, **kwargs):
        self._store_refs(serie)
        x = np.asarray(self.serie, dtype=float)
        n = len(x)
        w = self.seqlen
        scores = np.array([np.var(x[i : i + w]) for i in range(n - w + 1)])
        best = int(np.argmax(scores))
        mask = np.zeros(n, dtype=bool)
        mask[best] = True
        det = self._restore_refs(anomalies=mask)
        det["seq"] = None
        det["seqlen"] = np.nan
        det.loc[det["event"], "seq"] = "discord_1"
        det.loc[det["event"], "seqlen"] = w
        det.loc[det["event"], "type"] = "discord"
        return det

dataset = datasets.examples_anomalies()["sequence"]
model = RollingVarDiscord(seqlen=8).fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
