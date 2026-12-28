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

# Custom Extension — Transformation

## Objective

Write a custom preprocessing transformation (e.g., z-score standardization) that composes seamlessly with `pyharbinger` detectors and `har_plot()`.

```python
import numpy as np
from pyharbinger import Harbinger, datasets, har_plot

class ZScoreTransform:
    def fit(self, x):
        arr = np.asarray(x, dtype=float)
        self.mean_ = float(np.nanmean(arr))
        self.std_ = float(np.nanstd(arr)) or 1.0
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=float) - self.mean_) / self.std_

dataset = datasets.examples_anomalies()["point_anomaly"]
z = ZScoreTransform().fit(dataset["serie"]).transform(dataset["serie"])
_ = har_plot(Harbinger(), z, event=dataset["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
