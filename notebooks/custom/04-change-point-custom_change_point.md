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

# Custom Extension — Change-Point Detector

## Objective

Subclass `Harbinger` to implement a custom mean-shift change-point detector that returns `type == "changepoint"`.

```python
import numpy as np
from pyharbinger import Harbinger, datasets, har_plot

class SimpleMeanShiftCp(Harbinger):
    def __init__(self, min_seg: int = 10):
        super().__init__()
        self.min_seg = min_seg

    def detect(self, serie, **kwargs):
        self._store_refs(serie)
        x = np.asarray(self.serie, dtype=float)
        n = len(x)
        gaps = [
            abs(np.mean(x[:t]) - np.mean(x[t:]))
            for t in range(self.min_seg, n - self.min_seg)
        ]
        cp = self.min_seg + int(np.argmax(gaps))
        mask = np.zeros(n, dtype=bool)
        mask[cp] = True
        return self._restore_refs(change_points=mask)

dataset = datasets.examples_changepoints()["abrupt"]
model = SimpleMeanShiftCp().fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
