# Custom Extension — Anomaly Detector

## Objective

Subclass `Harbinger` to build a custom z-score anomaly detector that plugs directly into `evaluate()` and `har_plot()`.


```python
import numpy as np
from pyharbinger import Harbinger, datasets, har_plot

class ZScoreAnomaly(Harbinger):
    def __init__(self, threshold: float = 3.0):
        super().__init__()
        self.threshold = threshold

    def detect(self, serie, **kwargs):
        self._store_refs(serie)
        x = np.asarray(self.serie, dtype=float)
        z = np.abs((x - np.mean(x)) / (np.std(x) or 1.0))
        return self._restore_refs(anomalies=z > self.threshold, res=z)

dataset = datasets.examples_anomalies()["point_anomaly"]
model = ZScoreAnomaly(threshold=2.5).fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

    Empty DataFrame
    Columns: [idx, event, type]
    Index: []




![png](fig/02-anomaly-custom_anomaly/output_1_1.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
