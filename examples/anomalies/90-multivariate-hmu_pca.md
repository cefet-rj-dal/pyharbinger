# Multivariate Anomaly Detection — PCA (`HmuPca`)

## Objective

Detect anomalies in a multivariate time series using `HmuPca`, which projects observations onto the leading principal components and flags large reconstruction errors.


```python
import pandas as pd
from pyharbinger import HmuPca, datasets, har_plot

raw = datasets.examples_harbinger()["multidimensional"]
features = raw[["serie", "x"]]
event = raw["event"]

model = HmuPca().fit(features)
detection = model.detect(features)
print(detection[detection["event"]])
```

         idx  event     type
    112  112   True  anomaly
    137  137   True  anomaly
    153  153   True  anomaly
    157  157   True  anomaly
    174  174   True  anomaly
    180  180   True  anomaly



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
_ = har_plot(model, raw["serie"], detection, event)
```

                     event_TRUE  event_FALSE
    detection_TRUE            0            6
    detection_FALSE           1          193




![png](fig/90-multivariate-hmu_pca/output_2_1.png)



## References

- Jolliffe, I. T. (2002). *Principal Component Analysis*. Springer.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
