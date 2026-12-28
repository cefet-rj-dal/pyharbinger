# Anomaly Detection — ML Regression with MLP (`HanrMl` + `TsMlp`)

## Objective

Use `HanrMl` with `pytspredit.TsMlp` to forecast one step ahead over sliding windows, compute residuals, and flag unusual deviations as anomalies.


```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts
from pyharbinger import HanrMl, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/31-regression-ml-hanr_ml_mlp/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrMl(ts.TsMlp(ts.TsNormGminmax(), input_size=5, size=3, decay=0)).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event     type
    49   49   True  anomaly



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100
    F1: 1.0


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/31-regression-ml-hanr_ml_mlp/output_6_0.png)



## References

- Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533-536.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
