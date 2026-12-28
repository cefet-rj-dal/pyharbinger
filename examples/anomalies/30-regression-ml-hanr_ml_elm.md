# Anomaly Detection — ML Regression with ELM (`HanrMl` + `TsElm`)

## Objective

Use `HanrMl` with `pytspredit.TsElm` to forecast one step ahead over sliding windows, compute residuals, and flag unusual deviations as anomalies.


```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts
from pyharbinger import HanrMl, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/30-regression-ml-hanr_ml_elm/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrMl(ts.TsElm(ts.TsNormGminmax(), input_size=4, nhid=4, actfun='purelin')).fit(serie)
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



![png](fig/30-regression-ml-hanr_ml_elm/output_6_0.png)



## References

- Huang, G.-B., Zhu, Q.-Y., Siew, C.-K. (2006). Extreme learning machine: Theory and applications. *Neurocomputing*, 70(1-3), 489-501.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
