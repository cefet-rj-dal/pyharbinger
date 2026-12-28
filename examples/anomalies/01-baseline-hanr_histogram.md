# Anomaly Detection — Histogram Density (`HanrHistogram`)

## Objective

`HanrHistogram` builds an empirical histogram of the series and flags points falling into low-density bins.


```python
from pyharbinger import HanrHistogram, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/01-baseline-hanr_histogram/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrHistogram(density_threshold=0.05).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event     type
    0     0   True  anomaly
    49   49   True  anomaly



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            1
    detection_FALSE           0           99
    F1: 0.6666666666666666


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/01-baseline-hanr_histogram/output_6_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
