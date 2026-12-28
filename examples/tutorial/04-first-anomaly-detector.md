# Tutorial 04 — First Anomaly Detector

## Objective

This tutorial introduces anomaly detection with a simple, interpretable baseline: `HanrHistogram`. Points that fall in low-density histogram bins are flagged as anomalies.


```python
from pyharbinger import HanrHistogram, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```



![png](fig/04-first-anomaly-detector/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrHistogram(density_threshold=0.05).fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
```

        idx  event     type
    0     0   True  anomaly
    49   49   True  anomaly



```python
evaluation = model.evaluate(detection, dataset["event"])
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            1
    detection_FALSE           0           99
    F1: 0.6666666666666666


### Plot detections against ground truth


```python
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```



![png](fig/04-first-anomaly-detector/output_6_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
