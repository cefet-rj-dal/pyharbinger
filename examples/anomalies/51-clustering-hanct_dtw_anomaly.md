# Anomaly Detection — DTW + DBA Clustering (`HanctDtw`, `seq=1`)

## Objective

`HanctDtw` uses native Dynamic Time Warping with Sakoe-Chiba band and DBA centroids to flag anomalous points (`seq=1`).


```python
from pyharbinger import HanctDtw, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/51-clustering-hanct_dtw_anomaly/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanctDtw(seq=1, centers=3).fit(serie)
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



![png](fig/51-clustering-hanct_dtw_anomaly/output_6_0.png)



## References

- Sakoe, H., Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. *IEEE TASSP*, 26(1), 43-49.
- Petitjean, F., Ketterlin, A., Gancarski, P. (2011). A global averaging method for dynamic time warping, with applications to clustering. *Pattern Recognition*, 44(3), 678-693.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
