# Anomaly Detection — k-Means Clustering (`HanctKmeans`, `seq=1`)

## Objective

`HanctKmeans` with `seq=1` clusters individual values and flags observations far from their assigned centroid.


```python
from pyharbinger import HanctKmeans, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/50-clustering-hanct_kmeans_anomaly/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanctKmeans(seq=1, centers=3).fit(serie)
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



![png](fig/50-clustering-hanct_kmeans_anomaly/output_6_0.png)



## References

- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *5th Berkeley Symp. Math. Statist. Prob.*
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
