# Discord Detection — k-Means Subsequences (`HanctKmeans`, `seq=4`)

## Objective

`HanctKmeans` with `seq>1` clusters sliding subsequences and flags the most unusual subsequences as discords.


```python
from pyharbinger import HanctKmeans, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["sequence"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/60-discord-hanct_kmeans_discord/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanctKmeans(seq=4, centers=3).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event     type  seq  seqlen
    51   51   True  discord  4.0     4.0



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            0            1
    detection_FALSE           1           99
    F1: nan


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/60-discord-hanct_kmeans_discord/output_6_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
