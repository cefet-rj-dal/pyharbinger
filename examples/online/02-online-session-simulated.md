# Online — Simulated Online Session (`HarOnlineSession`)

## Objective

Run a full online detection session over `examples_anomalies["point_anomaly"]` using `HarOnlineSession` and visualize the streaming detections with `har_plot()`.


```python
from pyharbinger import (
    HanrFft,
    HarMemoryFull,
    HarOnlineRefitFull,
    HarOnlineSession,
    HarSourceSimulated,
    datasets,
    har_plot,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

session = HarOnlineSession(
    source=HarSourceSimulated(serie),
    detector=HanrFft(),
    executor=HarOnlineRefitFull(),
    warmup_size=30,
    batch_size=20,
    memory=HarMemoryFull(),
)
session.run()
detection = session.collect_detection()
print(detection[detection["event"]])
```

        idx  event     type  detection_probability  detection_lag_batches  detection_lag_observations
    0     0   True  anomaly                   0.50                    1.0                        40.0
    49   49   True  anomaly                   0.75                    0.0                        20.0
    88   88   True  anomaly                   0.50                    0.0                        20.0



```python
_ = har_plot(session.detector, serie, detection, event)
```



![png](fig/02-online-session-simulated/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
