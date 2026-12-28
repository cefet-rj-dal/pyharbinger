# Online — Dependency-Free Kafka Seam (`HarSourceKafka`)

## Objective

Show how `HarSourceKafka` decouples streaming pipelines from any Kafka client dependency by delegating message polling to a `HarStreamCollector` (here `HarSimulatedCollector`).


```python
from pyharbinger import (
    HanrFft,
    HarOnlineSession,
    HarSimulatedCollector,
    HarSourceKafka,
    datasets,
    har_plot,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

collector = HarSimulatedCollector(serie)
source = HarSourceKafka(
    topic="sensors",
    bootstrap_servers="localhost:9092",
    group_id="pyharbinger-demo",
    collector=collector,
)

session = HarOnlineSession(source=source, detector=HanrFft(), warmup_size=30, batch_size=20)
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



![png](fig/07-kafka-stub/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
