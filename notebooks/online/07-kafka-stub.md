---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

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

```python
_ = har_plot(session.detector, serie, detection, event)
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
