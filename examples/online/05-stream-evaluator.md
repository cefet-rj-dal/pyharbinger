# Online — Stream Evaluator (`HarStreamEval`)

## Objective

Evaluate streaming detection quality and latency/cost metrics (Detection Proportion and Detection Latency) using `HarStreamEval`.


```python
from pyharbinger import (
    HanrFft,
    HarOnlineSession,
    HarSourceSimulated,
    HarStreamEval,
    datasets,
    har_plot,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

session = HarOnlineSession(
    source=HarSourceSimulated(serie),
    detector=HanrFft(),
    warmup_size=30,
    batch_size=20,
)
session.run()

ev = HarStreamEval().evaluate(session.collect_trace(), reference=event)
print(ev["summary"])
print(ev["hard_metrics"]["confMatrix"])
```

    {'n_observations': 101, 'n_detected': 3, 'mean_detection_probability': 0.017326732673267328, 'median_detection_probability': 0.0, 'mean_detection_lag_batches': 0.3333333333333333, 'median_detection_lag_batches': 0.0, 'mean_detection_lag_observations': 26.666666666666668, 'median_detection_lag_observations': 20.0, 'zero_lag_rate': 0.6666666666666666}
                     event_TRUE  event_FALSE
    detection_TRUE            1            2
    detection_FALSE           0           98



```python
_ = har_plot(session.detector, serie, session.collect_detection(), event)
```



![png](fig/05-stream-evaluator/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
