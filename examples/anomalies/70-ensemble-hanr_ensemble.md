# Anomaly Detection — Majority-Vote Ensemble (`HarEnsemble`)

## Objective

Combine multiple anomaly detectors (`HanrFft`, `HanrFbiad`, `HanrHistogram`) using majority voting via `HarEnsemble`.


```python
from pyharbinger import (
    HanrFbiad,
    HanrFft,
    HanrHistogram,
    HarEnsemble,
    datasets,
    har_plot,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

model = HarEnsemble(HanrFft(), HanrFbiad(), HanrHistogram()).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event     type
    49   49   True  anomaly



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
_ = har_plot(model, serie, detection, event)
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100




![png](fig/70-ensemble-hanr_ensemble/output_2_1.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
