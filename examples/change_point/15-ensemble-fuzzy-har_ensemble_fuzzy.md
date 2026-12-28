# Change-Point Detection — Fuzzy Consensus Ensemble (`HarEnsembleFuzzy`)

## Objective

Combine multiple change-point detectors (`HcpAmoc`, `HcpBinseg`, `HcpPelt`) with fuzzy temporal consensus via `HarEnsembleFuzzy`.


```python
from pyharbinger import (
    HarEnsembleFuzzy,
    HcpAmoc,
    HcpBinseg,
    HcpPelt,
    datasets,
    har_plot,
)

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]

model = HarEnsembleFuzzy(HcpAmoc(), HcpBinseg(Q=4), HcpPelt()).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    199  199   True  changepoint
    311  311   True  changepoint
    388  388   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
_ = har_plot(model, serie, detection, event)
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            2
    detection_FALSE           3          494




![png](fig/15-ensemble-fuzzy-har_ensemble_fuzzy/output_2_1.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
