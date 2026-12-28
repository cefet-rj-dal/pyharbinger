# Tutorial 05 — Model-Based Anomaly Detection

## Objective

After a density baseline, the next step is to model the expected dynamics of the series and inspect the residuals. `HanrArima` fits an automatic ARIMA model (reusing `pytspredit.fit_arima`) and flags large residuals as anomalies.


```python
import warnings
warnings.filterwarnings("ignore")

from pyharbinger import HanrArima, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
model = HanrArima().fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
```

        idx  event     type
    49   49   True  anomaly



```python
evaluation = model.evaluate(detection, dataset["event"])
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100
    F1: 1.0



```python
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```



![png](fig/05-model-based-anomaly-detection/output_3_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
