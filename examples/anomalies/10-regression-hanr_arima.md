# Anomaly Detection — ARIMA (`HanrArima`)

## Objective

`HanrArima` fits an automatic ARIMA model (reusing `pytspredit.fit_arima`) and flags large in-sample residuals as anomalies.


```python
import warnings
warnings.filterwarnings('ignore')

from pyharbinger import HanrArima, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/10-regression-hanr_arima/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrArima().fit(serie)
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



![png](fig/10-regression-hanr_arima/output_6_0.png)



## References

- Box, G. E. P., Jenkins, G. M., Reinsel, G. C., Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control*. Wiley.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
