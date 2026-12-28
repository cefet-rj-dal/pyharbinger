# Anomaly Detection — REMD (`HanrRemd`)

## Objective

`HanrRemd` combines native EMD decomposition with ARIMA residual modeling (`TsArima`) to detect anomalies.


```python
import warnings
warnings.filterwarnings('ignore')

from pyharbinger import HanrRemd, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/21-regression-hanr_remd/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrRemd().fit(serie)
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



![png](fig/21-regression-hanr_remd/output_6_0.png)



## References

- Huang, N. E., et al. (1998). The empirical mode decomposition and the Hilbert spectrum. *Proc. R. Soc. Lond. A*, 454, 903-995.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
