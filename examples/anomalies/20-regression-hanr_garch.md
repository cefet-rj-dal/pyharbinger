# Anomaly Detection — GARCH (`HanrGarch`)

## Objective

`HanrGarch` fits a native ARMA(1,1)-GARCH(1,1) model by maximum likelihood and flags large standardized residuals.


```python
import warnings
warnings.filterwarnings('ignore')

from pyharbinger import HanrGarch, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/20-regression-hanr_garch/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrGarch().fit(serie)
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



![png](fig/20-regression-hanr_garch/output_6_0.png)



## References

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
