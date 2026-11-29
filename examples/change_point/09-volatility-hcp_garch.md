# Change-Point Detection — GARCH Volatility (`HcpGarch`)

## Objective

`HcpGarch` detects volatility and regime breaks using native ARMA(1,1)-GARCH(1,1) log-variance BIC segmentation fused with ChangeFinder on standardized residuals.


```python
import warnings
warnings.filterwarnings('ignore')

from pyharbinger import HcpGarch, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["volatility"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/09-volatility-hcp_garch/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpGarch().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    125  125   True  changepoint
    195  195   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            0            2
    detection_FALSE           1          197


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/09-volatility-hcp_garch/output_6_0.png)



## References

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
