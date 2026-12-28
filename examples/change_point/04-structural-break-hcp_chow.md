# Change-Point Detection — Chow Test (`HcpChow`)

## Objective

`HcpChow` performs a native structural-break test (mean + variance cost) to locate the dominant regime change.


```python
from pyharbinger import HcpChow, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/04-structural-break-hcp_chow/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpChow().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    199  199   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           3          496


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/04-structural-break-hcp_chow/output_6_0.png)



## References

- Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. *Econometrica*, 28(3), 591-605.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
