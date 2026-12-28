# Change-Point Detection — AMOC (`HcpAmoc`)

## Objective

`HcpAmoc` (At Most One Change) searches for a single most significant structural break in a univariate series.


```python
from pyharbinger import HcpAmoc, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/01-single-break-hcp_amoc/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpAmoc().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    388  388   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            0            1
    detection_FALSE           4          495


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/01-single-break-hcp_amoc/output_6_0.png)



## References

- Hinkley, D. V. (1970). Inference about the change-point in a sequence of random variables. *Biometrika*, 57(1), 1-17.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
