# Change-Point Detection — Page-Hinkley (`HcpPageHinkley`)

## Objective

`HcpPageHinkley` monitors cumulative deviations from the running mean to detect abrupt drift online.


```python
from pyharbinger import HcpPageHinkley, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["abrupt"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/17-page-hinkley-hcp_page_hinkley/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpPageHinkley(threshold=30, delta=0.005).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    104  104   True  changepoint
    192  192   True  changepoint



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



![png](fig/17-page-hinkley-hcp_page_hinkley/output_6_0.png)



## References

- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100-115.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
