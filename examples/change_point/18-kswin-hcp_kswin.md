# Change-Point Detection — KSWIN (`HcpKswin`)

## Objective

`HcpKswin` compares recent and historical sliding windows via the Kolmogorov-Smirnov test to detect distributional drift.


```python
from pyharbinger import HcpKswin, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["abrupt"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/18-kswin-hcp_kswin/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpKswin(alpha=0.005, window_size=100, stat_size=30).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    106  106   True  changepoint
    188  188   True  changepoint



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



![png](fig/18-kswin-hcp_kswin/output_6_0.png)



## References

- Raab, C., Heusinger, M., Schleif, F.-M. (2020). Reactive soft prototype computing for concept drift streams. *Neurocomputing*, 416, 340-351.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
