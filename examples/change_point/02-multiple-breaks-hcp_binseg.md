# Change-Point Detection — Binary Segmentation (`HcpBinseg`)

## Objective

`HcpBinseg` recursively partitions the series to locate multiple change points.


```python
from pyharbinger import HcpBinseg, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/02-multiple-breaks-hcp_binseg/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpBinseg(Q=4).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    199  199   True  changepoint
    311  311   True  changepoint
    348  348   True  changepoint
    388  388   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            3
    detection_FALSE           3          493


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/02-multiple-breaks-hcp_binseg/output_6_0.png)



## References

- Scott, A. J., Knott, M. (1974). A cluster analysis method for grouping means in the analysis of variance. *Biometrics*, 30(3), 507-512.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
