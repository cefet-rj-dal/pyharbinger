# Change-Point Detection — Generalized Fluctuation Test (`HcpGft`)

## Objective

`HcpGft` detects multiple structural breaks via native mean + variance segmentation with the Liu-Wu-Zidek (LWZ) penalty.


```python
from pyharbinger import HcpGft, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/05-structural-break-hcp_gft/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpGft().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    199  199   True  changepoint
    297  297   True  changepoint
    390  390   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            2
    detection_FALSE           3          494


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/05-structural-break-hcp_gft/output_6_0.png)



## References

- Bai, J., Perron, P. (2003). Computation and analysis of multiple structural change models. *Journal of Applied Econometrics*, 18(1), 1-22.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
