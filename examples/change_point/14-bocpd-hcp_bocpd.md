# Change-Point Detection — Bayesian Online Change Point Detection (`HcpBocpd`)

## Objective

`HcpBocpd` runs native streaming Bayesian Online Change Point Detection with a conjugate autoregressive UPM and log-space epsilon pruning.


```python
from pyharbinger import HcpBocpd, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/14-bocpd-hcp_bocpd/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpBocpd().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    200  200   True  changepoint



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



![png](fig/14-bocpd-hcp_bocpd/output_6_0.png)



## References

- Adams, R. P., MacKay, D. J. C. (2007). Bayesian online changepoint detection. *arXiv:0710.3742*.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
