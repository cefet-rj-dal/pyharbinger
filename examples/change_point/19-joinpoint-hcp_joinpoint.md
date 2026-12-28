# Change-Point Detection — Joinpoint Regression (`HcpJoinpoint`)

## Objective

`HcpJoinpoint` fits piecewise-linear segments via dynamic programming to identify slope/trend change points.


```python
from pyharbinger import HcpJoinpoint, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["mean_shift"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/19-joinpoint-hcp_joinpoint/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpJoinpoint(k_max=3).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event         type
    49   49   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/19-joinpoint-hcp_joinpoint/output_6_0.png)



## References

- Kim, H.-J., Fay, M. P., Feuer, E. J., Midthune, D. N. (2000). Permutation tests for joinpoint regression with applications to cancer rates. *Statistics in Medicine*, 19(3), 335-351.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
