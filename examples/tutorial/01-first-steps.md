# Tutorial 01 — First Steps

## Objective

This tutorial introduces the basic `pyharbinger` Experiment Line workflow (`fit -> detect -> evaluate`) using a labeled synthetic time series and the base `Harbinger` object.


```python
from pyharbinger import Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
dataset.head()
```




          serie  event
    0  1.000000  False
    1  0.968912  False
    2  0.877583  False
    3  0.731689  False
    4  0.540302  False



### Visualize the raw series

`har_plot()` renders the signal together with its ground-truth event labels before any detector is configured.


```python
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```



![png](fig/01-first-steps/output_3_0.png)



### Run the base contract

The base `Harbinger()` object is a no-op detector that returns the canonical detection table (`idx`, `event`, `type`), which every concrete detector extends.


```python
model = Harbinger().fit(dataset["serie"])
detection = model.detect(dataset["serie"])
detection.head()
```




       idx  event type
    0    0  False     
    1    1  False     
    2    2  False     
    3    3  False     
    4    4  False     



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
