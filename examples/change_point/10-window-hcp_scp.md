# Change-Point Detection — Segmented Change Point (`HcpScp`)

## Objective

`HcpScp` slides a window and compares piecewise linear fits on the left and right halves to flag structural breaks.


```python
from pyharbinger import HcpScp, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/10-window-hcp_scp/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpScp(sw_size=30).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    111  111   True  changepoint
    120  120   True  changepoint
    130  130   True  changepoint
    139  139   True  changepoint
    149  149   True  changepoint
    159  159   True  changepoint
    169  169   True  changepoint
    179  179   True  changepoint
    192  192   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            0            9
    detection_FALSE           4          487


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/10-window-hcp_scp/output_6_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
