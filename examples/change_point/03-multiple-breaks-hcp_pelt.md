# Change-Point Detection — PELT (`HcpPelt`)

## Objective

`HcpPelt` (Pruned Exact Linear Time) finds multiple optimal change points under a penalized cost function.


```python
from pyharbinger import HcpPelt, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/03-multiple-breaks-hcp_pelt/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HcpPelt().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event         type
    7      7   True  changepoint
    101  101   True  changepoint
    106  106   True  changepoint
    199  199   True  changepoint
    207  207   True  changepoint
    311  311   True  changepoint
    325  325   True  changepoint
    331  331   True  changepoint
    345  345   True  changepoint
    351  351   True  changepoint
    364  364   True  changepoint
    371  371   True  changepoint
    384  384   True  changepoint
    391  391   True  changepoint
    400  400   True  changepoint
    407  407   True  changepoint



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1           15
    detection_FALSE           3          481


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/03-multiple-breaks-hcp_pelt/output_6_0.png)



## References

- Killick, R., Fearnhead, P., Eckley, I. A. (2012). Optimal detection of changepoints with a linear computational cost. *JASA*, 107(500), 1590-1598.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
