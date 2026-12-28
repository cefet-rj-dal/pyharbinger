# Tutorial 08 — Smoothing with MAS

## Objective

`mas()` computes a simple moving average that attenuates local fluctuations and exposes broader trends or regime shifts.


```python
from pyharbinger import Harbinger, datasets, har_plot, mas

dataset = datasets.examples_changepoints()["mean_shift"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```



![png](fig/08-smoothing-with-mas/output_1_0.png)




```python
ma_5 = mas(dataset["serie"], order=5)
ma_15 = mas(dataset["serie"], order=15)

_ = har_plot(Harbinger(), ma_5, event=dataset["event"].iloc[4:].reset_index(drop=True))
```



![png](fig/08-smoothing-with-mas/output_2_0.png)




```python
_ = har_plot(Harbinger(), ma_15, event=dataset["event"].iloc[14:].reset_index(drop=True))
```



![png](fig/08-smoothing-with-mas/output_3_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
