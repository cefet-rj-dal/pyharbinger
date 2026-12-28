# General Orientation — `examples_anomalies`

## Objective

Inspect the 10 labeled synthetic series in `examples_anomalies` used across anomaly detection examples and parity benchmarks.


```python
from pyharbinger import Harbinger, datasets, har_plot

col = datasets.examples_anomalies()
print("Available series:", list(col.keys()))
```

    Available series: ['point_anomaly', 'contextual', 'trend', 'multiple', 'sequence', 'train_test', 'train_test_warped', 'increasing_amplitude', 'decreasing_amplitude', 'volatile']



```python
model = Harbinger()
for name in ("point_anomaly", "contextual", "trend", "multiple"):
    df = col[name]
    det = model.fit(df["serie"]).detect(df["serie"])
    _ = har_plot(model, df["serie"], det, df["event"])
```



![png](fig/02-orientation-examples_anomalies/output_2_0.png)





![png](fig/02-orientation-examples_anomalies/output_2_1.png)





![png](fig/02-orientation-examples_anomalies/output_2_2.png)





![png](fig/02-orientation-examples_anomalies/output_2_3.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
