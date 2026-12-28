# General Orientation — `examples_changepoints`

## Objective

Inspect the 7 labeled series in `examples_changepoints` covering abrupt shifts, incremental ramps, sinusoidal regimes, volatility changes, and complex multi-regime signals.


```python
from pyharbinger import Harbinger, datasets, har_plot

col = datasets.examples_changepoints()
print("Available series:", list(col.keys()))
```

    Available series: ['mean_shift', 'sinusoidal', 'incremental', 'abrupt', 'volatility', 'increasing_amplitude', 'multiregime']



```python
model = Harbinger()
for name in ("mean_shift", "abrupt", "volatility", "multiregime"):
    df = col[name]
    det = model.fit(df["serie"]).detect(df["serie"])
    _ = har_plot(model, df["serie"], det, df["event"])
```



![png](fig/03-orientation-examples_changepoints/output_2_0.png)





![png](fig/03-orientation-examples_changepoints/output_2_1.png)





![png](fig/03-orientation-examples_changepoints/output_2_2.png)





![png](fig/03-orientation-examples_changepoints/output_2_3.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
