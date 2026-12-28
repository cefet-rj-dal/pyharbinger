# General Orientation — `examples_harbinger`

## Objective

Inspect the general `examples_harbinger` collection — starting with the curated multi-regime synthetic suite (`multiregime`, `multiregime_trend_season`, `multiregime_drift_volatility`, `multiregime_motif_discord`, `multiregime_multivariate`) alongside the reference series (`nonstationarity`, global temperature, multidimensional, and Seattle) — using the base `Harbinger` contract and `har_plot()`.


```python
from pyharbinger import Harbinger, datasets, har_plot

col = datasets.examples_harbinger()
print("Available series:", list(col.keys()))
```

    Available series: ['multiregime', 'multiregime_trend_season', 'multiregime_drift_volatility', 'multiregime_motif_discord', 'multiregime_multivariate', 'nonstationarity', 'global_temperature_yearly', 'global_temperature_monthly', 'multidimensional', 'seattle_week', 'seattle_daily']



```python
model = Harbinger()
for name in (
    "multiregime",
    "multiregime_trend_season",
    "multiregime_drift_volatility",
    "multiregime_motif_discord",
    "multiregime_multivariate",
    "nonstationarity",
    "global_temperature_yearly",
    "seattle_week",
):
    df = col[name]
    det = model.fit(df["serie"]).detect(df["serie"])
    _ = har_plot(model, df["serie"], det, df["event"])
```



![png](fig/01-orientation-examples_harbinger/output_2_0.png)





![png](fig/01-orientation-examples_harbinger/output_2_1.png)





![png](fig/01-orientation-examples_harbinger/output_2_2.png)





![png](fig/01-orientation-examples_harbinger/output_2_3.png)





![png](fig/01-orientation-examples_harbinger/output_2_4.png)





![png](fig/01-orientation-examples_harbinger/output_2_5.png)





![png](fig/01-orientation-examples_harbinger/output_2_6.png)





![png](fig/01-orientation-examples_harbinger/output_2_7.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
