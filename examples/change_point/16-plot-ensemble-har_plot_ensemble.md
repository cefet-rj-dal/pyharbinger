# Change-Point Detection — Plotting Ensembles (`har_ensemble_plot`)

## Objective

Visualize both the fuzzy consensus score (`har_ensemble_plot`) and individual member votes (`har_ensemble_plot_models`) for a change-point ensemble.


```python
from pyharbinger import (
    HarEnsembleFuzzy,
    HcpAmoc,
    HcpBinseg,
    HcpPelt,
    datasets,
    har_ensemble_plot,
    har_ensemble_plot_models,
)

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]

model = HarEnsembleFuzzy(HcpAmoc(), HcpBinseg(Q=4), HcpPelt()).fit(serie)
detection = model.detect(serie)

_ = har_ensemble_plot(detection, serie)
```



![png](fig/16-plot-ensemble-har_plot_ensemble/output_1_0.png)




```python
_ = har_ensemble_plot_models(detection, serie)
```



![png](fig/16-plot-ensemble-har_plot_ensemble/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
