# Utilities — Filter Criteria and Candidate Selection

## Objective

Show how residual-based detectors can swap their outlier filter (`har_filter_gaussian`, `har_filter_boxplot`, `har_filter_mad`, `har_filter_grubbs`, `har_filter_ratio`) and candidate-selection rule (`har_candidate_selection_firstgroup`, `har_candidate_selection_highgroup`, `har_candidate_selection_referencedistribution`).


```python
from pyharbinger import (
    HanrFft,
    datasets,
    har_candidate_selection_firstgroup,
    har_candidate_selection_highgroup,
    har_filter_boxplot,
    har_filter_gaussian,
    har_filter_mad,
    har_plot,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

for name, flt, sel in [
    ("gaussian + highgroup", har_filter_gaussian, har_candidate_selection_highgroup),
    ("boxplot + firstgroup", har_filter_boxplot, har_candidate_selection_firstgroup),
    ("mad + highgroup", har_filter_mad, har_candidate_selection_highgroup),
]:
    m = HanrFft()
    m.har_outliers = flt
    m.har_outliers_check = sel
    m.fit(serie)
    det = m.detect(serie)
    print(f"{name}: detected={det.index[det['event']].tolist()}")
```

    gaussian + highgroup: detected=[49]
    boxplot + firstgroup: detected=[0, 43, 100]
    mad + highgroup: detected=[0, 7, 49, 93, 100]



```python
model = HanrFft()
model.har_outliers = har_filter_mad
model.fit(serie)
det = model.detect(serie)
_ = har_plot(model, serie, det, event)
```



![png](fig/06-utilities-examples_filter_criteria_candidate_selection/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
