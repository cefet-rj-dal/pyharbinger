# Evaluation — Hard Evaluation (`HarEval`)

## Objective

Demonstrate exact (hard) event-detection evaluation with `HarEval`, computing the confusion matrix, accuracy, precision, recall, and F1 score.


```python
from pyharbinger import HanrFft, HarEval, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

model = HanrFft().fit(serie)
detection = model.detect(serie)

ev = HarEval().evaluate(detection["event"], event)
print(ev["confMatrix"])
print(f"Precision={ev['precision']:.3f}, Recall={ev['recall']:.3f}, F1={ev['F1']:.3f}")
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100
    Precision=1.000, Recall=1.000, F1=1.000



```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/07-evaluation-har_eval/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
