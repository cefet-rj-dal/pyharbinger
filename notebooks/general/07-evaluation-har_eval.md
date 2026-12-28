---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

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

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
