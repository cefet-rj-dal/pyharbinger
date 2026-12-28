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

# Evaluation — Soft Evaluation (`HarEvalSoft`)

## Objective

Demonstrate SoftED (`HarEvalSoft`), which uses a tolerance window `sw` and the Hungarian algorithm to award partial credit when a detection lands close to a ground-truth event.

```python
from pyharbinger import HanrFft, HarEvalSoft, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

model = HanrFft().fit(serie)
detection = model.detect(serie)

ev = HarEvalSoft(sw_size=15).evaluate(detection["event"], event)
print(ev["confMatrix"])
print(f"Soft Precision={ev['precision']:.3f}, Recall={ev['recall']:.3f}, F1={ev['F1']:.3f}")
```

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Salles, R., Escobar, L., Baroni, L., Zorrilla, R., Ziviani, A., Kreischer, V., Delicato, F., Pires, P. F., Maia, L., Coutinho, R., Assis, L., Ogasawara, E. (2020). Evaluating temporal bias in time series event detection methods. *Information Sciences*.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
