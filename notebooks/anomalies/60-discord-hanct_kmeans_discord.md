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

# Discord Detection — k-Means Subsequences (`HanctKmeans`, `seq=4`)

## Objective

`HanctKmeans` with `seq>1` clusters sliding subsequences and flags the most unusual subsequences as discords.

```python
from pyharbinger import HanctKmeans, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["sequence"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit, detect, and evaluate

```python
model = HanctKmeans(seq=4, centers=3).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

### Plot detections

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
