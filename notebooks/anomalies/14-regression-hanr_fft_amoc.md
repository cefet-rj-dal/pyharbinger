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

# Anomaly Detection — FFT + AMOC (`HanrFftAmoc`)

## Objective

`HanrFftAmoc` selects the Fourier spectral cutoff automatically using an AMOC change point on the power spectrum.

```python
from pyharbinger import HanrFftAmoc, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit, detect, and evaluate

```python
model = HanrFftAmoc().fit(serie)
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
