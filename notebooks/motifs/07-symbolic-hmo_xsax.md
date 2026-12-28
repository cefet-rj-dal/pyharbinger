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

# Motif Discovery — Symbolic XSAX (`HmoXsax`)

## Objective

Discover recurring motifs while XSAX adapts alphabet resolution and recurrence support from the observed symbolic vocabulary.

```python
from pyharbinger import Harbinger, HmoXsax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

```python
model = HmoXsax(w=15).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
print(detection.attrs["xsax_diagnostics"])
```

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
