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

# Tutorial 10 — Motifs and Discords

## Objective

Motif discovery asks which subsequences recur with similar shape. `HmoSax` converts the series into SAX words and identifies repeated symbolic patterns.

```python
from pyharbinger import Harbinger, HmoSax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```

```python
model = HmoSax(a=8, w=15, qtd=3).fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
```

```python
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
