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

# Motif Discovery — Pan Matrix Profile (`HmoMp`)

## Objective

Discover recurring motifs in `examples_motifs["synthetic_motif"]` using `HmoMp` in `pmp` mode (native pure-NumPy STOMP/MASS engine with Dau & Keogh Annotation Vectors).

```python
from pyharbinger import Harbinger, HmoMp, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit and detect motifs

```python
model = HmoMp(mode="pmp", w=15, qtd=3).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Madrid, F., et al. (2019). Matrix Profile XX: Finding and Visualizing Time Series Motifs of All Lengths using the Matrix Profile. *IEEE ICBK*.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
