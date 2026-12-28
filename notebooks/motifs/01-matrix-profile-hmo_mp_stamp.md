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

# Motif Discovery — Matrix Profile STAMP (`HmoMp`)

## Objective

Discover recurring motifs in `examples_motifs["synthetic_motif"]` using `HmoMp` in `stamp` mode (native pure-NumPy STOMP/MASS engine with Dau & Keogh Annotation Vectors).

```python
from pyharbinger import Harbinger, HmoMp, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit and detect motifs

```python
model = HmoMp(mode="stamp", w=15, qtd=3).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Yeh, C.-C. M., et al. (2016). Matrix Profile I: All Pairs Similarity Joins for Time Series. *IEEE ICDM*, 1317-1322.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
