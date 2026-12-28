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

# Discord Discovery — Symbolic SAX (`HdisSax`)

## Objective

Identify unusual symbolic subsequences (discords) using `HdisSax`.

```python
from pyharbinger import Harbinger, HdisSax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

```python
model = HdisSax(a=8, w=15, qtd=1).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Keogh, E., Lin, J., Fu, A. (2005). HOT SAX: Efficiently Finding the Most Unusual Time Series Subsequence. *IEEE ICDM*, 226-233.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
