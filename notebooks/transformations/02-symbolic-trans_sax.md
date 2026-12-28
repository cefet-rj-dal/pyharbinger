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

# Transformations — SAX Encoding (`TransSax`)

## Objective

Discretize a numeric time series into a finite symbolic alphabet using Symbolic Aggregate approXimation (`TransSax`).

```python
import pandas as pd
from pyharbinger import Harbinger, TransSax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```

```python
model = TransSax(alpha=8).fit(dataset["serie"])
symbols = model.transform(dataset["serie"])
pd.DataFrame({"serie": dataset["serie"], "sax": symbols}).head(15)
```

## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
