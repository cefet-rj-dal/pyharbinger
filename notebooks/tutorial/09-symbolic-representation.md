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

# Tutorial 09 — Symbolic Representation

## Objective

Numeric series can be discretized into symbolic strings with `TransSax` (SAX) and `TransXsax` (extended SAX), simplifying downstream motif and discord analysis.

```python
import pandas as pd
from pyharbinger import Harbinger, TransSax, TransXsax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```

```python
sax = TransSax(alpha=8).fit(dataset["serie"]).transform(dataset["serie"])
xsax = TransXsax(alpha=16).fit(dataset["serie"]).transform(dataset["serie"])

pd.DataFrame({"value": dataset["serie"], "sax": sax, "xsax": xsax}).head(10)
```

## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
