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

# Transformations — Extended SAX Encoding (`TransXsax`)

## Objective

Increase symbolic resolution over standard SAX by using `TransXsax` with a larger alphanumeric alphabet (`alpha=16`).

```python
import pandas as pd
from pyharbinger import Harbinger, TransXsax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```

```python
model = TransXsax(alpha=16).fit(dataset["serie"])
symbols = model.transform(dataset["serie"])
pd.DataFrame({"serie": dataset["serie"], "xsax": symbols}).head(15)
```

## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
