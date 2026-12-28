# Tutorial 09 — Symbolic Representation

## Objective

Numeric series can be discretized into symbolic strings with `TransSax` (SAX) and `TransXsax` (extended SAX), simplifying downstream motif and discord analysis.


```python
import pandas as pd
from pyharbinger import Harbinger, TransSax, TransXsax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```



![png](fig/09-symbolic-representation/output_1_0.png)




```python
sax = TransSax(alpha=8).fit(dataset["serie"]).transform(dataset["serie"])
xsax = TransXsax(alpha=16).fit(dataset["serie"]).transform(dataset["serie"])

pd.DataFrame({"value": dataset["serie"], "sax": sax, "xsax": xsax}).head(10)
```




          value sax xsax
    0  1.000000   D    6
    1  0.993912   D    6
    2  0.927583   D    6
    3  0.806689   C    5
    4  0.640302   C    4
    5  0.440322   B    3
    6  0.220737   B    2
    7 -0.003246   B    2
    8 -0.216147   A    1
    9 -0.403174   A    0



## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
