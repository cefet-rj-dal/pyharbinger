# Transformations — SAX Encoding (`TransSax`)

## Objective

Discretize a numeric time series into a finite symbolic alphabet using Symbolic Aggregate approXimation (`TransSax`).


```python
import pandas as pd
from pyharbinger import Harbinger, TransSax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```



![png](fig/02-symbolic-trans_sax/output_1_0.png)




```python
model = TransSax(alpha=8).fit(dataset["serie"])
symbols = model.transform(dataset["serie"])
pd.DataFrame({"serie": dataset["serie"], "sax": symbols}).head(15)
```




           serie sax
    0   1.000000   D
    1   0.993912   D
    2   0.927583   D
    3   0.806689   C
    4   0.640302   C
    5   0.440322   B
    6   0.220737   B
    7  -0.003246   B
    8  -0.216147   A
    9  -0.403174   A
    10 -0.551144   A
    11 -0.649302   A
    12 -0.689992   A
    13 -0.669130   A
    14 -0.586457   A



## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
