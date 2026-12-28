# Transformations — Extended SAX Encoding (`TransXsax`)

## Objective

Increase symbolic resolution over standard SAX by using `TransXsax` with a larger alphanumeric alphabet (`alpha=16`).


```python
import pandas as pd
from pyharbinger import Harbinger, TransXsax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```



![png](fig/03-symbolic-trans_xsax/output_1_0.png)




```python
model = TransXsax(alpha=16).fit(dataset["serie"])
symbols = model.transform(dataset["serie"])
pd.DataFrame({"serie": dataset["serie"], "xsax": symbols}).head(15)
```




           serie xsax
    0   1.000000    6
    1   0.993912    6
    2   0.927583    6
    3   0.806689    5
    4   0.640302    4
    5   0.440322    3
    6   0.220737    2
    7  -0.003246    2
    8  -0.216147    1
    9  -0.403174    0
    10 -0.551144    0
    11 -0.649302    0
    12 -0.689992    0
    13 -0.669130    0
    14 -0.586457    0



## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
