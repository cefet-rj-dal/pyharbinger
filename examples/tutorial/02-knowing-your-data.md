# Tutorial 02 — Knowing Your Data

## Objective

Before choosing a detector, inspect the schema, dimensionality, and event column of your series. `pyharbinger` ships both univariate and multivariate benchmark miniatures (expandable via `datasets.loadfulldata()`).


```python
from pyharbinger import Harbinger, datasets, har_plot

a1 = datasets.benchmark("A1Benchmark")
first_key = next(iter(a1))
uni = a1[first_key]
print("Series name:", first_key, "| shape:", uni.shape)
uni.head()
```

    Series name: real_1 | shape: (30, 4)





       idx     value  event  type
    0    1  0.000000  False   NaN
    1    2  0.091758  False   NaN
    2    3  0.172297  False   NaN
    3    4  0.226219  False   NaN
    4    5  0.176358  False   NaN




```python
_ = har_plot(Harbinger(), uni["value"], event=uni["event"])
```



![png](fig/02-knowing-your-data/output_2_0.png)



### Inspecting a multivariate benchmark


```python
oil = datasets.benchmark("oil_3w_Type_1")
oil_key = next(iter(oil))
mv = oil[oil_key]
print("Series name:", oil_key, "| columns:", list(mv.columns))
mv.head()
```

    Series name: WELL-00001_20140124213136 | columns: ['idx', 'p_pdg', 'p_tpt', 't_tpt', 'p_mon_ckp', 't_jus_ckp', 'p_jus_ckgl', 'qgl', 'event', 'type']





       idx  p_pdg     p_tpt     t_tpt  p_mon_ckp  t_jus_ckp  p_jus_ckgl  qgl  event  type
    0    1      0  18433410  116.9109    9366608   75.34820   -300917.8    0  False   NaN
    1    2      0  18433410  116.9109    9366602   75.34825   -300917.8    0  False   NaN
    2    3      0  18433410  116.9109    9366598   75.34831   -300917.8    0  False   NaN
    3    4      0  18433410  116.9109    9366592   75.34837   -300917.8    0  False   NaN
    4    5      0  18433410  116.9109    9366588   75.34843   -300917.8    0  False   NaN




```python
_ = har_plot(Harbinger(), mv["p_pdg"], event=mv["event"])
```



![png](fig/02-knowing-your-data/output_5_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
