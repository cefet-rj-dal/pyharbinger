# Datasets — Oil 3W (Multivariate)

## Objective

Inspect the multivariate 3W oil-well datasets (`oil_3w_Type_1` .. `oil_3w_Type_8`) and plot one of the pressure/temperature sensor channels.


```python
from pyharbinger import Harbinger, datasets, har_plot

oil_names = [n for n in datasets.list_benchmarks() if n.startswith("oil_3w_")]
for name in oil_names:
    col = datasets.benchmark(name)
    key = next(iter(col))
    print(f"{name} | first={key} | shape={col[key].shape}")
```

    oil_3w_Type_1 | first=WELL-00001_20140124213136 | shape=(30, 10)
    oil_3w_Type_2 | first=WELL-00002_20131104014101 | shape=(30, 10)
    oil_3w_Type_4 | first=WELL-00001_20170316110203 | shape=(30, 11)
    oil_3w_Type_5 | first=WELL-00015_20170620160349 | shape=(30, 10)
    oil_3w_Type_6 | first=WELL-00002_20140212170333 | shape=(30, 10)
    oil_3w_Type_7 | first=WELL-00001_20170226220309 | shape=(30, 10)
    oil_3w_Type_8 | first=WELL-00019_20170301182317 | shape=(30, 9)



```python
oil = datasets.benchmark("oil_3w_Type_1")
df = next(iter(oil.values()))
print("Columns:", list(df.columns))
_ = har_plot(Harbinger(), df["p_pdg"], event=df["event"])
```

    Columns: ['idx', 'p_pdg', 'p_tpt', 't_tpt', 'p_mon_ckp', 't_jus_ckp', 'p_jus_ckgl', 'qgl', 'event', 'type']




![png](fig/05-domain-oil_3w/output_2_1.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
