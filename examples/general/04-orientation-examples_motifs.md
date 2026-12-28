# General Orientation — `examples_motifs`

## Objective

Inspect the `examples_motifs` collection (`synthetic_motif`, `mitdb100`, `mitdb102`) used to illustrate symbolic and Matrix Profile motif/discord discovery.


```python
from pyharbinger import Harbinger, datasets, har_plot

col = datasets.examples_motifs()
print("Available series:", list(col.keys()))
for name, df in col.items():
    print(f"{name}: shape={df.shape}, columns={list(df.columns)}")
```

    Available series: ['synthetic_motif', 'mitdb100', 'mitdb102']
    synthetic_motif: shape=(101, 2), columns=['serie', 'event']
    mitdb100: shape=(7202, 3), columns=['serie', 'event', 'symbol']
    mitdb102: shape=(7202, 3), columns=['serie', 'event', 'symbol']



```python
model = Harbinger()
for name in ("synthetic_motif", "mitdb100"):
    df = col[name]
    det = model.fit(df["serie"]).detect(df["serie"])
    _ = har_plot(model, df["serie"], det, df["event"])
```



![png](fig/04-orientation-examples_motifs/output_2_0.png)





![png](fig/04-orientation-examples_motifs/output_2_1.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
