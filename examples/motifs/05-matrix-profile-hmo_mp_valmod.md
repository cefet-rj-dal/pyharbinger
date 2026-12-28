# Motif Discovery — VALMOD (`HmoMp`)

## Objective

Discover recurring motifs in `examples_motifs["synthetic_motif"]` using `HmoMp` in `valmod` mode (native pure-NumPy STOMP/MASS engine with Dau & Keogh Annotation Vectors).


```python
from pyharbinger import Harbinger, HmoMp, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/05-matrix-profile-hmo_mp_valmod/output_1_0.png)



### Fit and detect motifs


```python
model = HmoMp(mode="valmod", w=15, qtd=3).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event   type seq  seqlen
    9     9   True  motif   1    15.0
    34   34   True  motif   1    15.0
    59   59   True  motif   1    15.0



```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/05-matrix-profile-hmo_mp_valmod/output_4_0.png)



## References

- Linardi, M., Zhu, Y., Palpanas, T., Keogh, E. (2018). VALMOD: A scalable approach for variable-length motif discovery in data series. *ACM SIGMOD*.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
