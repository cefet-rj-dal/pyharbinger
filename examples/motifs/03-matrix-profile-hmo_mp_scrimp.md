# Motif Discovery — Matrix Profile SCRIMP (`HmoMp`)

## Objective

Discover recurring motifs in `examples_motifs["synthetic_motif"]` using `HmoMp` in `scrimp` mode (native pure-NumPy STOMP/MASS engine with Dau & Keogh Annotation Vectors).


```python
from pyharbinger import Harbinger, HmoMp, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/03-matrix-profile-hmo_mp_scrimp/output_1_0.png)



### Fit and detect motifs


```python
model = HmoMp(mode="scrimp", w=15, qtd=3).fit(serie)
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



![png](fig/03-matrix-profile-hmo_mp_scrimp/output_4_0.png)



## References

- Zhu, Y., et al. (2018). Matrix Profile XI: SCRIMP++: Time Series Motif Discovery at Interactive Speeds. *IEEE ICDM*.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
