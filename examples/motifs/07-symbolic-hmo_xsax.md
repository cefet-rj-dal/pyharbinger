# Motif Discovery — Symbolic XSAX (`HmoXsax`)

## Objective

Discover recurring motifs using the extended alphanumeric SAX alphabet (`HmoXsax`).


```python
from pyharbinger import Harbinger, HmoXsax, datasets, har_plot

dataset = datasets.examples_motifs()["simple"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/07-symbolic-hmo_xsax/output_1_0.png)




```python
model = HmoXsax(a=16, w=15, qtd=3).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

    Empty DataFrame
    Columns: [idx, event, type, seq, seqlen]
    Index: []



```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/07-symbolic-hmo_xsax/output_3_0.png)



## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
