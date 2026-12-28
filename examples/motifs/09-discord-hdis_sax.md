# Discord Discovery — Symbolic SAX (`HdisSax`)

## Objective

Identify unusual symbolic subsequences (discords) using `HdisSax`.


```python
from pyharbinger import Harbinger, HdisSax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/09-discord-hdis_sax/output_1_0.png)




```python
model = HdisSax(a=8, w=15, qtd=1).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event     type              seq  seqlen
    15   15   True  discord  AAABBCDDEFFFFEE    15.0
    36   36   True  discord  AAABBBBCDEFGGFF    15.0
    62   62   True  discord  BCCCDDEFGHHHFFF    15.0
    83   83   True  discord  GEEEDDDEEGGHHHH    15.0



```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/09-discord-hdis_sax/output_3_0.png)



## References

- Keogh, E., Lin, J., Fu, A. (2005). HOT SAX: Efficiently Finding the Most Unusual Time Series Subsequence. *IEEE ICDM*, 226-233.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
