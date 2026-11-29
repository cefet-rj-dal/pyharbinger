# Discord Discovery — Matrix Profile (`HdisMp`)

## Objective

Find the most unusual subsequences (discords) using `HdisMp` with the native Matrix Profile engine and Annotation Vectors.


```python
from pyharbinger import Harbinger, HdisMp, datasets, har_plot

dataset = datasets.examples_anomalies()["sequence"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/08-discord-hdis_mp_stamp/output_1_0.png)




```python
model = HdisMp(mode="stamp", w=15, qtd=1).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event     type seq  seqlen
    43   43   True  discord   1    15.0



```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/08-discord-hdis_mp_stamp/output_3_0.png)



## References

- Keogh, E., Lin, J., Fu, A. (2005). HOT SAX: Efficiently Finding the Most Unusual Time Series Subsequence. *IEEE ICDM*, 226-233.
- Dau, H. A., Keogh, E. (2017). Matrix Profile V: A Generic Technique to Incorporate Domain Knowledge into Motif Discovery. *ACM SIGKDD*, 125-134.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
