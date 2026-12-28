# Online — Streaming Source Family

## Objective

Demonstrate the three core in-memory streaming sources: `HarSourceSimulated`, `HarSourceDataframe`, and `HarSourceCallback`.


```python
import pandas as pd
from pyharbinger import (
    HarSourceCallback,
    HarSourceDataframe,
    HarSourceSimulated,
    datasets,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie = dataset["serie"]

src_sim = HarSourceSimulated(serie)
print("Simulated info:", src_sim.info())
print("First 3 observations:", [src_sim.next_observation()["value"] for _ in range(3)])
```

    Simulated info: {'name': 'simulated', 'type': 'simulated', 'n': 101, 'cursor': 0}
    First 3 observations: [np.float64(1.0), np.float64(0.968912421710645), np.float64(0.877582561890373)]



```python
df = pd.DataFrame({"ts": range(len(serie)), "value": serie})
src_df = HarSourceDataframe(df, timestamp_col="ts", value_cols=["value"])
print("Dataframe info:", src_df.info())
print("First obs:", src_df.next_observation())
```

    Dataframe info: {'name': 'dataframe', 'type': 'dataframe', 'n': 101, 'cursor': 0, 'timestamp_col': 'ts', 'value_cols': ['value']}
    First obs: {'idx': 0, 'value': np.float64(1.0), 'timestamp': np.int64(0), 'payload': np.float64(1.0)}



```python
it = iter(serie.iloc[:5].tolist())
src_cb = HarSourceCallback(lambda: next(it, None))
vals = []
while True:
    obs = src_cb.next_observation()
    if obs is None:
        break
    vals.append(obs["value"])
print("Callback values:", vals)
```

    Callback values: [1.0, 0.968912421710645, 0.877582561890373, 0.731688868873821, 0.54030230586814]


## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
