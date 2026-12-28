# Online — Stream Experiment Grid (`har_stream_experiment`)

## Objective

Run a reproducible grid search over detectors, warmup sizes, batch sizes, and memory policies with `har_stream_experiment()`.


```python
from pyharbinger import (
    HanrFbiad,
    HanrFft,
    HarMemoryFull,
    HarMemoryLastObservations,
    HarSourceSimulated,
    datasets,
    har_stream_experiment,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

res = har_stream_experiment(
    detectors={"fft": HanrFft(), "fbiad": HanrFbiad()},
    source_factory=lambda: HarSourceSimulated(serie),
    warmup_grid=[30],
    batch_grid=[20, 30],
    memory_grid=[HarMemoryFull(), HarMemoryLastObservations(n=40)],
    reference=event,
)
res["summary"][["detector", "warmup_size", "batch_size", "memory", "F1"]]
```




      detector  warmup_size  batch_size                memory   F1
    0      fft           30          20                  full  0.5
    1      fft           30          20  last_observations_40  0.4
    2      fft           30          30                  full  0.4
    3      fft           30          30  last_observations_40  NaN
    4    fbiad           30          20                  full  1.0
    5    fbiad           30          20  last_observations_40  1.0
    6    fbiad           30          30                  full  1.0
    7    fbiad           30          30  last_observations_40  1.0



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
