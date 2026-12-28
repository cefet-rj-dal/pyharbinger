# Anomaly Detection — FFT + BinSeg + CUSUM (`HanrFftBinsegCusum`)

## Objective

`HanrFftBinsegCusum` combines a BinSeg spectral cutoff with CUSUM accumulation.


```python
from pyharbinger import HanrFftBinsegCusum, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/17-regression-hanr_fft_binseg_cusum/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrFftBinsegCusum().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

        idx  event     type
    49   49   True  anomaly



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100
    F1: 1.0


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/17-regression-hanr_fft_binseg_cusum/output_6_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
