# Anomaly Detection — Wavelet MODWT (`HanrWavelet`)

## Objective

`HanrWavelet` decomposes the series with native MODWT (`pytspredit.wavelet.modwt`) and flags anomalies in the combined detail bands.


```python
from pyharbinger import HanrWavelet, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["train_test"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/23-regression-hanr_wavelet/output_1_0.png)



### Fit, detect, and evaluate


```python
model = HanrWavelet(filter="haar").fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

         idx  event     type
    11    11   True  anomaly
    37    37   True  anomaly
    49    49   True  anomaly
    100  100   True  anomaly



```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            4            0
    detection_FALSE           2           95
    F1: 0.8


### Plot detections


```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/23-regression-hanr_wavelet/output_6_0.png)



## References

- Percival, D. B., Walden, A. T. (2000). *Wavelet Methods for Time Series Analysis*. Cambridge University Press.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
