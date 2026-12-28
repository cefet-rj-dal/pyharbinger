# Tutorial 06 — Evaluating Detections

## Objective

Compare exact (hard) evaluation via `HarEval` with tolerance-aware soft evaluation via `HarEvalSoft` (SoftED), which credits near-miss detections within a configurable tolerance window `k`.


```python
import warnings
warnings.filterwarnings("ignore")

from pyharbinger import HanrArima, HarEval, HarEvalSoft, datasets

dataset = datasets.examples_anomalies()["point_anomaly"]
model = HanrArima().fit(dataset["serie"])
detection = model.detect(dataset["serie"])

hard = HarEval().evaluate(detection["event"], dataset["event"])
print("Hard confusion matrix:")
print(hard["confMatrix"])
print("Hard F1:", hard["F1"])
```

    Hard confusion matrix:
                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100
    Hard F1: 1.0



```python
soft = HarEvalSoft(sw_size=15).evaluate(detection["event"], dataset["event"])
print("Soft confusion matrix:")
print(soft["confMatrix"])
print("Soft F1:", soft["F1"])
```

    Soft confusion matrix:
                     event_TRUE  event_FALSE
    detection_TRUE          1.0          0.0
    detection_FALSE         0.0        100.0
    Soft F1: 1.0


## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
- Salles, R., Escobar, L., Baroni, L., Zorrilla, R., Ziviani, A., Kreischer, V., Delicato, F., Pires, P. F., Maia, L., Coutinho, R., Assis, L., Ogasawara, E. (2020). Evaluating temporal bias in time series event detection methods. *Information Sciences*.
