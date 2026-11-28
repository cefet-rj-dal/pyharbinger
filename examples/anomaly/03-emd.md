# EMD-based anomaly detection

The EMD family decomposes a time series into intrinsic mode functions (IMFs)
using the native deterministic EMD from `pytspredit`:

- `HanrEmd`: flags deviations in the highest-frequency IMF.
- `HanrRtad` (Resilient Transformation Anomaly Detector): selects high-frequency
  IMFs by maximum roughness curvature, differentiates, and normalizes by local
  rolling dispersion.
- `HanrRemd` (REMD): selects high-frequency IMFs by minimum cumulative roughness
  curvature and flags large ARIMA residuals.


```python
from pyharbinger import HanrEmd, HanrRemd, HanrRtad, datasets

dataset = datasets.examples_anomalies()["simple"]
serie, event = dataset["serie"], dataset["event"]

for name, model in [
    ("HanrEmd", HanrEmd()),
    ("HanrRtad", HanrRtad()),
    ("HanrRemd", HanrRemd()),
]:
    det = model.fit(serie).detect(serie)
    print(f"{name:10s} detected:", det.index[det["event"]].tolist())
```

    HanrEmd    detected: []
    HanrRtad   detected: [49]


    HanrRemd   detected: [49]


On the multi-event `multiple` series, `HanrRtad` and `HanrRemd` recover all
three injected anomalies:


```python
multi = datasets.examples_anomalies()["multiple"]
for name, model in [("HanrRtad", HanrRtad()), ("HanrRemd", HanrRemd())]:
    det = model.fit(multi["serie"]).detect(multi["serie"])
    print(f"{name:10s} detected:", det.index[det["event"]].tolist())
    print(model.evaluate(det, multi["event"])["confMatrix"])
```

    HanrRtad   detected: [30, 49, 69]
                     event_TRUE  event_FALSE
    detection_TRUE            2            1
    detection_FALSE           1           97


    HanrRemd   detected: [29, 49, 69]
                     event_TRUE  event_FALSE
    detection_TRUE            3            0
    detection_FALSE           0           98

