# Anomaly Detection — Supervised Naive Bayes (`HancMl` + `ClaNb`)

## Objective

Train a supervised anomaly detector (`HancMl`) wrapping `pydaltoolbox.ClaNb` on labeled observations and detect anomalous points on the series.


```python
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import pydaltoolbox as dal
from pyharbinger import HancMl, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
frame = pd.DataFrame({
    "serie": dataset["serie"],
    "event": dataset["event"].map({False: "FALSE", True: "TRUE"}),
})
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```



![png](fig/43-classification-hanc_ml_nb/output_1_0.png)



### Fit, detect, and evaluate


```python
clf = dal.ClaNb("event", ["FALSE", "TRUE"])
model = HancMl(clf, threshold=0.5).fit(frame)
detection = model.detect(frame[["serie"]])
print(detection[detection["event"]])
```

        idx  event     type
    49   49   True  anomaly



```python
evaluation = model.evaluate(detection, dataset["event"])
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100
    F1: 1.0


### Plot detections


```python
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```



![png](fig/43-classification-hanc_ml_nb/output_6_0.png)



## References

- Hand, D. J., Yu, K. (2001). Idiot's Bayes — not so stupid after all? *International Statistical Review*, 69(3), 385-398.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
