# Anomaly Detection — Supervised SVM (`HancMl` + `ClaSvm`)

## Objective

Train a supervised anomaly detector (`HancMl`) wrapping `pydaltoolbox.ClaSvm` on labeled observations and detect anomalous points on the series.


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



![png](fig/45-classification-hanc_ml_svm/output_1_0.png)



### Fit, detect, and evaluate


```python
clf = dal.ClaSvm("event", ["FALSE", "TRUE"])
model = HancMl(clf, threshold=0.5).fit(frame)
detection = model.detect(frame[["serie"]])
print(detection[detection["event"]])
```

    Empty DataFrame
    Columns: [idx, event, type]
    Index: []



```python
evaluation = model.evaluate(detection, dataset["event"])
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

                     event_TRUE  event_FALSE
    detection_TRUE            0            0
    detection_FALSE           1          100
    F1: nan


### Plot detections


```python
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```



![png](fig/45-classification-hanc_ml_svm/output_6_0.png)



## References

- Cortes, C., Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273-297.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
