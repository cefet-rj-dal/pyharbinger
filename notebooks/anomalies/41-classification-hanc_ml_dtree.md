---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Anomaly Detection — Supervised Decision Tree (`HancMl` + `ClaDtree`)

## Objective

Train a supervised anomaly detector (`HancMl`) wrapping `pydaltoolbox.ClaDtree` on labeled observations and detect anomalous points on the series.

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

### Fit, detect, and evaluate

```python
clf = dal.ClaDtree("event", ["FALSE", "TRUE"])
model = HancMl(clf, threshold=0.5).fit(frame)
detection = model.detect(frame[["serie"]])
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, dataset["event"])
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

### Plot detections

```python
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

## References

- Breiman, L., Friedman, J., Stone, C. J., Olshen, R. A. (1984). *Classification and Regression Trees*. Wadsworth.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
