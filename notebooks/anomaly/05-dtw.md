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

# DTW clustering-based anomaly and discord detection

`HanctDtw` clusters sliding-window subsequences using Dynamic Time Warping
(Sakoe & Chiba 1978; Berndt & Clifford 1994) with DTW Barycenter Averaging
(DBA, Petitjean et al. 2011) centroids, entirely in native NumPy.

- `seq=1`: flags isolated observations far from the nearest centroid as `"anomaly"`.
- `seq>1`: flags subsequences with large DTW distance to the nearest centroid as `"discord"`.

```python
from pyharbinger import HanctDtw, datasets

dataset = datasets.examples_anomalies()["tt"]
serie = dataset["serie"]

det_an = HanctDtw(seq=1).fit(serie).detect(serie)
print("HanctDtw(seq=1) anomalies:", det_an.index[det_an["event"]].tolist())

seq_ds = datasets.examples_anomalies()["sequence"]
det_dis = HanctDtw(seq=4).fit(seq_ds["serie"]).detect(seq_ds["serie"])
print("HanctDtw(seq=4) discords:")
print(det_dis[det_dis["event"]])
```
