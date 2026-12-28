# Custom Extension — Motif Detector

## Objective

Subclass `Harbinger` to build a custom nearest-pair subsequence motif detector returning `seq` and `seqlen`.


```python
import numpy as np
import pandas as pd
from pyharbinger import Harbinger, datasets, har_plot

class ClosestPairMotif(Harbinger):
    def __init__(self, w: int = 15):
        super().__init__()
        self.w = w

    def detect(self, serie, **kwargs):
        self._store_refs(serie)
        x = np.asarray(self.serie, dtype=float)
        n, w = len(x), self.w
        best_dist, pair = np.inf, (0, w)
        for i in range(n - w + 1):
            for j in range(i + w, n - w + 1):
                d = float(np.linalg.norm(x[i : i + w] - x[j : j + w]))
                if d < best_dist:
                    best_dist, pair = d, (i, j)
        mask = np.zeros(n, dtype=bool)
        mask[list(pair)] = True
        det = self._restore_refs(anomalies=mask)
        det["seq"] = None
        det["seqlen"] = np.nan
        det.loc[det["event"], "seq"] = "motif_1"
        det.loc[det["event"], "seqlen"] = w
        det.loc[det["event"], "type"] = "motif"
        return det

dataset = datasets.examples_motifs()["synthetic_motif"]
model = ClosestPairMotif(w=15).fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

        idx  event   type      seq  seqlen
    15   15   True  motif  motif_1    15.0
    37   37   True  motif  motif_1    15.0




![png](fig/05-motif-custom_motif/output_1_1.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
