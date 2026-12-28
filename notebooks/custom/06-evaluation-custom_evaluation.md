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

# Custom Extension — Evaluator

## Objective

Write a custom evaluator (e.g., F-beta score) that consumes the standard `detection["event"]` and ground-truth `event` series.

```python
import numpy as np
from pyharbinger import HanrFft, HarEval, datasets

class FBetaEval(HarEval):
    def __init__(self, beta: float = 2.0):
        super().__init__()
        self.beta = beta

    def evaluate(self, detection, event):
        base = super().evaluate(detection, event)
        p, r = base["precision"], base["recall"]
        b2 = self.beta ** 2
        base["F_beta"] = (1 + b2) * p * r / (b2 * p + r) if (p + r) > 0 else 0.0
        return base

dataset = datasets.examples_anomalies()["point_anomaly"]
det = HanrFft().fit(dataset["serie"]).detect(dataset["serie"])
res = FBetaEval(beta=2.0).evaluate(det["event"], dataset["event"])
print(f"F1={res['F1']:.3f}, F2={res['F_beta']:.3f}")
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
