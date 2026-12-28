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

# Tutorial 07 — First Change-Point Detector

## Objective

Change-point detection targets a transition in the regime of the series rather than an isolated unusual observation. `HcpAmoc` (At Most One Change) searches for a single dominant structural break.

```python
from pyharbinger import Harbinger, HcpAmoc, datasets, har_plot

dataset = datasets.examples_changepoints()["mean_shift"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```

```python
model = HcpAmoc().fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, dataset["event"])
print(evaluation["confMatrix"])
```

```python
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

## References

- Hinkley, D. V. (1970). Inference about the change-point in a sequence of random variables. *Biometrika*, 57(1), 1-17.
- Killick, R., Fearnhead, P., Eckley, I. A. (2012). Optimal detection of changepoints with a linear computational cost. *JASA*, 107(500), 1590-1598.
