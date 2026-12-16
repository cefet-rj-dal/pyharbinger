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

# Datasets — MIT-BIH Arrhythmia (ECG)

## Objective

Inspect the standardized, motif-labeled MIT-BIH benchmark at 50k, 350k, and 650k scales, together with the retained historical V2 example.

```python
from pyharbinger import Harbinger, datasets, har_plot

mit_names = [n for n in datasets.list_benchmarks() if n.startswith("mit_bih_")]
for name in mit_names:
    col = datasets.benchmark(name)
    key = next(iter(col))
    print(f"{name} | first={key} | shape={col[key].shape}")
```

```python
mit = datasets.benchmark("mit_bih_50k")
df = next(iter(mit.values()))
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```

The miniature contains 30 rows of the first series. Materializing the full
benchmark yields 78 series from 39 independent subjects, each with the frozen
source interval from sample 50,001 through 100,000:

```python
full = datasets.loadfulldata("mit_bih_50k")
assert len(full) == 78
assert len({frame["subject"].iloc[0] for frame in full.values()}) == 39
assert all(len(frame) == 50_000 for frame in full.values())
```

The `mit_bih_350k` and `mit_bih_650k` objects use the same 78 series and 39
subjects for medium- and large-scale experiments. Their full artifacts contain
27.3 million and 50.7 million rows, while the package retains only 30-row
miniatures.

## References

- Moody, G. B., Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
