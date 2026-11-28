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

# Matrix Profile motif and discord discovery (Keogh++)

`HmoMp` and `HdisMp` provide a self-contained pure-NumPy implementation of the
Keogh Matrix Profile framework (STOMP / MASS, Yeh et al. / Keogh 2016; Zhu et
al. / Keogh 2016) with `++` enhancements from *Matrix Profile V* (Dau & Keogh
2017 — Flatness & Complexity Annotation Vectors) and adaptive statistical
discord selection. No external Matrix Profile package is required.

```python
from pyharbinger import HdisMp, HmoMp, datasets

# Motif discovery on examples_motifs$simple
motif_ds = datasets.examples_motifs()["simple"]
motifs = HmoMp(w=4, qtd=3, n_motifs=1).fit(motif_ds["serie"]).detect(motif_ds["serie"])
print("motifs detected:", motifs.index[motifs["event"]].tolist())

# Adaptive discord discovery on examples_anomalies$simple
anom_ds = datasets.examples_anomalies()["simple"]
discords = HdisMp(w=10).fit(anom_ds["serie"]).detect(anom_ds["serie"])
print("discords detected:")
print(discords[discords["event"]])
```

Passing `qtd=k` to `HdisMp` selects the pure Keogh Top-K discords; leaving
`qtd=None` (default) applies adaptive statistical thresholding over the
complexity-weighted Matrix Profile (`CMP = MP * AV`). Both detectors expose
`mp_`, `mpi_`, and `av_` after `detect()` for downstream analysis.
