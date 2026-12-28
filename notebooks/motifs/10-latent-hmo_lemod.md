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

# Motif Discovery — LEMOD (`HmoLemod`)

## Objective

LEMOD separates motif discovery from representation learning: it normalizes sliding
windows, maps them into a latent space through a configurable DAL encoder, and applies
the adaptive symbolic backend shared with `HmoXsax` (collision-based alphabet selection
and occupancy-calibrated recurrence support).

The recommended default encoder is `pydaltoolboxdp.AutoencPcaE`, an analytically fitted
tied linear autoencoder whose frozen weights are executed by PyTorch (`epochs_done_ == 0`).

```python
from pyharbinger import Harbinger, HmoLemod, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

## Fit the recommended configuration (`AutoencPcaE`)

```python
model = HmoLemod(sw=30, r=0.6).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
print(detection.attrs["lemod_diagnostics"])
```

```python
_ = har_plot(model, serie, detection, event)
```

## Swap only the latent representation

Pass any compatible DAL encoder through `autoencoder_class` (and `autoencoder_kwargs`)
to evaluate an alternative latent representation while keeping the exact same LEMOD
motif-selection backend.

```python
from pydaltoolboxdp import AutoencE

dense = HmoLemod(
    sw=30,
    r=0.6,
    autoencoder_class=AutoencE,
    autoencoder_kwargs={"epochs": 5, "random_state": 42},
)
print(dense.autoencoder_class.__name__, dense.w)
```

## References

- Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer perceptrons and
  singular value decomposition. *Biological Cybernetics*, 59(4-5), 291-294.
  doi:10.1007/BF00332918
- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis:
  Learning from examples without local minima. *Neural Networks*, 2(1), 53-58.
  doi:10.1016/0893-6080(89)90014-2
- Lin, J., Keogh, E., Lonardi, S., & Chiu, B. (2007). Experiencing SAX: a novel symbolic
  representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
  doi:10.1007/s10618-007-0064-z
- Chao, A. (1984). Nonparametric estimation of the number of classes in a population.
  *Scandinavian Journal of Statistics*, 11(4), 265-270.
- Ogasawara, E., Salles, R., Porto, F., & Pacitti, E. (2025). *Event Detection in Time
  Series*. Springer. doi:10.1007/978-3-031-75941-3
