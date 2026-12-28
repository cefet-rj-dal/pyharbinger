# Custom Extension — SCAMP Motif Detector

## Objective

Wrap the official `pyscamp` implementation of SCAMP in a custom
`pyharbinger.Harbinger` class. SCAMP computes the exact Matrix Profile and
Matrix Profile Index; the adapter converts the closest non-trivial pair into
PyHarbinger's standard motif table.

This is intentionally an example rather than a package dependency. It shows
how an optimized external backend can be introduced without changing
PyHarbinger itself.

## Optional dependency

For a CPU installation:

```bash
python -m pip install pyscamp
```

For an official conda-forge GPU build:

```bash
conda install -c conda-forge pyscamp-gpu
```

A GPU-enabled source build additionally requires a supported CUDA toolkit and
C++ build toolchain. Confirm the active backend with
`pyscamp.gpu_supported()` before requesting the GPU.

## Custom class

```python
import os
from pathlib import Path

import numpy as np

from pyharbinger import Harbinger, datasets, har_plot


def import_pyscamp():
    """Import SCAMP, including an optional Windows compiler-runtime path."""
    try:
        import pyscamp
        return pyscamp
    except ImportError as first_error:
        if os.name != "nt" or not hasattr(os, "add_dll_directory"):
            raise
        candidates = [os.environ.get("SCAMP_DLL_DIR", ""), r"C:\Strawberry\c\bin"]
        for candidate in candidates:
            if candidate and Path(candidate).is_dir():
                os.add_dll_directory(candidate)
                try:
                    import pyscamp
                    return pyscamp
                except ImportError:
                    pass
        raise RuntimeError(
            "pyscamp is installed but its compiler runtime is unavailable; "
            "set SCAMP_DLL_DIR to the directory containing the runtime DLLs"
        ) from first_error


pyscamp = import_pyscamp()


class ScampMotif(Harbinger):
    """Exact closest-pair motif detector backed by official UCR SCAMP."""

    def __init__(self, window: int = 15, use_gpu: bool = False, threads: int = 0):
        super().__init__()
        if window < 4:
            raise ValueError("window must be at least 4")
        self.window = int(window)
        self.use_gpu = bool(use_gpu)
        self.threads = int(threads)
        self.profile_ = None
        self.profile_index_ = None

    def detect(self, serie, **kwargs):
        self._store_refs(serie)
        x = np.asarray(self.serie, dtype=np.float64).ravel()
        if len(x) < self.window:
            raise ValueError("window must not exceed the non-missing series length")
        if self.use_gpu and not pyscamp.gpu_supported():
            raise RuntimeError("use_gpu=True, but this pyscamp build has no GPU support")

        backend = {"gpus": [0]} if self.use_gpu else {"gpus": []}
        if not self.use_gpu and self.threads > 0:
            backend["threads"] = self.threads
        profile, profile_index = pyscamp.selfjoin(
            x,
            self.window,
            pearson=False,
            precision="double",
            **backend,
        )
        self.profile_ = np.asarray(profile, dtype=np.float64)
        self.profile_index_ = np.asarray(profile_index, dtype=np.int64)

        valid = np.isfinite(self.profile_) & (self.profile_index_ >= 0)
        if not np.any(valid):
            raise RuntimeError("SCAMP did not return a finite motif pair")
        first = int(np.argmin(np.where(valid, self.profile_, np.inf)))
        second = int(self.profile_index_[first])

        mask = np.zeros(len(x), dtype=bool)
        mask[[first, second]] = True
        detection = self._restore_refs(anomalies=mask)
        detection["seq"] = None
        detection["seqlen"] = np.nan
        detection.loc[detection["event"], "type"] = "motif"
        detection.loc[detection["event"], "seq"] = "motif_1"
        detection.loc[detection["event"], "seqlen"] = self.window
        return detection
```

## Run the example

The portable example uses the CPU. Set `use_gpu=True` only after
`pyscamp.gpu_supported()` returns `True`.

```python
dataset = datasets.examples_motifs()["synthetic_motif"]
model = ScampMotif(window=15, use_gpu=False, threads=2).fit(dataset["serie"])
detection = model.detect(dataset["serie"])

print(detection[detection["event"]])
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

The custom class retains `profile_` and `profile_index_`, making it possible to
audit the values returned by SCAMP instead of hiding the external backend.

## References

- Zimmerman, Z. et al. (2019). *Matrix Profile XIV: Scaling Time Series Motif
  Discovery with GPUs to Break a Quintillion Pairwise Comparisons a Day and
  Beyond*. ACM SoCC. doi:10.1145/3357223.3362721
- [SCAMP Python documentation](https://scamp-docs.readthedocs.io/en/latest/pyscamp/intro.html)
