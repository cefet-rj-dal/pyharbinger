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



![png](fig/10-latent-hmo_lemod/output_1_0.png)



## Fit the recommended configuration (`AutoencPcaE`)


```python
model = HmoLemod(sw=30, r=0.6).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
print(detection.attrs["lemod_diagnostics"])
```

        idx  event   type           seq  seqlen   entropy
    41   41   True  motif  414444000404    30.0  1.280672
    {'method': 'LEMOD', 'autoencoder': 'AutoencPcaE', 'representation': 'PCA', 'input_window': 30, 'latent_width': 12, 'training_fraction': 0.3, 'n_train_samples': 50, 'n_train_windows': 21, 'alphabet_candidates': [40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5], 'selected_alphabet': 5, 'symbolic_code_width': 1, 'collision_floor': 0.1, 'collision_floor_reached': False, 'collision_rate': 0.09722222222222221, 'alphabet_trials':     alphabet_size  n_windows  n_unique_words  collision_rate
    0              40         72              72        0.000000
    1              39         72              72        0.000000
    2              38         72              72        0.000000
    3              37         72              72        0.000000
    4              36         72              72        0.000000
    5              35         72              72        0.000000
    6              34         72              72        0.000000
    7              33         72              72        0.000000
    8              32         72              72        0.000000
    9              31         72              72        0.000000
    10             30         72              72        0.000000
    11             29         72              72        0.000000
    12             28         72              72        0.000000
    13             27         72              72        0.000000
    14             26         72              72        0.000000
    15             25         72              72        0.000000
    16             24         72              72        0.000000
    17             23         72              72        0.000000
    18             22         72              72        0.000000
    19             21         72              72        0.000000
    20             20         72              72        0.000000
    21             19         72              72        0.000000
    22             18         72              72        0.000000
    23             17         72              72        0.000000
    24             16         72              72        0.000000
    25             15         72              71        0.013889
    26             14         72              72        0.000000
    27             13         72              72        0.000000
    28             12         72              70        0.027778
    29             11         72              71        0.013889
    30             10         72              71        0.013889
    31              9         72              70        0.027778
    32              8         72              68        0.055556
    33              7         72              69        0.041667
    34              6         72              66        0.083333
    35              5         72              65        0.097222, 'minimum_qtd': 2, 'selected_qtd': 2, 'occupancy_model': {'observed_vocabulary': 65, 'singletons': 60, 'doubletons': 4, 'effective_vocabulary': 515.0, 'lambda': 0.13980582524271845, 'false_motif_budget': 10.0, 'selected_qtd': 2, 'expected_false_motifs': np.float64(4.587616241800967), 'trials':    qtd  expected_false_motifs
    0    2               4.587616}, 'n_windows': 72, 'n_unique_words': 65, 'eligible_words': 5, 'accepted_words': 1, 'occurrences_before_nms': 2, 'occurrences_after_nms': 1}



```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/10-latent-hmo_lemod/output_4_0.png)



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

    AutoencE 12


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
