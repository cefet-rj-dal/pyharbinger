# Motif Discovery — Symbolic XSAX (`HmoXsax`)

## Objective

Discover recurring motifs while XSAX adapts alphabet resolution and recurrence support from the observed symbolic vocabulary.


```python
from pyharbinger import Harbinger, HmoXsax, datasets, har_plot

dataset = datasets.examples_motifs()["synthetic_motif"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```



![png](fig/07-symbolic-hmo_xsax/output_1_0.png)




```python
model = HmoXsax(w=15).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
print(detection.attrs["xsax_diagnostics"])
```

        idx  event   type              seq  seqlen   entropy
    41   41   True  motif  222334444444444    15.0  1.241946
    63   63   True  motif  222334444444444    15.0  1.241946
    {'method': 'XSAX', 'alphabet_mode': 'adaptive_collision', 'support_mode': 'occupancy_budget', 'training_fraction': 0.3, 'n_train_samples': 30, 'alphabet_candidates': [40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5], 'selected_alphabet': 5, 'symbolic_code_width': 1, 'collision_floor': 0.1, 'collision_floor_reached': False, 'collision_rate': 0.05747126436781613, 'alphabet_trials':     alphabet_size  n_windows  n_unique_words  collision_rate
    0              40         87              87        0.000000
    1              39         87              87        0.000000
    2              38         87              87        0.000000
    3              37         87              87        0.000000
    4              36         87              87        0.000000
    5              35         87              87        0.000000
    6              34         87              87        0.000000
    7              33         87              87        0.000000
    8              32         87              87        0.000000
    9              31         87              87        0.000000
    10             30         87              87        0.000000
    11             29         87              87        0.000000
    12             28         87              87        0.000000
    13             27         87              87        0.000000
    14             26         87              87        0.000000
    15             25         87              87        0.000000
    16             24         87              87        0.000000
    17             23         87              87        0.000000
    18             22         87              87        0.000000
    19             21         87              87        0.000000
    20             20         87              87        0.000000
    21             19         87              87        0.000000
    22             18         87              87        0.000000
    23             17         87              87        0.000000
    24             16         87              87        0.000000
    25             15         87              87        0.000000
    26             14         87              87        0.000000
    27             13         87              87        0.000000
    28             12         87              87        0.000000
    29             11         87              87        0.000000
    30             10         87              87        0.000000
    31              9         87              87        0.000000
    32              8         87              87        0.000000
    33              7         87              84        0.034483
    34              6         87              86        0.011494
    35              5         87              82        0.057471, 'minimum_qtd': 2, 'selected_qtd': 2, 'occupancy_model': {'observed_vocabulary': 82, 'singletons': 79, 'doubletons': 2, 'effective_vocabulary': 1642.25, 'lambda': 0.05297609986299284, 'false_motif_budget': 10.0, 'selected_qtd': 2, 'expected_false_motifs': np.float64(2.224667053234306), 'trials':    qtd  expected_false_motifs
    0    2               2.224667}, 'n_windows': 87, 'n_unique_words': 82, 'eligible_words': 3, 'accepted_words': 1, 'occurrences_before_nms': 2, 'occurrences_after_nms': 2}



```python
_ = har_plot(model, serie, detection, event)
```



![png](fig/07-symbolic-hmo_xsax/output_3_0.png)



## References

- Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: a novel symbolic representation of time series. *Data Mining and Knowledge Discovery*, 15(2), 107-144.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
