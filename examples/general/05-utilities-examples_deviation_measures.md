# Utilities — Deviation Measures

## Objective

Compare the three deviation transforms provided in `pyharbinger`: L1 (`har_deviation_l1`), L2 (`har_deviation_l2`), and Huber (`har_deviation_huber`).


```python
import numpy as np
from pyharbinger import (
    Harbinger,
    har_deviation_huber,
    har_deviation_l1,
    har_deviation_l2,
    har_plot,
)

rng = np.random.default_rng(42)
values = rng.normal(0.0, 1.0, size=40)
values[20] = 6.0

v_l1 = har_deviation_l1(values)
v_l2 = har_deviation_l2(values)
v_huber = har_deviation_huber(values)

_ = har_plot(Harbinger(), v_l1)
```



![png](fig/05-utilities-examples_deviation_measures/output_1_0.png)




```python
_ = har_plot(Harbinger(), v_l2)
```



![png](fig/05-utilities-examples_deviation_measures/output_2_0.png)




```python
_ = har_plot(Harbinger(), v_huber)
```



![png](fig/05-utilities-examples_deviation_measures/output_3_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
