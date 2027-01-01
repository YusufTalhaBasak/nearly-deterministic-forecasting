"""The fixed evaluation task sets shared by every analysis.

* ``"test"`` — the test tasks: ``sample_ar_batch(data, 20 000, 257, rng=[0, 7])``, first
  ``tasks`` rows.  The batch size is part of the definition: it changes the random stream.
* ``"pmin-pmax"`` — sets with other orders (orders drawn from {pmin … pmax}, all else as
  in training): ``sample_ar_batch(data with p_min, p_max, 3 000, 257, rng=[0, 99, pmin])``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import numpy.typing as npt

from .ar import ARConfig, sample_ar_batch


def load_tasks(
    data: ARConfig, which: str = "test", tasks: int = 3000
) -> dict[str, npt.NDArray[Any]]:
    if which == "test":
        b = sample_ar_batch(data, 20_000, 257, rng=[0, 7])
    else:
        pmin, pmax = (int(v) for v in which.split("-"))
        b = sample_ar_batch(
            dataclasses.replace(data, p_min=pmin, p_max=pmax), 3000, 257, rng=[0, 99, pmin]
        )
    sl = slice(0, tasks)
    return {
        "x": b.x[sl],
        "v": b.v[sl],
        "s2": b.noise_var[sl],
        "order": b.order[sl],
        "rho": np.abs(b.poles[sl]).max(1),
    }
