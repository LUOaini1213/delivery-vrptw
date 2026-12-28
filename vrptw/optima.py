"""Solomon instances in the distance convention of the exact-method literature, and published optima.

Papers that prove optimality for the first 25 or 50 customers truncate every distance to one decimal
(20.396 becomes 20.3) and use the truncated number as travel time too. The rest of this repository uses
double precision, as the SINTEF table does. The two give different optimal values for the same instance
(C101 with 25 customers: 191.3 truncated, 191.81 in double precision), so results must never be mixed.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from .instance import DATA_DIR, load_solomon

COST_STEP = 0.1      # with truncated distances every plan length is a multiple of 0.1


def truncate(matrix, decimals=1):
    """Cut a matrix off after the given number of decimals (never rounds up)."""
    f = 10.0 ** decimals
    # 1e-9: an exact value such as 5.0 may be stored as 4.999999999999999
    return np.floor(np.asarray(matrix, dtype=float) * f + 1e-9) / f


def load_truncated(name, n_customers):
    """First n customers of a Solomon instance with distances and travel times cut to one decimal."""
    inst = load_solomon(name, n_customers)
    d = truncate(inst.dist)
    return replace(inst, dist=d, time=d.copy(), energy_dist=None)


def published(n_customers):
    """{instance: {"optimum": ..., "root_bound": ...}} from data/optima, for 25 or 50 customers."""
    doc = json.loads((DATA_DIR / "optima" / "solomon_25_50_optima.json").read_text(encoding="utf-8"))
    return doc["instances"][str(n_customers)]
