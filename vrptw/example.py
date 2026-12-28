"""The three-customer example that README.md works through by hand.

Depot 0; customers 1, 2, 3 are called A, B, C. One vehicle takes two parcels, every customer wants one.
Driving times equal distances, no service time. B must be reached by time 13, so B can only be the first
stop (0 -> A -> B arrives at 10 + 6 = 16). The other windows do not matter.
"""
from __future__ import annotations

import numpy as np

from .instance import Instance
from .pricing import NgSets, Pricer, RouteData
from .solvers import make_master

NAMES = "0ABC"
#                     0   A   B   C
DISTANCE = np.array([[0, 10, 12, 10],
                     [10, 0, 6, 8],
                     [12, 6, 0, 6],
                     [10, 8, 6, 0]], dtype=float)


def hand_instance():
    return Instance("hand example", 1, np.zeros((4, 2)), demand=np.array([0, 1, 1, 1]), ready=np.zeros(4),
                    due=np.array([60, 40, 13, 40]), service=np.zeros(4), capacity=2, dist=DISTANCE,
                    time=DISTANCE.copy())


def label(route):
    """(0, 2, 1, 0) -> 'BA'"""
    return "".join(NAMES[j] for j in route[1:-1])


def rounds(low=1, solver="highs", start=((0, 1, 0), (0, 2, 0), (0, 3, 0))):
    """Plain column generation that adds only the single best route per round; returns one record per round.

    low: smallest allowed number of vehicles (2 for the second half of the example).
    """
    data = RouteData(hand_instance())
    n = data.n
    pricer = Pricer(data, NgSets(data.neighbour_sets(n), n))
    lp = make_master(solver, [1.0] * n + [low], [1.0] * n + [n])
    routes, out = [], []
    new = list(start)
    while new:
        lp.add_columns([data.route_cost(r) for r in new], [{**{j - 1: 1.0 for j in r[1:-1]}, n: 1.0} for r in new])
        routes += new
        value, z, dual = lp.solve()
        found, _ = pricer.exact(dual[:n].tolist(), float(dual[n]), max_routes=1)
        out.append({"routes": [label(r) for r in routes], "objective": round(value, 6),
                    "prices": [round(float(v), 6) + 0.0 for v in dual[:n]], "vehicle_price": round(float(dual[n]), 6) + 0.0,
                    "used": {label(r): round(float(v), 6) for r, v in zip(routes, z) if v > 1e-9},
                    "new_route": label(found[0][1]) if found else None,
                    "new_route_cost": data.route_cost(found[0][1]) if found else None,
                    "reduced_cost": round(found[0][0], 6) if found else None})
        new = [r for _, r in found]
    return out
