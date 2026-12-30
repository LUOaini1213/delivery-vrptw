"""Random pricing questions put to both engines (engine.py). The answers must be identical, bit for bit.

Used by tests/test_rust_core.py (a few hundred cases) and scripts/run_rust_core.py (thousands). Every returned
route without repeated customers is also judged by the independent checker, and for small cases with full memory
the smallest reduced cost is compared with a plain enumeration of all feasible routes.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import numpy as np

from .checker import evaluate
from .engine import make_pricer
from .instance import make_instance
from .optima import truncate
from .pricing import NgSets, RouteData


def random_case(seed):
    """One instance with everything a pricing call can be asked for."""
    rng = np.random.default_rng([20261229, seed])
    n = int(rng.integers(3, 10))
    whole = rng.random() < 0.3                   # whole numbers everywhere: many exact ties
    grid = 6 if whole else 21
    coords = rng.integers(0, grid, (n + 1, 2)).astype(float)
    demand = np.r_[0, rng.integers(1, 6, n)]
    width = float(rng.choice([15.0, 40.0, 150.0]))
    closing = float(rng.choice([50.0, 90.0, 150.0]))     # 50: some routes come home too late
    opening = float(rng.choice([0.0, 0.0, 15.0]))
    ready = np.r_[opening, rng.integers(0, int(0.4 * closing), n)].astype(float)
    due = np.r_[closing, np.minimum(ready[1:] + rng.uniform(5, width, n).round(0 if whole else 1), closing)]
    if rng.random() < 0.3:                       # some customers do not keep to the depot's opening hours
        odd = 1 + rng.permutation(n)[:int(rng.integers(1, n + 1))]
        due[odd] += rng.choice([20.0, 300.0, 1e6], len(odd))
        never = odd[rng.random(len(odd)) < 0.15]
        ready[never] = closing + 5.0
        due[never] += closing
    capacity = int(rng.choice([5, 9, 14, 200]))  # 200: loads can never bind
    inst = make_instance(f"random-{seed}", coords, demand, ready, due, np.r_[0, np.full(n, 3.0)], capacity)
    d = truncate(inst.dist, 0 if whole else 1)
    inst = replace(inst, dist=d, time=d.copy(), energy_dist=None)

    pi = rng.uniform(0.2, 1.6, n) * 2 * d[0, 1:]
    sigma = float(rng.uniform(-8, 2))
    if whole:
        pi, sigma = np.rint(pi), float(np.rint(sigma))
    share = float(rng.choice([0.0, 0.1, 0.3]))
    closed = frozenset((int(i), int(j)) for i, j in np.argwhere(rng.random((n + 1, n + 1)) < share))
    credit = None
    if rng.random() < 0.4:
        credit = np.where(rng.random((n + 1, n + 1)) < 0.3, rng.uniform(-6, 12, (n + 1, n + 1)).round(2), 0.0).tolist()
    size = int(rng.integers(1, n + 1)) if rng.random() < 0.6 else n
    grow = [(int(i), int(j)) for i, j in rng.integers(1, n + 1, (3, 2))] if rng.random() < 0.5 else []
    return {"inst": inst, "pi": tuple(pi.tolist()), "sigma": sigma, "closed": closed, "credit": credit,
            "memory": size, "grow": grow, "max_routes": int(rng.choice([1, 8, 60]))}


def large_case(n):
    """n customers, up to 128. Customer j + 64 is next door to customer j and open at the same hours, so good routes
    visit both: a set of customers that confused the two would not get away with it."""
    rng = np.random.default_rng(n)
    base = min(n, 64)
    at = rng.integers(0, 61, (base + 1, 2)).astype(float)
    ready = np.r_[0.0, rng.integers(0, 150, base)]
    due = np.r_[230.0, np.minimum(ready[1:] + 40.0, 200.0)]
    twin = np.r_[np.arange(base + 1), np.arange(65, n + 1) - 64]
    coords = at[twin] + np.outer(np.arange(n + 1) > 64, [1.0, 0.0])
    demand = np.r_[0, rng.integers(1, 5, n)]
    inst = make_instance(f"large-{n}", coords, demand, ready[twin], due[twin], np.r_[0, np.full(n, 5.0)], 20)
    d = truncate(inst.dist)
    inst = replace(inst, dist=d, time=d.copy(), energy_dist=None)
    pi = rng.uniform(0.2, 0.9, n) * 2 * d[0, 1:]
    return {"inst": inst, "pi": tuple(pi.tolist()), "sigma": 0.0, "closed": frozenset({(1, 2), (n, 1)}), "credit": None,
            "memory": 5, "grow": [(n, 1), (1, n)], "max_routes": 60}


def answers(case, engine):
    """Everything the column generation can get out of a pricer, in one structure that can be compared."""
    data = RouteData(case["inst"])
    ng = NgSets(data.neighbour_sets(case["memory"]), data.n)
    pricer = make_pricer(data, ng, engine)
    asked = (case["pi"], case["sigma"], case["closed"])
    first = pricer.exact(*asked, case["max_routes"], credit=case["credit"])
    for i, j in case["grow"]:                    # memory sets grow during column generation
        ng.add(i, data.bit[j])
    return {"exact": first, "exact_after_growing": pricer.exact(*asked, case["max_routes"], credit=case["credit"]),
            "quick": pricer.heuristic(*asked, case["max_routes"], credit=case["credit"]),
            "road_bounds": pricer.arc_bounds(*asked, credit=case["credit"]), "work": pricer.stats}


def reduced_cost(case, route):
    inst, credit = case["inst"], case["credit"]
    roads = list(zip(route[:-1], route[1:]))
    return (sum(inst.dist[a] for a in roads) - sum(credit[i][j] for i, j in roads if credit)
            - sum(case["pi"][j - 1] for j in route[1:-1]) - case["sigma"])


def all_routes(case):
    """Every feasible route that avoids the closed roads, judged by the independent checker."""
    inst = case["inst"]
    for k in range(1, inst.n_customers + 1):
        for p in permutations(inst.customers, k):
            r = (0, *p, 0)
            if not case["closed"] & set(zip(r[:-1], r[1:])) and evaluate(inst, [r], allow_unassigned=True).feasible:
                yield r


def compare(seed):
    """Put one random case to both engines. Returns counts; raises AssertionError with the seed if anything differs."""
    return compare_case(random_case(seed), seed)


def compare_case(case, seed):
    python, rust = answers(case, "python"), answers(case, "rust")
    for key, value in python.items():            # repr tells apart any two different floats, even 0.0 and -0.0
        assert repr(rust[key]) == repr(value), f"case {seed}: {key} differs"
    counts = {"cases": 1, "attractive": int(bool(rust["exact"][0])), "routes_checked": 0, "routes_with_repeats": 0,
              "enumerated": 0, "odd_hours": int(np.any(case["inst"].due[1:] > case["inst"].due[0])
                                                | np.any(case["inst"].ready[1:] < case["inst"].ready[0]))}
    for key in ("exact", "exact_after_growing", "quick"):
        for rc, route in rust[key][0]:
            assert abs(rc - reduced_cost(case, route)) < 1e-9, f"case {seed}: reduced cost of {route}"
            assert not case["closed"] & set(zip(route[:-1], route[1:])), f"case {seed}: closed road in {route}"
            if len(set(route[1:-1])) < len(route) - 2:
                counts["routes_with_repeats"] += 1       # allowed by the relaxation; no plan could use it
                continue
            assert evaluate(case["inst"], [route], allow_unassigned=True).feasible, f"case {seed}: {route} is infeasible"
            counts["routes_checked"] += 1
    if case["inst"].n_customers <= 5 and case["memory"] == case["inst"].n_customers:
        best = min((reduced_cost(case, r) for r in all_routes(case)), default=0.0)
        assert abs(rust["exact"][1] - (best if best < -1e-6 else 0.0)) < 1e-6, f"case {seed}: enumeration finds {best}"
        counts["enumerated"] += 1
    return counts
