"""Unusual input to the label search, for every engine that is there: windows outside the depot's opening hours, and
sizes that must be refused before any memory is asked for."""
import dataclasses

import numpy as np
import pytest

from vrptw import pricing
from vrptw.branch_price import solve_branch_price
from vrptw.engine import available_engines, make_pricer, rust_module
from vrptw.engine_check import all_routes, reduced_cost
from vrptw.instance import make_instance
from vrptw.optima import load_truncated
from vrptw.pricing import NgSets, RouteData

ENGINES = available_engines()


def square(depot=(0.0, 40.0), windows=None, demand=(0, 1, 1, 1, 1), capacity=3):
    """Depot in a corner, customers 1 to 4 close by; windows: {customer: (from, until)}, otherwise the depot's hours."""
    at = [(0, 0), (3, 0), (3, 4), (0, 4), (1, 1)]
    hours = [depot] + [(windows or {}).get(j, depot) for j in range(1, 5)]
    return make_instance("square", at, demand, [a for a, _ in hours], [b for _, b in hours], [0, 1, 1, 1, 1], capacity)


def pricer(inst, engine, remember=4):
    data = RouteData(inst)
    return make_pricer(data, NgSets(data.neighbour_sets(remember), remember), engine)


UNUSUAL = {
    "open long after the depot closes": dict(windows={1: (0.0, 400.0), 3: (0.0, 90.0)}),
    "open until a very large number": dict(windows={j: (0.0, 1e9) for j in range(1, 5)}),
    "opens after the depot has closed": dict(windows={2: (100.0, 120.0)}),
    "closes before the depot opens": dict(depot=(50.0, 90.0), windows={1: (0.0, 40.0), 2: (0.0, 80.0)}),
    "opens long before the depot": dict(depot=(500.0, 540.0), windows={j: (0.0, 530.0) for j in range(1, 5)}),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", UNUSUAL)
def test_windows_outside_the_depots_hours(name, engine):
    inst = square(**UNUSUAL[name])
    case = {"inst": inst, "pi": (9.0, 14.0, 11.0, 6.0), "sigma": 0.0, "closed": frozenset(), "credit": None}
    routes = list(all_routes(case))
    best = min(reduced_cost(case, r) for r in routes)
    assert best < -1
    p = pricer(inst, engine)
    found, least = p.exact(case["pi"], 0.0)
    assert least == pytest.approx(best, abs=1e-9)
    assert {r for _, r in found} | {r for _, r in p.heuristic(case["pi"], 0.0)[0]} <= set(routes)
    bounds = p.arc_bounds(case["pi"], 0.0)
    for r in routes:
        assert all(bounds[a] <= reduced_cost(case, r) + 1e-9 for a in zip(r[:-1], r[1:]))


@pytest.mark.parametrize("engine", ENGINES)
def test_whole_search_with_such_windows(engine):
    longer = square(windows={1: (0.0, 400.0), 2: (0.0, 1e9)})
    assert solve_branch_price(longer, engine=engine)["objective"] == pytest.approx(
        solve_branch_price(square(), engine=engine)["objective"], abs=1e-9)
    never = square(windows={2: (100.0, 120.0)})
    assert solve_branch_price(never, engine=engine)["status"] == "infeasible"


# ------------------------------------------------------------------ sizes that are refused

def no_memory(*_, **__):
    raise AssertionError("a table was asked for")


@pytest.mark.parametrize("engine", ENGINES)
def test_remembering_too_many_customers_is_refused_before_any_table_is_made(engine, monkeypatch):
    data = RouteData(load_truncated("R101", 25))
    p = make_pricer(data, NgSets(data.neighbour_sets(23), 23), engine)
    monkeypatch.setattr(pricing.np, "full", no_memory)       # the only place where the Python search asks for tables
    with pytest.raises(ValueError, match="can remember at most 15 others, not 22"):
        p._sweep(data.forward, (30.0,) * 25, 0.0, frozenset(), p.ng, True, None, None)


@pytest.mark.parametrize("engine", ENGINES)
def test_too_many_numbers_in_all_tables_together_are_refused(engine, monkeypatch):
    inst = load_truncated("R101", 25)
    fine = dataclasses.replace(inst, demand=inst.demand * 1000 + np.r_[0, np.ones(25)], capacity=200_000.0)
    data = RouteData(fine)
    assert data.max_level == 200_000
    p = make_pricer(data, NgSets(data.neighbour_sets(10), 10), engine)
    monkeypatch.setattr(pricing.np, "full", no_memory)
    with pytest.raises(ValueError, match="tables would need"):
        p._sweep(data.forward, (30.0,) * 25, 0.0, frozenset(), p.ng, True, None, None)


def test_the_whole_search_passes_the_refusal_on(monkeypatch):
    real = np.full

    def small_only(shape, *a, **k):
        assert np.prod(shape) <= 2 ** 15, f"a table of {shape} was asked for"
        return real(shape, *a, **k)
    monkeypatch.setattr(pricing.np, "full", small_only)
    with pytest.raises(ValueError, match="can remember at most 15 others"):
        solve_branch_price(load_truncated("R101", 25), ng_size=23, engine="python")


def test_loads_that_are_graded_too_finely_are_refused():
    """In 32 bits the load of four such customers used to run over, and the Rust search returned overfull routes."""
    huge = square(demand=(0, 2 ** 31 - 1, 2 ** 31 - 3, 2 ** 31 - 5, 5), capacity=2 ** 32 - 1)
    with pytest.raises(ValueError, match="too finely graded"):
        RouteData(huge)
    # the same proportions in a larger unit are fine
    RouteData(square(demand=(0, 21, 21, 21, 1), capacity=42))


def test_a_depot_that_never_closes_is_refused():
    with pytest.raises(ValueError, match="opening hours"):
        RouteData(square(depot=(0.0, 1e9)))


def test_both_engines_have_the_same_limits():
    module = rust_module()
    if module is not None:
        assert (module.MAX_OTHERS, module.MAX_CELLS, module.MAX_LEVELS) == (
            pricing.MAX_OTHERS, pricing.MAX_CELLS, pricing.MAX_LEVELS)


# ------------------------------------------------------------------ tables that the caller changes in place

@pytest.mark.parametrize("engine", ENGINES)
def test_a_credit_table_or_road_set_changed_in_place_is_noticed(engine):
    p, pi = pricer(square(), engine), (9.0, 14.0, 11.0, 6.0)
    credit = [[0.0] * 5 for _ in range(5)]
    before = p.exact(pi, 0.0, credit=credit)[1]
    credit[1][0] = 100.0
    assert p.exact(pi, 0.0, credit=credit)[1] < before - 90
    rows = tuple(credit)                         # a tuple of lists can still change inside
    p.exact(pi, 0.0, credit=rows)
    credit[1][0] = 0.0
    assert p.exact(pi, 0.0, credit=rows)[1] == before
    closed = set()
    assert p.exact(pi, 0.0, closed)[1] == before
    closed |= {(0, j) for j in range(1, 5)}
    assert p.exact(pi, 0.0, closed) == ([], 0.0)
