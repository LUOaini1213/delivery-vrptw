"""The labelling algorithm against a plain enumeration of every feasible route."""
import dataclasses
from itertools import permutations

import numpy as np
import pytest

from vrptw.checker import evaluate
from vrptw.instance import make_instance
from vrptw.optima import load_truncated, truncate
from vrptw.pricing import NgSets, Pricer, RouteData


def small_instance(seed, n=6, capacity=8, width=40.0):
    """n customers on a 0..20 grid, one-decimal distances, integer demands; windows that exclude many orders."""
    rng = np.random.default_rng(seed)
    coords = rng.integers(0, 21, (n + 1, 2)).astype(float)
    demand = np.r_[0, rng.integers(1, 5, n)]
    ready = np.r_[0, rng.integers(0, 60, n)].astype(float)
    due = np.r_[150.0, ready[1:] + rng.uniform(10, width, n).round(1)]
    inst = make_instance(f"small-{seed}", coords, demand, ready, due, np.r_[0, np.full(n, 3.0)], capacity)
    d = truncate(inst.dist)
    return dataclasses.replace(inst, dist=d, time=d.copy(), energy_dist=None)


def random_prices(inst, seed):
    rng = np.random.default_rng(1000 + seed)
    return (rng.uniform(0.2, 1.4, inst.n_customers) * 2 * inst.dist[0, 1:]).tolist(), float(rng.uniform(-8, 2))


def reduced_cost(inst, route, pi, sigma):
    return sum(inst.dist[i][j] for i, j in zip(route[:-1], route[1:])) - sum(pi[j - 1] for j in route[1:-1]) - sigma


def all_routes(inst):
    """Every feasible route without repeated customers, judged by the independent checker."""
    out = []
    for k in range(1, inst.n_customers + 1):
        for p in permutations(inst.customers, k):
            r = (0, *p, 0)
            if evaluate(inst, [r], allow_unassigned=True).feasible:
                out.append(r)
    return out


def elementary_pricer(inst):
    data = RouteData(inst)
    return Pricer(data, NgSets(data.neighbour_sets(inst.n_customers), inst.n_customers))


@pytest.mark.parametrize("capacity", [6, 9, 100])     # 100: the capacity can never bind
@pytest.mark.parametrize("seed", range(8))
def test_smallest_reduced_cost_equals_enumeration(seed, capacity):
    inst = small_instance(seed, capacity=capacity, n=5)
    routes = all_routes(inst)
    for k in range(3):
        pi, sigma = random_prices(inst, 10 * seed + k)
        best = min(reduced_cost(inst, r, pi, sigma) for r in routes)
        found, least = elementary_pricer(inst).exact(pi, sigma)
        assert least == pytest.approx(min(best, 0.0), abs=1e-6)
        assert bool(found) == (best < -1e-6)
        for rc, r in found:
            assert rc == pytest.approx(reduced_cost(inst, r, pi, sigma), abs=1e-9)
            assert r in routes


def test_enumeration_cases_are_not_trivial():
    """The instances above must contain windows and loads that really exclude routes."""
    tight = small_instance(0, capacity=6, n=5)
    loose = dataclasses.replace(tight, capacity=100.0)
    no_window = dataclasses.replace(loose, ready=np.zeros(6), due=np.full(6, 150.0))
    a, b, c = (len(all_routes(i)) for i in (tight, loose, no_window))
    assert a < b < c


@pytest.mark.parametrize("seed", range(6))
def test_forbidden_roads_are_never_used_and_nothing_else_is_lost(seed):
    inst = small_instance(seed, n=5)
    pi, sigma = random_prices(inst, seed)
    pricer = elementary_pricer(inst)
    first = pricer.exact(pi, sigma)[0][0][1]
    forbidden = frozenset({(first[1], first[2]) if len(first) > 3 else (0, first[1])})
    allowed = [r for r in all_routes(inst) if not forbidden & set(zip(r[:-1], r[1:]))]
    best = min([reduced_cost(inst, r, pi, sigma) for r in allowed], default=0.0)
    found, least = pricer.exact(pi, sigma, forbidden)
    assert least == pytest.approx(min(best, 0.0), abs=1e-6)
    for quick in (found, pricer.heuristic(pi, sigma, forbidden)[0]):
        assert all(not forbidden & set(zip(r[:-1], r[1:])) for _, r in quick)


@pytest.mark.parametrize("seed", range(6))
def test_road_credits_are_part_of_the_reduced_cost(seed):
    """Prices of area rules arrive as credits on roads; the enumeration simply subtracts them."""
    inst = small_instance(seed, n=5, capacity=9)
    pi, sigma = random_prices(inst, seed)
    rng = np.random.default_rng(seed)
    credit = np.where(rng.random((6, 6)) < 0.3, rng.uniform(-6, 12, (6, 6)).round(2), 0.0)
    full = lambda r: reduced_cost(inst, r, pi, sigma) - sum(credit[i][j] for i, j in zip(r[:-1], r[1:]))
    routes = all_routes(inst)
    pricer = elementary_pricer(inst)
    found, least = pricer.exact(pi, sigma, credit=credit.tolist())
    assert least == pytest.approx(min(0.0, min(map(full, routes))), abs=1e-6)
    for rc, r in found + pricer.heuristic(pi, sigma, credit=credit.tolist())[0]:
        assert rc == pytest.approx(full(r), abs=1e-9)
    bounds = pricer.arc_bounds(pi, sigma, credit=credit.tolist())
    assert all(bounds[a] <= full(r) + 1e-9 for r in routes for a in zip(r[:-1], r[1:]))


def ng_walks(inst, masks):
    """Every route allowed when customer i only remembers the set masks[i] (repeats possible).

    As in RouteData, loads count only if the customers do not all fit into one vehicle."""
    room = inst.capacity if inst.demand.sum() > inst.capacity else np.inf
    out, stack = [], [((0,), float(inst.ready[0]), 0.0, 0)]
    while stack:
        r, t, q, mem = stack.pop()
        i = r[-1]
        for j in range(inst.n_nodes):
            if j == i or (j and mem >> (j - 1) & 1):
                continue
            t2 = max(t + inst.service[i] + inst.time[i][j], inst.ready[j])
            if t2 > inst.due[j] + 1e-9 or q + inst.demand[j] > room:
                continue
            if j == 0:
                out.append((*r, 0))
            else:
                stack.append(((*r, j), t2, q + inst.demand[j], (mem & masks[j]) | 1 << (j - 1)))
    return out


@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("seed", range(10))
def test_small_memory_sets_give_exactly_the_relaxed_optimum(seed, size):
    inst = small_instance(seed, n=5, capacity=11, width=90.0)
    data = RouteData(inst)
    masks = data.neighbour_sets(size)
    walks = ng_walks(inst, masks)
    pi, sigma = random_prices(inst, seed)
    best = min(reduced_cost(inst, r, pi, sigma) for r in walks)
    found, least = Pricer(data, NgSets(masks, size)).exact(pi, sigma)
    assert least == pytest.approx(min(best, 0.0), abs=1e-6)
    assert all(NgSets(masks, size).accepts(r) for _, r in found)
    assert set(r for _, r in found) <= set(walks)


def test_small_memory_can_repeat_a_customer_and_a_larger_one_forbids_it():
    inst = small_instance(3, n=5, capacity=11, width=90.0)
    data = RouteData(inst)
    repeats = [r for r in ng_walks(inst, data.neighbour_sets(1)) if len(set(r[1:-1])) < len(r) - 2]
    assert repeats
    sets = NgSets(data.neighbour_sets(1), 5)
    r = min(repeats, key=len)
    assert sets.accepts(r)
    j = next(j for j in r[1:-1] if r.count(j) > 1)
    a = r.index(j)
    for mid in r[a + 1:r.index(j, a + 1)]:
        assert sets.add(mid, data.bit[j])
    assert not sets.accepts(r) and sets.version > 0


def test_memory_sets_respect_their_size_limit():
    sets = NgSets([0, 0b1, 0b10, 0b100], 2)
    assert sets.add(1, 0b10) and sets.add(1, 0b10)       # adding twice changes nothing
    assert sets.version == 1 and sets.size(1) == 2
    assert not sets.add(1, 0b100)
    assert sets.mask[1] == 0b11


@pytest.mark.parametrize("seed", range(6))
def test_quick_search_never_claims_more_than_the_exact_one(seed):
    inst = small_instance(seed, n=6, capacity=9)
    routes = set(all_routes(inst))
    pi, sigma = random_prices(inst, seed)
    pricer = elementary_pricer(inst)
    quick, least = pricer.heuristic(pi, sigma)
    assert least >= pricer.exact(pi, sigma)[1] - 1e-9
    for rc, r in quick:
        assert r in routes
        assert rc == pytest.approx(reduced_cost(inst, r, pi, sigma), abs=1e-9) and rc < 0


@pytest.mark.parametrize("seed", range(5))
def test_road_bounds_never_exceed_the_cheapest_route_through_the_road(seed):
    inst = small_instance(seed, n=5, capacity=9)
    pi, sigma = random_prices(inst, seed)
    cheapest = {}
    for r in all_routes(inst):
        rc = reduced_cost(inst, r, pi, sigma)
        for a in zip(r[:-1], r[1:]):
            cheapest[a] = min(cheapest.get(a, np.inf), rc)
    bounds = elementary_pricer(inst).arc_bounds(pi, sigma)
    assert set(cheapest) <= set(bounds)
    assert all(bounds[a] <= rc + 1e-9 for a, rc in cheapest.items())
    # ... and they are not vacuous: many are exact
    assert sum(abs(bounds[a] - rc) < 1e-6 for a, rc in cheapest.items()) >= len(cheapest) // 3


def line_instance(due, capacity=10, demand=(0, 1, 1)):
    d = np.array([[0, 2.1, 3.3], [2.1, 0, 1.2], [3.3, 1.2, 0]])
    inst = make_instance("line", [(0, 0), (1, 0), (2, 0)], demand, [0, 0, 0], due, [0, 1, 1], capacity)
    return dataclasses.replace(inst, dist=d, time=d.copy(), energy_dist=None)


def test_arrival_exactly_at_the_end_of_a_window_is_allowed_and_a_tenth_later_is_not():
    pi = [10.0, 10.0]                                     # 0 -> 1 -> 2: service at 2 starts at 2.1 + 1 + 1.2 = 4.3
    on_time = elementary_pricer(line_instance((20, 2.1, 4.3))).exact(pi, 0.0)[0]
    late = elementary_pricer(line_instance((20, 2.1, 4.2))).exact(pi, 0.0)[0]
    assert (0, 1, 2, 0) in [r for _, r in on_time]
    assert (0, 1, 2, 0) not in [r for _, r in late]


def test_return_to_the_depot_must_be_in_time_and_the_load_must_fit():
    pi = [10.0, 10.0]                                     # back at the depot at 4.3 + 1 + 3.3 = 8.6

    def routes(**k):
        pricer = elementary_pricer(line_instance(**k))
        exact, quick = ({r for _, r in search(pi, 0.0)[0]} for search in (pricer.exact, pricer.heuristic))
        assert quick <= exact
        return exact

    assert (0, 1, 2, 0) in routes(due=(8.6, 9, 9))
    assert (0, 1, 2, 0) not in routes(due=(8.5, 9, 9))
    assert (0, 1, 2, 0) in routes(due=(20, 9, 9), capacity=2)
    assert (0, 1, 2, 0) not in routes(due=(20, 9, 9), capacity=2, demand=(0, 1, 2))


def test_unsupported_instances_are_refused():
    base = line_instance((20, 9, 9))
    with pytest.raises(ValueError, match="duration"):
        RouteData(dataclasses.replace(base, max_duration=5.0))
    with pytest.raises(ValueError, match="integer demands"):
        RouteData(dataclasses.replace(base, demand=np.array([0, 1.5, 1])))
    with pytest.raises(ValueError, match="exceeds"):
        RouteData(dataclasses.replace(base, capacity=0.5))
    two = make_instance("two", [(0, 0), (1, 1), (2, 2)], [0, 0, 1], [0] * 3, [9] * 3, [0] * 3, 5, n_depots=2)
    with pytest.raises(ValueError, match="one depot"):
        RouteData(two)
    still = make_instance("still", [(0, 0), (1, 1), (1, 1)], [0, 1, 1], [0] * 3, [9] * 3, [0] * 3, 5)
    with pytest.raises(ValueError, match="positive"):
        RouteData(still)


def test_loads_are_dropped_only_when_the_capacity_cannot_bind():
    inst = load_truncated("RC201", 25)
    assert RouteData(inst).max_level == 0                 # 25 customers fit into one vehicle
    tight = RouteData(load_truncated("RC101", 25))
    assert tight.max_level == 20 and max(tight.level) == max(tight.demand) // 10   # demands are multiples of 10
