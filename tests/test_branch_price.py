"""Column generation and branch and price: bounds, optima, and honest statuses."""
import dataclasses

import numpy as np
import pytest

from vrptw import branch_price as bp
from vrptw.branch_price import BranchPrice, Node, solve_branch_price
from vrptw.brute import brute_force
from vrptw.checker import evaluate
from vrptw.example import hand_instance, rounds
from vrptw.instance import load_solomon
from vrptw.mip import solve_mip
from vrptw.optima import COST_STEP, load_truncated, published
from vrptw.solvers import available_solvers

from test_pricing import small_instance

SOLVERS = available_solvers()


def all_plans(routes, n):
    """Every way to serve customers 1..n exactly once with the given routes."""
    out = []

    def extend(plan, served):
        if len(served) == n:
            out.append(plan)
            return
        first = min(set(range(1, n + 1)) - served)
        for r in routes:
            stops = set(r[1:-1])
            if first in stops and not stops & served:
                extend((*plan, r), served | stops)

    extend((), frozenset())
    return out


def check(inst, result):
    """Feasible by the independent checker, with the reported cost, and never below the reported bound."""
    ev = evaluate(inst, result["routes"])
    assert ev.feasible, ev.violations
    assert ev.cost == pytest.approx(result["objective"], abs=1e-6)
    assert result["bound"] <= result["objective"] + 1e-6
    assert result["root"]["bound"] <= result["objective"] + 1e-6
    return ev


def test_option_checks():
    with pytest.raises(ValueError, match="node_limit"):
        solve_branch_price(small_instance(1), node_limit=0)
    with pytest.raises(ValueError, match="unknown solver"):
        solve_branch_price(small_instance(1), "simplex")


def test_a_repeated_customer_counts_twice_in_its_row():
    s = BranchPrice(load_truncated("R101", 5))
    s._add((0, 2, 1, 2, 0))
    assert s.column_of[0, 2, 1, 2, 0] == {0: 1.0, 1: 2.0, s.n: 1.0}


def test_bounds_are_rounded_up_only_to_possible_plan_lengths():
    s = BranchPrice(load_truncated("C101", 10), cost_step=0.1)
    assert s._round(191.23) == pytest.approx(191.3)
    assert s._round(191.3) == pytest.approx(191.3)
    assert s._round(191.3000001) == pytest.approx(191.3)      # solver noise is not a reason to go up a step
    # every vehicle may hide a reduced cost of RC_EPS; a full fleet of them must not lift the bound by a step
    fleet = load_truncated("C101", 50).max_vehicles
    assert fleet == 25 and s._round(191.3 + 2 * fleet * bp.RC_EPS) == pytest.approx(191.3)
    assert s._round(191.301) == pytest.approx(191.4)          # but a real excess does
    assert BranchPrice(load_truncated("C101", 10))._round(191.23) == 191.23
    with pytest.raises(ValueError, match="cost_step"):
        BranchPrice(load_solomon("C101", 10), cost_step=0.1)  # double-precision lengths have no such step


def test_bound_formula_holds_for_every_plan_and_any_prices():
    """Weak duality checked directly: for arbitrary prices the bound is below every feasible plan."""
    from test_pricing import all_routes, elementary_pricer, random_prices
    inst = small_instance(4, n=4, capacity=7, width=80.0)
    routes = all_routes(inst)
    plans = [(len(plan), evaluate(inst, plan).cost) for plan in all_plans(routes, 4)]
    assert len(plans) > 10
    tight = 0
    for seed in range(12):
        pi, sigma = random_prices(inst, seed)
        least = elementary_pricer(inst).exact(pi, sigma)[1]
        for low, high in ((1, 4), (2, 3), (3, 4)):
            bound = bp._bound_value(pi, sigma, least, low, high)
            costs = [c for k, c in plans if low <= k <= high]
            assert bound <= min(costs) + 1e-6
            tight += bound > 0
    assert tight > 5


def test_no_time_means_no_claim():
    """Out of time before the first bound: only the starting plan (I1 heuristic) is left, and no proof."""
    inst = load_truncated("R101", 25)
    r = solve_branch_price(inst, cost_step=COST_STEP, time_limit=0.0)
    assert r["status"] == "time limit" and not r["optimal"] and r["bound"] == -np.inf
    assert evaluate(inst, r["routes"]).feasible and r["objective"] > 617.1
    r = solve_branch_price(inst, cost_step=COST_STEP, time_limit=0.0, start_routes=False)
    assert r["routes"] is None and r["objective"] is None and not r["optimal"]


def test_a_partial_bound_survives_running_out_of_time(monkeypatch):
    """If time runs out during the root, the best bound found so far is reported, not thrown away."""
    from vrptw.pricing import Pricer, PricingTimeout
    real, calls = Pricer.exact, []

    def stop_after_two(self, *a, **k):
        calls.append(1)
        if len(calls) > 2:
            raise PricingTimeout
        return real(self, *a, **k)

    monkeypatch.setattr(Pricer, "exact", stop_after_two)
    r = solve_branch_price(load_truncated("RC201", 25), cost_step=COST_STEP)
    assert r["status"] == "time limit" and -np.inf < r["bound"] < 360.2


@pytest.mark.parametrize("solver", SOLVERS)
def test_hand_example_step_by_step(solver):
    """The numbers of the README example, checked against the pencil-and-paper values.

    The prices are not unique in the middle rounds, so only what every solver must agree on is fixed:
    the objective values, the final prices, and that the stated reduced cost follows from the stated prices.
    """
    steps = rounds(low=1, solver=solver)
    assert [s["objective"] for s in steps] == [64, 48, 48, 42]
    assert steps[0]["prices"] == [20, 24, 20] and steps[-1]["prices"] == [14, 14, 14]
    for s in steps[:-1]:
        price = dict(zip("ABC", s["prices"]))
        assert s["reduced_cost"] == 28 - sum(price[c] for c in s["new_route"]) - s["vehicle_price"] < 0
    assert steps[-1]["new_route"] is None and set(steps[-1]["used"].values()) == {0.5}
    two = rounds(low=2, solver=solver)[-1]
    assert two["objective"] == 48 and sum(two["used"].values()) >= 2
    # B can only be the first stop
    assert not {"AB", "CB"} & set(steps[-1]["routes"])
    assert not evaluate(hand_instance(), [[0, 1, 2, 0], [0, 3, 0]]).feasible


@pytest.mark.parametrize("solver", SOLVERS)
def test_hand_example_needs_a_branch_on_the_number_of_vehicles(solver):
    trace = []
    r = solve_branch_price(hand_instance(), solver, trace=trace, start_routes=False)
    assert trace[0]["objective"] == pytest.approx(64)          # one vehicle per customer: 20 + 24 + 20
    assert r["root"]["bound"] == pytest.approx(42)             # every pair half used: 3 * 28 / 2
    assert sum(r["root"]["values"].values()) == pytest.approx(1.5)
    assert r["branches"] == ["vehicles"]
    assert r["optimal"] and r["objective"] == pytest.approx(48) and len(r["routes"]) == 2


def test_the_two_parts_of_a_split_cover_every_plan_exactly_once():
    inst = small_instance(20, n=5, capacity=9, width=80.0)
    solver = BranchPrice(inst)
    from test_pricing import all_routes
    routes = all_routes(inst)
    plans = all_plans(routes, 5)
    assert len(plans) > 20

    def inside(plan, node):
        arcs = {a for r in plan for a in zip(r[:-1], r[1:])}
        visits = lambda area: sum(i not in area and j in area for i, j in
                                  [a for r in plan for a in zip(r[:-1], r[1:])])
        return (node.low <= len(plan) <= node.high and not arcs & node.forbidden
                and all(low <= visits(area) <= high for area, low, high in node.areas))

    root = Node(frozenset(), 1, 5)
    pair = next(r for r in routes if len(r) == 4)
    kinds = {kind for kind, _, _ in solver._candidates({pair: 0.5, routes[0]: 1.0})}
    assert "vehicles" in kinds and "road" in kinds
    areas = [a for a in solver.areas if len(a) in (2, 3)]
    options = [("vehicles", None, 2.5), ("road", pair[1:3], 0.5), *(("area", a, 1.5) for a in areas)]
    for option in options:
        parts = solver._split(root, *option)
        sides = set()
        for plan in plans:
            where = [inside(plan, p) for p in parts]
            assert sum(where) == 1, (option, plan)
            sides.add(where[0])
        if option[0] != "area":
            assert sides == {True, False}
    # splitting an area again only narrows its rule
    once = solver._split(root, "area", areas[0], 1.5)[1]
    again = solver._split(once, "area", areas[0], 2.5) if len(areas[0]) > 2 else [once]
    assert len(once.areas) == 1 and all(len(p.areas) == 1 and p.areas[0][1] >= 2 for p in again)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(8))
def test_optimum_equals_exhaustive_search(seed, solver):
    inst = small_instance(20 + seed, n=6, capacity=[6, 9, 40][seed % 3])
    if seed % 2:
        inst = dataclasses.replace(inst, vehicle_cost=12.0)
    best, _ = brute_force(inst)
    r = solve_branch_price(inst, solver)
    assert r["optimal"] and r["objective"] == pytest.approx(best, abs=1e-6)
    check(inst, r)


@pytest.mark.parametrize("seed", range(4))
def test_fleet_limit_is_respected_and_can_make_the_problem_infeasible(seed):
    inst = small_instance(20 + seed, n=5, capacity=9, width=80.0)
    free = brute_force(inst)
    vehicles = len(free[1])
    for limit in range(1, vehicles + 1):
        limited = dataclasses.replace(inst, max_vehicles=limit)
        best, routes = brute_force(limited)
        r = solve_branch_price(limited)
        if routes is None:
            assert r["status"] == "infeasible" and not r["optimal"] and r["routes"] is None
        else:
            assert r["optimal"] and r["objective"] == pytest.approx(best, abs=1e-6)
            assert len(r["routes"]) <= limit


def test_customer_that_no_vehicle_can_reach_makes_the_problem_infeasible():
    inst = small_instance(1, n=4)
    late = dataclasses.replace(inst, ready=np.zeros(5), due=np.r_[150.0, inst.due[1], 0.0, inst.due[3:]])
    assert late.dist[0, 2] > 0
    r = solve_branch_price(late)
    assert r["status"] == "infeasible" and r["routes"] is None


@pytest.mark.parametrize("name, size", [("RC201", 1), ("R203", 3), ("RC104", 1)])
def test_root_bound_does_not_depend_on_the_first_memory_size(name, size):
    """Starting with (almost) no memory, the sets must grow until no used route repeats a customer."""
    inst = load_truncated(name, 15)
    full = BranchPrice(inst, ng_size=15, ng_max=15)
    small = BranchPrice(inst, ng_size=size, ng_max=15)
    root = Node(frozenset(), 1, full.fleet)
    a, _ = full.column_generation(root)
    b, used = small.column_generation(root)
    assert small.ng.version > 0
    assert b == pytest.approx(a, abs=1e-5)
    assert all(len(set(r[1:-1])) == len(r) - 2 for r in used)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["R101", "R102", "RC101", "C101", "R110"])
def test_25_customers_reach_the_published_optimum_and_root_bound(name, solver):
    if solver != "highs" and name in ("R110",):
        name = "RC105"
    inst = load_truncated(name, 25)
    r = solve_branch_price(inst, solver, cost_step=COST_STEP, time_limit=120)
    known = published(25)[name]
    assert r["optimal"], r["status"]
    assert r["objective"] == pytest.approx(known["optimum"], abs=1e-6)
    # published root bounds for routes without repetitions are printed with one decimal
    assert r["root"]["bound"] == pytest.approx(known["root_bound"], abs=0.1)
    check(inst, r)


@pytest.mark.parametrize("name", ["R101", "RC201", "C201"])
def test_agrees_with_the_arc_model_on_double_precision_distances(name):
    inst = load_solomon(name, 10)
    m = solve_mip(inst)
    r = solve_branch_price(inst)
    assert m["optimal"] and r["optimal"]
    assert r["objective"] == pytest.approx(m["objective"], abs=1e-6)


def test_stopping_after_the_root_gives_a_valid_bound_and_no_false_proof():
    inst = load_truncated("RC101", 25)
    r = solve_branch_price(inst, cost_step=COST_STEP, node_limit=1)
    assert r["status"] == "node limit" and not r["optimal"] and r["nodes"] == 1
    assert 406 < r["bound"] < 461.1
    assert r["objective"] >= 461.1 - 1e-6
    check(inst, r)


def test_dropping_roads_keeps_every_better_plan():
    """Roads removed at the root because of the incumbent must not be needed by any optimal plan."""
    inst = load_truncated("RC101", 25)
    s = BranchPrice(inst, cost_step=COST_STEP)
    optimum = s.solve()["routes"]
    fresh = BranchPrice(inst, cost_step=COST_STEP)
    root = Node(frozenset(), 1, fresh.fleet)
    bound, _ = fresh.column_generation(root)
    fresh.best_cost, fresh.best_routes = 461.2, optimum       # pretend the incumbent is one step worse
    gone = fresh._drop_hopeless_roads(root, None).forbidden
    assert len(gone) > 50
    assert not gone & {a for r in optimum for a in zip(r[:-1], r[1:])}


def test_settings_are_those_stated_in_the_readme():
    """README 1c: 10 customers remembered at first, at most 13, or 10 where loads need fine counting; areas up to 12."""
    limits = {name: BranchPrice(load_truncated(name, 50)).ng.max_size for name in ("C101", "R101", "RC101")}
    assert limits == {"C101": 13, "R101": 10, "RC101": 13}
    s = BranchPrice(load_truncated("R208", 25))
    assert s.ng.max_size == 13 and {s.ng.size(i) for i in s.data.cust} == {10}
    assert {len(a) for a in s.areas} == set(range(2, 13)) and s.trials == 60


@pytest.mark.parametrize("seed", range(3))
def test_area_rules_give_a_valid_and_sharper_bound(seed):
    """Every plan that obeys "vehicles enter this area at most / at least k times" costs at least the bound of that part."""
    from test_pricing import all_routes
    inst = small_instance(20 + seed, n=5, capacity=9, width=80.0)
    routes = all_routes(inst)
    plans = [(evaluate(inst, plan).cost, plan) for plan in all_plans(routes, 5)]
    entries = lambda area, plan: sum(i not in area and j in area for r in plan for i, j in zip(r[:-1], r[1:]))
    s = BranchPrice(inst)
    free, _ = s.column_generation(Node(frozenset(), 1, s.fleet), stop_at_incumbent=False)
    assert s._visits(frozenset({1, 2}), (0, 1, 2, 3, 0)) == 1 and s._visits(frozenset({1, 3}), (0, 1, 2, 3, 0)) == 2
    sharper = 0
    for area in s.areas:
        for low, high in ((1, 1), (2, len(area))):
            best = min((c for c, plan in plans if low <= entries(area, plan) <= high), default=np.inf)
            bound, _ = s.column_generation(Node(frozenset(), 1, s.fleet, ((area, low, high),)), stop_at_incumbent=False)
            assert bound <= best + 1e-6, (sorted(area), low, high)
            assert bound >= free - 1e-6
            sharper += np.isfinite(best) and bound > free + 1e-3
    assert sharper >= 3
