"""The two solvers behind vrptw/solvers.py: same models, same optimal values, usable dual prices.

COPT is optional. Tests run on every solver that is installed; setting VRPTW_REQUIRE_COPT=1 makes the
suite fail when COPT is missing, so that a run meant to cover it cannot quietly leave it out.
"""
import itertools
import os

import numpy as np
import pytest

from vrptw import solvers
from vrptw.mip import solve_mip
from vrptw.optima import load_truncated

INSTALLED = solvers.available_solvers()


def test_highs_is_installed_and_copt_too_when_required():
    assert "highs" in INSTALLED
    if os.environ.get("VRPTW_REQUIRE_COPT"):
        assert "copt" in INSTALLED


def test_missing_and_unknown_solvers_are_reported(monkeypatch):
    with pytest.raises(ValueError, match="unknown solver"):
        solvers.make_master("simplex", [1], [1])
    monkeypatch.setattr(solvers.importlib.util, "find_spec", lambda name: None)
    assert solvers.available_solvers() == ()
    monkeypatch.setattr(solvers, "_READY", set())
    with pytest.raises(solvers.SolverError, match="coptpy"):
        solvers.solve_milp("copt", [1], np.eye(1), [0], [1], [0], [1], [1])


def test_copt_can_be_hidden(monkeypatch):
    monkeypatch.setenv("VRPTW_NO_COPT", "1")
    assert solvers.available_solvers() == ("highs",)


@pytest.mark.parametrize("solver", INSTALLED)
@pytest.mark.parametrize("seed", range(6))
def test_integer_programs_match_enumeration(solver, seed):
    rng = np.random.default_rng(seed)
    c, A = rng.integers(-9, 10, 5), rng.integers(-4, 5, (3, 5))
    low, high = rng.integers(-6, 0, 3), rng.integers(1, 7, 3)
    best = min((c @ np.array(x) for x in itertools.product(range(3), repeat=5)
                if np.all(low <= A @ np.array(x)) and np.all(A @ np.array(x) <= high)))
    r = solvers.solve_milp(solver, c, A, low, high, np.zeros(5), np.full(5, 2), np.ones(5))
    assert r.status == 0 and r.mip_gap == 0
    assert r.fun == pytest.approx(best, abs=1e-6) and r.mip_dual_bound == pytest.approx(best, abs=1e-6)
    relaxed = solvers.solve_milp(solver, c, A, low, high, np.zeros(5), np.full(5, 2), np.zeros(5))
    assert relaxed.fun <= best + 1e-6


def test_cpu_limit_stops_the_arc_model_without_a_false_proof():
    inst = load_truncated("R104", 25)
    r = solve_mip(inst, solver="highs", cpu_limit=1.0)
    assert not r["optimal"]                                # this instance takes minutes with the arc model
    assert r["routes"] is None or r["objective"] >= 416.9 - 1e-6
    assert r["bound"] is None or r["bound"] <= 416.9 + 1e-6
    with pytest.raises(ValueError, match="cpu_limit"):
        solve_mip(inst, cpu_limit=1.0)


@pytest.mark.parametrize("solver", INSTALLED)
def test_infeasible_program_is_status_2_without_a_vector(solver):
    r = solvers.solve_milp(solver, [1, 1], [[1, 1]], [5], [np.inf], [0, 0], [1, 1], [1, 1])
    assert r.status == 2 and r.x is None and r.fun is None


@pytest.mark.parametrize("solver", INSTALLED)
def test_growing_master_has_correct_duals_after_every_addition(solver):
    """Optimality conditions checked by hand: reduced costs >= 0, zero on used columns, equal objectives."""
    lp = solvers.make_master(solver, [1, 1, 1, 0], [1, 1, 1, 3])
    cost, cols = [], []
    for batch in ([(20, (0,)), (24, (1,)), (20, (2,))], [(28, (0, 1))], [(28, (1, 2)), (28, (0, 2))]):
        new = [{**{r: 1.0 for r in rows}, 3: 1.0} for _, rows in batch]
        lp.add_columns([c for c, _ in batch], new)
        cost += [c for c, _ in batch]
        cols += new
        value, x, dual = lp.solve()
        reduced = np.array([c - sum(v * dual[r] for r, v in col.items()) for c, col in zip(cost, cols)])
        assert np.all(reduced >= -1e-7)
        assert np.all(np.abs(reduced[x > 1e-7]) <= 1e-7)
        assert value == pytest.approx(np.dot(cost, x)) == pytest.approx(dual[:3].sum() + 3 * min(dual[3], 0))
    assert value == pytest.approx(42)            # each pair half used
    assert dual[:3] == pytest.approx([14, 14, 14])


@pytest.mark.parametrize("solver", INSTALLED)
def test_trial_solves_answer_the_restricted_question_and_leave_the_master_unchanged(solver):
    lp = solvers.make_master(solver, [1, 1, 1, 0], [1, 1, 1, 3])
    lp.add_columns([20, 24, 20, 28, 28, 28],
                   [{**{r: 1.0 for r in rows}, 3: 1.0} for rows in ((0,), (1,), (2,), (0, 1), (1, 2), (0, 2))])
    assert lp.solve()[0] == pytest.approx(42)
    assert lp.solve_restricted([], 3, 2, 3) == pytest.approx(48)          # at least two vehicles
    assert lp.solve()[0] == pytest.approx(42)
    assert lp.solve_restricted([5], 3, 0, 3) == pytest.approx(48)         # without the pair (0, 2)
    assert lp.solve()[0] == pytest.approx(42)
    assert lp.solve_restricted([3, 4, 5], 3, 0, 2) == np.inf              # three single trips need three vehicles
    assert lp.solve()[0] == pytest.approx(42)
    assert lp.solve_with_row({0: 1, 1: 1, 2: 1}, 1, 3) == pytest.approx(48)   # at least one single trip
    assert lp.solve()[0] == pytest.approx(42)
    assert lp.solve_with_row({0: 1, 1: 1, 2: 1}, 4, 9) == np.inf
    assert lp.solve()[0] == pytest.approx(42)


@pytest.mark.parametrize("solver", INSTALLED)
@pytest.mark.parametrize("name", ["C101", "R101", "RC201"])
def test_arc_model_has_the_same_optimum_in_every_solver(solver, name):
    inst = load_truncated(name, 6)
    reference = solve_mip(inst)
    r = solve_mip(inst, solver=solver)
    assert reference["optimal"] and r["optimal"]
    assert r["objective"] == pytest.approx(reference["objective"], abs=1e-6)
    relaxed = solve_mip(inst, solver=solver, relaxation_only=True)
    assert relaxed["routes"] is None and not relaxed["optimal"]
    assert relaxed["bound"] <= r["objective"] + 1e-6
    assert relaxed["bound"] == pytest.approx(solve_mip(inst, relaxation_only=True)["bound"], abs=1e-6)
