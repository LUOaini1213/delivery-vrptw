"""The Rust engine against the Python engine: the answers must be identical.

Only collected when the compiled module is there (conftest.py); python scripts/build_rust.py makes it.
"""
from collections import Counter

import pytest

from vrptw.branch_price import solve_branch_price
from vrptw.engine import EngineError, make_pricer, rust_module, source_fingerprint
from vrptw.engine_check import answers, compare, compare_case, large_case
from vrptw.instance import make_instance
from vrptw.optima import COST_STEP, load_truncated, published
from vrptw.pricing import NgSets, Pricer, PricingTimeout, RouteData

PER_CHUNK = 60


def rust_pricer(name="R101", n=25, ng=6):
    data = RouteData(load_truncated(name, n))
    return make_pricer(data, NgSets(data.neighbour_sets(ng), ng), "rust")


def test_the_module_was_built_from_the_sources_that_are_here():
    assert rust_module().SOURCE == source_fingerprint(), "run python scripts/build_rust.py again"


@pytest.mark.parametrize("chunk", range(10))
def test_random_questions_get_identical_answers(chunk):
    total = Counter()
    for seed in range(chunk * PER_CHUNK, (chunk + 1) * PER_CHUNK):
        total.update(compare(seed))
    assert total["cases"] == PER_CHUNK
    # the cases must not be trivial
    assert total["attractive"] > PER_CHUNK // 2 and total["routes_checked"] > 5 * PER_CHUNK and total["enumerated"] > 3
    assert total["odd_hours"] > PER_CHUNK // 6


@pytest.mark.parametrize("n", [65, 128])
def test_more_than_64_customers(n):
    """Sets of customers are 128 bits wide; the ones above 64 must not be mistaken for those 64 places before."""
    case = large_case(n)
    assert compare_case(case, f"large-{n}")["routes_checked"] > 60
    routes = [r for key in ("exact", "quick") for _, r in answers(case, "rust")[key][0]]
    assert any(j in r and j - 64 in r for r in routes for j in range(65, n + 1))


@pytest.mark.parametrize("name,n", [("R101", 25), ("RC105", 25), ("C201", 25), ("R110", 25), ("RC201", 25), ("R105", 50)])
def test_the_whole_search_takes_the_same_path(name, n):
    results = {e: solve_branch_price(load_truncated(name, n), cost_step=COST_STEP, engine=e) for e in ("python", "rust")}
    for r in results.values():
        r.pop("seconds"), r["root"].pop("seconds")
    assert repr(results["rust"]) == repr(results["python"])
    assert results["rust"]["optimal"]
    assert results["rust"]["objective"] == pytest.approx(published(n)[name]["optimum"], abs=1e-6)


def test_running_out_of_time_is_reported_and_leaves_the_engine_usable():
    pricer, pi = rust_pricer(), (30.0,) * 25
    good = pricer.exact(pi, 0.0)
    assert good[0]
    with pytest.raises(PricingTimeout):
        pricer.exact(pi, 0.0, deadline=0.0)
    assert pricer.exact(pi, 0.0) == good


def test_wrong_sizes_are_refused():
    pricer, pi = rust_pricer(), (30.0,) * 25
    with pytest.raises(ValueError, match="25 customers"):
        pricer.exact(pi[:-1], 0.0)
    pricer.ng.mask[1] = 2 ** 25 - 1
    with pytest.raises(ValueError, match="remember at most"):
        pricer.exact(pi, 0.0)


def test_more_than_128_customers_are_left_to_python():
    inst = make_instance("many", [(k % 12, k // 12) for k in range(130)], [0] + [1] * 129, [0] * 130, [999] * 130,
                         [0] + [1] * 129, 50)
    data = RouteData(inst)
    sets = NgSets(data.neighbour_sets(2), 2)
    with pytest.raises(EngineError, match="at most 128"):
        make_pricer(data, sets, "rust")
    assert type(make_pricer(data, sets, "auto")) is Pricer
