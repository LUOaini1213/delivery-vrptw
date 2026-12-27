"""The stored column-generation results, audited again from the raw records."""
import json
from pathlib import Path

import pytest

from vrptw.branch_price import solve_branch_price
from vrptw.checker import evaluate
from vrptw.example import rounds
from vrptw.instance import SOLOMON_NAMES
from vrptw.optima import COST_STEP, load_truncated, published

RES = Path(__file__).resolve().parents[1] / "results"
DOC = json.loads((RES / "colgen.json").read_text(encoding="utf-8"))
STAGE = {k: {r["instance"]: r for r in v["runs"]} for k, v in DOC["stages"].items()}


def test_nothing_was_left_out():
    type1 = [n for n in SOLOMON_NAMES if n[:2] in ("C1", "R1") or n[:3] == "RC1"]
    assert len(type1) == 29
    for stage in ("bp25", "bp25_copt", "alns25", "arc25", "solvers10"):
        assert sorted(STAGE[stage]) == sorted(SOLOMON_NAMES)
    for stage in ("bp50", "alns50", "arc50_relaxation"):
        assert sorted(STAGE[stage]) == sorted(type1)


@pytest.mark.parametrize("stage", ["bp25", "bp25_copt", "bp50", "arc25"])
def test_stored_routes_are_feasible_and_have_the_stored_length(stage):
    for name, r in STAGE[stage].items():
        if r.get("routes") is None:
            assert not r["optimal"] and r["distance"] is None
            continue
        ev = evaluate(load_truncated(name, r["n"]), r["routes"])
        assert ev.feasible, (name, ev.violations[:2])
        assert ev.distance == pytest.approx(r["distance"], abs=1e-6) and ev.n_routes == r["vehicles"]


@pytest.mark.parametrize("stage", ["bp25", "bp25_copt", "bp50", "arc25"])
def test_proofs_match_the_published_optimum_and_bounds_never_pass_it(stage):
    for name, r in STAGE[stage].items():
        optimum = published(r["n"])[name]["optimum"]
        if r["bound"] is not None:
            assert r["bound"] <= optimum + 1e-3, name       # the arc model's bound carries solver tolerances
        if r["distance"] is not None:
            assert r["distance"] >= optimum - 1e-6, name
        if r["optimal"]:
            assert r["distance"] == pytest.approx(optimum, abs=1e-6), name
            assert r["bound"] == pytest.approx(optimum, abs=1e-3), name
        elif r["distance"] is not None and stage != "arc25":
            assert r["bound"] < r["distance"] - 1e-6, name  # an open case must show its open gap


def test_the_route_model_is_never_weaker_than_the_arc_model():
    for bp, arc in (("bp25", "arc25"), ("bp50", "arc50_relaxation")):
        for name, r in STAGE[bp].items():
            if r["root_bound"] is not None and r["root_integral"] is not None:
                assert r["root_bound"] >= STAGE[arc][name]["relaxation"] - 1e-4, name


def test_root_bounds_never_exceed_the_published_ones():
    for stage in ("bp25", "bp50"):
        for name, r in STAGE[stage].items():
            known = published(r["n"])[name]["root_bound"]
            if known is not None and r["root_bound"] is not None:
                assert r["root_bound"] <= known + 1e-4, name


def test_first_version_is_kept_and_its_proofs_were_right_too():
    first = json.loads((RES / "colgen_first_version.json").read_text(encoding="utf-8"))
    assert [len(first[k]["runs"]) for k in ("bp25", "bp50")] == [56, 29]
    for r in first["bp25"]["runs"] + first["bp50"]["runs"]:
        optimum = published(r["n"])[r["instance"]]["optimum"]
        assert r["bound"] <= optimum + 1e-6 <= r["distance"] + 2e-6
        assert r["optimal"] == (abs(r["bound"] - r["distance"]) < 1e-6)


def test_heuristic_plans_are_never_shorter_than_the_optimum():
    for stage in ("alns25", "alns50"):
        for name, r in STAGE[stage].items():
            optimum = published(r["n"])[name]["optimum"]
            assert r["i1"] >= optimum - 1e-6
            assert len(r["alns"]) == 5 and all(a["distance"] >= optimum - 1e-6 for a in r["alns"])


def test_both_solvers_agree_and_only_values_of_copt_runs_are_stored():
    for name, r in STAGE["solvers10"].items():
        assert r["highs"]["optimal"] and r["copt"]["optimal"]
        assert r["highs"]["distance"] == pytest.approx(r["copt"]["distance"], abs=1e-6), name
        assert not any("second" in k for k in (*r, *r["copt"], *r["highs"]))
    for name, r in STAGE["bp25_copt"].items():
        assert set(r) == {"instance", "family", "n", "status", "optimal", "distance", "vehicles", "bound", "root_bound", "routes"}
        if r["optimal"] and STAGE["bp25"][name]["optimal"]:
            assert r["distance"] == pytest.approx(STAGE["bp25"][name]["distance"], abs=1e-6), name


@pytest.mark.parametrize("name", ["C105", "R102", "R105", "RC105", "R108"])
def test_current_code_reproduces_stored_runs(name):
    stored = STAGE["bp25"][name]
    r = solve_branch_price(load_truncated(name, 25), cost_step=COST_STEP)
    assert r["optimal"] == stored["optimal"]
    assert r["objective"] == pytest.approx(stored["distance"], abs=1e-6)
    assert r["root"]["bound"] == pytest.approx(stored["root_bound"], abs=1e-4)


def test_stored_example_is_what_the_code_computes():
    doc = json.loads((RES / "colgen_example.json").read_text(encoding="utf-8"))
    for key, low in (("one_vehicle_or_more", 1), ("two_vehicles_or_more", 2)):
        assert [r["objective"] for r in doc[key]] == [r["objective"] for r in rounds(low)]
        assert doc[key][-1]["new_route"] is None
