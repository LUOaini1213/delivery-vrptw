"""Python or Rust for the label search: the choice is obeyed, and without the compiled module nothing breaks."""
import importlib
import os

import pytest

from vrptw import engine
from vrptw.branch_price import BranchPrice
from vrptw.engine import EngineError, available_engines, make_pricer
from vrptw.optima import COST_STEP, load_truncated
from vrptw.pricing import NgSets, Pricer, RouteData


def pricer(which):
    data = RouteData(load_truncated("R101", 25))
    return make_pricer(data, NgSets(data.neighbour_sets(4), 4), which)


def test_the_module_is_there_when_it_is_required():
    """CI sets VRPTW_REQUIRE_RUST=1 in the job that builds it, so that the comparison cannot be left out quietly."""
    if os.environ.get("VRPTW_REQUIRE_RUST"):
        assert "rust" in available_engines(), "vrptw/_labels is missing: python scripts/build_rust.py"


def test_the_choice_is_obeyed():
    best = "RustPricer" if "rust" in available_engines() else "Pricer"
    assert type(pricer("python")) is Pricer
    assert type(pricer("auto")).__name__ == best
    with pytest.raises(ValueError, match="unknown engine"):
        pricer("fortran")


def test_without_the_module_everything_runs_in_python(monkeypatch):
    monkeypatch.setenv("VRPTW_NO_RUST", "1")
    assert available_engines() == ("python",)
    search = BranchPrice(load_truncated("R101", 25), cost_step=COST_STEP)
    assert type(search.pricer) is Pricer
    assert search.solve()["objective"] == pytest.approx(617.1)
    with pytest.raises(EngineError, match="build_rust"):
        pricer("rust")


def test_a_module_that_was_never_built_is_not_an_error(monkeypatch):
    def missing(name, package=None):
        raise ModuleNotFoundError(name)
    monkeypatch.setattr(importlib, "import_module", missing)
    assert engine.rust_module() is None and available_engines() == ("python",)
