"""The stored comparison of the two engines, audited again from the raw records. Needs no compiled module."""
import json
from pathlib import Path

import pytest

from vrptw.checker import evaluate
from vrptw.instance import SOLOMON_NAMES
from vrptw.optima import load_truncated, published

RES = Path(__file__).resolve().parents[1] / "results"
DOC = json.loads((RES / "rust_core.json").read_text(encoding="utf-8"))
WHOLE = {(r["instance"], r["engine"]): r for r in DOC["whole"]["runs"]}
SAME = ("distance", "vehicles", "bound", "root_bound", "nodes", "columns", "master_solves", "trial_solves",
        "exact_pricing_calls", "quick_pricing_calls", "labels", "routes")


def test_nothing_was_left_out():
    assert sum(r["cases"] for r in DOC["random"]["runs"]) >= 5000
    colgen = json.loads((RES / "colgen.json").read_text(encoding="utf-8"))["stages"]
    proven = {(r["instance"], r["n"]) for s in ("bp25", "bp50") for r in colgen[s]["runs"] if r["optimal"]}
    assert {(r["instance"], r["n"]) for r in DOC["stored"]["runs"]} == proven
    assert set(WHOLE) == {(n, e) for n in SOLOMON_NAMES for e in ("python", "rust")}


def test_the_repeated_searches_took_the_same_path():
    assert all(r["optimal"] and r["differs_in"] == [] for r in DOC["stored"]["runs"])
    both = [n for n in SOLOMON_NAMES if WHOLE[n, "python"]["optimal"] and WHOLE[n, "rust"]["optimal"]]
    assert len(both) > 40
    for n in both:
        assert all(WHOLE[n, "python"][k] == WHOLE[n, "rust"][k] for k in SAME), n


@pytest.mark.parametrize("stage", ["stored", "whole"])
def test_stored_routes_are_feasible_and_have_the_stored_length(stage):
    for r in DOC[stage]["runs"]:
        ev = evaluate(load_truncated(r["instance"], r["n"]), r["routes"])
        assert ev.feasible and ev.distance == pytest.approx(r["distance"], abs=1e-6), r["instance"]
        assert r["optimal"] == (abs(r["distance"] - r["bound"]) < 1e-5)


@pytest.mark.parametrize("stage", ["stored", "whole"])
def test_proofs_match_a_published_optimum_and_bounds_never_pass_it(stage):
    contradicted = set()
    for r in DOC[stage]["runs"]:
        row = published(r["n"])[r["instance"]]
        known = [v for v in (row["optimum"], row.get("second_source")) if v is not None]
        if r["optimal"]:
            assert any(abs(r["distance"] - v) < 1e-6 for v in known), r["instance"]
            if row["optimum"] is None or abs(r["distance"] - row["optimum"]) > 1e-6:
                contradicted.add(r["instance"])
        assert r["bound"] <= max(known) + 1e-3
    # every proof that the main source contradicts was looked at a second time
    checked = {c["instance"]: c for c in json.loads((RES / "rust_doubt.json").read_text(encoding="utf-8"))["checks"]}
    assert contradicted <= set(checked)
    for name in contradicted:
        c = checked[name]
        assert c["feasible"] and set(c["attractive_routes_without_completion_bounds"].values()) == {0}
        assert c["plan"] == pytest.approx(c["root_bound"], abs=1e-6)
        ev = evaluate(load_truncated(name, 50), c["routes"])
        assert ev.feasible and ev.distance == pytest.approx(WHOLE[name, "rust"]["distance"], abs=1e-6)


def test_timings_were_taken_in_turns_on_a_quiet_machine():
    for r in DOC["speed"]["runs"]:
        assert len(r["pairs"]) >= 7
        assert all(p["other_load"] <= DOC["largest_other_load"] for p in r["pairs"])
    service = {e: [r for r in DOC["service"]["runs"] if r["piece"][1] == e] for e in ("python", "rust")}
    assert [r["replies"] for r in service["python"]] == [r["replies"] for r in service["rust"]]
    assert all(r["other_load"] <= DOC["largest_other_load"] for e in service for r in service[e])
    assert all(json.loads(x)["proven"] for r in service["rust"] for x in r["replies"])


def test_every_planted_defect_was_caught():
    doc = json.loads((RES / "rust_mutation.json").read_text(encoding="utf-8"))
    assert doc["total"] == len(doc["mutants"]) >= 10 and doc["caught"] == doc["total"]
    assert all(m["unit_tests_failed"] or m["comparison_tests_failed"] for m in doc["mutants"])
    assert all(c["passed"] for c in doc["controls"])
