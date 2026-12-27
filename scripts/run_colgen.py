"""Column generation against the arc model and ALNS, on one-decimal truncated Solomon instances.

What is run, with which limits, and what counts as failure was fixed beforehand in
docs/DESIGN-column-generation.md. One solver process at a time; every finished instance is written to
artifacts/colgen/<stage>.jsonl at once, so an interrupted run continues where it stopped.

    python scripts/run_colgen.py                      # all stages that are not finished yet, then assemble
    python scripts/run_colgen.py --stage bp25         # one stage
    python scripts/run_colgen.py --assemble           # only rebuild results/colgen.json from the pieces

The limit counts CPU seconds of the process, not the clock on the wall: the machine is shared, and other
programs must not decide what counts as solved. For COPT runs only values are recorded, neither times nor
counts of work (see the design document).
"""
from __future__ import annotations

import argparse
import json
import time

from common import ROOT, machine_info, write_json

from vrptw.alns import solve
from vrptw.branch_price import BranchPrice
from vrptw.checker import evaluate
from vrptw.construct import best_i1
from vrptw.instance import SOLOMON_NAMES, family
from vrptw.mip import solve_mip
from vrptw.optima import COST_STEP, load_truncated
from vrptw.solvers import THREADS, available_solvers, solver_version

WORK = ROOT / "artifacts" / "colgen"
OUT = ROOT / "results" / "colgen.json"
LIMIT = 300.0            # CPU seconds per instance
WALL = 3600.0            # safety net only
ALNS_ITERS, SEEDS = 2000, [1, 2, 3, 4, 5]
TYPE1 = [n for n in SOLOMON_NAMES if family(n) in ("C1", "R1", "RC1")]


def base(name, n):
    return {"instance": name, "family": family(name), "n": n}


def audited(inst, routes):
    ev = evaluate(inst, routes)
    assert ev.feasible, (inst.name, ev.violations[:3])
    return round(ev.distance, 6), ev.n_routes


def run_bp(name, n, solver, timed):
    inst = load_truncated(name, n)
    search = BranchPrice(inst, solver, cost_step=COST_STEP, time_limit=LIMIT)
    r = search.solve()
    root = r["root"]
    distance, vehicles = audited(inst, r["routes"])
    rec = {**base(name, n), "status": r["status"], "optimal": r["optimal"], "distance": distance,
           "vehicles": vehicles, "bound": round(r["bound"], 6), "root_bound": round(root["bound"], 6) if root else None}
    if not timed:            # a cross-check of values only: nothing that measures how much work the solver needed
        return {**rec, "routes": r["routes"]}
    rec.update({"root_integral": root.get("integral"), "root_without_repeats": root.get("elementary"),
           "root_plan": None if root.get("plan") is None else round(root["plan"], 6), "root_columns": root.get("columns"),
           "nodes": r["nodes"], "columns": r["columns"], "master_solves": r["lp_solves"],
           "trial_solves": search.trial_lps, "splits": {k: r["branches"].count(k) for k in ("vehicles", "area", "road")},
           "integer_masters": r["ip_solves"], "exact_pricing_calls": r["pricing"]["exact_calls"],
           "quick_pricing_calls": r["pricing"]["heuristic_calls"],
           "largest_memory": max(search.ng.size(i) for i in search.data.cust), "routes": r["routes"],
           "cpu_seconds": round(r["seconds"], 1), "root_cpu_seconds": round(root["seconds"], 1) if root else None})
    return rec


def run_arc(name, n, solver="highs", integer=True):
    inst = load_truncated(name, n)
    rec = {**base(name, n), "relaxation": round(solve_mip(inst, WALL, solver=solver, relaxation_only=True)["bound"], 6)}
    if integer:
        t0 = time.process_time()
        m = solve_mip(inst, WALL, solver=solver, cpu_limit=LIMIT)
        used = time.process_time() - t0
        rec.update(optimal=bool(m["optimal"]), bound=None if m["bound"] is None else round(m["bound"], 6),
                   variables=m["n_vars"], rows=m["n_cons"], cpu_seconds=round(used, 1), distance=None, vehicles=None)
        if m["routes"] is not None:
            rec["distance"], rec["vehicles"] = audited(inst, m["routes"])
            rec["routes"] = m["routes"]
    return rec


def run_two_solvers(name, n):
    inst = load_truncated(name, n)
    rec = {**base(name, n), "variables": None, "rows": None}
    for solver in ("highs", "copt"):
        m = solve_mip(inst, WALL, solver=solver)
        rec.update(variables=m["n_vars"], rows=m["n_cons"])
        rec[solver] = {"optimal": bool(m["optimal"]), "distance": audited(inst, m["routes"])[0]}
    return rec


def run_alns(name, n):
    inst = load_truncated(name, n)
    start = best_i1(inst)
    rec = {**base(name, n), "i1": audited(inst, start.as_lists())[0], "alns": []}
    for seed in SEEDS:
        sol, _ = solve(inst, start, iters=ALNS_ITERS, seed=seed)
        distance, vehicles = audited(inst, sol.as_lists())
        rec["alns"].append({"seed": seed, "distance": distance, "vehicles": vehicles})
    return rec


STAGES = {
    "bp25": (SOLOMON_NAMES, lambda name: run_bp(name, 25, "highs", True)),
    "bp50": (TYPE1, lambda name: run_bp(name, 50, "highs", True)),
    "solvers10": (SOLOMON_NAMES, lambda name: run_two_solvers(name, 10)),
    "bp25_copt": (SOLOMON_NAMES, lambda name: run_bp(name, 25, "copt", False)),
    "alns25": (SOLOMON_NAMES, lambda name: run_alns(name, 25)),
    "alns50": (TYPE1, lambda name: run_alns(name, 50)),
    "arc50_relaxation": (TYPE1, lambda name: run_arc(name, 50, integer=False)),
    "arc25": (SOLOMON_NAMES, lambda name: run_arc(name, 25)),
}


def finished(stage):
    path = WORK / f"{stage}.jsonl"
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {r["instance"]: r for r in rows}


def run_stage(stage, machine):
    names, job = STAGES[stage]
    done = finished(stage)
    WORK.mkdir(parents=True, exist_ok=True)
    meta = WORK / f"{stage}.meta.json"
    if not meta.exists():
        write_json(meta, {"machine": machine})
    for name in names:
        if name in done:
            continue
        t0 = time.perf_counter()
        rec = job(name)
        with open(WORK / f"{stage}.jsonl", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(stage, name, {k: rec[k] for k in ("status", "optimal", "distance", "bound", "nodes") if k in rec},
              f"{time.perf_counter() - t0:.1f}s", flush=True)


def assemble():
    doc = {"experiment": "column_generation", "design": "docs/DESIGN-column-generation.md",
           "convention": "distances and travel times truncated to one decimal; objective total distance",
           "cpu_limit_seconds": LIMIT, "solver_threads": THREADS, "alns_iterations": ALNS_ITERS, "seeds": SEEDS,
           "note": "Times are CPU seconds of the process. Of the COPT runs only values are recorded. Only one solver process "
                   "ran at a time; ALNS and other programs were running beside it.", "stages": {}}
    for stage, (names, _) in STAGES.items():
        rows = finished(stage)
        missing = [n for n in names if n not in rows]
        if missing:
            raise SystemExit(f"stage {stage}: {len(missing)} instances not run yet ({', '.join(missing[:5])} ...)")
        meta = json.loads((WORK / f"{stage}.meta.json").read_text(encoding="utf-8"))
        doc["stages"][stage] = {"machine": meta["machine"], "runs": [rows[n] for n in names]}
    write_json(OUT, doc)
    print(f"wrote {OUT.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, action="append")
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    if not a.assemble:
        # taken once at the start: this is the code that all stages of this process run
        machine = {**machine_info(), **{f"{s}_version": solver_version(s) for s in available_solvers()}}
        for stage in a.stage or STAGES:
            if "copt" in stage or stage == "solvers10":
                if "copt" not in available_solvers():
                    raise SystemExit(f"stage {stage} needs coptpy (pip install -r requirements-copt.txt)")
            run_stage(stage, machine)
    if a.assemble or not a.stage:
        assemble()


if __name__ == "__main__":
    main()
