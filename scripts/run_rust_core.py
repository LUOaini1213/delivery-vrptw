"""The Rust label search against the Python one: same answers first, then speed, whole searches, a small service.

What is run, and what counts as failure, was fixed beforehand in docs/DESIGN-rust-core.md. Every finished piece is
written to artifacts/rust/ at once, so an interrupted run continues where it stopped.

    python scripts/build_rust.py
    python scripts/run_rust_core.py --stage random stored --workers 3     # 1: are the answers the same?
    python scripts/run_rust_core.py --stage whole --workers 3             # 2b: 50 customers, 300 CPU seconds each
    python scripts/run_rust_core.py --stage profile speed parts tiny service   # one process; needs a quiet machine
    python scripts/run_rust_core.py --assemble                            # results/rust_core.json

--limit-minutes N stops starting new pieces after N minutes.
"""
from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from common import RESULTS, ROOT, machine_info, write_json
from machine_load import OtherLoad, peak_memory_mb, stay_on_one_processor

from vrptw import branch_price, solvers
from vrptw.alns import solve as alns
from vrptw.branch_price import BranchPrice
from vrptw.checker import evaluate
from vrptw.construct import best_i1
from vrptw.engine import make_pricer, rust_module, source_fingerprint
from vrptw.engine_check import answers, compare, random_case
from vrptw.instance import SOLOMON_NAMES, load_solomon, make_instance
from vrptw.optima import COST_STEP, load_truncated, truncate
from vrptw.pricing import NgSets, RouteData

WORK = ROOT / "artifacts" / "rust"
OUT = RESULTS / "rust_core.json"
ENGINES = ("python", "rust")
LIMIT = 300.0                      # processor seconds per whole search, as in run_colgen.py
MAX_OTHER = 0.25                   # a timing is thrown away if other programs used more than this share of the machine

RANDOM_CASES, RANDOM_CHUNK = 6000, 200
PROFILED = [("R111", 50), ("RC105", 50), ("C104", 50), ("R208", 25), ("R211", 25)]
SPEED_NAMES, SPEED_SIZES, PAIRS, SAMPLE = ("R104", "C104", "RC204"), (25, 50, 100), 9, 0.25
SPARE = {("RC204", 100): "RC201"}  # used instead if one Python call takes longer than a minute
REQUESTS, ORDERS, REQUEST_CHUNK = 200, 20, 20


# ------------------------------------------------------------------ 1: the same answers

def job_random(chunk):
    total = Counter()
    first = int(chunk) * RANDOM_CHUNK
    for seed in range(first, first + RANDOM_CHUNK):
        total.update(compare(seed))
    return dict(total)


def record(name, n, engine, limit=LIMIT):
    """One whole search, in the form of the records in results/colgen.json."""
    inst = load_truncated(name, int(n))
    search = BranchPrice(inst, cost_step=COST_STEP, time_limit=limit, engine=engine)
    r = search.solve()
    ev = evaluate(inst, r["routes"])
    assert ev.feasible, (name, ev.violations[:3])
    root = r["root"]
    return {"instance": name, "n": int(n), "engine": engine, "status": r["status"], "optimal": r["optimal"],
            "distance": round(ev.distance, 6), "vehicles": ev.n_routes, "bound": round(r["bound"], 6),
            "root_bound": round(root["bound"], 6) if root else None, "nodes": r["nodes"], "columns": r["columns"],
            "master_solves": r["lp_solves"], "trial_solves": search.trial_lps, "integer_masters": r["ip_solves"],
            "exact_pricing_calls": r["pricing"]["exact_calls"], "quick_pricing_calls": r["pricing"]["heuristic_calls"],
            "labels": r["pricing"]["labels"] + r["pricing"]["bound_labels"], "routes": r["routes"],
            "cpu_seconds": round(r["seconds"], 2), "peak_mb": round(peak_memory_mb())}


SAME = ("optimal", "distance", "vehicles", "bound", "root_bound", "nodes", "columns", "master_solves", "trial_solves",
        "integer_masters", "exact_pricing_calls", "quick_pricing_calls", "routes")


def stored_python_runs():
    doc = json.loads((RESULTS / "colgen.json").read_text(encoding="utf-8"))
    return {(r["instance"], r["n"]): r for s in ("bp25", "bp50") for r in doc["stages"][s]["runs"] if r["optimal"]}


def job_stored(name, n):
    old, new = stored_python_runs()[name, int(n)], record(name, n, "rust")
    return {**new, "differs_in": [k for k in SAME if new[k] != old[k]], "python_cpu_seconds": old["cpu_seconds"]}


# ------------------------------------------------------------------ where the time goes

class Stopwatch:
    """Exclusive time per part: while an inner part runs, the outer one is paused."""

    def __init__(self):
        self.seconds, self.stack, self.last = Counter(), ["other"], time.perf_counter()

    def switch(self):
        now = time.perf_counter()
        self.seconds[self.stack[-1]] += now - self.last
        self.last = now

    def wrap(self, owner, name, part):
        inner = getattr(owner, name)

        def timed(*a, **k):
            self.switch()
            self.stack.append(part)
            try:
                return inner(*a, **k)
            finally:
                self.switch()
                self.stack.pop()
        setattr(owner, name, timed)


def job_profile(name, n, engine):
    if engine == "alns":
        inst = load_solomon(name, int(n))
        start, prof = best_i1(inst), cProfile.Profile()
        prof.runcall(alns, inst, start, iters=400, seed=1)
        rows = pstats.Stats(prof).stats
        total = sum(v[2] for v in rows.values())
        (file, _, func), top = max(rows.items(), key=lambda kv: kv[1][2])
        return {"seconds": round(total, 2), "largest_function": f"{func} ({file.replace(chr(92), '/').split('/')[-1]})",
                "largest_share": round(top[2] / total, 4)}
    watch = Stopwatch()
    search = BranchPrice(load_truncated(name, int(n)), cost_step=COST_STEP, time_limit=LIMIT, engine=engine)
    watch.wrap(search.pricer, "_sweep", "label_search")
    for method in ("solve", "solve_with_row", "solve_restricted", "add_columns"):
        watch.wrap(solvers._HighsMaster, method, "linear_programs")
    watch.wrap(branch_price, "solve_milp", "integer_programs")
    watch.last = time.perf_counter()
    r = search.solve()
    watch.switch()
    total = sum(watch.seconds.values())
    return {"status": r["status"], "seconds": round(total, 2),
            "share": {k: round(watch.seconds[k] / total, 4) for k in ("label_search", "linear_programs", "integer_programs", "other")}}


# ------------------------------------------------------------------ 2a: one pricing call

def pricer_at_root(name, n, engine):
    data = RouteData(load_truncated(name, n))
    search = BranchPrice(data.inst, cost_step=COST_STEP, engine=engine, start_routes=False)
    return search.pricer                     # with the same memory sets as at the start of a real search


def root_prices(name, n):
    """Prices in the middle and at the end of the root's column generation (found with the Rust engine)."""
    path = WORK / f"prices-{name}-{n}.json"
    if not path.exists():
        trace = []
        search = BranchPrice(load_truncated(name, n), cost_step=COST_STEP, engine="rust", time_limit=LIMIT, node_limit=1,
                             trace=trace)
        node = branch_price.Node(frozenset(), 1, search.fleet)
        try:
            search.column_generation(node, time.process_time() + LIMIT, stop_at_incumbent=False)
            finished = True
        except branch_price.PricingTimeout:
            finished = False
        pick = {"middle": trace[len(trace) // 2], "last": trace[-1]}
        write_json(path, {"rounds": len(trace), "finished": finished,
                          **{k: {"pi": t["pi"], "sigma": t["sigma"]} for k, t in pick.items()}})
    return json.loads(path.read_text(encoding="utf-8"))


def seconds_per_call(call, repeats):
    t0 = time.perf_counter()
    for _ in range(repeats):
        call()
    return (time.perf_counter() - t0) / repeats


def timed_pairs(what, calls, pairs, too_long=60.0):
    """Both engines in turn, the order changing every time; samples last at least SAMPLE seconds.

    Every pair, accepted or thrown away, goes to artifacts/rust/pairs-<what>.jsonl at once; after an interruption
    the count continues from there.
    """
    path = WORK / f"pairs-{what}.jsonl"
    old = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    rows, thrown_away = [r for r in old if r["accepted"]], sum(not r["accepted"] for r in old)
    repeats, tries = {}, 0
    if len(rows) < pairs:
        for e, call in calls.items():
            once = seconds_per_call(call, 1)
            if once > too_long:
                return None
            repeats[e] = max(1, int(np.ceil(SAMPLE / min(once, seconds_per_call(call, 1)))))
    while len(rows) < pairs:
        order = ENGINES if len(rows) % 2 == 0 else ENGINES[::-1]
        with OtherLoad() as load:
            row = {e: round(seconds_per_call(calls[e], repeats[e]), 9) for e in order}
        row.update(other_load=round(load.share, 3), calls=repeats, accepted=load.share <= MAX_OTHER)
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")
        if row["accepted"]:
            rows.append(row)
            continue
        thrown_away, tries = thrown_away + 1, tries + 1
        if tries > 3 * pairs:
            raise SystemExit("the machine is not quiet enough; try again later")
        time.sleep(5)
    return {"pairs": [{k: r[k] for k in ("python", "rust", "other_load", "calls")} for r in rows[:pairs]], "thrown_away": thrown_away}


def job_speed(name, n, when):
    n = int(n)
    used = name
    while True:
        q = root_prices(used, n)
        pricers = {e: pricer_at_root(used, n, e) for e in ENGINES}
        pi, sigma = tuple(q[when]["pi"]), q[when]["sigma"]
        results = {e: p.exact(pi, sigma) for e, p in pricers.items() if e == "rust"}
        timing = timed_pairs(f"{used}-{n}-{when}", {e: (lambda p=p: p.exact(pi, sigma)) for e, p in pricers.items()}, PAIRS)
        if timing is not None:
            break
        used = SPARE[name, n]
    results["python"] = pricers["python"].exact(pi, sigma)
    assert repr(results["python"]) == repr(results["rust"]), (used, n, when)
    return {"asked_for": name, "instance": used, "n": n, "prices": when, "root_finished": q["finished"],
            "rounds": q["rounds"], "routes_returned": len(results["rust"][0]), **timing}


def job_parts(name, n):
    """The three sweeps of one exact call, timed one by one: which of them gains how much?"""
    q = root_prices(name, int(n))
    pi, sigma, none = tuple(q["middle"]["pi"]), q["middle"]["sigma"], frozenset()
    sweeps = {"first": {}, "second": {}, "third": {}}
    for e in ENGINES:
        p = pricer_at_root(name, int(n), e)
        d = p.data
        ahead = p._sweep(d.forward, pi, -sigma, none, p.crude, False, None, None)[3]
        back = p._sweep(d.backward, pi, 0.0, none, p.medium, False, ahead, None)[3]
        sweeps["first"][e] = lambda p=p, d=d: p._sweep(d.forward, pi, -sigma, none, p.crude, False, None, None)
        sweeps["second"][e] = lambda p=p, d=d, a=ahead: p._sweep(d.backward, pi, 0.0, none, p.medium, False, a, None)
        sweeps["third"][e] = lambda p=p, d=d, b=back: p._sweep(d.forward, pi, -sigma, none, p.ng, True, b, None)
    return {"instance": name, "n": int(n), "load_levels": d.max_level + 1, "remembered_sets": 2 ** (p.ng.size(1) - 1),
            **{k: timed_pairs(f"parts-{name}-{n}-{k}", calls, PAIRS) for k, calls in sweeps.items()}}


def job_tiny():
    """Where Rust hardly matters: 3 to 5 customers, exact call; and the cost of preparing an instance."""
    cases = [c for c in map(random_case, range(200)) if c["inst"].n_customers <= 5][:40]
    calls, setups = {}, {}
    for e in ENGINES:
        ready = []
        for c in cases:
            data = RouteData(c["inst"])
            ready.append((make_pricer(data, NgSets(data.neighbour_sets(c["memory"]), data.n), e), c))
        calls[e] = lambda ready=ready: [p.exact(c["pi"], c["sigma"], c["closed"], credit=c["credit"]) for p, c in ready]
        data50 = RouteData(load_truncated("R104", 50))
        sets = data50.neighbour_sets(10)
        setups[e] = lambda e=e: make_pricer(data50, NgSets(sets, 10), e)
    out = {"cases": len(cases), "exact": timed_pairs("tiny", calls, PAIRS),
           "prepare_50_customers": timed_pairs("prepare", setups, PAIRS)}
    for c in cases:
        assert repr(answers(c, "python")) == repr(answers(c, "rust"))
    return out


# ------------------------------------------------------------------ 3: a small service

def request(k):
    """One request as JSON text: 20 orders drawn from a Solomon instance with 100 customers."""
    rng = np.random.default_rng([20, k])
    name = SOLOMON_NAMES[int(rng.integers(len(SOLOMON_NAMES)))]
    inst = load_solomon(name)
    pick = np.sort(rng.choice(np.arange(1, 101), ORDERS, replace=False))
    row = lambda i: {"x": float(inst.coords[i][0]), "y": float(inst.coords[i][1]), "demand": int(inst.demand[i]),
                     "from": float(inst.ready[i]), "until": float(inst.due[i]), "minutes": float(inst.service[i])}
    return json.dumps({"id": k, "capacity": int(inst.capacity), "depot": row(0), "orders": [row(i) for i in pick]})


def handle(text, engine):
    """JSON in, JSON out: read, solve to proven optimality, check with the independent checker, write."""
    q = json.loads(text)
    stops = [q["depot"], *q["orders"]]
    column = lambda key: [s[key] for s in stops]
    inst = make_instance(f"request-{q['id']}", [(s["x"], s["y"]) for s in stops], column("demand"), column("from"),
                         column("until"), column("minutes"), q["capacity"])
    d = truncate(inst.dist)
    inst = branch_price.replace(inst, dist=d, time=d.copy(), energy_dist=None)
    r = BranchPrice(inst, cost_step=COST_STEP, time_limit=60.0, engine=engine).solve()
    ev = evaluate(inst, r["routes"])
    if not ev.feasible:
        raise RuntimeError(f"request {q['id']}: {ev.violations[:2]}")
    return json.dumps({"id": q["id"], "routes": r["routes"], "distance": round(ev.distance, 1), "proven": r["optimal"]})


def job_service(chunk, engine):
    """One worker process on one logical processor, one request after the other."""
    stay_on_one_processor()
    first = int(chunk) * REQUEST_CHUNK
    texts = [request(k) for k in range(first, first + REQUEST_CHUNK)]
    handle(request(10 ** 6), engine)                 # loads the solver library; not counted
    before = peak_memory_mb()
    seconds, replies = [], []
    cpu = time.process_time()
    with OtherLoad() as load:
        for text in texts:
            t0 = time.perf_counter()
            replies.append(handle(text, engine))
            seconds.append(round(time.perf_counter() - t0, 6))
    cpu = time.process_time() - cpu
    if load.share > MAX_OTHER:
        return None
    return {"seconds": seconds, "cpu_seconds": round(cpu, 3), "replies": replies, "peak_mb": round(peak_memory_mb(), 1),
            "peak_mb_before": round(before, 1), "other_load": round(load.share, 3)}


# ------------------------------------------------------------------ bookkeeping

JOBS = {"random": job_random, "stored": job_stored, "profile": job_profile, "whole": record, "speed": job_speed,
        "parts": job_parts, "tiny": job_tiny, "service": job_service}


def pieces(stage):
    if stage == "random":
        return [(k,) for k in range(RANDOM_CASES // RANDOM_CHUNK)]
    if stage == "stored":
        return list(stored_python_runs())
    if stage == "profile":
        return [(*c, e) for c in PROFILED for e in ENGINES] + [("R101", 100, "alns"), ("RC201", 100, "alns")]
    if stage == "whole":         # the engines take turns in the queue, and in who goes first
        return [(name, 50, e) for k, name in enumerate(SOLOMON_NAMES) for e in (ENGINES if k % 2 else ENGINES[::-1])]
    if stage == "speed":
        return [(name, n, when) for n in SPEED_SIZES for name in SPEED_NAMES for when in ("middle", "last")]
    if stage == "parts":
        return [("R104", 50), ("RC204", 50)]
    if stage == "tiny":
        return [()]
    return [(k, e) for k in range(REQUESTS // REQUEST_CHUNK) for e in ENGINES]


def done(stage):
    path = WORK / f"{stage}.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {tuple(map(str, r["piece"])): r for r in rows}


def run_piece(stage, piece):
    """Every piece in a process of its own, so that memory and warm caches do not carry over."""
    p = subprocess.run([sys.executable, __file__, "--job", stage, *map(str, piece)], capture_output=True, text=True,
                       encoding="utf-8")
    if p.returncode:
        raise SystemExit(f"{stage} {piece} failed:\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.splitlines()[-1])


def run_stage(stage, workers, stop_at, machine):
    todo = [p for p in pieces(stage) if tuple(map(str, p)) not in done(stage)]
    WORK.mkdir(parents=True, exist_ok=True)

    def one(piece):
        if time.time() > stop_at:
            return
        result = run_piece(stage, piece)
        for _ in range(20):
            if result is not None:
                break
            print(stage, *piece, "thrown away: other programs were busy", flush=True)
            with open(WORK / f"{stage}-thrown-away.jsonl", "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps({"piece": piece, "at": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
            time.sleep(15)
            result = run_piece(stage, piece)
        if result is None:
            raise SystemExit("the machine is not quiet enough; try again later")
        with open(WORK / f"{stage}.jsonl", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"piece": piece, "at": time.strftime("%Y-%m-%d %H:%M"), "workers": workers,
                                 "commit": machine["git_commit"], "result": result}) + "\n")
        brief = {k: result[k] for k in ("status", "bound", "distance", "cpu_seconds", "differs_in", "share", "cases") if k in result}
        print(stage, *piece, brief, flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))


def second_look(name):
    """For a proven value that a published table contradicts: is the proof right?

    The final prices of the root are searched once more without discarding "hopeless" labels, so the completion
    bounds, the cleverest part of the search, play no role. Only for instances whose root solution is a plan.
    """
    search = BranchPrice(load_truncated(name, 50), cost_step=COST_STEP, engine="rust")
    bound, values = search.column_generation(branch_price.Node(frozenset(), 1, search.fleet), stop_at_incumbent=False)
    assert all(abs(v - 1) < 1e-6 for v in values.values()), "the root solution is fractional"
    ev = evaluate(search.inst, list(values))
    assert ev.feasible, ev.violations[:3]
    pi, sigma = search.prices[:50], search.prices[50]
    found = {e: len(make_pricer(search.data, search.ng, e)._sweep(search.data.forward, pi, -sigma, frozenset(), search.ng,
                                                                   True, None, None)[0]) for e in ENGINES}
    return {"instance": name, "n": 50, "root_bound": round(bound, 6), "plan": round(ev.distance, 6), "feasible": ev.feasible,
            "routes": [list(r) for r in values], "sum_of_customer_prices": round(sum(pi), 6), "vehicle_price": round(sigma, 6),
            "attractive_routes_without_completion_bounds": found}


def assemble():
    doc = {"experiment": "rust_core", "design": "docs/DESIGN-rust-core.md", "machine": machine_info(),
           "rust": subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip(),
           "source": source_fingerprint(), "cpu_limit_seconds": LIMIT, "largest_other_load": MAX_OTHER, "orders_per_request": ORDERS,
           "max_customers": rust_module().MAX_CUSTOMERS}
    for stage in JOBS:
        rows, want = done(stage), pieces(stage)
        missing = [p for p in want if tuple(map(str, p)) not in rows]
        if missing:
            raise SystemExit(f"stage {stage}: {len(missing)} pieces not run yet, e.g. {missing[0]}")
        rows = [rows[tuple(map(str, p))] for p in want]
        doc[stage] = {"workers": sorted({r["workers"] for r in rows}), "commits": sorted({r["commit"] for r in rows}),
                      "from": min(r["at"] for r in rows), "to": max(r["at"] for r in rows),
                      "runs": [{"piece": r["piece"], **r["result"]} for r in rows]}
        away = WORK / f"{stage}-thrown-away.jsonl"
        if stage == "service":
            doc[stage]["thrown_away"] = len(away.read_text(encoding="utf-8").splitlines()) if away.exists() else 0
    write_json(OUT, doc)
    print(f"wrote {OUT.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", choices=JOBS, default=[])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit-minutes", type=float, default=float("inf"))
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--second-look", nargs="+", metavar="INSTANCE", help="check proofs that a published table contradicts")
    ap.add_argument("--job", nargs="+", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.job:
        print(json.dumps(JOBS[a.job[0]](*a.job[1:])))
        return
    if a.second_look:
        write_json(RESULTS / "rust_doubt.json", {"machine": machine_info(), "checks": [second_look(n) for n in a.second_look]})
        return
    module = rust_module()
    if module is None or module.SOURCE != source_fingerprint():
        raise SystemExit("build the Rust module from the current sources first: python scripts/build_rust.py")
    if a.workers > 1 and set(a.stage) & {"profile", "speed", "parts", "tiny", "service"}:
        ap.error("these stages measure time on the clock and need --workers 1")
    machine = machine_info()
    for stage in a.stage:
        run_stage(stage, a.workers, time.time() + 60 * a.limit_minutes, machine)
    if a.assemble:
        assemble()


if __name__ == "__main__":
    main()
