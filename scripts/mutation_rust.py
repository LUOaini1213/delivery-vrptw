"""Plant deliberate errors in the Rust code, one at a time, and see whether the tests notice.

    python scripts/mutation_rust.py                    # all of them; writes results/rust_mutation.json
    python scripts/mutation_rust.py --only R05 R17     # some of them; writes nothing

Two suites judge every defect: the unit tests of the crate (cargo test) and the comparison with the Python
version (tests/test_rust_core.py, run with a module built from the defective sources). A defect counts as caught
only if a test really failed; code that does not compile is an error of this script, not a catch. The unchanged
code and a changed comment must pass both suites. The sources here are never edited: everything happens in a copy.

Left out on purpose: two shortcuts that only save time (comparing a label with the table before it is stored, and
leaving equal steps out of the step functions): without them the answers stay the same, so no test can object. And
keeping labels that are exactly as good as a finished one: their number then doubles at every stop, and the tests run
out of memory instead of failing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

from build_rust import TARGET, build
from common import RESULTS, ROOT, git_info, write_json
from mutation_check import make_copy, run_tests

NET, SWEEP = "rust/src/network.rs", "rust/src/sweep.rs"
MUTANTS = [
    ("R01", NET, "sorted.partition_point(|&v| v <= x)", "sorted.partition_point(|&v| v < x)",
     "step functions: a label exactly at the limit is overlooked"),
    ("R02", NET, "&self.slack, TIME_TOL - time", "&self.slack, TIME_TOL + time",
     "memory: customers that can no longer be reached are not forgotten"),
    ("R03", NET, "Way::Backward => (arc.to, arc.from),", "Way::Backward => (arc.from, arc.to),",
     "backward sweep closes the opposite roads"),
    ("R04", NET, "arc.cost - credit[at]", "arc.cost + credit[at]", "road credits get the wrong sign"),
    ("R05", SWEEP, "for cell in cells[column as usize..].iter_mut()", "for cell in cells.iter_mut()",
     "dominance: a full vehicle also beats lighter ones"),
    ("R06", SWEEP, "next = (next + 1) | row as usize;", "next += 1;",
     "dominance: also beats labels that remember different customers"),
    ("R07", SWEEP, "        self.tables.iter_mut().for_each(Table::wipe);\n", "",
     "workspace: the tables of the previous sweep are not wiped"),
    ("R08", SWEEP, "pub const DOM_TOL: f64 = 1e-10;", "pub const DOM_TOL: f64 = 0.5;",
     "dominance: a label also beats one that is slightly cheaper"),
    ("R09", SWEEP, "if load > self.max_level {", "if load >= self.max_level && self.max_level > 0 {",
     "capacity: the last free place in the vehicle is never used"),
    ("R10", SWEEP, "if arrival > stop.latest {", "if arrival > stop.latest + 0.1 {", "time windows: a tenth too late is accepted"),
    ("R11", SWEEP, "let time = if arrival < stop.ready { stop.ready } else { arrival };", "let time = arrival;",
     "time windows: service starts before the window opens"),
    ("R12", SWEEP, "limit: -RC_EPS - question.prices[j - 1],", "limit: -RC_EPS,",
     "bounds: the price of a customer is counted twice"),
    ("R13", SWEEP, "latest: way.due[0] - arc.duration + TIME_TOL", "latest: way.due[0] + TIME_TOL",
     "the drive home is not counted when the depot closes"),
    ("R14", SWEEP, "visited = label.visited | stop.bit;", "visited |= stop.bit;", "quick search: a customer can be visited twice"),
    ("R15", SWEEP, "by_load: max_level > 0 && !question.remember_all,", "by_load: false,", "dominance: loads are not compared at all"),
    ("R16", SWEEP, "if *used >= quota {", "if *used > quota {", "one route too many per last customer is returned"),
    ("R17", SWEEP, ".then(a.id.cmp(&b.id))", ".then(b.id.cmp(&a.id))", "ties are broken the other way round"),
    ("R18", SWEEP, "slice: net.slice * (1.0 - 1e-9),", "slice: net.slice * 2.0,",
     "time slices too long: labels are written into the slice that is being read, and lost"),
    ("R19", SWEEP, "cost - sigma + onward(way.ready[0])", "cost + onward(way.ready[0])",
     "road bounds forget the price of the vehicle"),
    ("R20", SWEEP, "if label.time <= home.latest && cost < -RC_EPS {", "if label.time <= home.latest && cost < 0.0 {",
     "routes that gain nothing are reported as attractive"),
    ("R21", NET, "1 << (customer - 1)", "1 << ((customer - 1) % 64)", "sets of customers: 65 is mistaken for 1, 66 for 2, and so on"),
    ("R22", NET, "self.max_level >= MAX_LEVELS || ", "", "loads so large that their sum leaves the range of the numbers are let in"),
]
# What the first runs showed; stored with the results so that the README can say it.
HISTORY = {"first_run": {"planted": 20, "caught": 18, "gap_closed": ["R13"], "replaced_because_it_changed_nothing": ["R19"]},
           "after_an_independent_review": {"added": ["R21", "R22"], "not_noticed_by_the_tests_before": ["R21"]}}
CONTROLS = [("BASE", None, "", "", "unchanged copy: must pass"),
            ("SAME", SWEEP, "/// Labels this close in reduced cost count as equal.", "/// Labels this near in reduced cost count as equal.",
             "a changed comment: must pass")]
COPY = ROOT / "artifacts" / "rust-mutants"


def compile_unit_tests(work, mid):
    """Path of the test program. It is run directly, so that a time limit really stops it."""
    p = subprocess.run(["cargo", "test", "--no-run", "--locked", "--message-format=json", "--manifest-path",
                        str(work / "rust" / "Cargo.toml")], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise SystemExit(f"{mid} does not compile, so it proves nothing:\n{p.stdout[-3000:]}")
    messages = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    return next(m["executable"] for m in messages if m.get("executable") and m["profile"]["test"])


def judge(work, mutant, evidence):
    mid, file, old, new, what = mutant
    path = raw = None
    if file:
        path = work / file
        raw = path.read_text(encoding="utf-8")
        if raw.count(old) != 1:
            raise SystemExit(f"{mid}: the text to change occurs {raw.count(old)} times in {file}")
        path.write_text(raw.replace(old, new), encoding="utf-8", newline="\n")
    try:
        unit = subprocess.run([compile_unit_tests(work, mid)], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=60)
        failed = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", unit.stdout, re.M)))
        if bool(failed) != bool(unit.returncode):
            raise SystemExit(f"{mid}: the unit tests ended with {unit.returncode} but names no failed test:\n{unit.stdout[-1500:]}")
        build(work / "rust", work / "vrptw" / TARGET.name)
        pairs = run_tests(work, 600, evidence / mid, tests=["tests/test_rust_core.py"])
    finally:
        if path:
            path.write_text(raw, encoding="utf-8", newline="\n")
    return {"id": mid, "file": file, "defect": what, "caught": bool(failed or pairs["failures"]),
            "unit_tests_failed": failed, "comparison_tests_failed": [f["test"].split("::")[-1] for f in pairs["failures"]],
            "comparison_tests": pairs["tests"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=[m[0] for m in MUTANTS])
    a = ap.parse_args()
    work, evidence = COPY / "copy", COPY / "evidence" / time.strftime("%Y%m%d-%H%M%S")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    make_copy(work)
    shutil.copytree(ROOT / "rust", work / "rust", ignore=shutil.ignore_patterns("target"), copy_function=shutil.copyfile,
                    dirs_exist_ok=True)
    # copyfile gives the copies a new date: with the old one, cargo would run what an interrupted earlier run left built
    # one build folder for all copies; link-time optimisation would only make each build slower
    os.environ.update(CARGO_TARGET_DIR=str(COPY / "target"), CARGO_PROFILE_RELEASE_LTO="off")
    controls = []
    for control in CONTROLS:
        controls.append(judge(work, control, evidence))
        print(control[0], "passes" if not controls[-1]["caught"] else f"FAILS {controls[-1]}", flush=True)
        if controls[-1]["caught"]:
            raise SystemExit("a control must pass both suites; nothing can be concluded")
    rows = []
    for m in MUTANTS:
        if a.only is None or m[0] in a.only:
            rows.append(judge(work, m, evidence))
            r = rows[-1]
            print(r["id"], "caught" if r["caught"] else "SURVIVED", f"unit tests: {len(r['unit_tests_failed'])},",
                  f"comparison: {len(r['comparison_tests_failed'])} |", r["defect"], flush=True)
    caught = sum(r["caught"] for r in rows)
    print(f"{caught} of {len(rows)} caught")
    if a.only is None:
        write_json(RESULTS / "rust_mutation.json", {
            "what": "deliberate defects in the Rust code; caught = at least one test failed",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **git_info(),
            "history": HISTORY, "controls": [{"id": c["id"], "defect": c["defect"], "passed": not c["caught"]} for c in controls],
            "total": len(rows), "caught": caught, "by_unit_tests": sum(bool(r["unit_tests_failed"]) for r in rows),
            "by_comparison": sum(bool(r["comparison_tests_failed"]) for r in rows), "mutants": rows})
    return 0 if caught == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
