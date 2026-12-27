"""Condense a finished run of mutation_check.py into results/colgen_mutation.json (one line per defect).

    python scripts/mutation_check.py --only M23 ... M68 --workers 1 --timeout 900 --output-dir artifacts/mut1 \\
        --tests tests/test_optima.py tests/test_solvers.py tests/test_pricing.py tests/test_branch_price.py \\
                tests/test_mip_integrity.py tests/test_mip_brute.py
    python scripts/store_colgen_mutation.py artifacts/mut1/mutation.json
"""
import json
import subprocess
import sys
from pathlib import Path

from common import RESULTS, write_json

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert report["outcome"] == "passed" and not report["incomplete"], report["outcome"]
# the commit that was tested, which need not be the working copy this script runs in
tested = subprocess.run(["git", "rev-parse", "HEAD"], cwd=report["source_root"], capture_output=True, text=True,
                        check=True).stdout.strip()
rows = [{"id": r["id"], "file": r["file"], "defect": r["desc"], "status": r["status"],
         "caught_by": r["failures"][0]["test"]} for r in report["mutants"]]
write_json(RESULTS / "colgen_mutation.json", {
    "what": "deliberate defects in the column-generation and arc-model code; caught = a test of the suite failed",
    "finished_at_utc": report["finished_at_utc"], "git_commit": tested, "suite": report["suite"], "tests_in_unchanged_copy": report["baseline"]["tests"],
    "total": len(rows), "killed": sum(r["status"] == "killed" for r in rows), "mutants": rows})
print(f"{len(rows)} defects stored")
