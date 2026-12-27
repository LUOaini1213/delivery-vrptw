"""Condense a finished run of mutation_check.py into results/colgen_mutation.json (one line per defect).

    python scripts/mutation_check.py --only M41 ... M62 --workers 1 --timeout 900 --output-dir artifacts/mut1
    python scripts/store_colgen_mutation.py artifacts/mut1/mutation.json
"""
import json
import sys
from pathlib import Path

from common import RESULTS, git_info, write_json

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert report["outcome"] == "passed" and not report["incomplete"], report["outcome"]
rows = [{"id": r["id"], "file": r["file"], "defect": r["desc"], "status": r["status"],
         "caught_by": r["failures"][0]["test"]} for r in report["mutants"]]
write_json(RESULTS / "colgen_mutation.json", {
    "what": "deliberate defects in the column-generation code; caught = a test of the full suite failed",
    "finished_at_utc": report["finished_at_utc"], **git_info(), "tests_in_unchanged_copy": report["baseline"]["tests"],
    "total": len(rows), "killed": sum(r["status"] == "killed" for r in rows), "mutants": rows})
print(f"{len(rows)} defects stored")
