"""Truncated distances and the table of published optima."""
import hashlib
import json

import numpy as np
import pytest

from vrptw.instance import DATA_DIR, SOLOMON_NAMES, load_solomon
from vrptw.optima import load_truncated, published, truncate


def test_truncation_cuts_and_never_rounds():
    assert truncate([20.396, 0.19999, 5.0, 4.999999999999999, 7.05]).tolist() == [20.3, 0.1, 5.0, 5.0, 7.0]


def test_truncated_instance_uses_the_same_number_for_distance_and_time():
    exact, cut = load_solomon("R101", 25), load_truncated("R101", 25)
    assert np.array_equal(cut.dist, cut.time)
    assert cut.energy_dist is cut.dist
    gap = exact.dist - cut.dist
    assert gap.min() >= -1e-12 and 0.05 < gap.max() < 0.1
    assert np.allclose(cut.dist * 10, np.rint(cut.dist * 10))


def test_published_tables_are_complete_and_consistent():
    for n in (25, 50):
        table = published(n)
        assert sorted(table) == sorted(SOLOMON_NAMES)
        for name, row in table.items():
            if row["optimum"] is not None and row["root_bound"] is not None:
                assert row["root_bound"] <= row["optimum"], name
    assert published(25)["C101"]["optimum"] == 191.3


def test_the_two_literature_sources_differ_only_where_the_readme_says_so():
    differ = {(n, name) for n in (25, 50) for name, row in published(n).items()
              if row["optimum"] != row.get("second_source")}
    assert differ == {(25, "RC208"), (50, "R207"), (50, "R208"), (50, "RC204"), (50, "RC208")}


def test_the_table_is_covered_by_the_data_hashes():
    manifest = json.loads((DATA_DIR / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    name = "optima/solomon_25_50_optima.json"
    assert manifest[name] == hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest()


def test_unknown_size_is_an_error():
    with pytest.raises(KeyError):
        published(100)
