"""Choose who does the label search of the pricing step: the Python version or the one compiled from rust/.

Both answer every question identically (tests/test_rust_core.py); only the time differs. The compiled module is
optional: python scripts/build_rust.py makes it, and without it everything runs in Python.
"""
from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path

from .pricing import Pricer, PricingTimeout

ENGINES = ("auto", "python", "rust")


class EngineError(RuntimeError):
    """The Rust engine was asked for but cannot be used here."""


def source_fingerprint(crate=None):
    """SHA-256 over the Rust sources; the compiled module stores the one it was built from."""
    crate = Path(crate or Path(__file__).resolve().parents[1] / "rust")
    h = hashlib.sha256()
    for path in [crate / "Cargo.toml", crate / "Cargo.lock", *sorted((crate / "src").rglob("*.rs"))]:
        h.update(path.relative_to(crate).as_posix().encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def rust_module():
    """The compiled module, or None. Setting VRPTW_NO_RUST=1 hides it."""
    if os.environ.get("VRPTW_NO_RUST"):
        return None
    try:
        return importlib.import_module("._labels", __package__)
    except ModuleNotFoundError:
        return None


def available_engines() -> tuple[str, ...]:
    return ("python",) if rust_module() is None else ("python", "rust")


class RustPricer(Pricer):
    """The same search with the inner loop in Rust. Which sweeps are made, and in which order, stays in Pricer."""

    def __init__(self, data, ng, **sizes):
        super().__init__(data, ng, **sizes)
        self._rust = rust_module()
        if self._rust is None:
            raise EngineError("the Rust engine is not built; run python scripts/build_rust.py or use engine='python'")
        if data.n > self._rust.MAX_CUSTOMERS:
            raise EngineError(f"the Rust engine handles at most {self._rust.MAX_CUSTOMERS} customers; use engine='python'")
        self._engine = self._rust.Engine(data.horizon, data.slice, data.level, data.max_level,
                                         *((w.ready, w.due, w.arcs, w.reach) for w in (data.forward, data.backward)))
        self._roads = (None, None, None)

    def _prepared(self, forbidden, credit):
        """Closed roads and credits as a Rust object. The last one is used again for the very same two objects, but
        only if nobody can have changed them since: a frozenset, and a tuple of tuples (or no credits)."""
        if self._roads[0] is not forbidden or self._roads[1] is not credit:
            roads = self._rust.Roads(self.data.n + 1, list(forbidden), credit)
            fixed = type(forbidden) is frozenset and (credit is None or type(credit) is tuple
                                                      and all(type(row) is tuple for row in credit))
            if not fixed:
                return roads
            self._roads = (forbidden, credit, roads)
        return self._roads[2]

    def _sweep(self, way, pi, start_cost, forbidden, ng, use_load, bounds, deadline, credit=None, remember_all=False):
        try:
            swept = self._engine.sweep(way is self.data.backward, pi, start_cost, self._prepared(forbidden, credit),
                                       ng.mask[1:], use_load, remember_all, bounds, deadline)
        except TimeoutError:
            raise PricingTimeout from None
        self.stats["labels" if use_load else "bound_labels"] += swept.kept
        return swept, None, None, swept         # routes found and step functions both stay inside `swept`

    @staticmethod
    def _collect(found, parent, node, max_routes):
        return found.collect(max_routes)

    def arc_bounds(self, pi, sigma, forbidden=frozenset(), deadline=None, credit=None):
        ahead, back = self._both_ways(pi, sigma, forbidden, deadline, credit)
        roads = self._prepared(forbidden, credit)
        return {(i, j): rc for i, j, rc in self._engine.through_roads(roads, sigma, ahead, back)}


def make_pricer(data, ng, engine="auto") -> Pricer:
    """engine: "python", "rust" (an error if it cannot be used), or "auto" (Rust if it can be used)."""
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}; choose one of {', '.join(ENGINES)}")
    if engine == "auto":
        rust = rust_module()
        engine = "rust" if rust is not None and data.n <= rust.MAX_CUSTOMERS else "python"
    return RustPricer(data, ng) if engine == "rust" else Pricer(data, ng)
