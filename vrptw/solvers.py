"""One small interface to two solvers: HiGHS (package highspy) and COPT (package coptpy).

Two jobs are needed by this project:

  solve_milp(...)  hand over a complete (mixed-integer) model, get the solution and the dual bound;
  make_master(...) a linear program that only ever grows by new columns, as column generation needs,
                   and that returns the dual price of every row.

Both packages are imported only when they are asked for. COPT is optional: without coptpy
everything else keeps working, `available_solvers()` simply does not list it. Without a licence file
coptpy runs in a size-limited mode that its own start-up message describes as "for non-commercial
use" (2000 variables and 2000 rows for integer models, 10000 and 10000 for linear programs).

Sign convention for all duals returned here (minimisation): the reduced cost of a column is
    cost - sum over rows of (coefficient * dual of the row).
"""
from __future__ import annotations

import importlib.util
import math
import os
import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix

SOLVERS = ("highs", "copt")
_PACKAGE = {"highs": "highspy", "copt": "coptpy"}
THREADS = 1
COPT_FREE_LIMIT = 2000  # rows and columns of an integer model without a licence file


class SolverError(RuntimeError):
    """A solver is missing, or stopped without a usable answer."""


def available_solvers() -> tuple[str, ...]:
    """Names of the solvers whose Python package is installed, HiGHS first.

    Setting VRPTW_NO_COPT=1 hides COPT, to see what a machine without it would do.
    """
    hidden = {"copt"} if os.environ.get("VRPTW_NO_COPT") else set()
    return tuple(s for s in SOLVERS if s not in hidden and importlib.util.find_spec(_PACKAGE[s]) is not None)


_READY = set()


def _require(name: str) -> None:
    if name in _READY:
        return
    if name not in SOLVERS:
        raise ValueError(f"unknown solver {name!r}; choose one of {', '.join(SOLVERS)}")
    if name not in available_solvers():
        raise SolverError(f"solver {name!r} needs the Python package {_PACKAGE[name]!r}, which is not installed")
    _READY.add(name)


def solver_version(name: str) -> str:
    _require(name)
    if name == "highs":
        import highspy
        return highspy.Highs().version()
    import coptpy
    c = coptpy.COPT
    return f"{c.VERSION_MAJOR}.{c.VERSION_MINOR}.{c.VERSION_TECHNICAL}"


@dataclass
class MilpResult:
    """Same field names as scipy.optimize.milp, so both can go through the same audit.

    status: 0 optimal, 1 time or node limit, 2 infeasible, 4 anything else.
    """
    status: int
    message: str
    x: np.ndarray | None
    fun: float | None
    mip_dual_bound: float | None
    mip_gap: float | None


def _gap(value, bound):
    if value is None or bound is None or not (math.isfinite(value) and math.isfinite(bound)):
        return None
    if abs(value - bound) <= 1e-6 + 1e-7 * abs(value):
        return 0.0
    return max(0.0, value - bound) / max(abs(value), 1e-10)


def solve_milp(solver, c, A, row_lower, row_upper, col_lower, col_upper, integer, *,
               time_limit=60.0, rel_gap=0.0, cpu_limit=None) -> MilpResult:
    """Minimise c x subject to row_lower <= A x <= row_upper, bounds, and x_j integer where integer[j].

    time_limit is wall-clock time. cpu_limit (HiGHS only) counts the seconds this process really computed,
    which is the fairer budget on a machine that other programs are using too.
    """
    _require(solver)
    if cpu_limit is not None and solver != "highs":
        raise ValueError("cpu_limit is available for HiGHS only")
    A = csc_matrix(A)
    args = [np.asarray(v, dtype=float) for v in (c, row_lower, row_upper, col_lower, col_upper)]
    integer = np.asarray(integer).astype(bool)
    if solver == "highs":
        return _highs_milp(args[0], A, *args[1:], integer, float(time_limit), float(rel_gap), cpu_limit)
    return _copt_milp(args[0], A, *args[1:], integer, float(time_limit), float(rel_gap))


# ------------------------------------------------------------------------------- HiGHS

def _new_highs():
    import highspy
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", THREADS)
    return h


def _stop_after_cpu(h, seconds):
    import highspy
    stop = time.process_time() + seconds

    def check(kind, message, data_out, data_in, user_data):
        if data_in is not None and time.process_time() >= stop:
            data_in.user_interrupt = True

    h.setCallback(check, None)
    kinds = highspy.cb.HighsCallbackType
    for kind in (kinds.kCallbackMipInterrupt, kinds.kCallbackSimplexInterrupt, kinds.kCallbackIpmInterrupt):
        h.startCallback(kind)


def _highs_milp(c, A, rl, ru, cl, cu, integer, time_limit, rel_gap, cpu_limit):
    import highspy
    h = _new_highs()
    if cpu_limit is not None:
        _stop_after_cpu(h, cpu_limit)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", rel_gap)
    h.setOptionValue("mip_abs_gap", 1e-6)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(c), len(rl)
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c, cl, cu
    lp.row_lower_, lp.row_upper_ = rl, ru
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in integer]
    h.passModel(lp)
    h.run()
    ms = h.getModelStatus()
    info = h.getInfo()
    S = highspy.HighsModelStatus
    status = {S.kOptimal: 0, S.kTimeLimit: 1, S.kIterationLimit: 1, S.kInterrupt: 1, S.kInfeasible: 2}.get(ms, 4)
    has_x = info.primal_solution_status == 2  # a feasible point is available
    x = np.array(h.getSolution().col_value) if has_x else None
    fun = float(info.objective_function_value) if has_x else None
    if integer.any():
        bound = float(info.mip_dual_bound) if math.isfinite(info.mip_dual_bound) else None
    else:
        bound = fun if status == 0 else None
    return MilpResult(status, h.modelStatusToString(ms), x, fun, bound, _gap(fun, bound))


class _HighsMaster:
    """Column-by-column linear program in HiGHS."""

    def __init__(self, row_lower, row_upper):
        self.h = _new_highs()
        self.h.setOptionValue("presolve", "off")       # small programs that restart from the last basis
        self.h.setOptionValue("solver", "simplex")
        self.m = len(row_lower)
        self.n = 0
        self.row_bounds = [(float(a), float(b)) for a, b in zip(row_lower, row_upper)]
        self.h.addRows(self.m, np.asarray(row_lower, float), np.asarray(row_upper, float), 0,
                       np.zeros(self.m, dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=float))

    def add_columns(self, costs, columns):
        """columns: one {row: coefficient} dict per new variable (all variables are >= 0)."""
        k = len(costs)
        if k == 0:
            return
        starts, index, value = [], [], []
        for col in columns:
            starts.append(len(index))
            index.extend(col.keys())
            value.extend(col.values())
        self.h.addCols(k, np.asarray(costs, float), np.zeros(k), np.full(k, np.inf), len(index),
                       np.array(starts, dtype=np.int32), np.array(index, dtype=np.int32), np.array(value, float))
        self.n += k

    def solve(self):
        """(objective, column values, row duals); raises SolverError if not solved to optimality."""
        import highspy
        self.h.run()
        ms = self.h.getModelStatus()
        if ms != highspy.HighsModelStatus.kOptimal:
            raise SolverError(f"HiGHS stopped with {self.h.modelStatusToString(ms)}")
        s = self.h.getSolution()
        return float(self.h.getInfo().objective_function_value), np.array(s.col_value), np.array(s.row_dual)

    def solve_with_row(self, terms, low, high):
        """Optimal value with one more row, low <= sum of terms <= high ({column: coefficient}); the row is removed again."""
        import highspy
        self.h.addRow(float(low), float(high), len(terms), np.array(list(terms), dtype=np.int32),
                      np.array(list(terms.values()), dtype=float))
        self.h.run()
        ok = self.h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        value = float(self.h.getInfo().objective_function_value) if ok else np.inf
        self.h.deleteRows(1, np.array([self.m], dtype=np.int32))
        return value

    def solve_restricted(self, off, row, low, high):
        """Optimal value with the columns in `off` fixed to 0 and new bounds on one row; the model is restored."""
        import highspy
        old = self.row_bounds[row]
        off = np.array(off, dtype=np.int32)
        zero, inf = np.zeros(len(off)), np.full(len(off), np.inf)
        self.h.changeColsBounds(len(off), off, zero, zero)
        self.h.changeRowBounds(row, float(low), float(high))
        self.h.run()
        ok = self.h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        value = float(self.h.getInfo().objective_function_value) if ok else np.inf
        self.h.changeColsBounds(len(off), off, zero, inf)
        self.h.changeRowBounds(row, *old)
        return value


# ------------------------------------------------------------------------------- COPT

_ENV = None


def _new_copt_model():
    global _ENV
    import coptpy
    if _ENV is None:
        cfg = coptpy.EnvrConfig()
        cfg.set("nobanner", "1")
        _ENV = coptpy.Envr(cfg)
    m = _ENV.createModel("m")
    m.setParam("Logging", 0)
    m.setParam("Threads", THREADS)
    return m


def _copt_milp(c, A, rl, ru, cl, cu, integer, time_limit, rel_gap):
    import coptpy
    C = coptpy.COPT
    model = _new_copt_model()
    model.setParam("TimeLimit", time_limit)
    model.setParam("RelGap", rel_gap)
    model.setParam("AbsGap", 1e-6)
    inf = C.INFINITY
    xs = [model.addVar(lb=max(lo, -inf), ub=min(hi, inf), obj=cost, vtype=C.INTEGER if isint else C.CONTINUOUS)
          for lo, hi, cost, isint in zip(cl.tolist(), cu.tolist(), c.tolist(), integer.tolist())]
    R = A.tocsr()
    for r in range(R.shape[0]):
        a, b = R.indptr[r], R.indptr[r + 1]
        e = coptpy.LinExpr([(xs[j], v) for j, v in zip(R.indices[a:b].tolist(), R.data[a:b].tolist())])
        model.addBoundConstr(e, max(float(rl[r]), -inf), min(float(ru[r]), inf))
    model.setObjSense(C.MINIMIZE)
    try:
        model.solve()
    except coptpy.CoptError as exc:
        raise SolverError(f"COPT: {exc}") from exc
    st = model.status
    status = {C.OPTIMAL: 0, C.TIMEOUT: 1, C.NODELIMIT: 1, C.INFEASIBLE: 2}.get(st, 4)
    mip = bool(integer.any())
    has_x = bool(model.hasmipsol) if mip else bool(model.haslpsol)
    x = np.array(model.getValues()) if has_x else None
    fun = float(model.objval) if has_x else None
    bound = (float(model.bestbnd) if mip else fun) if status in (0, 1) else None
    if bound is not None and abs(bound) >= inf:
        bound = None
    return MilpResult(status, f"COPT status {st}", x, fun, bound, _gap(fun, bound))


class _CoptMaster:
    """Column-by-column linear program in COPT."""

    def __init__(self, row_lower, row_upper):
        import coptpy
        self.cp = coptpy
        self.model = _new_copt_model()
        self.model.setObjSense(coptpy.COPT.MINIMIZE)
        inf = coptpy.COPT.INFINITY
        self.m = len(row_lower)
        self.n = 0
        self.vars = []
        self.rows = [self.model.addBoundConstr(coptpy.LinExpr(0.0), max(float(lo), -inf), min(float(hi), inf))
                     for lo, hi in zip(row_lower, row_upper)]

    def add_columns(self, costs, columns):
        for cost, col in zip(costs, columns):
            entry = self.cp.Column()
            for r, v in col.items():
                entry.addTerm(self.rows[r], float(v))
            self.vars.append(self.model.addVar(lb=0.0, obj=float(cost), column=entry))
            self.n += 1

    def solve(self):
        try:
            self.model.solveLP()
        except self.cp.CoptError as exc:
            raise SolverError(f"COPT: {exc}") from exc
        if self.model.status != self.cp.COPT.OPTIMAL:
            raise SolverError(f"COPT stopped with status {self.model.status}")
        return float(self.model.lpobjval), np.array(self.model.getValues()), np.array(self.model.getDuals())

    def solve_with_row(self, terms, low, high):
        expr = self.cp.LinExpr([(self.vars[c], float(v)) for c, v in terms.items()])
        extra = self.model.addBoundConstr(expr, float(low), float(high))
        self.model.solveLP()
        value = float(self.model.lpobjval) if self.model.status == self.cp.COPT.OPTIMAL else np.inf
        extra.remove()
        return value

    def solve_restricted(self, off, row, low, high):
        info = self.cp.COPT.Info
        cols, r = [self.vars[c] for c in off], self.rows[row]
        old = r.lb, r.ub
        if cols:
            self.model.setInfo(info.UB, cols, 0.0)
        self.model.setInfo(info.LB, r, float(low))
        self.model.setInfo(info.UB, r, float(high))
        self.model.solveLP()
        value = float(self.model.lpobjval) if self.model.status == self.cp.COPT.OPTIMAL else np.inf
        if cols:
            self.model.setInfo(info.UB, cols, self.cp.COPT.INFINITY)
        self.model.setInfo(info.LB, r, old[0])
        self.model.setInfo(info.UB, r, old[1])
        return value


def make_master(solver, row_lower, row_upper):
    """Empty linear program with the given row bounds; add variables with add_columns, then solve()."""
    _require(solver)
    return (_HighsMaster if solver == "highs" else _CoptMaster)(row_lower, row_upper)
