"""Column generation and branch and price for the VRPTW (one depot, capacity, time windows, distance).

The model used here has one variable per route instead of one per road:

    minimise   sum over routes r of cost_r * z_r
    subject to every customer is on exactly one chosen route,
               the number of chosen routes is between L and U,
               z_r is 0 or 1.

There are far too many routes to write them all down, so the linear relaxation is solved by column
generation: start with a few routes, solve the small linear program ("master problem"), read off the
dual prices, ask the pricing problem (pricing.py) for routes of negative reduced cost, add them, repeat.
When there are none left, the linear program is optimal over *all* routes and its value is a lower bound
on the best plan. An integer program over the routes found so far then gives a real plan. If its cost
equals the bound the plan is proven optimal; otherwise the problem is split in two (first on the number of
vehicles, then on "is road i -> j used or not") and each part is bounded the same way.

The bound that is reported is not the solver's objective value. It is recomputed from the prices and the
smallest reduced cost, which by linear-programming duality is a valid bound even before convergence.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from .checker import evaluate
from .construct import best_i1
from .pricing import RC_EPS, NgSets, Pricer, PricingTimeout, RouteData
from .solvers import COPT_FREE_LIMIT, make_master, solve_milp

LP_EPS = 1e-6
MAX_TABLE = 2 ** 17
MAX_IP_COLUMNS = COPT_FREE_LIMIT - 100    # the integer master must fit the size-limited COPT


@dataclass(frozen=True)
class Node:
    """One part of the split problem: forbidden roads and the allowed number of vehicles."""
    forbidden: frozenset
    low: int
    high: int
    depth: int = 0
    prices: tuple | None = None       # prices at the end of the parent problem: a good place to start
    bound: float = -math.inf          # lower bound of the parent problem


def _bound_value(pi, sigma, min_rc, low, high):
    """Lower bound from prices alone: v vehicles cost at least sum(pi) + v * (sigma + smallest reduced cost)."""
    m = sigma + min(min_rc, 0.0)
    return float(np.sum(pi)) + min(low * m, high * m)


class BranchPrice:
    def __init__(self, inst, solver="highs", ng_size=10, ng_max=None, cost_step=None, time_limit=None,
                 max_routes_per_call=60, node_limit=None, trace=None, start_routes=True, trials=12):
        """cost_step: if every route cost is a multiple of this number, bounds are rounded up to it."""
        self.inst, self.solver = inst, solver
        self.data = RouteData(inst)
        n = self.data.n
        self.n = n
        self.fleet = n if inst.max_vehicles is None else min(n, int(inst.max_vehicles))
        if ng_max is None:                 # the lookup tables hold 2^(size-1) x load levels numbers per customer
            ng_max = max(ng_size, 1 + min(12, int(math.log2(MAX_TABLE / (self.data.max_level + 1)))))
        self.ng = NgSets(self.data.neighbour_sets(ng_size), ng_max)
        self.pricer = Pricer(self.data, self.ng)
        if cost_step is not None:
            self._check_step(cost_step)
        self.step = cost_step
        self.time_limit, self.node_limit = time_limit, node_limit
        self.per_call = max_routes_per_call
        self.trace, self.trials = trace, trials
        self.pool: dict[tuple, float] = {}
        self.arcs_of: dict[tuple, frozenset] = {}
        self.column_of: dict[tuple, dict] = {}
        self.best_cost, self.best_routes = math.inf, None
        self.lp_solves = self.nodes = self.ip_solves = self.trial_lps = 0
        self.root = {}
        self.prices = self.last_master = None
        for j in self.data.cust:
            r = (0, j, 0)
            if (0, j) in self.data.arcs and (j, 0) in self.data.arcs and self._time_ok(r):
                self._add(r)
        # starting price of the artificial variables: twice the dearest single-customer trip
        self.big = 2.0 * max([1.0, *self.pool.values()])
        # no plan uses more than two roads per customer
        self.dearest = 2.0 * n * max([1.0, *(self.data.cost[i][j] for i, j in self.data.arcs)])
        self.node_bound = -math.inf        # best bound of the node being solved, also if time runs out
        if start_routes:
            first = best_i1(inst).as_lists()
            for r in first:
                self._add(tuple(r))
            self._try_plan(first)

    def _check_step(self, step):
        scaled = np.array([self.data.cost[i][j] for i, j in self.data.arcs]) / step
        if np.any(np.abs(scaled - np.rint(scaled)) > 1e-6):
            raise ValueError("cost_step does not divide every arc cost")

    def _time_ok(self, r):
        t = self.data.ready[0]
        for i, j in zip(r[:-1], r[1:]):
            t = max(t + self.data.dur[i][j], self.data.ready[j])
            if t > self.data.due[j] + 1e-9:
                return False
        return True

    def _add(self, r):
        if r in self.pool:
            return
        self.pool[r] = self.data.route_cost(r)
        col = {self.n: 1.0}
        for j in r[1:-1]:
            col[j - 1] = col.get(j - 1, 0.0) + 1.0
        self.column_of[r] = col
        self.arcs_of[r] = frozenset(zip(r[:-1], r[1:]))

    def _round(self, bound):
        """Round a bound up to the next possible plan cost."""
        if self.step is None or not math.isfinite(bound):
            return bound
        return math.ceil(bound / self.step - 1e-5) * self.step

    def _closed(self, bound):
        """Nothing better than the incumbent can be below this node."""
        return self._round(bound) >= self.best_cost - 1e-6

    # ------------------------------------------------------------------ column generation at one node

    def _new_master(self, node, scale=1.0):
        n = self.n
        lp = make_master(self.solver, [1.0] * n + [node.low], [1.0] * n + [node.high])
        # One artificial variable per customer, and one for a missing vehicle, keep the master feasible after
        # branching. They only relax the problem, so every bound stays valid. Their cost is also a ceiling
        # for the price of that row: starting a little above the parent's prices stops the prices from
        # jumping around. An artificial variable that is still used at the end was too cheap (or the node is
        # empty): column_generation then raises the ceilings and goes on.
        if node.prices is None:
            ceiling = [self.big] * (n + 1)
        else:
            ceiling = [1.25 * max(p, 0.0) + 0.02 * self.big for p in node.prices]
        lp.add_columns([scale * c for c in ceiling], [{r: 1.0} for r in range(n + 1)])
        routes = {}
        room = math.inf if node.prices is None else max(self.best_cost - node.bound, 1.0)
        self._extend(lp, routes, [r for r in self.pool if not node.forbidden & self.arcs_of[r]
                                  and self._reduced(r, node.prices) <= room])
        return lp, routes

    def _reduced(self, r, prices):
        """Reduced cost of a known route (0 when there are no prices yet)."""
        if prices is None:
            return 0.0
        return self.pool[r] - sum([prices[j - 1] for j in r[1:-1]]) - prices[-1]

    def _extend(self, lp, routes, new):
        """Put routes into the master; `routes` remembers their order (route -> column number)."""
        lp.add_columns([self.pool[r] for r in new], [self.column_of[r] for r in new])
        for r in new:
            routes[r] = self.n + 1 + len(routes)

    def column_generation(self, node, deadline=None, stop_at_incumbent=True):
        """Solve the linear relaxation of one node. Returns (bound, {route: value}) or (inf, None) if it is empty."""
        n = self.n
        scale = 1.0
        lp, routes = self._new_master(node)
        art = n + 1
        best_bound = self.node_bound = -math.inf
        while True:
            obj, x, dual = lp.solve()
            self.lp_solves += 1
            pi, sigma = dual[:n].tolist(), float(dual[n])
            new, _ = self.pricer.heuristic(pi, sigma, node.forbidden, self.per_call, deadline)
            exact = not new
            if exact:
                new, min_rc = self.pricer.exact(pi, sigma, node.forbidden, self.per_call, deadline)
                best_bound = max(best_bound, _bound_value(pi, sigma, min_rc, node.low, node.high))
                self.node_bound = best_bound
            if self.trace is not None:
                self.trace.append({"objective": obj, "pi": [round(v, 6) for v in pi], "sigma": round(sigma, 6),
                                   "exact": exact, "values": {r: float(v) for r, v in zip(routes, x[art:]) if v > LP_EPS},
                                   "new": [(round(rc, 6), r) for rc, r in new]})
            for _, r in new:
                self._add(r)
            fresh = [r for _, r in new if r not in routes]
            if fresh:
                if stop_at_incumbent and exact and self._closed(best_bound):
                    return best_bound, None
                self._extend(lp, routes, fresh)
                continue
            if new:
                raise RuntimeError("a route already in the master problem was priced as attractive")
            # no attractive route is left: the linear program is optimal over all allowed routes
            values = {r: float(v) for r, v in zip(routes, x[art:]) if v > LP_EPS}
            if x[:art].sum() > LP_EPS:
                if self._closed(best_bound):
                    return best_bound, None
                if best_bound > self.dearest:
                    return math.inf, None          # dearer than any plan can be: this part contains no plan
                scale *= 4.0
                lp, routes = self._new_master(node, scale)
                continue
            if self._grow_memory(values):          # a used route repeats a customer: remember more, go on
                lp, routes = self._new_master(node, scale)
                continue
            self.prices = (*pi, sigma)
            self.last_master = lp, routes
            return best_bound, values

    def _drop_hopeless_roads(self, node, deadline):
        """Forbid every road that no plan better than the incumbent can use below this node.

        A plan using road (i, j) costs at least the bound plus the smallest reduced cost of a route through it.
        """
        if self.best_routes is None:
            return node
        pi, sigma = list(self.prices[:-1]), self.prices[-1]
        base = _bound_value(pi, sigma, 0.0, node.low, node.high)
        try:
            via = self.pricer.arc_bounds(pi, sigma, node.forbidden, deadline)
        except PricingTimeout:
            return node
        gone = {a for a, rc in via.items() if self._closed(base + rc - self.n * RC_EPS)}
        return replace(node, forbidden=node.forbidden | gone)

    def _grow_memory(self, values):
        """Forbid the customer repetitions that the master problem currently uses."""
        before = self.ng.version
        for r in values:
            last = {}
            for pos, j in enumerate(r[1:-1], start=1):
                if j in last:
                    for mid in r[last[j] + 1:pos]:
                        self.ng.add(mid, self.data.bit[j])
                last[j] = pos
        if self.ng.version == before:
            return False
        for r in [r for r in self.pool if not self.ng.accepts(r)]:
            del self.pool[r], self.arcs_of[r], self.column_of[r]
        return True

    # ------------------------------------------------------------------ real plans

    def _try_plan(self, routes):
        plan = [list(r) for r in routes]
        ev = evaluate(replace(self.inst, max_vehicles=self.fleet), plan)
        if ev.feasible and ev.cost < self.best_cost - 1e-6:
            self.best_cost, self.best_routes = float(ev.cost), plan
            return True
        return False

    def integer_master(self, time_limit):
        """Best plan that can be assembled from the routes generated so far."""
        self.ip_solves += 1
        usable = [r for r in self.pool if len(set(r[1:-1])) == len(r) - 2]
        if len(usable) > MAX_IP_COLUMNS:
            # keep the routes with the smallest reduced cost under the last root prices
            usable.sort(key=lambda r: (self._reduced(r, self.root["prices"]), r))
            usable = usable[:MAX_IP_COLUMNS]
        n, k = self.n, len(usable)
        A = np.zeros((n + 1, k))
        A[n, :] = 1.0
        for c, r in enumerate(usable):
            for j in r[1:-1]:
                A[j - 1, c] = 1.0
        res = solve_milp(self.solver, [self.pool[r] for r in usable], A, [1.0] * n + [1.0],
                         [1.0] * n + [self.fleet], np.zeros(k), np.ones(k), np.ones(k), time_limit=time_limit)
        if res.x is None:
            return False
        return self._try_plan([r for r, v in zip(usable, res.x) if v > 0.5])

    # ------------------------------------------------------------------ branching

    def _candidates(self, values):
        """What could be split on: a fractional number of vehicles, and the roads used closest to one half."""
        flow = {}
        for r, v in values.items():
            for a in zip(r[:-1], r[1:]):
                if a[0] and a[1]:
                    flow[a] = flow.get(a, 0.0) + v
        roads = sorted((abs(v - 0.5), a) for a, v in flow.items() if abs(v - round(v)) > 1e-5)
        vehicles = sum(values.values())
        out = [a for _, a in roads[:self.trials]]
        return ([vehicles] if abs(vehicles - round(vehicles)) > 1e-5 else []) + out

    def _split(self, node, what):
        """Two smaller problems that together contain every plan of this one."""
        if not isinstance(what, tuple):
            f = math.floor(what)
            return [replace(node, high=f, depth=node.depth + 1), replace(node, low=f + 1, depth=node.depth + 1)]
        i, j = what
        without = node.forbidden | {what}
        force = node.forbidden | {(p, q) for p, q in self.data.arcs if (p == i) != (q == j)}
        return [replace(node, forbidden=without, depth=node.depth + 1),
                replace(node, forbidden=force, depth=node.depth + 1)]

    def _best_split(self, node, values, bound):
        """Try the candidates on the routes already at hand and take the one that lifts both bounds most.

        The trials reuse the finished master of this node: routes that break the new rule are switched off,
        the linear program is solved again, and everything is switched back on.
        """
        options = self._candidates(values)
        splits = [(what, self._split(node, what)) for what in options]
        if not splits:
            raise RuntimeError("the master solution is fractional but offers nothing to split on")
        if len(splits) == 1:
            return splits[0]
        lp, routes = self.last_master
        room = max(self.best_cost - bound, 0.1)

        def lift(part):
            if part.low > part.high:
                return room
            new = part.forbidden - node.forbidden
            off = [c for r, c in routes.items() if new & self.arcs_of[r]] if new else []
            self.trial_lps += 1
            return min(max(lp.solve_restricted(off, self.n, part.low, part.high) - bound, 1e-3), room)

        return max(splits, key=lambda s: lift(s[1][0]) * lift(s[1][1]))

    # ------------------------------------------------------------------ the whole search

    def solve(self):
        t0 = time.perf_counter()
        deadline = None if self.time_limit is None else t0 + self.time_limit
        left = lambda: 60.0 if deadline is None else min(60.0, max(1.0, deadline - time.perf_counter()))
        served = {r[1] for r in self.pool if len(r) == 3}
        if len(served) < self.n:
            return self._result("infeasible", math.inf, t0)
        open_nodes = [(-math.inf, 0, Node(frozenset(), 1, self.fleet))]
        counter, status = 0, "optimal"
        branches = []
        while open_nodes:
            entry = heapq.heappop(open_nodes)
            parent_bound, _, node = entry
            if self._closed(parent_bound):
                continue
            if self.node_limit is not None and self.nodes >= self.node_limit:
                heapq.heappush(open_nodes, entry)
                status = "node limit"
                break
            is_root = self.nodes == 0
            try:
                bound, values = self.column_generation(node, deadline, stop_at_incumbent=not is_root)
            except PricingTimeout:
                heapq.heappush(open_nodes, (max(parent_bound, self.node_bound), *entry[1:]))
                status = "time limit"
                break
            self.nodes += 1
            bound = max(bound, parent_bound)
            if is_root:
                self._record_root(node, bound, values, t0)
            if values is None or self._closed(bound):
                continue
            if all(abs(v - 1.0) < 1e-5 for v in values.values()):
                self._try_plan(values)
            elif is_root or self.nodes % 10 == 0:
                self.integer_master(left())
            if is_root:
                self.root["plan"] = None if self.best_routes is None else self.best_cost
            if self._closed(bound):
                continue
            node = replace(self._drop_hopeless_roads(node, deadline), prices=self.prices, bound=bound)
            what, parts = self._best_split(node, values, bound)
            branches.append(f"road {what[0]}->{what[1]}" if isinstance(what, tuple) else "vehicles")
            for part in parts:
                if part.low <= part.high:
                    counter += 1
                    heapq.heappush(open_nodes, (bound, counter, part))
        bound = min((b for b, _, _ in open_nodes), default=math.inf)
        bound = min(self._round(bound), self.best_cost)
        if status == "optimal" and self.best_routes is None:
            status, bound = "infeasible", math.inf
        elif self.best_routes is not None and bound >= self.best_cost - 1e-6:
            status = "optimal"
        out = self._result(status, bound, t0)
        out["branches"] = branches
        return out

    def _record_root(self, node, bound, values, t0):
        self.root.update(bound=bound, values=values, seconds=time.perf_counter() - t0,
                         columns=len(self.pool), lp_solves=self.lp_solves,
                         integral=bool(values) and all(abs(v - 1.0) < 1e-5 for v in values.values()),
                         elementary=bool(values) and all(len(set(r[1:-1])) == len(r) - 2 for r in values))
        self.root["prices"] = self.prices        # used to rank routes for the integer master

    def _result(self, status, bound, t0):
        return {"status": status, "optimal": status == "optimal",
                "objective": None if self.best_routes is None else self.best_cost,
                "bound": bound, "routes": self.best_routes, "root": self.root, "nodes": self.nodes,
                "columns": len(self.pool), "lp_solves": self.lp_solves, "ip_solves": self.ip_solves,
                "pricing": dict(self.pricer.stats), "seconds": time.perf_counter() - t0}


def solve_branch_price(inst, solver="highs", **options):
    """Convenience wrapper: BranchPrice(inst, solver, **options).solve()."""
    limit = options.get("node_limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1):
        raise ValueError("node_limit must be a positive integer")
    return BranchPrice(inst, solver, **options).solve()
