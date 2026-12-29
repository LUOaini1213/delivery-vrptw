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
equals the bound the plan is proven optimal; otherwise the problem is split in two and each part is bounded
the same way. Possible splits: the number of vehicles; how often vehicles enter a neighbourhood of a few
customers ("at most once" / "at least twice"); whether a road i -> j is used or not.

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
from .engine import make_pricer
from .pricing import RC_EPS, NgSets, PricingTimeout, RouteData
from .solvers import COPT_FREE_LIMIT, make_master, solve_milp

LP_EPS = 1e-6
MAX_TABLE = 2 ** 17
# "No attractive route left" still allows every route a reduced cost of up to -RC_EPS, so a bound can be too high
# by RC_EPS per vehicle: 25 vehicles, 2.5e-5. Before rounding up to the next multiple of cost_step, this share
# of a step is therefore given away (with a step of 0.1: 1e-4, four times the possible error).
STEP_SLACK = 1e-3
MAX_IP_COLUMNS = COPT_FREE_LIMIT - 100    # the integer master must fit the size-limited COPT


@dataclass(frozen=True)
class Node:
    """One part of the split problem: forbidden roads, allowed number of vehicles, visits to areas."""
    forbidden: frozenset
    low: int
    high: int
    areas: tuple = ()                 # (customers, fewest, most) times that vehicles enter this group of customers
    depth: int = 0
    prices: tuple | None = None       # prices at the end of the parent problem (customers, vehicles, areas)
    bound: float = -math.inf          # lower bound of the parent problem


def _bound_value(pi, sigma, min_rc, low, high):
    """Lower bound from prices alone: v vehicles cost at least sum(pi) + v * (sigma + smallest reduced cost)."""
    m = sigma + min(min_rc, 0.0)
    return float(np.sum(pi)) + min(low * m, high * m)


class BranchPrice:
    def __init__(self, inst, solver="highs", ng_size=10, ng_max=None, cost_step=None, time_limit=None,
                 max_routes_per_call=60, node_limit=None, trace=None, start_routes=True, trials=60, area_size=12,
                 engine="auto"):
        """cost_step: if every route cost is a multiple of this number, bounds are rounded up to it.
        Without it "optimal" means optimal up to about RC_EPS per vehicle.

        time_limit counts the seconds this process really computed (CPU time), not the clock on the wall:
        other programs on the machine must not decide what counts as solved.
        trials: how many roads and how many areas are tried before each split. area_size: largest area.
        engine: who does the label search, "python", "rust" or "auto"; the answers are the same (engine.py).
        """
        self.inst, self.solver = inst, solver
        self.data = RouteData(inst)
        n = self.data.n
        self.n = n
        self.fleet = n if inst.max_vehicles is None else min(n, int(inst.max_vehicles))
        if ng_max is None:                 # the lookup tables hold 2^(size-1) x load levels numbers per customer
            ng_max = max(ng_size, 1 + min(12, int(math.log2(MAX_TABLE / (self.data.max_level + 1)))))
        self.ng = NgSets(self.data.neighbour_sets(ng_size), ng_max)
        self.pricer = make_pricer(self.data, self.ng, engine)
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
        # areas that may be split on: every customer with its 1, 2, ... nearest neighbours
        dist, areas = self.data.cost, set()
        for i in self.data.cust:
            near = sorted(self.data.cust, key=lambda k: (0.0 if k == i else dist[i][k], k))
            areas |= {frozenset(near[:k]) for k in range(2, min(area_size, n - 1) + 1)}
        self.areas = sorted(areas, key=sorted)
        self.inside = np.array([[float(j in a) for j in range(n + 1)] for a in self.areas]).reshape(-1, n + 1)
        self.entries: dict[frozenset, dict] = {}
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
        return math.ceil(bound / self.step - STEP_SLACK) * self.step

    def _closed(self, bound):
        """Nothing better than the incumbent can be below this node."""
        return self._round(bound) >= self.best_cost - 1e-6

    # ------------------------------------------------------------------ column generation at one node

    def _new_master(self, node, scale=1.0):
        n = self.n
        lp = make_master(self.solver, [1.0] * n + [node.low] + [low for _, low, _ in node.areas],
                         [1.0] * n + [node.high] + [high for _, _, high in node.areas])
        rows = n + 1 + len(node.areas)
        # One artificial variable per row (a customer, a vehicle or a visit that is missing) keeps the master
        # feasible after branching. They only relax the problem, so every bound stays valid. Their cost is also a ceiling
        # for the price of that row: starting a little above the parent's prices stops the prices from
        # jumping around. An artificial variable that is still used at the end was too cheap (or the node is
        # empty): column_generation then raises the ceilings and goes on.
        ceiling = [self.big] * rows
        for r, p in enumerate(node.prices or ()):
            ceiling[r] = 1.25 * max(p, 0.0) + 0.02 * self.big
        lp.add_columns([scale * c for c in ceiling], [{r: 1.0} for r in range(rows)])
        routes = {}
        room = math.inf if node.prices is None else max(self.best_cost - node.bound, 1.0)
        self._extend(node, lp, routes, [r for r in self.pool if not node.forbidden & self.arcs_of[r]
                                        and self._reduced(node, r, node.prices) <= room])
        return lp, routes

    def _visits(self, area, r):
        """How often route r enters the area."""
        known = self.entries.setdefault(area, {})
        got = known.get(r)
        if got is None:
            got = known[r] = sum([i not in area and j in area for i, j in zip(r[:-1], r[1:])])
        return got

    def _reduced(self, node, r, prices):
        """Reduced cost of a known route (0 when there are no prices yet; a new area has no price yet)."""
        if prices is None:
            return 0.0
        n = self.n
        rc = self.pool[r] - sum([prices[j - 1] for j in r[1:-1]]) - prices[n]
        for (area, _, _), p in zip(node.areas, prices[n + 1:]):
            rc -= p * self._visits(area, r)
        return rc

    def _credit(self, node, area_prices):
        """What the area prices take off the cost of every road that enters an area (None if nothing)."""
        total = np.zeros((self.n + 1, self.n + 1))
        for (area, _, _), p in zip(node.areas, area_prices):
            z = np.array([float(j in area) for j in range(self.n + 1)])
            total += p * np.outer(1.0 - z, z)
        return tuple(map(tuple, total.tolist())) if np.any(total) else None

    def _bound(self, node, prices, min_rc):
        """Lower bound of this part from prices alone, see _bound_value; every area adds what its rule is worth."""
        n = self.n
        extra = sum(min(low * p, high * p) for (_, low, high), p in zip(node.areas, prices[n + 1:]))
        return _bound_value(prices[:n], prices[n], min_rc, node.low, node.high) + extra

    def _extend(self, node, lp, routes, new):
        """Put routes into the master; `routes` remembers their order (route -> column number)."""
        first = self.n + 1 + len(node.areas)
        cols = [self.column_of[r] for r in new]
        if node.areas:
            cols = [{**col, **{self.n + 1 + k: float(v) for k, (area, _, _) in enumerate(node.areas)
                               if (v := self._visits(area, r))}} for r, col in zip(new, cols)]
        lp.add_columns([self.pool[r] for r in new], cols)
        for r in new:
            routes[r] = first + len(routes)

    def column_generation(self, node, deadline=None, stop_at_incumbent=True):
        """Solve the linear relaxation of one node. Returns (bound, {route: value}) or (inf, None) if it is empty."""
        n = self.n
        scale = 1.0
        lp, routes = self._new_master(node)
        art = n + 1 + len(node.areas)
        best_bound = self.node_bound = -math.inf
        while True:
            obj, x, dual = lp.solve()
            self.lp_solves += 1
            prices = tuple(dual.tolist())
            pi, sigma, credit = prices[:n], prices[n], self._credit(node, prices[n + 1:])
            new, _ = self.pricer.heuristic(pi, sigma, node.forbidden, self.per_call, deadline, credit)
            exact = not new
            if exact:
                new, min_rc = self.pricer.exact(pi, sigma, node.forbidden, self.per_call, deadline, credit)
                best_bound = max(best_bound, self._bound(node, prices, min_rc))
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
                self._extend(node, lp, routes, fresh)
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
            self.prices = prices
            self.last_master = lp, routes
            return best_bound, values

    def _drop_hopeless_roads(self, node, deadline):
        """Forbid every road that no plan better than the incumbent can use below this node.

        A plan using road (i, j) costs at least the bound plus the smallest reduced cost of a route through it.
        """
        if self.best_routes is None:
            return node
        n, prices = self.n, self.prices
        base = self._bound(node, prices, 0.0)
        try:
            via = self.pricer.arc_bounds(prices[:n], prices[n], node.forbidden, deadline,
                                         self._credit(node, prices[n + 1:]))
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
            root = Node(frozenset(), 1, self.fleet)
            usable.sort(key=lambda r: (self._reduced(root, r, self.root["prices"]), r))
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
        """What could be split on: a fractional number of vehicles, of visits to an area, or of uses of a road.

        Values closest to one half come first. Returns a list of (kind, subject, value).
        """
        n = self.n
        flow = np.zeros((n + 1, n + 1))
        for r, v in values.items():
            for i, j in zip(r[:-1], r[1:]):
                flow[i, j] += v
        frac = lambda v: abs(v - np.rint(v)) > 1e-5
        vehicles = float(flow[0].sum())
        out = [("vehicles", None, vehicles)] if frac(vehicles) else []
        z = self.inside
        visits = z @ flow.sum(axis=0) - ((z @ flow) * z).sum(axis=1)       # everything that enters minus what stays inside
        off = np.abs(visits - np.floor(visits) - 0.5)
        out += [("area", self.areas[k], float(visits[k])) for k in np.lexsort((np.arange(len(off)), off))[:self.trials]
                if frac(visits[k])]
        roads = sorted((abs(flow[i, j] - 0.5), i, j) for i in self.data.cust for j in self.data.cust if frac(flow[i, j]))
        return out + [("road", (i, j), float(flow[i, j])) for _, i, j in roads[:self.trials]]

    def _split(self, node, kind, subject, value):
        """Two smaller problems that together contain every plan of this one."""
        f = math.floor(value)
        if kind == "vehicles":
            return [replace(node, high=f, depth=node.depth + 1), replace(node, low=f + 1, depth=node.depth + 1)]
        if kind == "area":
            rules = [(a, low, high) for a, low, high in node.areas]
            at = next((k for k, rule in enumerate(rules) if rule[0] == subject), None)
            need = sum(self.data.demand[j] for j in subject) / max(self.data.capacity, 1)
            low, high = (max(1, math.ceil(need - 1e-9)), len(subject)) if at is None else rules[at][1:]
            if at is None:
                rules.append(None)
                at = -1
            parts = []
            for new_low, new_high in ((low, f), (f + 1, high)):
                rules[at] = (subject, new_low, new_high)
                parts.append(replace(node, areas=tuple(rules), depth=node.depth + 1))
            return parts
        i, j = subject
        without = node.forbidden | {subject}
        force = node.forbidden | {(p, q) for p, q in self.data.arcs if (p == i) != (q == j)}
        return [replace(node, forbidden=without, depth=node.depth + 1),
                replace(node, forbidden=force, depth=node.depth + 1)]

    def _best_split(self, node, values, bound):
        """Try the candidates on the routes already at hand and take the one that lifts both bounds most.

        The trials reuse the finished master of this node: a rule is added (or routes that break it are
        switched off), the linear program is solved again, and the change is taken back.
        """
        options = self._candidates(values)
        if not options:
            raise RuntimeError("the master solution is fractional but offers nothing to split on")
        if len(options) == 1:
            return options[0], self._split(node, *options[0])
        lp, routes = self.last_master
        room = max(self.best_cost - bound, 0.1)
        users = {}                                          # road -> columns of the routes that use it
        for r, c in routes.items():
            for a in self.arcs_of[r]:
                users.setdefault(a, []).append(c)

        def trials(kind, subject, value):
            """The two trial values, one after the other so that the second can be skipped."""
            f = math.floor(value)
            if kind == "vehicles":
                yield lp.solve_restricted([], self.n, f + 1, max(node.high, f + 1))
                yield lp.solve_restricted([], self.n, node.low, f) if node.low <= f else math.inf
            elif kind == "area":
                terms = {c: v for r, c in routes.items() if (v := self._visits(subject, r))}
                yield lp.solve_with_row(terms, f + 1, len(subject))
                yield lp.solve_with_row(terms, 1, f) if f >= 1 else math.inf
            else:
                for part in self._split(node, kind, subject, value):
                    off = {c for a in part.forbidden - node.forbidden for c in users.get(a, ())}
                    yield lp.solve_restricted(sorted(off), self.n, node.low, node.high)

        best, chosen = -1.0, None
        for option in options:
            score = 1.0
            for k, value in enumerate(trials(*option)):
                self.trial_lps += 1
                score *= min(max(value - bound, 1e-3), room)
                if k == 0 and score * room <= best:
                    break                                   # cannot win any more
            else:
                if score > best:
                    best, chosen = score, option
        return chosen, self._split(node, *chosen)

    # ------------------------------------------------------------------ the whole search

    def solve(self):
        t0 = time.process_time()
        deadline = None if self.time_limit is None else t0 + self.time_limit
        left = lambda: 60.0 if deadline is None else min(60.0, max(1.0, deadline - time.process_time()))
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
            (kind, *_), parts = self._best_split(node, values, bound)
            branches.append(kind)
            for part in parts:
                if part.low <= part.high and all(low <= high for _, low, high in part.areas):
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
        self.root.update(bound=bound, values=values, seconds=time.process_time() - t0,
                         columns=len(self.pool), lp_solves=self.lp_solves,
                         integral=bool(values) and all(abs(v - 1.0) < 1e-5 for v in values.values()),
                         elementary=bool(values) and all(len(set(r[1:-1])) == len(r) - 2 for r in values))
        self.root["prices"] = self.prices        # used to rank routes for the integer master

    def _result(self, status, bound, t0):
        return {"status": status, "optimal": status == "optimal",
                "objective": None if self.best_routes is None else self.best_cost,
                "bound": bound, "routes": self.best_routes, "root": self.root, "nodes": self.nodes,
                "columns": len(self.pool), "lp_solves": self.lp_solves, "ip_solves": self.ip_solves,
                "pricing": dict(self.pricer.stats), "seconds": time.process_time() - t0}


def solve_branch_price(inst, solver="highs", **options):
    """Convenience wrapper: BranchPrice(inst, solver, **options).solve()."""
    limit = options.get("node_limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1):
        raise ValueError("node_limit must be a positive integer")
    return BranchPrice(inst, solver, **options).solve()
