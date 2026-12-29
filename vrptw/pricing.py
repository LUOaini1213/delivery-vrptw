"""Pricing problem of the column generation: which route is worth adding to the master problem?

The master problem gives every customer j a price pi_j ("what serving j is worth right now") and every
vehicle a price sigma. A route is worth adding when its reduced cost
    distance of the route - sum of pi_j over its customers - sigma
is negative. Finding the route with the smallest reduced cost is a shortest-path problem with a time
window at every customer and a limited load. It is solved here with labels: a label is a partial route
"depot ... i" with four numbers (start of service at i, load, reduced cost so far, remembered customers).
A label is thrown away
  * when another label at the same customer is no later, no fuller, no dearer and forbids no additional
    customer (dominance), or
  * when even an optimistic guess for the rest of the route cannot bring its reduced cost below zero
    (completion bound).

What a label remembers (ng-route relaxation, Baldacci, Mingozzi and Roberti 2011): demanding that no
customer is ever visited twice makes the label sets explode. So each customer i has a small set ng[i] of
customers it can remember; on arrival at i everything outside ng[i] is forgotten. With small sets a route
may visit a customer twice, which can only make the lower bound weaker, never wrong. branch_price.py
enlarges the sets exactly where the master problem uses such a cycle, so the bound at the end is the one
for routes without repeated customers unless a set would exceed its size limit.

Completion bounds come from the same procedure run from the other end. Read backwards in time, a route is
again a route: arcs are reversed and a window [e, l] becomes [H - l, H - e]. One exact call therefore
makes three sweeps with the same code: forward with almost no memory (fast, crude), backward with a little
memory (pruned by the first), forward with full memory and loads (pruned by the second).

Order of work: every arc between customers takes a positive amount of time, so labels are processed in
time slices no longer than the shortest such arc. A label is then never dominated by one created later.
"""
from __future__ import annotations

import time
from bisect import bisect_right
from functools import reduce
from itertools import combinations
from math import gcd

import numpy as np

TIME_TOL = 1e-9     # slack when a time is compared with the end of a window
DOM_TOL = 1e-10     # labels this close in reduced cost count as equal
RC_EPS = 1e-6       # a route must have reduced cost below -RC_EPS to be added
INF = float("inf")

# Sizes that are refused before any memory is asked for; the Rust engine has the same limits. A search keeps a table
# per customer with one row for every set of customers it can remember and one column for every load level.
MAX_OTHERS = 15     # customers that one customer can remember besides itself
MAX_LEVELS = 2 ** 20
MAX_CELLS = 2 ** 26     # numbers in all tables together: 512 MiB
MAX_SLICES = 2 ** 20


class PricingTimeout(RuntimeError):
    """The deadline passed inside a pricing call; no bound can be drawn from it."""


class _Direction:
    """Windows, arc durations and arc costs read forwards, or mirrored in time."""

    def __init__(self, ready, due, dur, cost, arcs, bit):
        N = len(ready)
        self.ready, self.due = ready, due
        self.arcs = [(i, j, dur[i][j], cost[i][j]) for i, j in arcs]
        # Shortest possible time from the start of service at i to that at k over any path. A customer that
        # can no longer be reached in time need not be remembered, which makes more labels comparable.
        M = np.full((N, N), np.inf)
        for i, j, t, _ in self.arcs:
            if i and j:
                M[i, j] = t
        for k in range(1, N):
            M = np.minimum(M, M[:, k:k + 1] + M[k:k + 1, :])
        self.reach = [None]
        for i in range(1, N):
            pairs = sorted((M[i, k] - due[k], bit[k]) for k in range(1, N) if k != i and M[i, k] < np.inf)
            masks = [0]
            for _, b in pairs:
                masks.append(masks[-1] | b)
            self.reach.append(([float(p[0]) for p in pairs], masks))


class RouteData:
    """Read-only numbers of one instance in the form the labelling loops need (node 0 is the depot)."""

    def __init__(self, inst):
        inst.validate()
        if inst.n_depots != 1 or inst.n_customers == 0:
            raise ValueError("column generation needs exactly one depot and at least one customer")
        if inst.energy is not None or inst.max_duration is not None or inst.w_energy:
            raise ValueError("column generation handles capacity and time windows only "
                             "(no energy model, no maximum route duration)")
        if np.any(inst.demand != np.rint(inst.demand)):
            raise ValueError("column generation needs integer demands")
        self.inst = inst
        self.n = inst.n_customers
        N = inst.n_nodes
        self.capacity = int(np.floor(inst.capacity + 1e-9))
        # Nobody can be served while the depot is closed, so windows are cut to its opening hours (a customer may be
        # open "until midnight"). Then every label lies between ready[0] and due[0], which is the time that the
        # sweeps divide into slices, forwards and backwards. A customer without any time left gets no roads.
        ready = [max(v, float(inst.ready[0])) for v in inst.ready.tolist()]
        due = [min(v, float(inst.due[0])) for v in inst.due.tolist()]
        self.ready, self.due = ready, due
        self.dur = (inst.service[:, None] + inst.time).tolist()    # serve i, then drive to j
        cost = inst.w_dist * inst.dist + 0.0
        cost[0, 1:] += inst.vehicle_cost
        self.cost = cost.tolist()
        self.cust = range(1, N)
        self.bit = [0] + [1 << (j - 1) for j in self.cust]

        # Loads are counted in units of their greatest common divisor. If all customers together fit into one
        # vehicle, no route without repetitions can be too full, and the load is dropped (one level). Relaxed
        # routes that repeat a customer may then exceed it, which only relaxes the problem a little more.
        self.demand = [int(v) for v in inst.demand]
        if any(v > self.capacity for v in self.demand):
            raise ValueError("a customer's demand exceeds the vehicle capacity")
        if sum(self.demand) <= self.capacity:
            self.level, self.max_level = [0] * N, 0
        else:
            unit = reduce(gcd, self.demand, 0) or 1
            self.level = [v // unit for v in self.demand]
            self.max_level = self.capacity // unit
            if self.max_level >= MAX_LEVELS:
                raise ValueError(f"the demands are too finely graded: {self.max_level + 1:,} load levels, at most "
                                 f"{MAX_LEVELS:,} are possible; measure loads in a larger unit")

        self.arcs = [(i, j) for i in range(N) for j in range(N)
                     if i != j and ready[i] <= due[i] and ready[j] <= due[j] and ready[i] + self.dur[i][j] <= due[j] + TIME_TOL
                     and self.level[i] + self.level[j] <= self.max_level]
        inner = [self.dur[i][j] for i, j in self.arcs if i and j]
        self.slice = min(inner) if inner else 1.0
        if self.slice <= 0:
            raise ValueError("service time plus travel time must be positive between any two customers")
        if (due[0] - ready[0]) / self.slice > MAX_SLICES:
            raise ValueError(f"the depot's opening hours are more than {MAX_SLICES:,} times as long as the shortest service "
                             "plus drive between two customers; close the depot earlier")

        self.horizon = H = due[0]
        self.forward = _Direction(ready, due, self.dur, self.cost, self.arcs, self.bit)
        back = [[self.dur[j][i] for j in range(N)] for i in range(N)]
        back_cost = [[self.cost[j][i] for j in range(N)] for i in range(N)]
        self.backward = _Direction([H - v for v in due], [H - v for v in ready], back, back_cost,
                                   [(j, i) for i, j in self.arcs], self.bit)

    def neighbour_sets(self, size):
        """ng sets of the given size: each customer remembers itself and its nearest neighbours in distance."""
        out = [0]
        for i in self.cust:
            near = sorted((k for k in self.cust if k != i), key=lambda k: (self.cost[i][k], k))[:max(size - 1, 0)]
            out.append(self.bit[i] | sum(self.bit[k] for k in near))
        return out

    def route_cost(self, route):
        return sum(self.cost[i][j] for i, j in zip(route[:-1], route[1:]))


class NgSets:
    """The memory sets, with the lookup structures that depend on them."""

    def __init__(self, masks, max_size):
        self.mask = list(masks)
        self.max_size = max_size
        self.version = 0
        self._setup = {}

    def setup(self, i):
        """Bits remembered at i besides i itself, and a cache: memory mask -> table row."""
        got = self._setup.get(i)
        if got is None or got[0] != self.mask[i]:
            m = self.mask[i] & ~(1 << (i - 1))
            bits = [1 << p for p in range(m.bit_length()) if m >> p & 1]
            got = self._setup[i] = (self.mask[i], bits, {})
        return got[1], got[2]

    def size(self, i):
        return bin(self.mask[i]).count("1")

    def add(self, i, bit):
        """Let customer i remember one more customer; False if its set is already full."""
        if self.mask[i] & bit:
            return True
        if self.size(i) >= self.max_size:
            return False
        self.mask[i] |= bit
        self.version += 1
        return True

    def accepts(self, route):
        """Is this route possible under the current memory sets?"""
        mem = 0
        for j in route[1:-1]:
            b = 1 << (j - 1)
            if mem & b:
                return False
            mem = (mem & self.mask[j]) | b
        return True


def _check_tables(widths, columns):
    """Refuse tables that would not fit, before they are made. widths: how many others each customer remembers."""
    if max(widths) > MAX_OTHERS:
        raise ValueError(f"a customer can remember at most {MAX_OTHERS} others, not {max(widths)}")
    cells = columns * sum([1 << w for w in widths[1:]])
    if cells > MAX_CELLS:
        raise ValueError(f"the search tables would need {cells:,} numbers, at most {MAX_CELLS:,} are allowed; let customers "
                         "remember fewer others or measure loads in a larger unit")


_SUPERSETS: dict = {}


def _supersets(k, idx):
    """All rows of a 2^k table whose memory contains the memory of row idx."""
    got = _SUPERSETS.get((k, idx))
    if got is None:
        free = [1 << p for p in range(k) if not idx >> p & 1]
        got = np.array(sorted(idx | sum(c) for r in range(len(free) + 1) for c in combinations(free, r)))
        _SUPERSETS[k, idx] = got
    return got


def _row(bits, cache, mem):
    idx = 0
    for p, b in enumerate(bits):
        if mem & b:
            idx |= 1 << p
    cache[mem] = idx
    return idx


def _lookup(step, t):
    """Smallest reduced cost of a label no later than t in a step function made by a sweep (inf if none)."""
    k = bisect_right(step[0], t + TIME_TOL)
    return step[1][k - 1] if k else INF


class Pricer:
    """Label-setting search for routes of negative reduced cost."""

    def __init__(self, data: RouteData, ng: NgSets, crude_size=1, bound_size=4, quick_sizes=(1, 4)):
        self.data, self.ng = data, ng
        self.quick = [NgSets(data.neighbour_sets(s), s) for s in quick_sizes]
        # The sweeps that only supply bounds must allow every route the main sweep allows, so their sets are
        # always parts of the main sets (which can only grow).
        self.crude, self.medium = (NgSets([a & b for a, b in zip(data.neighbour_sets(s), ng.mask)], s)
                                   for s in (crude_size, bound_size))
        self.stats = {"heuristic_calls": 0, "exact_calls": 0, "labels": 0, "bound_labels": 0}

    # ------------------------------------------------------------------ entry points

    def heuristic(self, pi, sigma, forbidden=frozenset(), max_routes=60, deadline=None, credit=None):
        """Quick searches for routes without repeated customers; an empty answer proves nothing.

        Labels remember everything, but dominance ignores the load and all remembered customers except a
        few neighbours (first none, then a few), so good routes can be thrown away.
        """
        for sets in self.quick:
            self.stats["heuristic_calls"] += 1
            found, parent, node, _ = self._sweep(self.data.forward, pi, -sigma, forbidden, sets, True, None,
                                                 deadline, credit, remember_all=True)
            if found:
                return self._collect(found, parent, node, max_routes)
        return [], 0.0

    def exact(self, pi, sigma, forbidden=frozenset(), max_routes=60, deadline=None, credit=None):
        """(routes, smallest reduced cost). No route is missed: an empty list proves that none is negative.

        credit[i][j], if given, is subtracted from the cost of road i -> j (prices of the area rules).
        """
        self.stats["exact_calls"] += 1
        d = self.data
        ahead = self._sweep(d.forward, pi, -sigma, forbidden, self.crude, False, None, deadline, credit)[3]
        back = self._sweep(d.backward, pi, 0.0, forbidden, self.medium, False, ahead, deadline, credit)[3]
        found, parent, node, _ = self._sweep(d.forward, pi, -sigma, forbidden, self.ng, True, back, deadline, credit)
        return self._collect(found, parent, node, max_routes)

    def _both_ways(self, pi, sigma, forbidden, deadline, credit):
        """Step functions of a forward and a backward sweep with a little memory, neither pruned by the other."""
        d = self.data
        return (self._sweep(d.forward, pi, -sigma, forbidden, self.medium, False, None, deadline, credit)[3],
                self._sweep(d.backward, pi, 0.0, forbidden, self.medium, False, None, deadline, credit)[3])

    def arc_bounds(self, pi, sigma, forbidden=frozenset(), deadline=None, credit=None):
        """For every allowed road i -> j: no route that uses it has a reduced cost below this number."""
        d = self.data
        ahead, back = self._both_ways(pi, sigma, forbidden, deadline, credit)
        H, out = d.horizon, {}
        for i, j in d.arcs:
            if (i, j) in forbidden:
                continue
            c, t = d.cost[i][j] - (credit[i][j] if credit else 0.0), d.dur[i][j]
            if i == 0:
                out[i, j] = c - sigma + _lookup(back[j], H - max(d.ready[0] + t, d.ready[j]))
            elif j == 0:
                out[i, j] = c + _lookup(ahead[i], d.due[0] - t)
            else:
                out[i, j] = c + min((rc + _lookup(back[j], H - max(s + t, d.ready[j])) for s, rc in zip(*ahead[i])),
                                    default=INF)
        return out

    # ------------------------------------------------------------------ one labelling sweep

    def _sweep(self, way, pi, start_cost, forbidden, ng, use_load, bounds, deadline, credit=None,
               remember_all=False):
        """Extend labels from the depot in one direction of time.

        way: forward or mirrored network. ng: memory sets. bounds: step functions from a sweep in the
        opposite direction, used to discard hopeless labels. remember_all: the quick, inexact variant - no
        customer twice at all, but labels are compared on the ng sets only and without their loads.
        Returns (complete routes found, parent of each label, customer of each label, step function per customer).
        The step function of customer i maps a time to the smallest reduced cost of a label at i by that time.
        """
        d = self.data
        n = d.n
        ready, due, reach = way.ready, way.due, way.reach
        level = d.level if use_load else [0] * (n + 1)
        top = d.max_level if use_load else 0
        by_load = top > 0 and not remember_all          # does dominance compare loads?
        H = d.horizon
        rows, tables, columns = [None] * (n + 1), [None] * (n + 1), top + 1 if by_load else 1
        widths = [0] + [len(ng.setup(i)[0]) for i in d.cust]
        _check_tables(widths, columns)
        for i in d.cust:
            tables[i] = np.full((1 << widths[i], columns), np.inf)
            rows[i] = list(tables[i])
        # everything the inner loop needs to know about an arc, in one tuple
        out = [[] for _ in range(n + 1)]
        home = [None] * (n + 1)
        for i, j, t, c in way.arcs:
            if ((i, j) if way is d.forward else (j, i)) in forbidden:
                continue
            if credit:
                c -= credit[i][j] if way is d.forward else credit[j][i]
            if j == 0:
                home[i] = (c, due[0] - t + TIME_TOL)
                continue
            bk, bv = bounds[j] if bounds is not None else (None, None)
            out[i].append((j, t, c - pi[j - 1], level[j], d.bit[j], ready[j], due[j] + TIME_TOL,
                           bk, bv, -RC_EPS - pi[j - 1], *reach[j],
                           ng.mask[j], *ng.setup(j), rows[j]))
        width = d.slice * (1 - 1e-9)
        t0 = ready[0]
        slices = [[] for _ in range(int((due[0] - t0) / width) + 3)]
        steps = [([], []) for _ in range(n + 1)]
        parent, node, found = [], [], []

        def extend(lab, rc, t, q, mem, arcs):
            for j, dur, cost, qj, bit, rj, dj, bk, bv, limit, rk, rm, keep, bits, cache, table in arcs:
                if mem & bit:
                    continue
                q2 = q + qj
                if q2 > top:
                    continue
                t2 = t + dur
                if t2 > dj:
                    continue
                if t2 < rj:
                    t2 = rj
                rc2 = rc + cost
                if bk is not None:
                    # both halves count the price of j, so it is added back once (inside limit)
                    k = bisect_right(bk, H - t2 + TIME_TOL)
                    if k == 0 or rc2 + bv[k - 1] >= limit:
                        continue
                mem2 = mem & keep & rm[bisect_right(rk, TIME_TOL - t2)] | bit
                idx = cache.get(mem2)
                if idx is None:
                    idx = _row(bits, cache, mem2)
                if table[idx][q2 if by_load else 0] <= rc2 + DOM_TOL:
                    continue
                if remember_all:
                    mem2 = mem | bit
                slices[int((t2 - t0) / width)].append((t2, rc2, len(node), j, mem2, q2, idx))
                parent.append(lab)
                node.append(j)

        extend(-1, start_cost, t0, 0, 0, out[0])
        kept = 0
        for labels in slices:
            if not labels:
                continue
            if deadline is not None and time.process_time() >= deadline:
                raise PricingTimeout
            labels.sort()
            for t, rc, lab, i, mem, q, idx in labels:
                if rows[i][idx][q if by_load else 0] <= rc + DOM_TOL:
                    continue                            # dominated by a finished label
                tab, sup = tables[i], _supersets(widths[i], idx)
                if by_load:
                    tab[sup, q:] = np.minimum(tab[sup, q:], rc)
                else:
                    tab[sup] = np.minimum(tab[sup], rc)
                kept += 1
                times, costs = steps[i]
                if not costs or rc < costs[-1]:
                    times.append(t)
                    costs.append(rc)
                h = home[i]
                if h is not None and t <= h[1] and rc + h[0] < -RC_EPS:
                    found.append((rc + h[0], lab))
                extend(lab, rc, t, q, mem, out[i])
            labels.clear()
        self.stats["labels" if use_load else "bound_labels"] += kept
        return found, parent, node, steps

    @staticmethod
    def _collect(found, parent, node, max_routes):
        """Best routes first, at most a few per last customer so that the new columns differ."""
        found.sort()
        out, per_last = [], {}
        quota = max(3, max_routes // 8)
        for rc, lab in found:
            last = node[lab]
            if per_last.get(last, 0) >= quota:
                continue
            per_last[last] = per_last.get(last, 0) + 1
            r = []
            while lab >= 0:
                r.append(node[lab])
                lab = parent[lab]
            out.append((rc, (0, *reversed(r), 0)))
            if len(out) >= max_routes:
                break
        return out, (found[0][0] if found else 0.0)
