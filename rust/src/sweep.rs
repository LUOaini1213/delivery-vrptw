//! One labelling sweep: extend partial routes from the depot through time, throw away the hopeless ones.
//!
//! A label is a partial route that ends at some customer. It is thrown away when a finished label at the same
//! customer is no later, no fuller, no dearer and forbids no additional customer; or when even the most
//! optimistic way home cannot make its reduced cost negative.

use crate::network::{bit, count_up_to, Customers, Network, Reach, Roads, Way, TIME_TOL};

/// Labels this close in reduced cost count as equal.
pub const DOM_TOL: f64 = 1e-10;
/// A route must have a reduced cost below `-RC_EPS` to count as attractive.
pub const RC_EPS: f64 = 1e-6;
/// How many customers one customer can remember besides itself; the same limit as in `vrptw/pricing.py`.
pub const MAX_OTHERS: u32 = 15;
/// Most numbers in the tables of all customers together (512 MiB); the same limit as in `vrptw/pricing.py`.
pub const MAX_CELLS: u64 = 1 << 26;

/// Smallest reduced cost of any label at one customer by a given time: a falling step function.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Steps {
    pub times: Vec<f64>,
    pub costs: Vec<f64>,
}

impl Steps {
    pub fn at(&self, time: f64) -> f64 {
        match count_up_to(&self.times, time + TIME_TOL) {
            0 => f64::INFINITY,
            k => self.costs[k - 1],
        }
    }
}

/// One search. Borrowed data only: nothing is copied from the instance or from the earlier sweep.
pub struct Question<'a> {
    pub way: Way,
    /// Price of each customer (customer 1 first) and the reduced cost before the first stop.
    pub prices: &'a [f64],
    pub start_cost: f64,
    pub roads: &'a Roads,
    /// Whom each customer can remember, itself included (customer 1 first).
    pub memory: &'a [Customers],
    /// Count loads? Sweeps that only supply bounds do not.
    pub use_load: bool,
    /// The quick, inexact variant: no customer twice at all, but labels are compared without their loads.
    pub remember_all: bool,
    /// Result of a sweep in the opposite direction; labels that it proves hopeless are dropped at once.
    pub bounds: Option<&'a [Steps]>,
}

/// All labels ever created, as links to where they came from: enough to read a route backwards.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    parent: Vec<Option<u32>>,
    customer: Vec<u8>,
}

impl Tree {
    fn add(&mut self, parent: Option<u32>, customer: usize) -> u32 {
        let id = self.customer.len() as u32;
        self.parent.push(parent);
        self.customer.push((customer - 1) as u8);
        id
    }

    fn last_customer(&self, label: u32) -> usize {
        self.customer[label as usize] as usize + 1
    }

    /// The whole route of a label, from the depot back to the depot.
    fn route(&self, label: u32) -> Vec<usize> {
        let mut route = vec![0];
        let mut next = Some(label);
        while let Some(l) = next {
            route.push(self.last_customer(l));
            next = self.parent[l as usize];
        }
        route.push(0);
        route.reverse();
        route
    }
}

#[derive(Clone, Debug)]
pub struct Answer {
    /// Attractive complete routes: reduced cost and last label.
    pub found: Vec<(f64, u32)>,
    pub tree: Tree,
    /// One step function per node (the depot's stays empty).
    pub steps: Vec<Steps>,
    /// Labels that were neither dominated nor hopeless.
    pub kept: usize,
}

impl Answer {
    /// Best routes first, only a few per last customer so that the new columns differ; and the smallest
    /// reduced cost (0 if no route is attractive).
    pub fn collect(&self, max_routes: usize) -> (Vec<(f64, Vec<usize>)>, f64) {
        let mut found = self.found.clone();
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let least = found.first().map_or(0.0, |f| f.0);
        let quota = 3.max(max_routes / 8);
        let mut per_last = vec![0; self.steps.len()];
        let mut routes = Vec::new();
        for (cost, label) in found {
            let used = &mut per_last[self.tree.last_customer(label)];
            if *used >= quota {
                continue;
            }
            *used += 1;
            routes.push((cost, self.tree.route(label)));
            if routes.len() >= max_routes {
                break;
            }
        }
        (routes, least)
    }
}

/// Why a sweep gave no answer; nothing can be concluded from it.
#[derive(Debug, PartialEq, Eq)]
pub enum Stopped {
    OutOfTime,
    /// The tables would be too large. Noticed before any memory was asked for.
    TooLarge(String),
}

/// A partial route waiting for its time slice.
#[derive(Clone, Copy, Debug)]
struct Label {
    time: f64,
    cost: f64,
    visited: Customers,
    id: u32,
    load: u32,
    /// Position of the remembered set in the table of `customer`.
    row: u32,
    customer: u8,
}

/// Smallest reduced cost seen so far at one customer, for every remembered set and every load.
///
/// Row = remembered set, column = load. An entry holds the best label that remembers no more and carries no
/// more, so one look answers "is this label dominated?". Entries only fall from left to right.
#[derive(Default)]
struct Table {
    cost: Vec<f64>,
    columns: usize,
    rows: usize,
    /// Rows that were written to. Wiping only these keeps the table ready for the next sweep.
    used: Vec<u32>,
}

impl Table {
    fn resize(&mut self, rows: usize, columns: usize) {
        debug_assert!(self.used.is_empty());
        (self.rows, self.columns) = (rows, columns);
        if self.cost.len() < rows * columns {
            self.cost.resize(rows * columns, f64::INFINITY);
        }
    }

    fn get(&self, row: u32, column: u32) -> f64 {
        self.cost[row as usize * self.columns + column as usize]
    }

    /// Enter a finished label: it speaks for every row that remembers at least as much, from its load on.
    fn enter(&mut self, row: u32, column: u32, cost: f64) {
        let mut next = row as usize;
        while next < self.rows {
            let cells = &mut self.cost[next * self.columns..][..self.columns];
            if cells[self.columns - 1] == f64::INFINITY {
                self.used.push(next as u32);
            }
            // entries fall from left to right: once one is as good, all that follow are
            for cell in cells[column as usize..].iter_mut().take_while(|cell| **cell > cost) {
                *cell = cost;
            }
            next = (next + 1) | row as usize; // the next larger number that contains all bits of `row`
        }
    }

    fn wipe(&mut self) {
        for row in self.used.drain(..) {
            self.cost[row as usize * self.columns..][..self.columns].fill(f64::INFINITY);
        }
    }
}

/// Memory that is used again from one sweep to the next instead of being asked for every time.
#[derive(Default)]
pub struct Workspace {
    tables: Vec<Table>,
    slices: Vec<Vec<Label>>,
}

impl Workspace {
    /// Numbers held in the tables of all customers (for the tests).
    #[cfg(test)]
    pub fn table_cells(&self) -> usize {
        self.tables.iter().map(|t| t.cost.len()).sum()
    }

    /// Wipe what a sweep left behind, also after it was cut short.
    fn wipe(&mut self) {
        self.tables.iter_mut().for_each(Table::wipe);
        self.slices.iter_mut().for_each(Vec::clear);
    }
}

/// Everything about arriving at one customer.
struct Stop<'a> {
    ready: f64,
    latest: f64,
    level: u32,
    bit: Customers,
    reach: &'a Reach,
    keep: Customers,
    /// The remembered customers other than itself; the k-th one is bit k of the row number.
    others: Vec<Customers>,
    home: Option<&'a Steps>,
    /// Labels that end up at or above this together with the best way home are hopeless.
    limit: f64,
}

impl Stop<'_> {
    fn row(&self, memory: Customers) -> u32 {
        self.others.iter().enumerate().fold(0, |row, (k, &b)| row | u32::from(memory & b != 0) << k)
    }
}

/// A road out of a node: where to, how long, and the cost minus the price of the customer there.
#[derive(Clone, Copy)]
struct Hop {
    to: usize,
    duration: f64,
    cost: f64,
}

/// The way back to the depot from a customer: cost, and the latest start of service that still makes it.
#[derive(Clone, Copy)]
struct Home {
    cost: f64,
    latest: f64,
}

struct Search<'a> {
    question: &'a Question<'a>,
    stops: Vec<Stop<'a>>,
    hops: Vec<Vec<Hop>>,
    homes: Vec<Option<Home>>,
    horizon: f64,
    opening: f64,
    slice: f64,
    max_level: u32,
    /// Does dominance compare loads?
    by_load: bool,
}

/// Refuse a question whose tables would not fit.
fn check_size(question: &Question, columns: u64) -> Result<(), Stopped> {
    let others = |(k, set): (usize, &Customers)| (set & !bit(k + 1)).count_ones();
    let most = question.memory.iter().enumerate().map(others).max().unwrap_or(0);
    if most > MAX_OTHERS {
        return Err(Stopped::TooLarge(format!("a customer can remember at most {MAX_OTHERS} others, not {most}")));
    }
    let cells = columns * question.memory.iter().enumerate().map(others).map(|w| 1u64 << w).sum::<u64>();
    if cells > MAX_CELLS {
        return Err(Stopped::TooLarge(format!(
            "the search tables would need {cells} numbers, at most {MAX_CELLS} are allowed"
        )));
    }
    Ok(())
}

/// Run one sweep. `out_of_time` is asked once per time slice.
pub fn sweep(
    net: &Network,
    work: &mut Workspace,
    question: &Question,
    out_of_time: &mut dyn FnMut() -> bool,
) -> Result<Answer, Stopped> {
    let search = Search::new(net, question);
    check_size(question, search.columns() as u64)?;
    let answer = search.run(work, out_of_time);
    work.wipe();
    answer
}

impl<'a> Search<'a> {
    fn new(net: &'a Network, question: &'a Question<'a>) -> Self {
        let way = net.direction(question.way);
        let nodes = net.customers + 1;
        let max_level = if question.use_load { net.max_level } else { 0 };
        let stops = (1..nodes)
            .map(|j| {
                let others = question.memory[j - 1] & !bit(j);
                Stop {
                    ready: way.ready[j],
                    latest: way.due[j] + TIME_TOL,
                    level: if question.use_load { net.level[j] } else { 0 },
                    bit: bit(j),
                    reach: &way.reach[j],
                    keep: question.memory[j - 1],
                    others: (0..128).map(|p| 1 << p).filter(|b| others & b != 0).collect(),
                    home: question.bounds.map(|b| &b[j]),
                    // both halves count the price of j, so it is added back once
                    limit: -RC_EPS - question.prices[j - 1],
                }
            })
            .collect();
        let mut hops = vec![Vec::new(); nodes];
        let mut homes = vec![None; nodes];
        for arc in &way.arcs {
            let Some(cost) = question.roads.cost(arc, question.way) else { continue };
            if arc.to == 0 {
                homes[arc.from] = Some(Home { cost, latest: way.due[0] - arc.duration + TIME_TOL });
            } else {
                let cost = cost - question.prices[arc.to - 1];
                hops[arc.from].push(Hop { to: arc.to, duration: arc.duration, cost });
            }
        }
        Self {
            question,
            stops,
            hops,
            homes,
            horizon: net.horizon,
            opening: way.ready[0],
            slice: net.slice * (1.0 - 1e-9),
            max_level,
            by_load: max_level > 0 && !question.remember_all,
        }
    }

    fn slice_of(&self, time: f64) -> usize {
        ((time - self.opening) / self.slice) as usize
    }

    fn columns(&self) -> usize {
        if self.by_load {
            self.max_level as usize + 1
        } else {
            1
        }
    }

    fn run(&self, work: &mut Workspace, out_of_time: &mut dyn FnMut() -> bool) -> Result<Answer, Stopped> {
        let nodes = self.stops.len() + 1;
        let columns = self.columns();
        work.tables.resize_with(nodes, Table::default);
        for (table, stop) in work.tables[1..].iter_mut().zip(&self.stops) {
            table.resize(1 << stop.others.len(), columns);
        }
        let closing = self.stops.iter().map(|s| s.latest).fold(self.opening, f64::max);
        let slices = self.slice_of(closing) + 2;
        if work.slices.len() < slices {
            work.slices.resize_with(slices, Vec::new);
        }
        let mut answer =
            Answer { found: Vec::new(), tree: Tree::default(), steps: vec![Steps::default(); nodes], kept: 0 };

        let start = Label {
            time: self.opening,
            cost: self.question.start_cost,
            visited: 0,
            id: 0,
            load: 0,
            row: 0,
            customer: 0,
        };
        self.extend(&start, None, 0, work, &mut answer.tree);
        for s in 0..slices {
            if work.slices[s].is_empty() {
                continue;
            }
            if out_of_time() {
                return Err(Stopped::OutOfTime);
            }
            // Take the slice out of the workspace: while its labels are read, new ones are written to later
            // slices. It is put back empty afterwards, so its memory is used again.
            let mut labels = std::mem::take(&mut work.slices[s]);
            labels.sort_unstable_by(|a, b| {
                a.time.total_cmp(&b.time).then(a.cost.total_cmp(&b.cost)).then(a.id.cmp(&b.id))
            });
            for label in &labels {
                let node = label.customer as usize;
                let column = if self.by_load { label.load } else { 0 };
                let table = &mut work.tables[node];
                if table.get(label.row, column) <= label.cost + DOM_TOL {
                    continue; // dominated by a finished label
                }
                table.enter(label.row, column, label.cost);
                answer.kept += 1;
                let steps = &mut answer.steps[node];
                if steps.costs.last().is_none_or(|&best| label.cost < best) {
                    steps.times.push(label.time);
                    steps.costs.push(label.cost);
                }
                if let Some(home) = self.homes[node] {
                    let cost = label.cost + home.cost;
                    if label.time <= home.latest && cost < -RC_EPS {
                        answer.found.push((cost, label.id));
                    }
                }
                self.extend(label, Some(label.id), node, work, &mut answer.tree);
            }
            labels.clear();
            work.slices[s] = labels;
        }
        Ok(answer)
    }

    /// Drive on from a label to every customer that is allowed and still worth it.
    fn extend(&self, label: &Label, parent: Option<u32>, node: usize, work: &mut Workspace, tree: &mut Tree) {
        for hop in &self.hops[node] {
            let stop = &self.stops[hop.to - 1];
            if label.visited & stop.bit != 0 {
                continue;
            }
            let load = label.load + stop.level;
            if load > self.max_level {
                continue;
            }
            let arrival = label.time + hop.duration;
            if arrival > stop.latest {
                continue;
            }
            let time = if arrival < stop.ready { stop.ready } else { arrival };
            let cost = label.cost + hop.cost;
            if let Some(home) = stop.home {
                if cost + home.at(self.horizon - time) >= stop.limit {
                    continue;
                }
            }
            let mut visited = label.visited & stop.keep & stop.reach.at(time) | stop.bit;
            let row = stop.row(visited);
            let column = if self.by_load { load } else { 0 };
            if work.tables[hop.to].get(row, column) <= cost + DOM_TOL {
                continue;
            }
            if self.question.remember_all {
                visited = label.visited | stop.bit;
            }
            let id = tree.add(parent, hop.to);
            let slice = self.slice_of(time);
            work.slices[slice].push(Label { time, cost, visited, id, load, row, customer: hop.to as u8 });
        }
    }
}

/// For every open road: no route that uses it has a reduced cost below this number.
///
/// `ahead` and `back` are the step functions of a forward and a backward sweep made without bounds.
pub fn through_roads(
    net: &Network,
    roads: &Roads,
    sigma: f64,
    ahead: &[Steps],
    back: &[Steps],
) -> Vec<(usize, usize, f64)> {
    let way = &net.forward;
    let mut out = Vec::with_capacity(way.arcs.len());
    for arc in &way.arcs {
        let Some(cost) = roads.cost(arc, Way::Forward) else { continue };
        let (i, j, t) = (arc.from, arc.to, arc.duration);
        let onward = |start: f64| back[j].at(net.horizon - (start + t).max(way.ready[j]));
        let least = if i == 0 {
            cost - sigma + onward(way.ready[0])
        } else if j == 0 {
            cost + ahead[i].at(way.due[0] - t)
        } else {
            let pairs = ahead[i].times.iter().zip(&ahead[i].costs);
            cost + pairs.map(|(&start, &rc)| rc + onward(start)).fold(f64::INFINITY, f64::min)
        };
        out.push((i, j, least));
    }
    out
}

#[cfg(test)]
mod table_tests {
    use super::Table;

    #[test]
    fn an_entry_speaks_for_larger_memories_and_heavier_loads_only() {
        let mut t = Table::default();
        t.resize(8, 4);
        t.enter(0b010, 1, 5.0);
        for row in 0..8 {
            for load in 0..4 {
                let covered = row & 0b010 != 0 && load >= 1;
                assert_eq!(t.get(row, load), if covered { 5.0 } else { f64::INFINITY }, "row {row}, load {load}");
            }
        }
    }

    #[test]
    fn a_better_entry_replaces_and_a_worse_one_does_not() {
        let mut t = Table::default();
        t.resize(2, 4);
        t.enter(0, 2, 5.0);
        t.enter(0, 0, 7.0);
        assert_eq!((0..4).map(|q| t.get(1, q)).collect::<Vec<_>>(), [7.0, 7.0, 5.0, 5.0]);
        t.enter(1, 1, 3.0);
        assert_eq!((0..4).map(|q| t.get(1, q)).collect::<Vec<_>>(), [7.0, 3.0, 3.0, 3.0]);
        assert_eq!((0..4).map(|q| t.get(0, q)).collect::<Vec<_>>(), [7.0, 7.0, 5.0, 5.0]);
    }

    #[test]
    fn a_wiped_table_can_take_another_shape() {
        let mut t = Table::default();
        t.resize(4, 3);
        t.enter(0, 2, 1.0);
        t.wipe();
        t.resize(2, 5);
        assert!((0..2).all(|row| (0..5).all(|q| t.get(row, q) == f64::INFINITY)));
        t.enter(0, 4, 1.0);
        t.wipe();
        t.resize(8, 2);
        assert!((0..8).all(|row| (0..2).all(|q| t.get(row, q) == f64::INFINITY)));
    }
}
