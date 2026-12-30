//! What does not change during a search: the instance, and which roads may be used at what extra credit.

/// Slack when a time is compared with the end of a time window.
pub const TIME_TOL: f64 = 1e-9;

/// Sets of customers are stored as bits: bit `j - 1` stands for customer `j`. 128 bits, so 128 customers.
pub type Customers = u128;
pub const MAX_CUSTOMERS: usize = 128;

/// Finer grading of the loads is refused, as in `vrptw/pricing.py`. Two loads below this can be added without
/// leaving the range of `u32`.
pub const MAX_LEVELS: u32 = 1 << 20;

pub fn bit(customer: usize) -> Customers {
    1 << (customer - 1)
}

/// A road from one node to another. `duration` = service at the start plus the drive.
#[derive(Clone, Copy, Debug)]
pub struct Arc {
    pub from: usize,
    pub to: usize,
    pub duration: f64,
    pub cost: f64,
}

/// Which customers can still be reached in time from one place.
///
/// `slack[k]` is increasing; starting service at time `t`, exactly the customers in `masks[k]` can still be
/// reached, where `k` is the number of entries with `slack <= -t`. So `masks` has one entry more.
#[derive(Clone, Debug, Default)]
pub struct Reach {
    pub slack: Vec<f64>,
    pub masks: Vec<Customers>,
}

impl Reach {
    pub fn at(&self, time: f64) -> Customers {
        self.masks[count_up_to(&self.slack, TIME_TOL - time)]
    }
}

/// How many entries of an increasing list are at most `x` (Python: `bisect_right`).
pub fn count_up_to(sorted: &[f64], x: f64) -> usize {
    sorted.partition_point(|&v| v <= x)
}

/// The network read in one direction of time. Node 0 is the depot; `arcs` are sorted by where they end
/// within each start.
#[derive(Clone, Debug)]
pub struct Direction {
    pub ready: Vec<f64>,
    pub due: Vec<f64>,
    pub arcs: Vec<Arc>,
    /// One entry per node; the one of the depot is empty and never used.
    pub reach: Vec<Reach>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    Forward,
    /// Time runs backwards: every road is travelled from its end to its start.
    Backward,
}

/// The unchanging numbers of one instance.
#[derive(Clone, Debug)]
pub struct Network {
    pub customers: usize,
    /// Closing time of the depot; a time `t` read backwards is `horizon - t`.
    pub horizon: f64,
    /// Shortest time between the starts of service at two customers. Labels are handled in time slices no
    /// longer than this, so a label can only create labels of later slices.
    pub slice: f64,
    /// Loads are whole numbers of a common unit; `max_level` is the vehicle's capacity (0: it cannot bind).
    pub level: Vec<u32>,
    pub max_level: u32,
    pub forward: Direction,
    pub backward: Direction,
}

impl Network {
    pub fn direction(&self, way: Way) -> &Direction {
        match way {
            Way::Forward => &self.forward,
            Way::Backward => &self.backward,
        }
    }

    /// Everything the search relies on when it uses node numbers as positions in lists.
    pub fn check(&self) -> Result<(), String> {
        let nodes = self.customers + 1;
        if self.customers == 0 || self.customers > MAX_CUSTOMERS {
            return Err(format!("the Rust engine handles 1 to {MAX_CUSTOMERS} customers, not {}", self.customers));
        }
        if !(self.slice > 0.0 && self.slice.is_finite() && self.horizon.is_finite()) {
            return Err("the time slice must be positive and the horizon finite".into());
        }
        if self.level.len() != nodes {
            return Err("one load level per node is needed".into());
        }
        if self.max_level >= MAX_LEVELS || self.level.iter().any(|&l| l > self.max_level) {
            return Err(format!("loads must be at most the capacity, and that below {MAX_LEVELS} levels"));
        }
        for way in [&self.forward, &self.backward] {
            let lists = [way.ready.len(), way.due.len(), way.reach.len()];
            if lists != [nodes; 3] {
                return Err(format!("expected {nodes} windows and reach lists, got {lists:?}"));
            }
            if way.arcs.iter().any(|a| a.from >= nodes || a.to >= nodes || a.from == a.to) {
                return Err("an arc leads to a node that does not exist".into());
            }
            if way.reach.iter().skip(1).any(|r| r.masks.len() != r.slack.len() + 1) {
                return Err("a reach list needs one mask more than thresholds".into());
            }
        }
        Ok(())
    }
}

/// Closed roads, and credits that are taken off the cost of a road. Always indexed as driven (forwards).
#[derive(Clone, Debug)]
pub struct Roads {
    nodes: usize,
    closed: Vec<bool>,
    credit: Option<Vec<f64>>,
}

impl Roads {
    pub fn new(nodes: usize, closed: &[(usize, usize)], credit: Option<Vec<f64>>) -> Result<Self, String> {
        let mut table = vec![false; nodes * nodes];
        for &(i, j) in closed {
            if i >= nodes || j >= nodes {
                return Err(format!("closed road ({i}, {j}) is not in the network"));
            }
            table[i * nodes + j] = true;
        }
        if credit.as_ref().is_some_and(|c| c.len() != nodes * nodes) {
            return Err("one credit per pair of nodes is needed".into());
        }
        Ok(Self { nodes, closed: table, credit })
    }

    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Cost of an arc after its credit, or None if the road is closed.
    pub fn cost(&self, arc: &Arc, way: Way) -> Option<f64> {
        let (i, j) = match way {
            Way::Forward => (arc.from, arc.to),
            Way::Backward => (arc.to, arc.from),
        };
        let at = i * self.nodes + j;
        if self.closed[at] {
            return None;
        }
        Some(match &self.credit {
            Some(credit) => arc.cost - credit[at],
            None => arc.cost,
        })
    }
}
