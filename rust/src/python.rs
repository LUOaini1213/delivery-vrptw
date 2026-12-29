//! The layer between Python and the search: convert the arguments, call, convert the answer.
//!
//! Step functions and label trees stay on the Rust side as objects of type `Swept`; Python only passes them
//! on to the next call. What crosses the border is small: prices, memory sets, and the few routes found.

use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::network::{Arc, Customers, Direction, Network, Reach, Roads, Way};
use crate::sweep::{sweep, through_roads, Answer, Question, Stopped, Workspace};

type Arcs = Vec<(usize, usize, f64, f64)>;
type Reaches = Vec<Option<(Vec<f64>, Vec<Customers>)>>;
type Window = (Vec<f64>, Vec<f64>, Arcs, Reaches);
type Routes<'py> = Vec<(f64, Bound<'py, PyTuple>)>;

fn wrong(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn direction((ready, due, arcs, reach): Window) -> Direction {
    let arcs = arcs.into_iter().map(|(from, to, duration, cost)| Arc { from, to, duration, cost }).collect();
    let reach =
        reach.into_iter().map(|r| r.map_or_else(Reach::default, |(slack, masks)| Reach { slack, masks })).collect();
    Direction { ready, due, arcs, reach }
}

/// Closed roads and road credits, prepared once and used by several sweeps.
#[pyclass(frozen, name = "Roads")]
struct PyRoads(Roads);

#[pymethods]
impl PyRoads {
    #[new]
    #[pyo3(signature = (nodes, closed, credit=None))]
    fn new(nodes: usize, closed: Vec<(usize, usize)>, credit: Option<Vec<Vec<f64>>>) -> PyResult<Self> {
        let credit = credit.map(|rows| rows.concat());
        Roads::new(nodes, &closed, credit).map(Self).map_err(wrong)
    }
}

/// The result of one sweep.
#[pyclass(frozen)]
struct Swept(Answer);

#[pymethods]
impl Swept {
    /// Labels that were neither dominated nor hopeless.
    #[getter]
    fn kept(&self) -> usize {
        self.0.kept
    }

    /// Number of attractive routes found.
    fn __len__(&self) -> usize {
        self.0.found.len()
    }

    /// (list of (reduced cost, route), smallest reduced cost)
    fn collect<'py>(&self, py: Python<'py>, max_routes: usize) -> PyResult<(Routes<'py>, f64)> {
        let (routes, least) = self.0.collect(max_routes);
        let routes = routes.into_iter().map(|(cost, r)| Ok((cost, PyTuple::new(py, r)?))).collect::<PyResult<_>>()?;
        Ok((routes, least))
    }

    /// Step function of one node as (times, smallest reduced costs); only needed for tests.
    fn steps(&self, node: usize) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let steps = self.0.steps.get(node).ok_or_else(|| wrong("no such node"))?;
        Ok((steps.times.clone(), steps.costs.clone()))
    }
}

/// One instance, ready to be searched, with the memory that the sweeps use again and again.
#[pyclass]
struct Engine {
    net: Network,
    work: Workspace,
}

#[pymethods]
impl Engine {
    #[new]
    fn new(
        horizon: f64,
        slice: f64,
        level: Vec<u32>,
        max_level: u32,
        forward: Window,
        backward: Window,
    ) -> PyResult<Self> {
        let customers = level.len().saturating_sub(1);
        let (forward, backward) = (direction(forward), direction(backward));
        let net = Network { customers, horizon, slice, level, max_level, forward, backward };
        net.check().map_err(wrong)?;
        Ok(Self { net, work: Workspace::default() })
    }

    /// One labelling sweep. `deadline` is compared with `time.process_time()`; TimeoutError if it has passed.
    #[pyo3(signature = (backward, prices, start_cost, roads, memory, use_load, remember_all, bounds=None, deadline=None))]
    #[allow(clippy::too_many_arguments)] // the same arguments as the Python version
    fn sweep(
        &mut self,
        py: Python<'_>,
        backward: bool,
        prices: Vec<f64>,
        start_cost: f64,
        roads: &PyRoads,
        memory: Vec<Customers>,
        use_load: bool,
        remember_all: bool,
        bounds: Option<&Swept>,
        deadline: Option<f64>,
    ) -> PyResult<Swept> {
        let n = self.net.customers;
        if prices.len() != n || memory.len() != n || roads.0.nodes() != n + 1 {
            return Err(wrong(format!("prices, memory sets and roads must be for {n} customers")));
        }
        if bounds.is_some_and(|b| b.0.steps.len() != n + 1) {
            return Err(wrong("the bounds belong to another instance"));
        }
        let way = if backward { Way::Backward } else { Way::Forward };
        let bounds = bounds.map(|b| b.0.steps.as_slice());
        let question = Question {
            way,
            prices: &prices,
            start_cost,
            roads: &roads.0,
            memory: &memory,
            use_load,
            remember_all,
            bounds,
        };

        // The clock is Python's own, so that both engines stop at the same moment by the same measure.
        let clock = deadline.map(|d| Ok::<_, PyErr>((py.import("time")?.getattr("process_time")?, d))).transpose()?;
        let mut clock_error = None;
        let mut out_of_time = || {
            let Some((clock, deadline)) = &clock else { return false };
            match clock.call0().and_then(|now| now.extract::<f64>()) {
                Ok(now) => now >= *deadline,
                Err(error) => {
                    clock_error = Some(error);
                    true
                }
            }
        };
        let answer = sweep(&self.net, &mut self.work, &question, &mut out_of_time);
        match (answer, clock_error) {
            (_, Some(error)) => Err(error),
            (Err(Stopped::OutOfTime), None) => Err(PyTimeoutError::new_err("the deadline passed inside a sweep")),
            (Err(Stopped::TooLarge(why)), None) => Err(wrong(why)),
            (Ok(answer), None) => Ok(Swept(answer)),
        }
    }

    /// [(i, j, lower bound on the reduced cost of every route that uses the road i -> j)]
    fn through_roads(
        &self,
        roads: &PyRoads,
        sigma: f64,
        ahead: &Swept,
        back: &Swept,
    ) -> PyResult<Vec<(usize, usize, f64)>> {
        let nodes = self.net.customers + 1;
        if [roads.0.nodes(), ahead.0.steps.len(), back.0.steps.len()] != [nodes; 3] {
            return Err(wrong("roads and sweeps must belong to this instance"));
        }
        Ok(through_roads(&self.net, &roads.0, sigma, &ahead.0.steps, &back.0.steps))
    }
}

#[pymodule]
mod _labels {
    #[pymodule_export]
    use super::{Engine, PyRoads, Swept};

    /// Fingerprint of the Rust sources this module was built from (see scripts/build_rust.py).
    #[pymodule_export]
    const SOURCE: &str = match option_env!("VRPTW_LABELS_SOURCE") {
        Some(hash) => hash,
        None => "unknown",
    };

    #[pymodule_export]
    const MAX_CUSTOMERS: usize = crate::network::MAX_CUSTOMERS;
    #[pymodule_export]
    const MAX_LEVELS: u32 = crate::network::MAX_LEVELS;
    #[pymodule_export]
    const MAX_OTHERS: u32 = crate::sweep::MAX_OTHERS;
    #[pymodule_export]
    const MAX_CELLS: u64 = crate::sweep::MAX_CELLS;
}
