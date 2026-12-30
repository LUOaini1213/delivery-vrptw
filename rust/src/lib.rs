//! The label search of the column generation: find the routes whose reduced cost is negative.
//!
//! This is the one step of the Python package `vrptw` that takes most of the time, written again in Rust.
//! It makes the same decisions in the same order as `_sweep` in `vrptw/pricing.py`, down to the order of
//! the floating-point operations, so both give bit-for-bit the same answer. The method is explained there.
//!
//! * [`network`]: the numbers of one instance, read forwards and backwards in time; which roads are closed.
//! * [`sweep`]: the search itself. No Python in there; `cargo test` runs without it.
//! * `python`: the thin layer that turns Python values into the types above (only with the feature `python`).

pub mod network;
#[cfg(feature = "python")]
mod python;
pub mod sweep;

#[cfg(test)]
mod tests;
