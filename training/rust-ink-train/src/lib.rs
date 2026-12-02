//! Training of the Studio ink model in Rust: see `README.md` beside this crate and
//! `docs/results.md` at the repository root.
pub mod augment;
pub mod data;
pub mod defects;
pub mod eval;
pub mod loss;
pub mod model;
pub mod optim;
pub mod precision;
pub mod reader_rows;
pub mod train;
