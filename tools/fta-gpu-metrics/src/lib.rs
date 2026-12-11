//! fta-gpu-metrics: hardware GPU metrics for fta-prof.
pub mod ffi;
pub mod host;
pub use host::{estimate_passes, list_metrics, supported_chips, validate_metrics, MetricType};
