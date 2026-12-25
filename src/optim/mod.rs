//! Optimizers — parameter update rules for training.
//!
//! Every optimizer implements [`Optimizer`]:
//!
//! ```rust,ignore
//! let mut opt = Sgd::with_momentum(0.01, 0.9);
//! // inside training loop:
//! opt.zero_grad(&net.parameters());
//! loss.backward();
//! opt.step(&net.parameters());
//! ```
//!
//! Available optimizers: [`Sgd`] (with optional heavy-ball momentum) and
//! [`Adam`].
//!
//! # State is keyed by position, not by TensorId
//!
//! [`Network::end_iter`](crate::nn::Network::end_iter) compacts the compute
//! arena every training iteration and remaps every parameter tensor to a
//! *new* id.  Optimizer state (momentum velocities, Adam moments, ...)
//! therefore must NOT be keyed by tensor id: ids are not stable across
//! iterations.  All optimizers in this module key their state by the
//! *position* of a parameter in the `params` slice handed to
//! [`Optimizer::step`] — stable for as long as the same parameter list is
//! passed in the same order.

pub mod adam;
pub mod sgd;

pub use adam::Adam;
pub use sgd::Sgd;

use crate::backend::Backend;
use crate::graph::GRAPH;
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// The trait every optimizer implements.
// ---------------------------------------------------------------------------
pub trait Optimizer<B: Backend> {
    /// Apply one parameter update using the gradients accumulated in the
    /// arena.  Call after `loss.backward()` and before `net.end_iter()`.
    ///
    /// Takes `&mut self`: optimizers keep per-parameter state (momentum
    /// velocities, Adam moments, step counters) that must survive across
    /// iterations.  That state is indexed by the *position* of each
    /// parameter in `params`, never by tensor id (see the module docs).
    fn step(&mut self, params: &[&Tensor<B>]);

    /// Clear the accumulated gradients of `params` (sets each `grad` slot
    /// to `None`).  Call at the start of every training iteration to
    /// prevent gradients accumulating across iterations.
    fn zero_grad(&self, params: &[&Tensor<B>]) {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            for param in params {
                gr.storage[param.id.0].grad = None;
            }
        });
    }
}