//! # MLRust
//!
//! A small, memory-safe machine learning library in pure Rust, designed to
//! be as easy to pick up as possible.  If you can write a PyTorch training
//! loop, you can write an MLRust one — the API mirrors the familiar
//! *forward → loss → `backward()` → optimizer step* shape.
//!
//! ## Quick start
//!
//! Train a tiny network to fit `y = 2x + 1`:
//!
//! ```
//! use mlrust::prelude::*;
//!
//! manual_seed(0); // reproducible runs
//!
//! let mut net = Network::<Cpu>::new()
//!     .add_layer(1, 8, Activation::Tanh)
//!     .add_layer(8, 1, Activation::Linear);
//! let mut opt = Sgd::new(0.05);
//!
//! for _ in 0..400 {
//!     opt.zero_grad(&net.parameters());
//!     let x    = Tensor::from_vec(vec![0.5], vec![1]);
//!     let y    = Tensor::from_vec(vec![2.0], vec![1]);
//!     let pred = net.forward(&x);
//!     let loss = Loss::Mse.compute(&pred, &y);
//!     loss.backward();
//!     opt.step(&net.parameters());
//!     net.end_iter(); // compact the arena between iterations
//! }
//!
//! // Inference without building graph history:
//! let pred = no_grad(|| net.forward(&Tensor::from_vec(vec![0.5], vec![1])).item());
//! assert!((pred - 2.0).abs() < 0.3);
//! ```
//!
//! ## Core concepts
//!
//! * [`Tensor`] — the only type you touch.  It is a lightweight handle into
//!   a thread-local compute-graph arena; every operation records itself so
//!   [`Tensor::backward`] can run reverse-mode autodiff.
//! * [`Network`] — a sequential stack of [`Linear`] layers with an
//!   [`Activation`] each.  Forward accepts single samples (`[in]`) or
//!   mini-batches (`[batch, in]`).
//! * [`Loss`] — MSE, BCE and cross-entropy (on softmax outputs with one-hot
//!   targets).
//! * Optimizers — see [`optim`].  Call `zero_grad` → forward → `backward` →
//!   `step` each iteration, then `net.end_iter()`.
//! * [`manual_seed`] — seed every random source on the current thread so a
//!   run is reproducible.
//! * [`no_grad`] — run inference without recording graph history.
//!
//! ## Threading
//!
//! The compute graph and the RNG are **thread-local**: one training loop per
//! thread, no locks, no `Send`/`Sync` requirements on [`Tensor`].  Seed and
//! use the library from each thread that creates tensors.
//!
//! ## Backends
//!
//! All compute goes through the [`Backend`] trait; [`Cpu`] (ndarray-based)
//! ships in the box.  Implement [`Backend`] to add your own.

pub mod backend;
pub mod graph;
pub mod random;
pub mod tensor;
pub mod nn;
pub mod optim;
pub mod prelude;

// Re-export the main types at the crate root for convenience
// (`use mlrust::Tensor`), in addition to the module paths and the prelude.
pub use crate::backend::{Backend, Cpu};
pub use crate::nn::{Activation, Linear, Loss, Network};
pub use crate::optim::{Adam, Sgd};
pub use crate::tensor::Tensor;

use crate::graph::GRAPH;

/// Seed every random source in the library on the current thread
/// (weight initialization, [`Tensor::randn`], ...).
///
/// After calling this, a training run built from the same code and data is
/// reproducible. The RNG is thread-local, so seed each thread that creates
/// random tensors. Without a call to `manual_seed`, the RNG is seeded from
/// system entropy (different results every run, like most frameworks).
pub fn manual_seed(seed: u64) {
    random::seed(seed);
}

/// Run `f` without recording compute-graph history — use it for inference,
/// evaluation, and any other code that should not build a backward graph.
///
/// Tensors allocated inside the closure are cheap and transient: when the
/// closure returns, every tensor allocated inside it is dropped from the
/// arena. **Return extracted values (`f32`, `Vec<f32>`, ...) from the
/// closure, not `Tensor` handles** — handles created inside are invalidated
/// on exit (using one afterwards panics loudly). Create parameters and any
/// long-lived tensors *outside* the `no_grad` region.
///
/// Nested calls are allowed; only the outermost region truncates.
///
/// ```rust,ignore
/// let probs = no_grad(|| {
///     let logits = net.forward(&x);
///     logits.softmax().data()   // extract values inside the closure
/// });
/// ```
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Guard {
        mark: usize,
        prev: bool,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            GRAPH.with(|g| g.borrow_mut().end_no_grad(self.mark, self.prev));
        }
    }

    let (mark, prev) = GRAPH.with(|g| g.borrow_mut().begin_no_grad());
    let _guard = Guard { mark, prev };
    f()
}