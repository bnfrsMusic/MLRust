// ---------------------------------------------------------------------------
// Thread-local RNG with optional seeding.
//
// Every random draw in the library (Tensor::randn, Linear weight init, ...)
// goes through here, so calling `mlrust::manual_seed(42)` makes a training
// run fully reproducible on this thread.  By default the RNG is seeded from
// entropy, matching the behavior of most frameworks.
// ---------------------------------------------------------------------------

use std::cell::RefCell;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

thread_local! {
    static RNG: RefCell<StdRng> = RefCell::new(StdRng::from_entropy());
}

/// Re-seed the thread-local RNG. Subsequent random draws are deterministic.
pub(crate) fn seed(seed: u64) {
    RNG.with(|cell| {
        *cell.borrow_mut() = StdRng::seed_from_u64(seed);
    });
}

/// Draw `n` standard-normal samples (f32) from the thread-local RNG
/// via the Box-Muller transform (two uniforms -> two normals per iteration).
pub(crate) fn normal(n: usize) -> Vec<f32> {
    RNG.with(|cell| {
        let mut rng = cell.borrow_mut();
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            // clamp away 0.0 so ln() is finite
            let u1: f32 = rng.gen::<f32>().max(f32::MIN_POSITIVE);
            let u2: f32 = rng.gen::<f32>();
            let radius = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            out.push(radius * theta.cos());
            if out.len() < n {
                out.push(radius * theta.sin());
            }
        }
        out
    })
}