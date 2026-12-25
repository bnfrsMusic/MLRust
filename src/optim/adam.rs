use crate::backend::Backend;
use crate::graph::GRAPH;
use crate::optim::Optimizer;
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Adam
// ---------------------------------------------------------------------------

/// Adam optimiser (Kingma & Ba, 2014) with PyTorch's default
/// hyper-parameters: β1 = 0.9, β2 = 0.999, ε = 1e-8.
///
/// Per-parameter update rule, with `t` the global step counter:
///
/// ```text
/// m <- β1*m + (1-β1)*g
/// v <- β2*v + (1-β2)*g²
/// m̂ <- m / (1 - β1ᵗ)
/// v̂ <- v / (1 - β2ᵗ)
/// θ <- θ - η * m̂ / (√v̂ + ε)
/// ```
///
/// The moment buffers and the step counter are keyed by the *position* of
/// each parameter in the `params` slice (see the [`optim`](crate::optim)
/// module docs) — tensor ids are remapped by `Network::end_iter()` and are
/// not stable.
///
/// How to use:
/// ```rust,ignore
/// let mut opt = Adam::new(1e-3);
/// // inside training loop:
/// opt.zero_grad(&net.parameters());
/// loss.backward();
/// opt.step(&net.parameters());
/// ```
pub struct Adam {
    /// Learning rate η.
    pub learning_rate: f32,
    /// Exponential decay rate for the first moment β1 (default 0.9).
    pub beta1: f32,
    /// Exponential decay rate for the second moment β2 (default 0.999).
    pub beta2: f32,
    /// Numerical-stability constant ε (default 1e-8).
    pub eps: f32,
    /// Global step counter `t`, incremented once per [`Optimizer::step`]
    /// call (used for the bias corrections).
    t: u64,
    /// First-moment buffers m, indexed by parameter position in the
    /// `params` slice.  Lazily (re)allocated to match each parameter's size.
    m: Vec<Vec<f32>>,
    /// Second-moment buffers v, indexed by parameter position.
    v: Vec<Vec<f32>>,
}

impl Adam {
    /// Adam with PyTorch's default hyper-parameters (β1 = 0.9,
    /// β2 = 0.999, ε = 1e-8).
    pub fn new(learning_rate: f32) -> Self {
        Self::with_params(learning_rate, 0.9, 0.999, 1e-8)
    }

    /// Adam with explicit hyper-parameters.
    pub fn with_params(learning_rate: f32, beta1: f32, beta2: f32, eps: f32) -> Self {
        Self {
            learning_rate,
            beta1,
            beta2,
            eps,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }
}

impl<B: Backend> Optimizer<B> for Adam {
    /// Apply one Adam update to every parameter that has a gradient.
    fn step(&mut self, params: &[&Tensor<B>]) {
        let lr = self.learning_rate;
        let (b1, b2, eps) = (self.beta1, self.beta2, self.eps);

        // One global step per step() call, then bias corrections.
        self.t += 1;
        let t = self.t as f32;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);

        // Resize the moment state to the current parameter count.
        if self.m.len() != params.len() {
            self.m.resize(params.len(), Vec::new());
            self.v.resize(params.len(), Vec::new());
        }

        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            for (i, param) in params.iter().enumerate() {
                // Clone grad first to avoid double-borrowing the arena.
                let grad = match gr.storage[param.id.0].grad.clone() {
                    Some(g) => g,
                    None => continue,
                };

                // Moment buffers for this position; (re)allocate them when
                // the parameter's size changed.
                let mut mi = std::mem::take(&mut self.m[i]);
                let mut vi = std::mem::take(&mut self.v[i]);
                if mi.len() != grad.len() || vi.len() != grad.len() {
                    mi = vec![0.0; grad.len()];
                    vi = vec![0.0; grad.len()];
                }

                let data = &mut gr.storage[param.id.0].data;
                for (((w, m), v), &g) in data
                    .iter_mut()
                    .zip(mi.iter_mut())
                    .zip(vi.iter_mut())
                    .zip(grad.iter())
                {
                    // First and second moment updates.
                    *m = b1 * *m + (1.0 - b1) * g;
                    *v = b2 * *v + (1.0 - b2) * g * g;

                    // Bias-corrected step: θ <- θ - η * m̂ / (√v̂ + ε)
                    let m_hat = *m / bc1;
                    let v_hat = *v / bc2;
                    *w -= lr * m_hat / (v_hat.sqrt() + eps);
                }

                self.m[i] = mi;
                self.v[i] = vi;
            }
        });
    }
}