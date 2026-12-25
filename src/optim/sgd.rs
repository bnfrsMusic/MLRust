use crate::backend::Backend;
use crate::graph::GRAPH;
use crate::optim::Optimizer;
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// SGD (+ heavy-ball momentum)
// ---------------------------------------------------------------------------

/// Stochastic Gradient Descent optimiser, with optional heavy-ball momentum.
///
/// Without momentum ([`Sgd::new`], μ = 0.0) the update is plain descent:
/// `θ <- θ - η * g`.
///
/// With momentum ([`Sgd::with_momentum`]) a velocity buffer accumulates the
/// gradients, PyTorch heavy-ball style (no dampening, no nesterov):
/// `v <- μ * v + g;  θ <- θ - η * v`.
///
/// The velocity buffers are keyed by the *position* of each parameter in
/// the `params` slice (see the [`optim`](crate::optim) module docs) —
/// tensor ids are remapped by `Network::end_iter()` and are not stable.
///
/// How to use:
/// ```rust,ignore
/// let mut opt = Sgd::new(0.01);
/// // inside training loop:
/// opt.zero_grad(&net.parameters());
/// loss.backward();
/// opt.step(&net.parameters());
/// ```
pub struct Sgd {
    /// Learning rate η.
    pub learning_rate: f32,
    /// Momentum coefficient μ (0.0 = plain SGD).
    momentum: f32,
    /// Velocity buffers, indexed by parameter position in the `params`
    /// slice.  Lazily (re)allocated to match each parameter's size.
    velocities: Vec<Vec<f32>>,
}

impl Sgd {
    /// Plain SGD with no momentum (μ = 0.0), backward-compatible with the
    /// original `Sgd::new`.
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            momentum: 0.0,
            velocities: Vec::new(),
        }
    }

    /// SGD with heavy-ball momentum μ: `v <- μ*v + g;  θ <- θ - η*v`.
    pub fn with_momentum(learning_rate: f32, momentum: f32) -> Self {
        Self {
            learning_rate,
            momentum,
            velocities: Vec::new(),
        }
    }
}

impl<B: Backend> Optimizer<B> for Sgd {
    /// Update parameters: with momentum `v <- μ*v + g;  θ <- θ - η*v`;
    /// with μ = 0 this reduces to plain `θ <- θ - η*g`.
    fn step(&mut self, params: &[&Tensor<B>]) {
        let lr = self.learning_rate;
        let mu = self.momentum;

        // Resize the velocity state to the current parameter count.
        if self.velocities.len() != params.len() {
            self.velocities.resize(params.len(), Vec::new());
        }

        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            for (i, param) in params.iter().enumerate() {
                // Clone grad first to avoid double-borrowing the arena.
                let grad = match gr.storage[param.id.0].grad.clone() {
                    Some(g) => g,
                    None => continue,
                };

                // Velocity buffer for this position; (re)allocate it when
                // the parameter's size changed.
                let mut v = std::mem::take(&mut self.velocities[i]);
                if v.len() != grad.len() {
                    v = vec![0.0; grad.len()];
                }

                // v <- μ*v + g   (μ = 0  ->  v = g, plain SGD)
                for (vi, &g) in v.iter_mut().zip(grad.iter()) {
                    *vi = mu * *vi + g;
                }

                // θ <- θ - η*v
                let data = &mut gr.storage[param.id.0].data;
                for (w, &vi) in data.iter_mut().zip(v.iter()) {
                    *w -= lr * vi;
                }

                self.velocities[i] = v;
            }
        });
    }
}