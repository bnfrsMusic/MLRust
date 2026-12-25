use std::cell::RefCell;
use crate::backend::Backend;

// ---------------------------------------------------------------------------
// Thread-local graph -> one graph per thread, zero synchronisation overhead
// during a forward pass. perfect for single-threaded training loops.
// ---------------------------------------------------------------------------
thread_local! {
    pub(crate) static GRAPH: RefCell<ComputeGraph> = RefCell::new(ComputeGraph::new());
}

// ---------------------------------------------------------------------------
//index into the arena
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorId(pub(crate) usize);

// ---------------------------------------------------------------------------
// the actual data that lives in the arena.
// ---------------------------------------------------------------------------
pub(crate) struct TensorStorage {
    pub(crate) data: Vec<f32>,
    pub(crate) shape: Vec<usize>,
    pub(crate) grad: Option<Vec<f32>>,
    pub(crate) requires_grad: bool,
}

// ---------------------------------------------------------------------------
// Op -> records which operation produced a tensor and from which inputs.
// This is all the information needed to compute gradients in backward().
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub(crate) enum Op {
    /// Leaf tensors: user-created weights, inputs, targets.
    Leaf,

    // ---- Elementwise -------------------------------------------------------
    Add(TensorId, TensorId),
    Sub(TensorId, TensorId),
    ElemMul(TensorId, TensorId),
    Neg(TensorId),
    Scale(TensorId, f32),
    AddScalar(TensorId),
    SubScalar(TensorId),

    // ---- Linear algebra ----------------------------------------------------
    /// 2D @ 2D.  lhs:[m,k]  rhs:[k,n]  out:[m,n]
    MatMul(TensorId, TensorId),
    /// W[rows,cols] @ x[cols] = y[rows]
    MatVec(TensorId, TensorId),
    /// 2D transpose: A[rows,cols] -> A^T[cols,rows]
    Transpose(TensorId),

    // ---- Activations -------------------------------------------------------
    Relu(TensorId),
    Sigmoid(TensorId),
    Tanh(TensorId),
    /// Softmax over the last dimension.
    Softmax(TensorId),

    // ---- Reductions --------------------------------------------------------
    /// Sum all elements to a scalar.
    Sum(TensorId),

    // ---- Loss functions (return scalar) ------------------------------------
    MseLoss(TensorId, TensorId),
    BceLoss(TensorId, TensorId),
    /// Cross-entropy on softmax outputs with one-hot targets:
    /// L = -mean(sum_i t_i * log(p_i + eps))
    CrossEntropyLoss(TensorId, TensorId),
}

// ---------------------------------------------------------------------------
// ComputeGraph: arena that owns all tensor storage and the op graph.
// ---------------------------------------------------------------------------
pub(crate) struct ComputeGraph {
    pub(crate) storage: Vec<TensorStorage>,
    pub(crate) ops: Vec<Op>,
    /// When true, allocations are recorded as leaves (no graph history).
    /// Set by `mlrust::no_grad` for inference / evaluation code.
    pub(crate) no_grad: bool,
}

impl Op {
    /// Input tensors recorded for this op (empty for leaves).
    fn inputs(&self) -> Vec<TensorId> {
        match self {
            Op::Leaf => Vec::new(),
            Op::Add(a, b) | Op::Sub(a, b) | Op::ElemMul(a, b)
            | Op::MatMul(a, b) | Op::MatVec(a, b)
            | Op::MseLoss(a, b) | Op::BceLoss(a, b)
            | Op::CrossEntropyLoss(a, b) => vec![*a, *b],
            Op::Neg(a) | Op::Scale(a, _) | Op::AddScalar(a) | Op::SubScalar(a)
            | Op::Transpose(a) | Op::Relu(a) | Op::Sigmoid(a) | Op::Tanh(a)
            | Op::Softmax(a) | Op::Sum(a) => vec![*a],
        }
    }
}

impl ComputeGraph {
    pub(crate) fn new() -> Self {
        Self {
            storage: Vec::new(),
            ops: Vec::new(),
            no_grad: false,
        }
    }

    /// Allocate new tensor in arena and return its stable ID.
    /// Under `no_grad` the op is recorded as `Leaf` so the tensor carries
    /// no backward history.
    pub(crate) fn alloc(
        &mut self,
        data: Vec<f32>,
        shape: Vec<usize>,
        requires_grad: bool,
        op: Op,
    ) -> TensorId {
        let id = TensorId(self.storage.len());
        let op = if self.no_grad { Op::Leaf } else { op };
        self.storage.push(TensorStorage {
            data,
            shape,
            grad: None,
            requires_grad,
        });
        self.ops.push(op);
        id
    }

    // -----------------------------------------------------------------------
    // no_grad support: remember where the region started, then drop every
    // tensor allocated inside it on exit (inference tensors are transient).
    // -----------------------------------------------------------------------

    /// Enter a no-grad region. Returns `(mark, previous_flag)` for the
    /// matching `end_no_grad` call. Nested regions are allowed; only the
    /// outermost one truncates.
    pub(crate) fn begin_no_grad(&mut self) -> (usize, bool) {
        let mark = self.storage.len();
        let prev = std::mem::replace(&mut self.no_grad, true);
        (mark, prev)
    }

    pub(crate) fn end_no_grad(&mut self, mark: usize, prev: bool) {
        self.no_grad = prev;
        if !prev {
            self.storage.truncate(mark);
            self.ops.truncate(mark);
        }
    }

    /// discard all transient (non-parameter) tensors from the arena and
    /// compact parameter tensors into a fresh arena at low indices.
    /// MUST be called between training iterations.
    /// returns a mapping old_id -> new_id so callers can patch their handles
    pub(crate) fn reset_transient(&mut self, keep: &[TensorId]) -> Vec<(TensorId, TensorId)> {
        let mut new_storage: Vec<TensorStorage> = Vec::with_capacity(keep.len());
        let mut new_ops: Vec<Op> = Vec::with_capacity(keep.len());
        let mut id_map: Vec<(TensorId, TensorId)> = Vec::with_capacity(keep.len());

        for &old_id in keep {
            let new_id = TensorId(new_storage.len());
            id_map.push((old_id, new_id));

            let s = &self.storage[old_id.0];
            new_storage.push(TensorStorage {
                data: s.data.clone(),
                shape: s.shape.clone(),
                grad: None,          //gradients always reset on compaction
                requires_grad: s.requires_grad,
            });
            new_ops.push(Op::Leaf); //parameters are leaves in every new sub-graph
        }

        self.storage = new_storage;
        self.ops = new_ops;
        id_map
    }

    // -----------------------------------------------------------------------
    // Accumulate a gradient into a tensor's grad slot.
    // -----------------------------------------------------------------------
    fn accumulate_grad(&mut self, id: TensorId, grad: Vec<f32>) {
        let s = &mut self.storage[id.0];
        if !s.requires_grad {
            return;
        }
        match &mut s.grad {
            Some(existing) => {
                for (e, g) in existing.iter_mut().zip(grad.iter()) {
                    *e += g;
                }
            }
            None => {
                s.grad = Some(grad);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Backward pass
    // -----------------------------------------------------------------------
    pub(crate) fn backward<B: Backend>(&mut self, root: TensorId) {
        // Seed the root gradient.
        let root_len = self.storage[root.0].data.len();
        self.storage[root.0].grad = Some(vec![1.0f32; root_len]);

        // Only propagate through tensors that actually produced `root`.
        // The arena also holds tensors from earlier iterations whose grad
        // slots may still be populated; a bare linear scan would re-fire
        // those stale gradients (this is what `Network::end_iter()`
        // compaction avoids — reachability makes backward correct even
        // for raw-tensor training loops that never compact).
        let mut reachable = vec![false; self.storage.len()];
        let mut stack = vec![root.0];
        reachable[root.0] = true;
        while let Some(id) = stack.pop() {
            for input in self.ops[id].inputs() {
                if !reachable[input.0] {
                    reachable[input.0] = true;
                    stack.push(input.0);
                }
            }
        }

        for i in (0..=root.0).rev() {
            if !reachable[i] {
                continue;
            }
            // Clone gradient and op so we can mutably borrow storage later.
            let grad = match self.storage[i].grad.clone() {
                Some(g) => g,
                None => continue,
            };
            let op = self.ops[i].clone();

            match op {
                Op::Leaf => { /* gradient has arrived at a leaf -> nothing to propagate */ }

                // ---- Elementwise -------------------------------------------
                // Add/Sub/ElemMul: the rhs operand may have been broadcast
                // against a larger lhs, so its gradient must be folded back.
                Op::Add(lhs, rhs) => {
                    self.accumulate_grad(lhs, grad.clone());
                    let rg = self.unbroadcast_grad(rhs, &grad);
                    self.accumulate_grad(rhs, rg);
                }

                Op::Sub(lhs, rhs) => {
                    self.accumulate_grad(lhs, grad.clone());
                    let mut rg = self.unbroadcast_grad(rhs, &grad);
                    for g in rg.iter_mut() {
                        *g = -*g;
                    }
                    self.accumulate_grad(rhs, rg);
                }

                Op::ElemMul(lhs, rhs) => {
                    let ld = self.storage[lhs.0].data.clone();
                    let rd = self.storage[rhs.0].data.clone();
                    let equal_len = ld.len() == rd.len();
                    let gl: Vec<f32> = if equal_len {
                        grad.iter().zip(rd.iter()).map(|(g, r)| g * r).collect()
                    } else {
                        // rhs was broadcast: cycle its values across the larger lhs
                        let rl = rd.len();
                        grad.iter().enumerate()
                            .map(|(l, &g)| g * rd[l % rl])
                            .collect()
                    };
                    // ∂L/∂rhs = unbroadcast(grad ⊙ lhs)
                    let gr_full: Vec<f32> = grad.iter().zip(ld.iter())
                        .map(|(g, l)| g * l)
                        .collect();
                    let gr = self.unbroadcast_grad(rhs, &gr_full);
                    self.accumulate_grad(lhs, gl);
                    self.accumulate_grad(rhs, gr);
                }

                Op::Neg(input) => {
                    let ng: Vec<f32> = grad.iter().map(|&g| -g).collect();
                    self.accumulate_grad(input, ng);
                }

                Op::Scale(input, scalar) => {
                    let sg: Vec<f32> = grad.iter().map(|&g| g * scalar).collect();
                    self.accumulate_grad(input, sg);
                }

                // d(x +/- c)/dx = 1 -> gradient passes through unchanged
                Op::AddScalar(input) => {
                    self.accumulate_grad(input, grad);
                }

                Op::SubScalar(input) => {
                    self.accumulate_grad(input, grad);
                }

                Op::Transpose(input) => {
                    let os = self.storage[i].shape.clone(); // output: [cols, rows]
                    let gt = B::transpose(&grad, os[0], os[1]); // back to [rows, cols]
                    self.accumulate_grad(input, gt);
                }

                // ---- Linear algebra ----------------------------------------
                // C = A @ B   A:[m,k]  B:[k,n]  C:[m,n]
                // ∂L/∂A = ∂L/∂C @ B^T    [m,n] @ [n,k] = [m,k]
                // ∂L/∂B = A^T @ ∂L/∂C    [k,m] @ [m,n] = [k,n]
                Op::MatMul(lhs, rhs) => {
                    let ls = self.storage[lhs.0].shape.clone(); // [m,k]
                    let rs = self.storage[rhs.0].shape.clone(); // [k,n]
                    let ld = self.storage[lhs.0].data.clone();
                    let rd = self.storage[rhs.0].data.clone();
                    let (m, k, n) = (ls[0], ls[1], rs[1]);

                    let b_t = B::transpose(&rd, k, n);             // [n,k]
                    let grad_a = B::matmul(&grad, m, n, &b_t, k); // [m,k]
                    let a_t = B::transpose(&ld, m, k);             // [k,m]
                    let grad_b = B::matmul(&a_t, k, m, &grad, n); // [k,n]

                    self.accumulate_grad(lhs, grad_a);
                    self.accumulate_grad(rhs, grad_b);
                }

                // y = W @ x   W:[out,in]  x:[in]  y:[out]
                // ∂L/∂W = ∂L/∂y ⊗ x          outer product [out,in]
                // ∂L/∂x = W^T @ ∂L/∂y         [in,out] @ [out] = [in]
                Op::MatVec(mat, vec) => {
                    let ms = self.storage[mat.0].shape.clone(); // [out,in]
                    let md = self.storage[mat.0].data.clone();
                    let xd = self.storage[vec.0].data.clone();
                    let (out, inp) = (ms[0], ms[1]);

                    let grad_w = B::outer(&grad, &xd);               // [out,in]
                    let grad_x = B::matvec_t(&md, out, inp, &grad);  // [in]

                    self.accumulate_grad(mat, grad_w);
                    self.accumulate_grad(vec, grad_x);
                }

                // ---- Activations -------------------------------------------
                // ReLU: f'(x) = 1 if output > 0 else 0
                Op::Relu(input) => {
                    let od = self.storage[i].data.clone(); // post-activation output
                    let gi: Vec<f32> = od.iter().zip(grad.iter())
                        .map(|(&o, &g)| if o > 0.0 { g } else { 0.0 })
                        .collect();
                    self.accumulate_grad(input, gi);
                }

                // Sigmoid: f'(x) = f(x) * (1 - f(x))
                Op::Sigmoid(input) => {
                    let od = self.storage[i].data.clone();
                    let gi: Vec<f32> = od.iter().zip(grad.iter())
                        .map(|(&o, &g)| g * o * (1.0 - o))
                        .collect();
                    self.accumulate_grad(input, gi);
                }

                // Tanh: f'(x) = 1 - f(x)^2
                Op::Tanh(input) => {
                    let od = self.storage[i].data.clone();
                    let gi: Vec<f32> = od.iter().zip(grad.iter())
                        .map(|(&o, &g)| g * (1.0 - o * o))
                        .collect();
                    self.accumulate_grad(input, gi);
                }

                // Softmax over the last dim, with p = output (post-softmax):
                // dL/dx_k = p_k * (g_k - sum_j p_j * g_j)   (per last-dim slice)
                Op::Softmax(input) => {
                    let od = self.storage[i].data.clone();
                    let s = self.storage[i].shape.clone();
                    let last = if s.is_empty() { od.len() } else { s[s.len() - 1] };
                    // last == 0 implies an empty tensor; max(1) keeps the division safe
                    let outer = od.len() / last.max(1);
                    let mut gi = vec![0.0f32; od.len()];
                    for o in 0..outer {
                        let row_p = &od[o * last..(o + 1) * last];
                        let row_g = &grad[o * last..(o + 1) * last];
                        let dot: f32 = row_p.iter().zip(row_g.iter())
                            .map(|(p, g)| p * g)
                            .sum();
                        for k in 0..last {
                            gi[o * last + k] = row_p[k] * (row_g[k] - dot);
                        }
                    }
                    self.accumulate_grad(input, gi);
                }

                // ---- reductions --------------------------------------------
                // Sum: gradient fans out equally to every input element.
                Op::Sum(input) => {
                    let n = self.storage[input.0].data.len();
                    let gi = vec![grad[0]; n];
                    self.accumulate_grad(input, gi);
                }

                // ---- loss functions ----------------------------------------
                // MSE = mean((p - t)^2)   ∂L/∂p = 2(p - t) / n
                Op::MseLoss(pred, target) => {
                    let pd = self.storage[pred.0].data.clone();
                    let td = self.storage[target.0].data.clone();
                    let n = pd.len() as f32;
                    let gp: Vec<f32> = pd.iter().zip(td.iter())
                        .map(|(&p, &t)| grad[0] * 2.0 * (p - t) / n)
                        .collect();
                    self.accumulate_grad(pred, gp);
                }

                // BCE = -mean(t*log(p) + (1-t)*log(1-p))
                // ∂L/∂p = (-t/p + (1-t)/(1-p)) / n
                Op::BceLoss(pred, target) => {
                    const EPS: f32 = 1e-7;
                    let pd = self.storage[pred.0].data.clone();
                    let td = self.storage[target.0].data.clone();
                    let n = pd.len() as f32;
                    let gp: Vec<f32> = pd.iter().zip(td.iter())
                        .map(|(&p, &t)| {
                            let pc = p.clamp(EPS, 1.0 - EPS);
                            grad[0] * (-t / pc + (1.0 - t) / (1.0 - pc)) / n
                        })
                        .collect();
                    self.accumulate_grad(pred, gp);
                }

                // CE = -mean(sum_i t_i * log(p_i + eps))   (p = softmax output)
                // ∂L/∂p_i = -t_i / (p_i + eps) / n
                Op::CrossEntropyLoss(pred, target) => {
                    const EPS: f32 = 1e-7;
                    let pd = self.storage[pred.0].data.clone();
                    let td = self.storage[target.0].data.clone();
                    let n = pd.len() as f32;
                    let gp: Vec<f32> = pd.iter().zip(td.iter())
                        .map(|(&p, &t)| grad[0] * (-t / (p + EPS)) / n)
                        .collect();
                    self.accumulate_grad(pred, gp);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Gradient of an operand that may have been broadcast against a larger
    // lhs.  If the operand already has the full shape, the gradient passes
    // through; otherwise it is folded back by summing over the broadcast
    // dimensions (the rhs shape is a suffix of the lhs shape, so in row-major
    // order element `l` of the gradient maps to element `l % rhs_len`).
    // -----------------------------------------------------------------------
    fn unbroadcast_grad(&self, id: TensorId, grad: &[f32]) -> Vec<f32> {
        let len: usize = self.storage[id.0].shape.iter().product();
        if len == 0 || len == grad.len() {
            grad.to_vec()
        } else {
            let mut out = vec![0.0f32; len];
            for (l, &g) in grad.iter().enumerate() {
                out[l % len] += g;
            }
            out
        }
    }
}