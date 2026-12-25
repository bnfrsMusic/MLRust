use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, Sub, Mul, Div, Neg};
use crate::backend::Backend;
use crate::graph::{GRAPH, TensorId, Op};

// ---------------------------------------------------------------------------
// Tensor<B>: the only type users ever touch
// just a u32-sized index into the thread-local arena.
// ---------------------------------------------------------------------------
pub struct Tensor<B: Backend> {
    pub(crate) id: TensorId,
    _backend: PhantomData<B>,
}

// Cloning a Tensor only copies the lightweight handle
impl<B: Backend> Clone for Tensor<B> {
    fn clone(&self) -> Self {
        Self { id: self.id, _backend: PhantomData }
    }
}

impl<B: Backend> Tensor<B> {
    // -----------------------------------------------------------------------
    // (internal helper) build a Tensor from a raw TensorId
    // -----------------------------------------------------------------------
    pub(crate) fn from_id(id: TensorId) -> Self {
        Self { id, _backend: PhantomData }
    }

    // -----------------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------------

    /// 0
    pub fn zeros(shape: &[usize]) -> Self {
        let data = vec![0.0f32; shape.iter().product()];
        GRAPH.with(|g| {
            let id = g.borrow_mut().alloc(data, shape.to_vec(), false, Op::Leaf);
            Self::from_id(id)
        })
    }

    /// 1
    pub fn ones(shape: &[usize]) -> Self {
        let data = vec![1.0f32; shape.iter().product()];
        GRAPH.with(|g| {
            let id = g.borrow_mut().alloc(data, shape.to_vec(), false, Op::Leaf);
            Self::from_id(id)
        })
    }

    /// RNG as given from the backend
    pub fn randn(shape: &[usize]) -> Self {
        let data = B::randn(shape);
        GRAPH.with(|g| {
            let id = g.borrow_mut().alloc(data, shape.to_vec(), false, Op::Leaf);
            Self::from_id(id)
        })
    }

    ///build from an existing Vec. Shape must match the data length.
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Self {
        assert_eq!(
            data.len(),
            shape.iter().product::<usize>(),
            "from_vec: data length {} doesn't match shape {:?}",
            data.len(), shape
        );
        GRAPH.with(|g| {
            let id = g.borrow_mut().alloc(data, shape, false, Op::Leaf);
            Self::from_id(id)
        })
    }

    // -----------------------------------------------------------------------
    // Grad tracking
    // -----------------------------------------------------------------------

    /// Mark this tensor as requiring a gradient.  Returns self for chaining.
    pub fn requires_grad(self, rg: bool) -> Self {
        GRAPH.with(|g| {
            g.borrow_mut().storage[self.id.0].requires_grad = rg;
        });
        self
    }

    pub fn is_requires_grad(&self) -> bool {
        GRAPH.with(|g| g.borrow().storage[self.id.0].requires_grad)
    }

    // -----------------------------------------------------------------------
    //Data access
    // -----------------------------------------------------------------------

    /// Clone underlying data out of the arena.
    pub fn data(&self) -> Vec<f32> {
        GRAPH.with(|g| g.borrow().storage[self.id.0].data.clone())
    }

    pub fn shape(&self) -> Vec<usize> {
        GRAPH.with(|g| g.borrow().storage[self.id.0].shape.clone())
    }

    /// Retrieve the accumulated gradient after backward().
    pub fn grad(&self) -> Option<Vec<f32>> {
        GRAPH.with(|g| g.borrow().storage[self.id.0].grad.clone())
    }

    /// Extract a scalar value. Panics if the tensor has more than one element.
    pub fn item(&self) -> f32 {
        GRAPH.with(|g| {
            let g = g.borrow();
            let d = &g.storage[self.id.0].data;
            assert_eq!(d.len(), 1, "item() on tensor with {} elements. use data() instead", d.len());
            d[0]
        })
    }

    // -----------------------------------------------------------------------
    //Autograd entry-point
    // -----------------------------------------------------------------------

    /// run backward pass from this tensor
    pub fn backward(&self) {
        GRAPH.with(|g| g.borrow_mut().backward::<B>(self.id));
    }

    // -----------------------------------------------------------------------
    // Forward operations
    // Each op: (1) read inputs from the arena, (2) compute the result,
    // (3) allocate the result in the arena with correct Op tag.
    // -----------------------------------------------------------------------

    /// matrix-vector product: self is \[out, in\], other is \[in\] -> \[out\]
    pub fn matvec(&self, other: &Tensor<B>) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let wd = gr.storage[self.id.0].data.clone();
            let ws = gr.storage[self.id.0].shape.clone();
            let xd = gr.storage[other.id.0].data.clone();

            assert_eq!(ws.len(), 2, "matvec: weight must be 2D, got {:?}", ws);
            assert_eq!(
                xd.len(), ws[1],
                "matvec shape mismatch: [{},{}] @ [{}]", ws[0], ws[1], xd.len()
            );

            let result = B::matvec(&wd, ws[0], ws[1], &xd);
            let rg = gr.storage[self.id.0].requires_grad
                   || gr.storage[other.id.0].requires_grad;
            let id = gr.alloc(result, vec![ws[0]], rg, Op::MatVec(self.id, other.id));
            Tensor::from_id(id)
        })
    }

    /// 2-D matrix multiplication: self is \[m,k\], other is \[k,n\] -> \[m,n\]
    pub fn matmul(&self, other: &Tensor<B>) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let ad = gr.storage[self.id.0].data.clone();
            let ash = gr.storage[self.id.0].shape.clone();
            let bd = gr.storage[other.id.0].data.clone();
            let bsh = gr.storage[other.id.0].shape.clone();

            assert_eq!(ash.len(), 2, "matmul: lhs must be 2D, got {:?}", ash);
            assert_eq!(bsh.len(), 2, "matmul: rhs must be 2D, got {:?}", bsh);
            assert_eq!(
                ash[1], bsh[0],
                "matmul shape mismatch: [{},{}] @ [{},{}]",
                ash[0], ash[1], bsh[0], bsh[1]
            );

            let (m, k, n) = (ash[0], ash[1], bsh[1]);
            let result = B::matmul(&ad, m, k, &bd, n);
            let rg = gr.storage[self.id.0].requires_grad
                   || gr.storage[other.id.0].requires_grad;
            let id = gr.alloc(result, vec![m, n], rg, Op::MatMul(self.id, other.id));
            Tensor::from_id(id)
        })
    }

    // ---- Activation Functions -------------------------------------------------------

    pub fn relu(&self) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let d = gr.storage[self.id.0].data.clone();
            let s = gr.storage[self.id.0].shape.clone();
            let result = B::relu(&d);
            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(result, s, rg, Op::Relu(self.id));
            Tensor::from_id(id)
        })
    }

    pub fn sigmoid(&self) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let d = gr.storage[self.id.0].data.clone();
            let s = gr.storage[self.id.0].shape.clone();
            let result = B::sigmoid(&d);
            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(result, s, rg, Op::Sigmoid(self.id));
            Tensor::from_id(id)
        })
    }

    pub fn tanh(&self) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let d = gr.storage[self.id.0].data.clone();
            let s = gr.storage[self.id.0].shape.clone();
            let result = B::tanh_act(&d);
            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(result, s, rg, Op::Tanh(self.id));
            Tensor::from_id(id)
        })
    }

    /// returns handle to the same tensor. 
    pub fn linear_act(&self) -> Tensor<B> {
        self.clone()
    }

    // ---- Reductions --------------------------------------------------------

    ///sum all elements to a scalar tensor.
    pub fn sum(&self) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let d = gr.storage[self.id.0].data.clone();
            let s: f32 = B::sum_all(&d);
            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(vec![s], vec![1], rg, Op::Sum(self.id));
            Tensor::from_id(id)
        })
    }

    // ---- Loss functions ----------------------------------------------------

    /// Mean Squared Error loss: mean((self - target)^2)
    pub fn mse_loss(&self, target: &Tensor<B>) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let pd = gr.storage[self.id.0].data.clone();
            let td = gr.storage[target.id.0].data.clone();
            assert_eq!(pd.len(), td.len(), "mse_loss: shape mismatch");

            let n = pd.len() as f32;
            let loss: f32 = pd.iter().zip(td.iter())
                .map(|(p, t)| (p - t).powi(2))
                .sum::<f32>() / n;

            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(vec![loss], vec![1], rg, Op::MseLoss(self.id, target.id));
            Tensor::from_id(id)
        })
    }

    /// Binary Cross-Entropy loss: -mean(t*log(p) + (1-t)*log(1-p))
    pub fn bce_loss(&self, target: &Tensor<B>) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let pd = gr.storage[self.id.0].data.clone();
            let td = gr.storage[target.id.0].data.clone();
            assert_eq!(pd.len(), td.len(), "bce_loss: shape mismatch");

            const EPS: f32 = 1e-7;
            let n = pd.len() as f32;
            let loss: f32 = pd.iter().zip(td.iter())
                .map(|(p, t)| {
                    let pc = p.clamp(EPS, 1.0 - EPS);
                    -(t * pc.ln() + (1.0 - t) * (1.0 - pc).ln())
                })
                .sum::<f32>() / n;

            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(vec![loss], vec![1], rg, Op::BceLoss(self.id, target.id));
            Tensor::from_id(id)
        })
    }

    /// Cross-entropy loss on softmax outputs with one-hot targets:
    /// `L = -mean(sum_i t_i * log(p_i + eps))`
    ///
    /// `self` is typically the output of [`Tensor::softmax`] with shape
    /// `[batch, num_classes]`; `target` is one-hot with the same shape.
    pub fn cross_entropy_loss(&self, target: &Tensor<B>) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let pd = gr.storage[self.id.0].data.clone();
            let td = gr.storage[target.id.0].data.clone();
            assert_eq!(pd.len(), td.len(), "cross_entropy_loss: shape mismatch");

            const EPS: f32 = 1e-7;
            let n = pd.len() as f32;
            let loss: f32 = pd.iter().zip(td.iter())
                .map(|(p, t)| -t * (p + EPS).ln())
                .sum::<f32>() / n;

            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(vec![loss], vec![1], rg, Op::CrossEntropyLoss(self.id, target.id));
            Tensor::from_id(id)
        })
    }

    // ---- Shape ops ---------------------------------------------------------

    /// Softmax over the last dimension.  For a 2-D tensor `[batch, classes]`
    /// each row is normalized independently; for 1-D the whole vector is
    /// normalized.  Numerically stable (the backend subtracts the max).
    pub fn softmax(&self) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let d = gr.storage[self.id.0].data.clone();
            let s = gr.storage[self.id.0].shape.clone();
            let last = if s.is_empty() { d.len() } else { s[s.len() - 1] };
            // last == 0 implies an empty tensor; max(1) keeps the division safe
            let outer = d.len() / last.max(1);
            let mut result = Vec::with_capacity(d.len());
            for o in 0..outer {
                result.extend_from_slice(&B::softmax(&d[o * last..(o + 1) * last]));
            }
            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(result, s, rg, Op::Softmax(self.id));
            Tensor::from_id(id)
        })
    }

    /// Transpose a 2-D tensor: `[rows, cols] -> [cols, rows]`.
    pub fn transpose(&self) -> Tensor<B> {
        GRAPH.with(|g| {
            let mut gr = g.borrow_mut();
            let d = gr.storage[self.id.0].data.clone();
            let s = gr.storage[self.id.0].shape.clone();
            assert_eq!(s.len(), 2,
                "transpose: only 2-D tensors are supported, got {:?}", s);
            let result = B::transpose(&d, s[0], s[1]);
            let rg = gr.storage[self.id.0].requires_grad;
            let id = gr.alloc(result, vec![s[1], s[0]], rg, Op::Transpose(self.id));
            Tensor::from_id(id)
        })
    }
}

// ---------------------------------------------------------------------------
// Binary tensor operations
//
// Every binary op supports two shape rules:
//   * equal shapes           -> plain elementwise
//   * rhs shape is a suffix  -> rhs is broadcast over the leading dims of
//     of the lhs shape          lhs (this is what lets `Linear` add a
//                             `[out]` bias to a `[batch, out]` activation)
// ---------------------------------------------------------------------------

fn broadcast_ok(lhs: &[usize], rhs: &[usize]) -> bool {
    lhs == rhs
        || (rhs.len() <= lhs.len()
            && lhs[lhs.len() - rhs.len()..] == *rhs)
}

fn binary_add<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    GRAPH.with(|g| {
        let mut gr = g.borrow_mut();
        let ad = gr.storage[a.id.0].data.clone();
        let ash = gr.storage[a.id.0].shape.clone();
        let bd = gr.storage[b.id.0].data.clone();
        let bsh = gr.storage[b.id.0].shape.clone();
        assert!(broadcast_ok(&ash, &bsh),
            "Add shape mismatch: {:?} vs {:?}", ash, bsh);
        let result = if ash == bsh {
            B::add(&ad, &bd)
        } else {
            let bl = bd.len();
            ad.iter().enumerate().map(|(i, &x)| x + bd[i % bl]).collect()
        };
        let rg = gr.storage[a.id.0].requires_grad || gr.storage[b.id.0].requires_grad;
        let id = gr.alloc(result, ash, rg, Op::Add(a.id, b.id));
        Tensor::from_id(id)
    })
}

fn binary_sub<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    GRAPH.with(|g| {
        let mut gr = g.borrow_mut();
        let ad = gr.storage[a.id.0].data.clone();
        let ash = gr.storage[a.id.0].shape.clone();
        let bd = gr.storage[b.id.0].data.clone();
        let bsh = gr.storage[b.id.0].shape.clone();
        assert!(broadcast_ok(&ash, &bsh),
            "Sub shape mismatch: {:?} vs {:?}", ash, bsh);
        let result = if ash == bsh {
            B::sub(&ad, &bd)
        } else {
            let bl = bd.len();
            ad.iter().enumerate().map(|(i, &x)| x - bd[i % bl]).collect()
        };
        let rg = gr.storage[a.id.0].requires_grad || gr.storage[b.id.0].requires_grad;
        let id = gr.alloc(result, ash, rg, Op::Sub(a.id, b.id));
        Tensor::from_id(id)
    })
}

fn binary_mul<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    GRAPH.with(|g| {
        let mut gr = g.borrow_mut();
        let ad = gr.storage[a.id.0].data.clone();
        let ash = gr.storage[a.id.0].shape.clone();
        let bd = gr.storage[b.id.0].data.clone();
        let bsh = gr.storage[b.id.0].shape.clone();
        assert!(broadcast_ok(&ash, &bsh),
            "Mul shape mismatch: {:?} vs {:?}", ash, bsh);
        let result = if ash == bsh {
            B::mul_elem(&ad, &bd)
        } else {
            let bl = bd.len();
            ad.iter().enumerate().map(|(i, &x)| x * bd[i % bl]).collect()
        };
        let rg = gr.storage[a.id.0].requires_grad || gr.storage[b.id.0].requires_grad;
        let id = gr.alloc(result, ash, rg, Op::ElemMul(a.id, b.id));
        Tensor::from_id(id)
    })
}

fn neg_tensor<B: Backend>(a: &Tensor<B>) -> Tensor<B> {
    GRAPH.with(|g| {
        let mut gr = g.borrow_mut();
        let d = gr.storage[a.id.0].data.clone();
        let s = gr.storage[a.id.0].shape.clone();
        let result = B::neg(&d);
        let rg = gr.storage[a.id.0].requires_grad;
        let id = gr.alloc(result, s, rg, Op::Neg(a.id));
        Tensor::from_id(id)
    })
}

/// Generate all four ownership combinations (`Tensor op Tensor`,
/// `Tensor op &Tensor`, `&Tensor op Tensor`, `&Tensor op &Tensor`) so users
/// can write `a + b` as well as `&a + &b`.
macro_rules! impl_tensor_binop {
    ($tr:ident, $method:ident, $helper:ident) => {
        impl<B: Backend> $tr<&Tensor<B>> for &Tensor<B> {
            type Output = Tensor<B>;
            fn $method(self, rhs: &Tensor<B>) -> Tensor<B> { $helper(self, rhs) }
        }
        impl<B: Backend> $tr<Tensor<B>> for &Tensor<B> {
            type Output = Tensor<B>;
            fn $method(self, rhs: Tensor<B>) -> Tensor<B> { $helper(self, &rhs) }
        }
        impl<B: Backend> $tr<&Tensor<B>> for Tensor<B> {
            type Output = Tensor<B>;
            fn $method(self, rhs: &Tensor<B>) -> Tensor<B> { $helper(&self, rhs) }
        }
        impl<B: Backend> $tr<Tensor<B>> for Tensor<B> {
            type Output = Tensor<B>;
            fn $method(self, rhs: Tensor<B>) -> Tensor<B> { $helper(&self, &rhs) }
        }
    };
}

impl_tensor_binop!(Add, add, binary_add);
impl_tensor_binop!(Sub, sub, binary_sub);
impl_tensor_binop!(Mul, mul, binary_mul);

impl<B: Backend> Neg for &Tensor<B> {
    type Output = Tensor<B>;
    fn neg(self) -> Tensor<B> { neg_tensor(self) }
}

impl<B: Backend> Neg for Tensor<B> {
    type Output = Tensor<B>;
    fn neg(self) -> Tensor<B> { neg_tensor(&self) }
}

// ---------------------------------------------------------------------------
// Scalar operations
// ---------------------------------------------------------------------------

fn scalar_binop<B: Backend>(
    t: &Tensor<B>,
    scalar: f32,
    compute: impl Fn(&[f32], f32) -> Vec<f32>,
    op: fn(TensorId, f32) -> Op,
) -> Tensor<B> {
    GRAPH.with(|g| {
        let mut gr = g.borrow_mut();
        let d = gr.storage[t.id.0].data.clone();
        let s = gr.storage[t.id.0].shape.clone();
        let result = compute(&d, scalar);
        let rg = gr.storage[t.id.0].requires_grad;
        let id = gr.alloc(result, s, rg, op(t.id, scalar));
        Tensor::from_id(id)
    })
}

impl<B: Backend> Mul<f32> for &Tensor<B> {
    type Output = Tensor<B>;
    fn mul(self, s: f32) -> Tensor<B> {
        scalar_binop(self, s, |d, k| B::scale(d, k), Op::Scale)
    }
}

impl<B: Backend> Mul<f32> for Tensor<B> {
    type Output = Tensor<B>;
    fn mul(self, s: f32) -> Tensor<B> {
        scalar_binop(&self, s, |d, k| B::scale(d, k), Op::Scale)
    }
}

impl<B: Backend> Mul<&Tensor<B>> for f32 {
    type Output = Tensor<B>;
    fn mul(self, t: &Tensor<B>) -> Tensor<B> {
        scalar_binop(t, self, |d, k| B::scale(d, k), Op::Scale)
    }
}

impl<B: Backend> Div<f32> for &Tensor<B> {
    type Output = Tensor<B>;
    fn div(self, s: f32) -> Tensor<B> {
        assert!(s != 0.0, "Div by zero scalar");
        let r = 1.0 / s;
        scalar_binop(self, r, B::scale, Op::Scale)
    }
}

impl<B: Backend> Div<f32> for Tensor<B> {
    type Output = Tensor<B>;
    fn div(self, s: f32) -> Tensor<B> {
        assert!(s != 0.0, "Div by zero scalar");
        let r = 1.0 / s;
        scalar_binop(&self, r, B::scale, Op::Scale)
    }
}

impl<B: Backend> Add<f32> for &Tensor<B> {
    type Output = Tensor<B>;
    fn add(self, s: f32) -> Tensor<B> {
        scalar_binop(self, s, |d, k| d.iter().map(|&x| x + k).collect(), |id, _| Op::AddScalar(id))
    }
}

impl<B: Backend> Add<f32> for Tensor<B> {
    type Output = Tensor<B>;
    fn add(self, s: f32) -> Tensor<B> {
        scalar_binop(&self, s, |d, k| d.iter().map(|&x| x + k).collect(), |id, _| Op::AddScalar(id))
    }
}

impl<B: Backend> Sub<f32> for &Tensor<B> {
    type Output = Tensor<B>;
    fn sub(self, s: f32) -> Tensor<B> {
        scalar_binop(self, s, |d, k| d.iter().map(|&x| x - k).collect(), |id, _| Op::SubScalar(id))
    }
}

impl<B: Backend> Sub<f32> for Tensor<B> {
    type Output = Tensor<B>;
    fn sub(self, s: f32) -> Tensor<B> {
        scalar_binop(&self, s, |d, k| d.iter().map(|&x| x - k).collect(), |id, _| Op::SubScalar(id))
    }
}

// ---------------------------------------------------------------------------
// Display
// ---------------------------------------------------------------------------
impl<B: Backend> fmt::Display for Tensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        GRAPH.with(|g| {
            let gr = g.borrow();
            let s = &gr.storage[self.id.0];
            let preview: Vec<String> = s.data.iter()
                .take(8)
                .map(|v| format!("{:.4}", v))
                .collect();
            let ellipsis = if s.data.len() > 8 { ", ..." } else { "" };
            write!(f, "Tensor(shape={:?}, data=[{}{}])", s.shape, preview.join(", "), ellipsis)
        })
    }
}

impl<B: Backend> fmt::Debug for Tensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
