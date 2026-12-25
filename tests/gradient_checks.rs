//! Numerical gradient checking for every differentiable operation.
//!
//! Strategy for each op:
//!   1. Build leaf tensors from fixed data with `requires_grad(true)`.
//!   2. Compose a scalar loss out of the op under test.
//!   3. Call `backward()` and read the analytic `grad()` of each leaf.
//!   4. Rebuild the *same* scalar loss from centrally-perturbed copies of
//!      the leaf data (h = 1e-3) and compare `(f(x+h) - f(x-h)) / 2h`
//!      against the analytic gradient.
//!
//! Tolerances are loose enough for f32 arithmetic (central differences on
//! f32 lose ~eps*|f|/h ≈ 1e-4·|f| per element), so we allow
//! `TOL_ABS + TOL_REL * |numeric|`.
//!
//! Every test builds fresh tensors and a fresh graph, so tests are
//! independent of each other and of arena growth.

use mlrust::prelude::*;

const H: f32 = 1e-3;
const TOL_ABS: f32 = 1e-3;
const TOL_REL: f32 = 1e-3;

/// Central-difference gradient of the scalar loss `f` w.r.t. every
/// coordinate of `x`.
fn numeric_grad(x: &[f32], f: impl Fn(&[f32]) -> f32) -> Vec<f32> {
    (0..x.len())
        .map(|i| {
            let mut xp = x.to_vec();
            xp[i] += H;
            let mut xm = x.to_vec();
            xm[i] -= H;
            (f(&xp) - f(&xm)) / (2.0 * H)
        })
        .collect()
}

fn assert_close_vec(analytic: &[f32], numeric: &[f32], what: &str) {
    assert_eq!(analytic.len(), numeric.len(), "{what}: length mismatch");
    for (i, (a, n)) in analytic.iter().zip(numeric).enumerate() {
        let tol = TOL_ABS + TOL_REL * n.abs();
        assert!(
            (a - n).abs() <= tol,
            "{what}: grad[{i}] analytic={a} numeric={n} (tol={tol})"
        );
    }
}

// ---------------------------------------------------------------------------
// Elementwise binary ops
// ---------------------------------------------------------------------------

#[test]
fn add_grad() {
    let a_data = vec![0.5, -1.2, 0.3, 2.0, -0.4, 1.1];
    let b_data = vec![-0.4, 0.9, 1.1, -0.7, 0.2, 0.6];
    let shape = vec![2, 3];

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), shape.clone()).requires_grad(true);
    let loss = (&a + &b).sum();
    loss.backward();

    let fa = |x: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(x.to_vec(), shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), shape.clone());
        (&ta + &tb).sum().item()
    };
    let fb = |x: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(a_data.clone(), shape.clone());
        let tb = Tensor::<Cpu>::from_vec(x.to_vec(), shape.clone());
        (&ta + &tb).sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, fa), "add/a");
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "add/b");
}

#[test]
fn sub_grad() {
    let a_data = vec![0.5, -1.2, 0.3, 2.0];
    let b_data = vec![-0.4, 0.9, 1.1, -0.7];
    let shape = vec![4];

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), shape.clone()).requires_grad(true);
    let loss = (&a - &b).sum();
    loss.backward();

    let fa = |x: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(x.to_vec(), shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), shape.clone());
        (&ta - &tb).sum().item()
    };
    let fb = |x: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(a_data.clone(), shape.clone());
        let tb = Tensor::<Cpu>::from_vec(x.to_vec(), shape.clone());
        (&ta - &tb).sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, fa), "sub/a");
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "sub/b");
}

/// Shared fixtures for the elem_mul gradient checks.
fn elem_mul_data() -> (Vec<f32>, Vec<f32>, Vec<usize>) {
    (
        vec![0.5, -1.2, 0.3, 2.0, -0.4, 1.1], // a
        vec![-0.4, 0.9, 1.1, -0.7, 0.2, 0.6], // b
        vec![2, 3],
    )
}

#[test]
fn elem_mul_grad_lhs() {
    // d/da (a*b) = b — this direction is computed correctly by the library.
    let (a_data, b_data, shape) = elem_mul_data();

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), shape.clone()).requires_grad(true);
    let loss = (&a * &b).sum();
    loss.backward();

    let fa = |x: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(x.to_vec(), shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), shape.clone());
        (&ta * &tb).sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, fa), "elem_mul/a");
}

#[test]
fn elem_mul_grad_rhs() {
    // d/db (a*b) = a
    let (a_data, b_data, shape) = elem_mul_data();

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), shape.clone()).requires_grad(true);
    let loss = (&a * &b).sum();
    loss.backward();

    let fb = |x: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(a_data.clone(), shape.clone());
        let tb = Tensor::<Cpu>::from_vec(x.to_vec(), shape.clone());
        (&ta * &tb).sum().item()
    };
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "elem_mul/b");
}

#[test]
fn neg_grad() {
    let x_data = vec![0.5, -1.2, 0.3, 2.0];
    let shape = vec![4];

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let loss = (-&x).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        (-&t).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "neg");
}

// ---------------------------------------------------------------------------
// Scalar ops (mul / div / add / sub)
// ---------------------------------------------------------------------------

#[test]
fn scalar_mul_grad() {
    let x_data = vec![0.5, -1.2, 0.3, 2.0];
    let shape = vec![4];
    let k = 2.5f32;

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let loss = (&x * k).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        (&t * k).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "scalar_mul");
}

#[test]
fn scalar_div_grad() {
    let x_data = vec![0.5, -1.2, 0.3, 2.0];
    let shape = vec![4];
    let k = 4.0f32;

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let loss = (&x / k).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        (&t / k).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "scalar_div");
}

#[test]
fn scalar_add_grad() {
    let x_data = vec![0.5, -1.2, 0.3, 2.0];
    let shape = vec![4];
    let c = 2.5f32;

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let loss = (&x + c).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        (&t + c).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "scalar_add");
}

#[test]
fn scalar_sub_grad() {
    let x_data = vec![0.5, -1.2, 0.3, 2.0];
    let shape = vec![4];
    let c = 2.5f32;

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let loss = (&x - c).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        (&t - c).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "scalar_sub");
}

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------

#[test]
fn matmul_grad() {
    // A [2,3] @ B [3,4] -> C [2,4], then a fixed-weight elementwise mask and
    // sum, so the gradient reaching A and B is non-trivial.
    let a_data = vec![1.0, -2.0, 3.0, 0.5, 1.0, -1.0];
    let b_data = vec![
        1.0, 0.0, -1.0, 2.0, 0.5, 1.0, 1.0, -0.5, -1.0, 2.0, 0.5, 1.0,
    ];
    let m_data = vec![0.7, -0.3, 1.2, 0.4, -0.8, 0.9, 0.2, -0.6];
    let a_shape = vec![2, 3];
    let b_shape = vec![3, 4];
    let m_shape = vec![2, 4];

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
    let c = a.matmul(&b);
    let loss = (&c * &m).sum();
    loss.backward();

    let fa = |x: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(x.to_vec(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
        (ta.matmul(&tb) * &tm).sum().item()
    };
    let fb = |x: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(x.to_vec(), b_shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
        (ta.matmul(&tb) * &tm).sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, fa), "matmul/a");
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "matmul/b");
}

#[test]
fn matvec_grad() {
    // W [2,3] @ x [3] -> y [2], weighted by fixed m [2], summed.
    let w_data = vec![1.0, -2.0, 3.0, 0.5, 1.0, -1.0];
    let x_data = vec![0.7, -0.4, 1.2];
    let m_data = vec![0.9, -0.6];
    let w_shape = vec![2, 3];
    let x_shape = vec![3];
    let m_shape = vec![2];

    let w = Tensor::<Cpu>::from_vec(w_data.clone(), w_shape.clone()).requires_grad(true);
    let x = Tensor::<Cpu>::from_vec(x_data.clone(), x_shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
    let y = w.matvec(&x);
    let loss = (&y * &m).sum();
    loss.backward();

    let fw = |v: &[f32]| {
        let tw = Tensor::<Cpu>::from_vec(v.to_vec(), w_shape.clone());
        let tx = Tensor::<Cpu>::from_vec(x_data.clone(), x_shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
        (tw.matvec(&tx) * &tm).sum().item()
    };
    let fx = |v: &[f32]| {
        let tw = Tensor::<Cpu>::from_vec(w_data.clone(), w_shape.clone());
        let tx = Tensor::<Cpu>::from_vec(v.to_vec(), x_shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
        (tw.matvec(&tx) * &tm).sum().item()
    };
    assert_close_vec(&w.grad().expect("w grad"), &numeric_grad(&w_data, fw), "matvec/w");
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, fx), "matvec/x");
}

#[test]
fn transpose_grad() {
    // A [2,3] -> A^T [3,2], weighted by fixed M [3,2], summed.
    let a_data = vec![1.0, -2.0, 3.0, 0.5, 1.0, -1.0];
    let m_data = vec![0.7, -0.3, 1.2, 0.4, -0.8, 0.9];
    let a_shape = vec![2, 3];
    let m_shape = vec![3, 2];

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
    let t = a.transpose();
    let loss = (&t * &m).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(v.to_vec(), a_shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
        (ta.transpose() * &tm).sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, f), "transpose");
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

#[test]
fn relu_grad() {
    // Index 2 is *exactly* 0: the library's subgradient there is 0
    // (f(x) = max(x, 0), backward uses output > 0).  Central differences at
    // a kink are undefined (they give 0.5), so that element is checked
    // analytically only; all other elements get full numeric checks.
    let x_data = vec![1.5, -2.0, 0.0, 0.7, -0.3, 2.2];
    let m_data = vec![1.0, 2.0, 0.5, 1.5, 1.0, 1.0];
    let shape = vec![6];

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
    let loss = (&x.relu() * &m).sum();
    loss.backward();

    let g = x.grad().expect("x grad");
    // Exact subgradient: m_i where x_i > 0, else 0.
    for i in 0..x_data.len() {
        let expected = if x_data[i] > 0.0 { m_data[i] } else { 0.0 };
        assert!(
            (g[i] - expected).abs() < 1e-6,
            "relu grad[{i}] (x={}) analytic={} expected={}",
            x_data[i], g[i], expected
        );
    }

    // Numeric check everywhere except the kink at index 2.
    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
        (&t.relu() * &tm).sum().item()
    };
    for i in [0usize, 1, 3, 4, 5] {
        let xp = {
            let mut v = x_data.clone();
            v[i] += H;
            v
        };
        let xm = {
            let mut v = x_data.clone();
            v[i] -= H;
            v
        };
        let numeric = (f(&xp) - f(&xm)) / (2.0 * H);
        let tol = TOL_ABS + TOL_REL * numeric.abs();
        assert!(
            (g[i] - numeric).abs() <= tol,
            "relu grad[{i}] analytic={} numeric={} (x={})",
            g[i], numeric, x_data[i]
        );
    }
}

#[test]
fn sigmoid_grad() {
    let x_data = vec![-2.0, -0.5, 0.25, 1.0, 2.0, 0.0];
    let m_data = vec![1.0, 2.0, 0.5, 1.5, 1.0, 1.0];
    let shape = vec![6];

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
    let loss = (&x.sigmoid() * &m).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
        (&t.sigmoid() * &tm).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "sigmoid");
}

#[test]
fn tanh_grad() {
    let x_data = vec![-2.0, -0.5, 0.25, 1.0, 2.0, 0.0];
    let m_data = vec![1.0, 2.0, 0.5, 1.5, 1.0, 1.0];
    let shape = vec![6];

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
    let loss = (&x.tanh() * &m).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
        (&t.tanh() * &tm).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "tanh");
}

#[test]
fn softmax_1d_grad() {
    let x_data = vec![0.5, -1.0, 2.0, 0.0];
    let m_data = vec![1.0, 2.0, 0.5, 1.5];
    let shape = vec![4];

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
    let loss = (&x.softmax() * &m).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
        (&t.softmax() * &tm).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "softmax_1d");
}

#[test]
fn softmax_2d_rowwise_grad() {
    // Each row is normalized independently: perturbing row 0 must not change
    // the gradient of row-1 entries.
    let x_data = vec![0.5, -1.0, 2.0, 0.3, 1.2, -0.4];
    let m_data = vec![1.0, 0.5, 2.0, -1.0, 1.5, 0.25];
    let shape = vec![2, 3];

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
    let loss = (&x.softmax() * &m).sum();
    loss.backward();

    let f = |v: &[f32]| {
        let t = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), shape.clone());
        (&t.softmax() * &tm).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "softmax_2d");
}

// ---------------------------------------------------------------------------
// Reductions and losses
// ---------------------------------------------------------------------------

#[test]
fn sum_grad() {
    let x_data = vec![0.5, -1.2, 0.3, 2.0, -0.4, 1.1];
    let shape = vec![2, 3];

    let x = Tensor::<Cpu>::from_vec(x_data.clone(), shape.clone()).requires_grad(true);
    let loss = x.sum();
    loss.backward();

    let f = |v: &[f32]| {
        Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone()).sum().item()
    };
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, f), "sum");
}

#[test]
fn mse_loss_grad() {
    let p_data = vec![0.5, -1.0, 2.0];
    let t_data = vec![1.0, 0.0, -0.5];
    let shape = vec![3];

    let p = Tensor::<Cpu>::from_vec(p_data.clone(), shape.clone()).requires_grad(true);
    let t = Tensor::<Cpu>::from_vec(t_data.clone(), shape.clone());
    let loss = p.mse_loss(&t);
    loss.backward();

    let f = |v: &[f32]| {
        let tp = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tt = Tensor::<Cpu>::from_vec(t_data.clone(), shape.clone());
        tp.mse_loss(&tt).item()
    };
    assert_close_vec(&p.grad().expect("p grad"), &numeric_grad(&p_data, f), "mse_loss");
}

#[test]
fn bce_loss_grad() {
    // Predictions kept away from 0/1 so the epsilon clamp never engages.
    let p_data = vec![0.7, 0.3, 0.6, 0.2];
    let t_data = vec![1.0, 0.0, 1.0, 0.0];
    let shape = vec![4];

    let p = Tensor::<Cpu>::from_vec(p_data.clone(), shape.clone()).requires_grad(true);
    let t = Tensor::<Cpu>::from_vec(t_data.clone(), shape.clone());
    let loss = p.bce_loss(&t);
    loss.backward();

    let f = |v: &[f32]| {
        let tp = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tt = Tensor::<Cpu>::from_vec(t_data.clone(), shape.clone());
        tp.bce_loss(&tt).item()
    };
    assert_close_vec(&p.grad().expect("p grad"), &numeric_grad(&p_data, f), "bce_loss");
}

#[test]
fn cross_entropy_loss_grad_direct() {
    // Gradient of the CE loss w.r.t. the probability tensor itself.
    let p_data = vec![0.6, 0.4, 0.2, 0.8];
    let t_data = vec![1.0, 0.0, 0.0, 1.0];
    let shape = vec![2, 2];

    let p = Tensor::<Cpu>::from_vec(p_data.clone(), shape.clone()).requires_grad(true);
    let t = Tensor::<Cpu>::from_vec(t_data.clone(), shape.clone());
    let loss = p.cross_entropy_loss(&t);
    loss.backward();

    let f = |v: &[f32]| {
        let tp = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tt = Tensor::<Cpu>::from_vec(t_data.clone(), shape.clone());
        tp.cross_entropy_loss(&tt).item()
    };
    assert_close_vec(&p.grad().expect("p grad"), &numeric_grad(&p_data, f), "ce_direct");
}

#[test]
fn cross_entropy_loss_grad_softmax_chain() {
    // logits -> softmax -> cross_entropy -> backward: the classic
    // (p - t) / n gradient w.r.t. the logits.
    let logits_data = vec![1.0, -0.5, 0.25, 0.0, 1.5, -1.0];
    let target_data = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let shape = vec![2, 3];

    let logits = Tensor::<Cpu>::from_vec(logits_data.clone(), shape.clone()).requires_grad(true);
    let target = Tensor::<Cpu>::from_vec(target_data.clone(), shape.clone());
    let probs = logits.softmax();
    let loss = probs.cross_entropy_loss(&target);
    loss.backward();

    let f = |v: &[f32]| {
        let tl = Tensor::<Cpu>::from_vec(v.to_vec(), shape.clone());
        let tt = Tensor::<Cpu>::from_vec(target_data.clone(), shape.clone());
        tl.softmax().cross_entropy_loss(&tt).item()
    };
    assert_close_vec(
        &logits.grad().expect("logits grad"),
        &numeric_grad(&logits_data, f),
        "ce_softmax_chain",
    );
}

// ---------------------------------------------------------------------------
// Broadcasting (rhs shape is a suffix of lhs shape)
// ---------------------------------------------------------------------------

#[test]
fn broadcast_add_grad() {
    // [2,3] + [3]: rhs gradient must be summed over the broadcast dim.
    let a_data = vec![0.5, -1.2, 0.3, 2.0, -0.4, 1.1];
    let b_data = vec![0.2, -0.5, 1.0];
    let a_shape = vec![2, 3];
    let b_shape = vec![3];

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone()).requires_grad(true);
    let loss = (&a + &b).sum();
    loss.backward();

    let fa = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(v.to_vec(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone());
        (&ta + &tb).sum().item()
    };
    let fb = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(v.to_vec(), b_shape.clone());
        (&ta + &tb).sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, fa), "bcast_add/a");
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "bcast_add/b");
}

#[test]
fn broadcast_sub_grad() {
    let a_data = vec![0.5, -1.2, 0.3, 2.0, -0.4, 1.1];
    let b_data = vec![0.2, -0.5, 1.0];
    let a_shape = vec![2, 3];
    let b_shape = vec![3];

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone()).requires_grad(true);
    let loss = (&a - &b).sum();
    loss.backward();

    let fa = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(v.to_vec(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone());
        (&ta - &tb).sum().item()
    };
    let fb = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(v.to_vec(), b_shape.clone());
        (&ta - &tb).sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, fa), "bcast_sub/a");
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "bcast_sub/b");
}

/// Shared fixtures for the broadcast-mul gradient checks: [2,3] * [3].
fn broadcast_mul_data() -> (Vec<f32>, Vec<f32>, Vec<usize>, Vec<usize>) {
    (
        vec![0.5, -1.2, 0.3, 2.0, -0.4, 1.1], // a [2,3]
        vec![0.2, -0.5, 1.0],                 // b [3]
        vec![2, 3],
        vec![3],
    )
}

#[test]
fn broadcast_mul_grad_lhs() {
    // grad a = upstream * b (b cycled over rows) — computed correctly.
    let (a_data, b_data, a_shape, b_shape) = broadcast_mul_data();

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone()).requires_grad(true);
    let loss = (&a * &b).sum();
    loss.backward();

    let fa = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(v.to_vec(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone());
        (&ta * &tb).sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, fa), "bcast_mul/a");
}

#[test]
fn broadcast_mul_grad_rhs() {
    // grad b_j = sum_i a_ij
    let (a_data, b_data, a_shape, b_shape) = broadcast_mul_data();

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone()).requires_grad(true);
    let loss = (&a * &b).sum();
    loss.backward();

    let fb = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(v.to_vec(), b_shape.clone());
        (&ta * &tb).sum().item()
    };
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "bcast_mul/b");
}

// ---------------------------------------------------------------------------
// Composed chain: matmul -> relu -> sum
// ---------------------------------------------------------------------------

#[test]
fn chain_matmul_relu_sum_grad() {
    // Hand-picked so every entry of C = A @ B stays away from 0
    // (C = [[-3, 4, -1.5, 6], [2.3, -1, -0.2, -0.5]]): the ReLU kink never
    // coincides with a sample point, keeping central differences valid.
    let a_data = vec![1.0, -2.0, 3.0, 0.6, 1.0, -1.2]; // [2,3]
    let b_data = vec![
        1.0, 0.0, -1.0, 2.0, //
        0.5, 1.0, 1.0, -0.5, //
        -1.0, 2.0, 0.5, 1.0, //
    ]; // [3,4]
    let a_shape = vec![2, 3];
    let b_shape = vec![3, 4];

    // Sanity: the intermediate C has no near-zero entries.
    {
        let c = {
            let ta = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone());
            let tb = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone());
            ta.matmul(&tb)
        };
        for (i, &v) in c.data().iter().enumerate() {
            assert!(v.abs() > 1e-3, "C[{i}] = {v} too close to the ReLU kink");
        }
    }

    let a = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone()).requires_grad(true);
    let c = a.matmul(&b);
    let r = c.relu();
    let loss = r.sum();
    loss.backward();

    let fa = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(v.to_vec(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone());
        ta.matmul(&tb).relu().sum().item()
    };
    let fb = |v: &[f32]| {
        let ta = Tensor::<Cpu>::from_vec(a_data.clone(), a_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(v.to_vec(), b_shape.clone());
        ta.matmul(&tb).relu().sum().item()
    };
    assert_close_vec(&a.grad().expect("a grad"), &numeric_grad(&a_data, fa), "chain/a");
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "chain/b");
}

#[test]
fn chain_linear_layer_grad() {
    // Linear forward path (matvec + bias broadcast) end to end:
    // y = W @ x + b, weighted by fixed m, summed.  Checks grads of W, x, b.
    let w_data = vec![1.0, -2.0, 3.0, 0.5, 1.0, -1.0]; // [2,3]
    let x_data = vec![0.7, -0.4, 1.2];
    let b_data = vec![0.25, -0.5];
    let m_data = vec![1.5, -0.5];
    let w_shape = vec![2, 3];
    let x_shape = vec![3];
    let b_shape = vec![2];
    let m_shape = vec![2];

    let w = Tensor::<Cpu>::from_vec(w_data.clone(), w_shape.clone()).requires_grad(true);
    let x = Tensor::<Cpu>::from_vec(x_data.clone(), x_shape.clone()).requires_grad(true);
    let b = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone()).requires_grad(true);
    let m = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());

    let y = w.matvec(&x);
    let z = &y + &b;
    let loss = (&z * &m).sum();
    loss.backward();

    let fw = |v: &[f32]| {
        let tw = Tensor::<Cpu>::from_vec(v.to_vec(), w_shape.clone());
        let tx = Tensor::<Cpu>::from_vec(x_data.clone(), x_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
        ((tw.matvec(&tx) + &tb) * &tm).sum().item()
    };
    let fx = |v: &[f32]| {
        let tw = Tensor::<Cpu>::from_vec(w_data.clone(), w_shape.clone());
        let tx = Tensor::<Cpu>::from_vec(v.to_vec(), x_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(b_data.clone(), b_shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
        ((tw.matvec(&tx) + &tb) * &tm).sum().item()
    };
    let fb = |v: &[f32]| {
        let tw = Tensor::<Cpu>::from_vec(w_data.clone(), w_shape.clone());
        let tx = Tensor::<Cpu>::from_vec(x_data.clone(), x_shape.clone());
        let tb = Tensor::<Cpu>::from_vec(v.to_vec(), b_shape.clone());
        let tm = Tensor::<Cpu>::from_vec(m_data.clone(), m_shape.clone());
        ((tw.matvec(&tx) + &tb) * &tm).sum().item()
    };
    assert_close_vec(&w.grad().expect("w grad"), &numeric_grad(&w_data, fw), "linear_chain/w");
    assert_close_vec(&x.grad().expect("x grad"), &numeric_grad(&x_data, fx), "linear_chain/x");
    assert_close_vec(&b.grad().expect("b grad"), &numeric_grad(&b_data, fb), "linear_chain/b");
}
