//! Forward-correctness tests: shapes, element values, broadcast semantics,
//! numerical stability, edge cases and panic behavior of the tensor API.
//!
//! Everything here is checked against hand-computed values; no autograd is
//! involved except where noted.

use mlrust::prelude::*;

fn assert_close_vec(actual: &[f32], expected: &[f32], what: &str, tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{what}: [{i}] actual={a} expected={e} (tol={tol})"
        );
    }
}

// ---------------------------------------------------------------------------
// Shapes after every op
// ---------------------------------------------------------------------------

#[test]
fn shapes_after_ops() {
    let a = Tensor::<Cpu>::from_vec(vec![1.0; 6], vec![2, 3]);
    let b = Tensor::<Cpu>::from_vec(vec![2.0; 6], vec![2, 3]);
    let r = Tensor::<Cpu>::from_vec(vec![3.0; 3], vec![3]);

    assert_eq!((&a + &b).shape(), vec![2, 3]);
    assert_eq!((&a - &b).shape(), vec![2, 3]);
    assert_eq!((&a * &b).shape(), vec![2, 3]);
    assert_eq!((-&a).shape(), vec![2, 3]);
    assert_eq!((&a * 2.0).shape(), vec![2, 3]);
    assert_eq!((&a / 2.0).shape(), vec![2, 3]);
    assert_eq!((&a + 1.0).shape(), vec![2, 3]);
    assert_eq!((&a - 1.0).shape(), vec![2, 3]);

    // broadcasting keeps the lhs shape
    assert_eq!((&a + &r).shape(), vec![2, 3]);
    assert_eq!((&a - &r).shape(), vec![2, 3]);
    assert_eq!((&a * &r).shape(), vec![2, 3]);

    // activations / softmax / transpose
    assert_eq!(a.relu().shape(), vec![2, 3]);
    assert_eq!(a.sigmoid().shape(), vec![2, 3]);
    assert_eq!(a.tanh().shape(), vec![2, 3]);
    assert_eq!(a.softmax().shape(), vec![2, 3]);
    assert_eq!(a.transpose().shape(), vec![3, 2]);
    assert_eq!(a.sum().shape(), vec![1]);
    assert_eq!(a.linear_act().shape(), vec![2, 3]);

    // matmul / matvec
    let m = Tensor::<Cpu>::from_vec(vec![1.0; 6], vec![3, 2]);
    let v = Tensor::<Cpu>::from_vec(vec![1.0; 2], vec![2]);
    assert_eq!(a.matmul(&m).shape(), vec![2, 2]);
    assert_eq!(m.matvec(&v).shape(), vec![3]);

    // losses are scalar-shaped
    let t = Tensor::<Cpu>::from_vec(vec![0.5; 6], vec![2, 3]);
    assert_eq!(a.mse_loss(&t).shape(), vec![1]);
    assert_eq!(a.bce_loss(&t).shape(), vec![1]);
    assert_eq!(a.softmax().cross_entropy_loss(&t).shape(), vec![1]);
}

// ---------------------------------------------------------------------------
// Broadcasting element-by-element
// ---------------------------------------------------------------------------

#[test]
fn broadcast_add_elementwise() {
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let r = Tensor::<Cpu>::from_vec(vec![10.0, 20.0, 30.0], vec![3]);
    let out = (&a + &r).data();
    assert_close_vec(
        &out,
        &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0],
        "bcast_add",
        1e-6,
    );
}

#[test]
fn broadcast_sub_elementwise() {
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let r = Tensor::<Cpu>::from_vec(vec![10.0, 20.0, 30.0], vec![3]);
    let out = (&a - &r).data();
    assert_close_vec(
        &out,
        &[-9.0, -18.0, -27.0, -6.0, -15.0, -24.0],
        "bcast_sub",
        1e-6,
    );
}

#[test]
fn broadcast_mul_elementwise() {
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let r = Tensor::<Cpu>::from_vec(vec![10.0, 20.0, 30.0], vec![3]);
    let out = (&a * &r).data();
    assert_close_vec(
        &out,
        &[10.0, 40.0, 90.0, 40.0, 100.0, 180.0],
        "bcast_mul",
        1e-6,
    );
}

#[test]
fn broadcast_equal_shapes_still_work() {
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
    let b = Tensor::<Cpu>::from_vec(vec![4.0, 5.0, 6.0], vec![3]);
    assert_close_vec(&(&a + &b).data(), &[5.0, 7.0, 9.0], "add_equal", 1e-6);
    assert_close_vec(&(&a - &b).data(), &[-3.0, -3.0, -3.0], "sub_equal", 1e-6);
    assert_close_vec(&(&a * &b).data(), &[4.0, 10.0, 18.0], "mul_equal", 1e-6);
}

// ---------------------------------------------------------------------------
// Softmax
// ---------------------------------------------------------------------------

#[test]
fn softmax_1d_values_and_sum() {
    let x = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
    let p = x.softmax().data();
    // stable softmax of [1,2,3]: exp(v - 3) normalized
    let e: Vec<f32> = [1.0f32, 2.0, 3.0].iter().map(|v| (v - 3.0).exp()).collect();
    let s: f32 = e.iter().sum();
    let expected: Vec<f32> = e.iter().map(|v| v / s).collect();
    assert_close_vec(&p, &expected, "softmax_1d", 1e-6);
    let sum: f32 = p.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "softmax row sum = {sum}");
}

#[test]
fn softmax_2d_rows_sum_to_one() {
    manual_seed(11);
    let x = Tensor::<Cpu>::randn(&[3, 4]);
    let p = x.softmax().data();
    for row in p.as_chunks::<4>().0 {
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row sum = {sum}");
        assert!(row.iter().all(|&v| v > 0.0 && v <= 1.0), "probabilities out of range");
    }
}

#[test]
fn softmax_rows_are_independent() {
    // Perturbing one entry of a row must leave the other row untouched.
    let x = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let p = x.softmax().data();
    let row0_sum: f32 = p[0..3].iter().sum();
    let row1_sum: f32 = p[3..6].iter().sum();
    assert!((row0_sum - 1.0).abs() < 1e-6);
    assert!((row1_sum - 1.0).abs() < 1e-6);
    // row 1 of softmax([4,5,6]) must equal softmax of that row alone
    let solo = Tensor::<Cpu>::from_vec(vec![4.0, 5.0, 6.0], vec![3]).softmax().data();
    assert_close_vec(&p[3..6], &solo, "softmax_row_independence", 1e-6);
}

#[test]
fn softmax_numerically_stable_for_large_inputs() {
    // Naive exp(1000) overflows; the max-shift must keep this finite.
    let x = Tensor::<Cpu>::from_vec(vec![1000.0, -1000.0], vec![2]);
    let p = x.softmax().data();
    assert_close_vec(&p, &[1.0, 0.0], "softmax_stability", 1e-6);

    let x = Tensor::<Cpu>::from_vec(vec![-1000.0, 1000.0], vec![2]);
    let p = x.softmax().data();
    assert_close_vec(&p, &[0.0, 1.0], "softmax_stability2", 1e-6);

    let x = Tensor::<Cpu>::from_vec(vec![1000.0, 1000.0], vec![2]);
    let p = x.softmax().data();
    assert_close_vec(&p, &[0.5, 0.5], "softmax_stability3", 1e-6);

    let x = Tensor::<Cpu>::from_vec(vec![-1000.0, -1000.0], vec![2]);
    let p = x.softmax().data();
    assert_close_vec(&p, &[0.5, 0.5], "softmax_stability4", 1e-6);
}

// ---------------------------------------------------------------------------
// Transpose / sum / scalar ops / activations
// ---------------------------------------------------------------------------

#[test]
fn transpose_2d_values() {
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let t = a.transpose();
    assert_eq!(t.shape(), vec![3, 2]);
    assert_close_vec(&t.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], "transpose", 1e-6);
    // double transpose is the identity
    let tt = t.transpose();
    assert_close_vec(&tt.data(), &a.data(), "transpose_twice", 1e-6);
    assert_eq!(tt.shape(), vec![2, 3]);
}

#[test]
fn sum_reduction_values() {
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let s = a.sum();
    assert_eq!(s.shape(), vec![1]);
    assert!((s.item() - 10.0).abs() < 1e-6);
}

#[test]
fn scalar_ops_values() {
    let t = Tensor::<Cpu>::from_vec(vec![1.0, -2.0, 0.5], vec![3]);
    assert_close_vec(&(&t * 2.0).data(), &[2.0, -4.0, 1.0], "scalar_mul", 1e-6);
    assert_close_vec(&(2.0 * &t).data(), &[2.0, -4.0, 1.0], "scalar_mul_rev", 1e-6);
    assert_close_vec(&(&t / 2.0).data(), &[0.5, -1.0, 0.25], "scalar_div", 1e-6);
    assert_close_vec(&(&t + 1.5).data(), &[2.5, -0.5, 2.0], "scalar_add", 1e-6);
    assert_close_vec(&(&t - 1.5).data(), &[-0.5, -3.5, -1.0], "scalar_sub", 1e-6);
    assert_close_vec(&(-&t).data(), &[-1.0, 2.0, -0.5], "neg", 1e-6);
    // owned forms produce the same values
    assert_close_vec(&(t.clone() * 2.0).data(), &[2.0, -4.0, 1.0], "owned_scalar_mul", 1e-6);
    assert_close_vec(&(t.clone() / 2.0).data(), &[0.5, -1.0, 0.25], "owned_scalar_div", 1e-6);
    assert_close_vec(&(-t.clone()).data(), &[-1.0, 2.0, -0.5], "owned_neg", 1e-6);
}

#[test]
fn activation_values() {
    let x = Tensor::<Cpu>::from_vec(vec![-2.0, -1.0, 0.0, 1.0, 2.0], vec![5]);
    assert_close_vec(
        &x.relu().data(),
        &[0.0, 0.0, 0.0, 1.0, 2.0],
        "relu",
        1e-6,
    );
    assert_close_vec(
        &x.sigmoid().data(),
        &[
            1.0 / (1.0 + (-(-2.0f32)).exp()),
            1.0 / (1.0 + 1.0f32.exp()),
            0.5,
            1.0 / (1.0 + (-1.0f32).exp()),
            1.0 / (1.0 + (-2.0f32).exp()),
        ],
        "sigmoid",
        1e-6,
    );
    assert_close_vec(
        &x.tanh().data(),
        &[-2.0f32.tanh(), -1.0f32.tanh(), 0.0, 1.0f32.tanh(), 2.0f32.tanh()],
        "tanh",
        1e-6,
    );
    // linear_act passes values through unchanged
    assert_close_vec(&x.linear_act().data(), &[-2.0, -1.0, 0.0, 1.0, 2.0], "linear_act", 0.0);
}

#[test]
fn matmul_values() {
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let b = Tensor::<Cpu>::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);
    let c = a.matmul(&b);
    assert_eq!(c.shape(), vec![2, 2]);
    // [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
    assert_close_vec(&c.data(), &[19.0, 22.0, 43.0, 50.0], "matmul", 1e-5);

    // rectangular: [2,3] @ [3,1]
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 0.0, 2.0, -1.0, 0.5, 3.0], vec![2, 3]);
    let b = Tensor::<Cpu>::from_vec(vec![2.0, 1.0, -1.0], vec![3, 1]);
    let c = a.matmul(&b);
    assert_eq!(c.shape(), vec![2, 1]);
    // row0: 1*2 + 0*1 + 2*(-1) = 0 ; row1: -1*2 + 0.5*1 + 3*(-1) = -4.5
    assert_close_vec(&c.data(), &[0.0, -4.5], "matmul_rect", 1e-5);
}

#[test]
fn matvec_values() {
    let w = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let x = Tensor::<Cpu>::from_vec(vec![5.0, 6.0], vec![2]);
    let y = w.matvec(&x);
    assert_eq!(y.shape(), vec![2]);
    assert_close_vec(&y.data(), &[17.0, 39.0], "matvec", 1e-5);
}

// ---------------------------------------------------------------------------
// Loss values (forward only)
// ---------------------------------------------------------------------------

#[test]
fn loss_forward_values() {
    // MSE: mean((p - t)^2)
    let p = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
    let t = Tensor::<Cpu>::from_vec(vec![2.0, 2.0, 2.0], vec![3]);
    let v = p.mse_loss(&t).item();
    assert!((v - (1.0 + 0.0 + 1.0) / 3.0).abs() < 1e-6, "mse = {v}");

    // BCE: -mean(t*log(p) + (1-t)*log(1-p))
    let p = Tensor::<Cpu>::from_vec(vec![0.5, 0.25], vec![2]);
    let t = Tensor::<Cpu>::from_vec(vec![1.0, 0.0], vec![2]);
    let expected = (-0.5f32.ln() - 0.75f32.ln()) / 2.0;
    let v = p.bce_loss(&t).item();
    assert!((v - expected).abs() < 1e-5, "bce = {v}, expected {expected}");

    // CE on softmax outputs with one-hot targets, divided by element count
    let probs = Tensor::<Cpu>::from_vec(vec![0.7, 0.2, 0.1], vec![1, 3]);
    let onehot = Tensor::<Cpu>::from_vec(vec![1.0, 0.0, 0.0], vec![1, 3]);
    let expected = -((0.7f32 + 1e-7).ln()) / 3.0;
    let v = probs.cross_entropy_loss(&onehot).item();
    assert!((v - expected).abs() < 1e-5, "ce = {v}, expected {expected}");
}

// ---------------------------------------------------------------------------
// Edge cases: empty tensors, 0-dim tensors, constructors
// ---------------------------------------------------------------------------

#[test]
fn zeros_ones_shapes_and_values() {
    let z = Tensor::<Cpu>::zeros(&[2, 3]);
    assert_eq!(z.shape(), vec![2, 3]);
    assert!(z.data().iter().all(|&v| v == 0.0));
    let o = Tensor::<Cpu>::ones(&[2, 3]);
    assert_eq!(o.shape(), vec![2, 3]);
    assert!(o.data().iter().all(|&v| v == 1.0));

    // 0-dim (scalar-shaped) tensors
    let s = Tensor::<Cpu>::ones(&[]);
    assert_eq!(s.shape(), vec![]);
    assert!((s.item() - 1.0).abs() < 1e-6);
    let z0 = Tensor::<Cpu>::zeros(&[]);
    assert!((z0.item()).abs() < 1e-6);
    assert_eq!(s.sum().shape(), vec![1]);
    assert!((s.sum().item() - 1.0).abs() < 1e-6);
}

#[test]
fn empty_tensors_edge_cases() {
    let z = Tensor::<Cpu>::zeros(&[0]);
    assert_eq!(z.shape(), vec![0]);
    assert!(z.data().is_empty());

    // reductions and elementwise ops behave on empty data
    let s = z.sum();
    assert_eq!(s.shape(), vec![1]);
    assert!((s.item()).abs() < 1e-6, "sum of empty = 0");

    let z2 = Tensor::<Cpu>::zeros(&[0]);
    assert_eq!((&z + &z2).shape(), vec![0]);
    assert!(z.relu().data().is_empty());
    assert!(z.sigmoid().data().is_empty());
    assert!(z.tanh().data().is_empty());
    assert!(z.softmax().data().is_empty());

    // 2-D with a zero column
    let e = Tensor::<Cpu>::zeros(&[2, 0]);
    assert_eq!(e.shape(), vec![2, 0]);
    assert!(e.data().is_empty());
    assert_eq!(e.softmax().shape(), vec![2, 0]);
}

#[test]
#[should_panic(expected = "item() on tensor with")]
fn item_panics_on_multi_element() {
    let t = Tensor::<Cpu>::from_vec(vec![1.0, 2.0], vec![2]);
    let _ = t.item();
}

#[test]
#[should_panic(expected = "item() on tensor with")]
fn item_panics_on_empty() {
    let t = Tensor::<Cpu>::zeros(&[0]);
    let _ = t.item();
}

#[test]
#[should_panic(expected = "from_vec: data length")]
fn from_vec_length_mismatch_panics() {
    let _ = Tensor::<Cpu>::from_vec(vec![1.0, 2.0], vec![3]);
}

#[test]
#[should_panic(expected = "Add shape mismatch")]
fn shape_mismatch_add_panics() {
    let a = Tensor::<Cpu>::zeros(&[2, 3]);
    let b = Tensor::<Cpu>::zeros(&[4]);
    let _ = &a + &b; // [4] is not a suffix of [2,3]
}

#[test]
#[should_panic(expected = "matmul shape mismatch")]
fn matmul_shape_mismatch_panics() {
    let a = Tensor::<Cpu>::zeros(&[2, 3]);
    let b = Tensor::<Cpu>::zeros(&[2, 3]);
    let _ = a.matmul(&b); // inner dims 3 != 2
}

#[test]
#[should_panic(expected = "matvec shape mismatch")]
fn matvec_shape_mismatch_panics() {
    let w = Tensor::<Cpu>::zeros(&[2, 3]);
    let x = Tensor::<Cpu>::zeros(&[2]); // needs len == 3
    let _ = w.matvec(&x);
}

#[test]
#[should_panic(expected = "transpose: only 2-D")]
fn transpose_1d_panics() {
    let t = Tensor::<Cpu>::zeros(&[3]);
    let _ = t.transpose(); // only 2-D supported
}

#[test]
#[should_panic(expected = "Div by zero scalar")]
fn div_by_zero_scalar_panics() {
    let t = Tensor::<Cpu>::ones(&[2]);
    let _ = &t / 0.0f32;
}

#[test]
fn display_and_debug_do_not_panic() {
    let small = Tensor::<Cpu>::from_vec(vec![1.0, 2.0], vec![2]);
    let big = Tensor::<Cpu>::from_vec(vec![1.0; 20], vec![4, 5]);
    let s = format!("{small}");
    assert!(s.contains("Tensor(shape=[2]"));
    let s = format!("{big:?}");
    assert!(s.contains("..."), "debug preview should truncate >8 elements: {s}");
    let s = format!("{:?}", small);
    assert!(s.contains("shape=[2]"));
}

// ---------------------------------------------------------------------------
// Ownership / operator-combination coverage
// ---------------------------------------------------------------------------

#[test]
fn operator_ownership_combinations() {
    // All four ownership combinations of the binary ops must exist and agree.
    let a = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
    let b = Tensor::<Cpu>::from_vec(vec![4.0, 5.0, 6.0], vec![3]);

    let r1 = (&a + &b).data();
    let r2 = (a.clone() + b.clone()).data();
    let r3 = (a.clone() + &b).data();
    let r4 = (&a + b.clone()).data();
    for r in [&r2, &r3, &r4] {
        assert_close_vec(r, &r1, "add ownership", 0.0);
    }

    let r1 = (&a * &b).data();
    let r2 = (a.clone() * b.clone()).data();
    let r3 = (a.clone() * &b).data();
    let r4 = (&a * b.clone()).data();
    for r in [&r2, &r3, &r4] {
        assert_close_vec(r, &r1, "mul ownership", 0.0);
    }

    let r1 = (&a - &b).data();
    let r2 = (a.clone() - b.clone()).data();
    let r3 = (a.clone() - &b).data();
    let r4 = (&a - b.clone()).data();
    for r in [&r2, &r3, &r4] {
        assert_close_vec(r, &r1, "sub ownership", 0.0);
    }

    // scalar ops in both directions and both ownerships
    assert_close_vec(&(&a * 2.0).data(), &[2.0, 4.0, 6.0], "ref mul scalar", 0.0);
    assert_close_vec(&(a.clone() * 2.0).data(), &[2.0, 4.0, 6.0], "owned mul scalar", 0.0);
    assert_close_vec(&(2.0 * &a).data(), &[2.0, 4.0, 6.0], "f32 mul tensor", 0.0);
    assert_close_vec(&(&a + 1.0).data(), &[2.0, 3.0, 4.0], "ref add scalar", 0.0);
    assert_close_vec(&(a.clone() + 1.0).data(), &[2.0, 3.0, 4.0], "owned add scalar", 0.0);
    assert_close_vec(&(&a - 1.0).data(), &[0.0, 1.0, 2.0], "ref sub scalar", 0.0);
    assert_close_vec(&(a.clone() - 1.0).data(), &[0.0, 1.0, 2.0], "owned sub scalar", 0.0);

    // neg in both ownerships
    assert_close_vec(&(-&a).data(), &[-1.0, -2.0, -3.0], "ref neg", 0.0);
    assert_close_vec(&(-a.clone()).data(), &[-1.0, -2.0, -3.0], "owned neg", 0.0);
}

// ---------------------------------------------------------------------------
// Grad-tracking flags
// ---------------------------------------------------------------------------

#[test]
fn requires_grad_flag_and_empty_grad() {
    let plain = Tensor::<Cpu>::from_vec(vec![1.0], vec![1]);
    assert!(!plain.is_requires_grad());
    // requires_grad consumes self and returns it (builder style)
    let tracked = plain.clone().requires_grad(true);
    assert!(tracked.is_requires_grad());
    assert!(tracked.grad().is_none(), "grad() before backward is None");
    assert!(!plain.clone().requires_grad(false).is_requires_grad());
}

#[test]
fn randn_is_deterministic_under_seed() {
    manual_seed(5);
    let t1 = Tensor::<Cpu>::randn(&[2, 3]);
    manual_seed(5);
    let t2 = Tensor::<Cpu>::randn(&[2, 3]);
    assert_eq!(t1.shape(), vec![2, 3]);
    assert!(t1.data().iter().all(|v| v.is_finite()));
    // same seed on the same thread -> identical draws
    assert_close_vec(&t1.data(), &t2.data(), "randn seeded", 0.0);
}
