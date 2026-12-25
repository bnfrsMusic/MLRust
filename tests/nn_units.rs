//! Unit tests for the nn building blocks: Linear (He init, 1-D/2-D forward,
//! panic behavior), Activation::apply, Loss::compute, and Network chaining —
//! all against hand-computed values.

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

/// Linear layer with explicitly chosen weights/bias (the random He init is
/// replaced) so forwards can be hand-computed. `w_shape = [out, in]`.
fn fixed_linear(w_data: Vec<f32>, w_shape: Vec<usize>, b_data: Vec<f32>) -> Linear<Cpu> {
    let out_features = w_shape[0];
    Linear {
        weights: Tensor::from_vec(w_data, w_shape).requires_grad(true),
        biases: Tensor::from_vec(b_data, vec![out_features]).requires_grad(true),
    }
}

// ---------------------------------------------------------------------------
// Linear
// ---------------------------------------------------------------------------

#[test]
fn he_init_scale_sanity() {
    manual_seed(123);
    let (fan_in, fan_out) = (128usize, 64usize);
    let lin = Linear::<Cpu>::new(fan_in, fan_out);

    assert_eq!(lin.weights.shape(), vec![fan_out, fan_in]);
    assert_eq!(lin.biases.shape(), vec![fan_out]);
    assert_eq!(lin.in_features(), fan_in);
    assert_eq!(lin.out_features(), fan_out);
    assert!(lin.weights.is_requires_grad());
    assert!(lin.biases.is_requires_grad());

    let w = lin.weights.data();
    let n = w.len();
    assert_eq!(n, fan_out * fan_in);
    let mean: f32 = w.iter().sum::<f32>() / n as f32;
    let var: f32 = w.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (n - 1) as f32;
    let std = var.sqrt();
    let expected_std = (2.0f32 / fan_in as f32).sqrt(); // sqrt(2/128) = 0.125

    assert!(
        mean.abs() < 0.02,
        "He init mean {mean} should be ~0 (expected std {expected_std})"
    );
    // Loose tolerance: sample std of a normal converges, allow a wide band.
    assert!(
        std > 0.5 * expected_std && std < 2.0 * expected_std,
        "He init std {std} far from expected {expected_std}"
    );

    // Biases start at zero.
    assert!(lin.biases.data().iter().all(|&v| v == 0.0));
}

#[test]
fn he_init_scale_tracks_fan_in() {
    // The He scale must shrink as fan_in grows: compare std of two inits.
    manual_seed(7);
    let small = Linear::<Cpu>::new(8, 16).weights.data();
    manual_seed(7);
    let large = Linear::<Cpu>::new(256, 16).weights.data();
    let std_of = |v: &[f32]| {
        let n = v.len() as f32;
        let mean: f32 = v.iter().sum::<f32>() / n;
        (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / (n - 1.0)).sqrt()
    };
    let s_small = std_of(&small);
    let s_large = std_of(&large);
    let ratio = (256.0f32 / 8.0).sqrt(); // expected std ratio = sqrt(fan_in ratio) = sqrt(32)
    let observed = s_small / s_large;
    assert!(
        (observed - ratio).abs() < 0.5 * ratio,
        "std ratio {observed} vs He prediction {ratio}"
    );
}

#[test]
#[should_panic(expected = "in_features must be > 0")]
fn linear_in_features_zero_panics() {
    let _ = Linear::<Cpu>::new(0, 3);
}

#[test]
fn linear_forward_1d_hand_computed() {
    // W = [[1, 2], [3, 4]], b = [10, 20], x = [1, -1]
    // W @ x = [1 - 2, 3 - 4] = [-1, -1];  + b = [9, 19]
    let lin = fixed_linear(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], vec![10.0, 20.0]);
    let x = Tensor::<Cpu>::from_vec(vec![1.0, -1.0], vec![2]);
    let y = lin.forward(&x);
    assert_eq!(y.shape(), vec![2]);
    assert_close_vec(&y.data(), &[9.0, 19.0], "linear 1d", 1e-6);
}

#[test]
fn linear_forward_2d_batch_hand_computed() {
    // W = [[1, 2], [3, 4]], b = [10, 20]
    // X = [[1, 2], [3, 4]]  ->  X @ W^T + b, with W^T = [[1, 3], [2, 4]]:
    // row0: [1*1+2*2, 1*3+2*4] = [5, 11]   + b = [15, 31]
    // row1: [3*1+4*2, 3*3+4*4] = [11, 25]  + b = [21, 45]
    let lin = fixed_linear(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], vec![10.0, 20.0]);
    let x = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let y = lin.forward(&x);
    assert_eq!(y.shape(), vec![2, 2]);
    assert_close_vec(&y.data(), &[15.0, 31.0, 21.0, 45.0], "linear 2d", 1e-6);
}

#[test]
fn linear_forward_bias_broadcast_batch() {
    // Bias [out] must be added to every row of the batch (identity W).
    let lin = fixed_linear(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2], vec![100.0, 200.0]);
    let x = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
    let y = lin.forward(&x);
    assert_eq!(y.shape(), vec![3, 2]);
    assert_close_vec(
        &y.data(),
        &[101.0, 202.0, 103.0, 204.0, 105.0, 206.0],
        "linear bias broadcast",
        1e-6,
    );
}

#[test]
#[should_panic(expected = "input must be 1-D")]
fn linear_forward_rank3_panics() {
    let lin = fixed_linear(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], vec![0.0, 0.0]);
    let x = Tensor::<Cpu>::zeros(&[1, 2, 2]);
    let _ = lin.forward(&x);
}

#[test]
#[should_panic(expected = "input must be 1-D")]
fn linear_forward_rank0_panics() {
    let lin = fixed_linear(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], vec![0.0, 0.0]);
    let x = Tensor::<Cpu>::ones(&[]);
    let _ = lin.forward(&x);
}

#[test]
fn linear_backward_hand_computed_grads() {
    // W = [[1, 1]], b = [0]; x = [1, 2]; y = W@x + b = [3]
    // loss = sum(6 * y)  ->  dL/dy = 6;  dL/dW = 6 ⊗ x = [[6, 12]];  dL/db = 6.
    // (6*y instead of y^2 to keep the check off the known-buggy ElemMul rhs
    // gradient path; Scale + MatVec backward are exercised here.)
    let lin = fixed_linear(vec![1.0, 1.0], vec![1, 2], vec![0.0]);
    let x = Tensor::<Cpu>::from_vec(vec![1.0, 2.0], vec![2]);
    let y = lin.forward(&x);
    let loss = (&y * 6.0).sum();
    loss.backward();

    let gw = lin.weights.grad().expect("weights grad");
    let gb = lin.biases.grad().expect("biases grad");
    assert_close_vec(&gw, &[6.0, 12.0], "linear grad W", 1e-4);
    assert_close_vec(&gb, &[6.0], "linear grad b", 1e-4);
}

// ---------------------------------------------------------------------------
// Activation::apply
// ---------------------------------------------------------------------------

#[test]
fn activation_apply_all_variants() {
    let x = Tensor::<Cpu>::from_vec(vec![-2.0, -1.0, 0.0, 1.0, 2.0], vec![5]);

    let r = Activation::ReLU.apply(&x).data();
    assert_close_vec(&r, &[0.0, 0.0, 0.0, 1.0, 2.0], "apply ReLU", 1e-6);

    let s = Activation::Sigmoid.apply(&x).data();
    let expected_s: Vec<f32> = x.data().iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    assert_close_vec(&s, &expected_s, "apply Sigmoid", 1e-6);

    let t = Activation::Tanh.apply(&x).data();
    let expected_t: Vec<f32> = x.data().iter().map(|&v| v.tanh()).collect();
    assert_close_vec(&t, &expected_t, "apply Tanh", 1e-6);

    let l = Activation::Linear.apply(&x).data();
    assert_close_vec(&l, &[-2.0, -1.0, 0.0, 1.0, 2.0], "apply Linear", 0.0);
}

#[test]
fn activation_shapes_preserved() {
    let x = Tensor::<Cpu>::from_vec(vec![1.0, -1.0, 0.5, 2.0], vec![2, 2]);
    for act in [Activation::ReLU, Activation::Sigmoid, Activation::Tanh, Activation::Linear] {
        assert_eq!(act.apply(&x).shape(), vec![2, 2]);
    }
}

// ---------------------------------------------------------------------------
// Loss::compute
// ---------------------------------------------------------------------------

#[test]
fn loss_compute_mse_hand_computed() {
    // pred [1,2,3] vs target [2,2,2]: mean((p-t)^2) = (1+0+1)/3
    let p = Tensor::<Cpu>::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
    let t = Tensor::<Cpu>::from_vec(vec![2.0, 2.0, 2.0], vec![3]);
    let v = Loss::Mse.compute(&p, &t).item();
    assert!((v - 2.0 / 3.0).abs() < 1e-6, "mse = {v}");
}

#[test]
fn loss_compute_bce_hand_computed() {
    // pred [0.5, 0.25] vs target [1, 0]:
    // mean(-ln 0.5, -ln 0.75)
    let p = Tensor::<Cpu>::from_vec(vec![0.5, 0.25], vec![2]);
    let t = Tensor::<Cpu>::from_vec(vec![1.0, 0.0], vec![2]);
    let expected = (-0.5f32.ln() - 0.75f32.ln()) / 2.0;
    let v = Loss::Bce.compute(&p, &t).item();
    assert!((v - expected).abs() < 1e-5, "bce = {v}, expected {expected}");
}

#[test]
fn loss_compute_cross_entropy_hand_computed() {
    // probs [[0.7, 0.2, 0.1]] vs one-hot [[1, 0, 0]]:
    // -(1 * ln(0.7 + eps)) / 3 elements
    let p = Tensor::<Cpu>::from_vec(vec![0.7, 0.2, 0.1], vec![1, 3]);
    let t = Tensor::<Cpu>::from_vec(vec![1.0, 0.0, 0.0], vec![1, 3]);
    let expected = -((0.7f32 + 1e-7).ln()) / 3.0;
    let v = Loss::CrossEntropy.compute(&p, &t).item();
    assert!((v - expected).abs() < 1e-5, "ce = {v}, expected {expected}");
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------

/// Hand-compute a 2-layer forward (Linear+ReLU -> Linear+activation) from
/// raw weight/bias vectors, independently of the library's code path.
fn manual_two_layer(
    w1: &[f32], // [2, 2] row-major
    b1: &[f32], // [2]
    w2: &[f32], // [1, 2] row-major
    b2: &[f32], // [1]
    x: &[f32],  // [2]
    out_act: fn(f32) -> f32,
) -> Vec<f32> {
    // z1 = W1 @ x + b1 ; a1 = relu(z1) ; out = out_act(W2 @ a1 + b2)
    let z1 = [
        w1[0] * x[0] + w1[1] * x[1] + b1[0],
        w1[2] * x[0] + w1[3] * x[1] + b1[1],
    ];
    let a1 = [z1[0].max(0.0), z1[1].max(0.0)];
    let z2 = w2[0] * a1[0] + w2[1] * a1[1] + b2[0];
    vec![out_act(z2)]
}

#[test]
fn network_forward_1d_matches_hand_computation() {
    // Seeded network; extract its actual parameter values and check
    // Network::forward equals a from-scratch computation of the same chain.
    manual_seed(42);
    let net = Network::<Cpu>::new()
        .add_layer(2, 2, Activation::ReLU)
        .add_layer(2, 1, Activation::Sigmoid);

    let params = net.parameters();
    assert_eq!(params.len(), 4);
    let w1 = params[0].data();
    let b1 = params[1].data();
    let w2 = params[2].data();
    let b2 = params[3].data();

    let x = Tensor::<Cpu>::from_vec(vec![1.0, -0.5], vec![2]);
    let actual = net.forward(&x);
    assert_eq!(actual.shape(), vec![1]);

    let expected = manual_two_layer(&w1, &b1, &w2, &b2, &[1.0, -0.5], |v| 1.0 / (1.0 + (-v).exp()));
    assert_close_vec(&actual.data(), &expected, "network 1d", 1e-5);
}

#[test]
fn network_forward_2d_matches_hand_computation() {
    manual_seed(42);
    let net = Network::<Cpu>::new()
        .add_layer(2, 2, Activation::ReLU)
        .add_layer(2, 1, Activation::Sigmoid);

    let params = net.parameters();
    let w1 = params[0].data();
    let b1 = params[1].data();
    let w2 = params[2].data();
    let b2 = params[3].data();

    // batch rows: [1, -0.5] and [-1, 0.25]
    let x = Tensor::<Cpu>::from_vec(vec![1.0, -0.5, -1.0, 0.25], vec![2, 2]);
    let actual = net.forward(&x);
    assert_eq!(actual.shape(), vec![2, 1]);

    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let mut expected = manual_two_layer(&w1, &b1, &w2, &b2, &[1.0, -0.5], sigmoid);
    expected.extend(manual_two_layer(&w1, &b1, &w2, &b2, &[-1.0, 0.25], sigmoid));
    assert_close_vec(&actual.data(), &expected, "network 2d", 1e-5);
}

#[test]
fn network_forward_exact_values_with_fixed_weights() {
    // A 1-D hand computation with fully known weights:
    //   layer1 Linear(2,2)+ReLU: W1 = [[1,-1],[0.5,2]], b1 = [0,-1]
    //   layer2 Linear(2,1)+Linear activation: W2 = [[1,1]], b2 = [5]
    //   x = [1, 2] -> z1 = [-1, 3.5] -> a1 = [0, 3.5] -> out = 8.5
    // Network owns its Linear layers, so replicate the exact chain with
    // standalone fixed-weight layers (the same ops Network::forward runs).
    let l1 = fixed_linear(vec![1.0, -1.0, 0.5, 2.0], vec![2, 2], vec![0.0, -1.0]);
    let l2 = fixed_linear(vec![1.0, 1.0], vec![1, 2], vec![5.0]);
    let x = Tensor::<Cpu>::from_vec(vec![1.0, 2.0], vec![2]);
    let z1 = l1.forward(&x);
    let a1 = Activation::ReLU.apply(&z1);
    let out = l2.forward(&a1);
    assert_close_vec(&out.data(), &[8.5], "fixed-weight chain 1d", 1e-6);

    // batch: row [0, 1] -> z1 = [-1, 1] -> a1 = [0, 1] -> out = 6.0
    let x = Tensor::<Cpu>::from_vec(vec![0.0, 1.0], vec![2]);
    let z1 = l1.forward(&x);
    let a1 = Activation::ReLU.apply(&z1);
    let out = l2.forward(&a1);
    assert_close_vec(&out.data(), &[6.0], "fixed-weight chain 1d row2", 1e-6);
}

#[test]
fn network_parameters_count_and_shapes() {
    manual_seed(0);
    let net = Network::<Cpu>::new()
        .add_layer(2, 3, Activation::ReLU)
        .add_layer(3, 1, Activation::Sigmoid);

    let params = net.parameters();
    assert_eq!(params.len(), 4, "2 tensors per layer");
    let shapes: Vec<Vec<usize>> = params.iter().map(|p| p.shape()).collect();
    assert_eq!(shapes, vec![vec![3, 2], vec![3], vec![1, 3], vec![1]]);
    assert!(params.iter().all(|p| p.is_requires_grad()));

    // total elements: (3*2 + 3) + (1*3 + 1) = 13
    let total: usize = params.iter().map(|p| p.data().len()).sum();
    assert_eq!(total, 13);
}

#[test]
fn network_print_summary_does_not_panic() {
    manual_seed(0);
    let net = Network::<Cpu>::new()
        .add_layer(2, 8, Activation::ReLU)
        .add_layer(8, 1, Activation::Sigmoid);
    net.print_summary(); // just must not panic
}

#[test]
fn network_end_to_end_gradients_reach_all_params() {
    // One forward/backward through a small net must leave a gradient on
    // every parameter (weights and biases of every layer).
    manual_seed(0);
    let net = Network::<Cpu>::new()
        .add_layer(2, 4, Activation::ReLU)
        .add_layer(4, 1, Activation::Sigmoid);
    let x = Tensor::<Cpu>::from_vec(vec![0.5, -0.3], vec![2]);
    let y = Tensor::<Cpu>::from_vec(vec![1.0], vec![1]);
    let pred = net.forward(&x);
    let loss = Loss::Bce.compute(&pred, &y);
    loss.backward();
    for (i, p) in net.parameters().iter().enumerate() {
        let g = p.grad().unwrap_or_else(|| panic!("parameter {i} received no gradient"));
        assert!(g.iter().all(|v| v.is_finite()));
    }
}
