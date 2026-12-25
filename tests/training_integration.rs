//! Small end-to-end training loops. Every test seeds the RNG with
//! `manual_seed` for determinism and asserts convergence (final metric),
//! not exact values. Budgets stay under ~2000 single-sample or ~300 batched
//! steps so the suite runs quickly in debug mode.

use mlrust::prelude::*;

const XOR_INPUTS: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
const XOR_TARGETS: [f32; 4] = [0.0, 1.0, 1.0, 0.0];

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite probs"))
        .map(|(i, _)| i)
        .unwrap()
}

// ---------------------------------------------------------------------------
// (a) Linear regression: y = 2x + 1, Linear(1,1) + identity + MSE + SGD
// ---------------------------------------------------------------------------

#[test]
fn linear_regression_recovers_weights() {
    manual_seed(0);
    let mut net = Network::<Cpu>::new().add_layer(1, 1, Activation::Linear);
    let mut opt = Sgd::new(0.05);
    let xs = [-2.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];

    for _epoch in 0..200 {
        for &xv in &xs {
            opt.zero_grad(&net.parameters());
            let x = Tensor::<Cpu>::from_vec(vec![xv], vec![1]);
            let y = Tensor::<Cpu>::from_vec(vec![2.0 * xv + 1.0], vec![1]);
            let pred = net.forward(&x);
            let loss = Loss::Mse.compute(&pred, &y);
            loss.backward();
            opt.step(&net.parameters());
            net.end_iter();
        }
    }

    let w = net.parameters()[0].data()[0];
    let b = net.parameters()[1].data()[0];
    assert!((w - 2.0).abs() < 0.1, "weight w = {w}, expected ~2.0");
    assert!((b - 1.0).abs() < 0.1, "bias b = {b}, expected ~1.0");

    // generalization sanity: prediction at an unseen x
    let pred = no_grad(|| net.forward(&Tensor::<Cpu>::from_vec(vec![3.0], vec![1])).item());
    assert!((pred - 7.0).abs() < 0.2, "prediction at x=3 is {pred}, expected ~7.0");
}

// ---------------------------------------------------------------------------
// (b) XOR: 2 -> 8 ReLU -> 1 sigmoid + BCE, single-sample SGD
// ---------------------------------------------------------------------------

/// (number of correct samples, smallest distance of any probability from
/// the 0.5 decision threshold — negative means misclassified).
fn xor_margins(net: &Network<Cpu>) -> (usize, f32) {
    let mut correct = 0;
    let mut min_margin = f32::INFINITY;
    for (i, &t) in XOR_TARGETS.iter().enumerate() {
        let p = no_grad(|| {
            let x = Tensor::<Cpu>::from_vec(XOR_INPUTS[i].to_vec(), vec![2]);
            net.forward(&x).item()
        });
        if (p >= 0.5) == (t >= 0.5) {
            correct += 1;
        }
        let margin = if t >= 0.5 { p - 0.5 } else { 0.5 - p };
        min_margin = min_margin.min(margin);
    }
    (correct, min_margin)
}

#[test]
fn xor_reaches_perfect_train_accuracy() {
    manual_seed(42);
    let mut net = Network::<Cpu>::new()
        .add_layer(2, 8, Activation::ReLU)
        .add_layer(8, 1, Activation::Sigmoid);
    let mut opt = Sgd::new(0.5);

    let mut correct = 0;
    let mut min_margin = f32::NEG_INFINITY;
    for _epoch in 0..475 {
        // 4 single-sample SGD steps (475 * 4 = 1900 < 2000 step budget)
        for i in 0..4 {
            opt.zero_grad(&net.parameters());
            let x = Tensor::<Cpu>::from_vec(XOR_INPUTS[i].to_vec(), vec![2]);
            let y = Tensor::<Cpu>::from_vec(vec![XOR_TARGETS[i]], vec![1]);
            let pred = net.forward(&x);
            let loss = Loss::Bce.compute(&pred, &y);
            loss.backward();
            opt.step(&net.parameters());
            net.end_iter();
        }
        (correct, min_margin) = xor_margins(&net);
        if correct == 4 && min_margin > 0.1 {
            break;
        }
    }

    assert_eq!(correct, 4, "XOR not solved: only {correct}/4 correct");
    // probabilities must be decisively on the right side of 0.5, not perched
    // on the threshold
    assert!(
        min_margin > 0.05,
        "weakest decision margin is only {min_margin} (p perched near 0.5)"
    );
}

// ---------------------------------------------------------------------------
// (c) Multi-class: 3 Gaussian clusters in 2-D, 2 -> 8 ReLU -> 3 linear,
//     softmax outside the network, CrossEntropy + one-hot targets
// ---------------------------------------------------------------------------

#[test]
fn three_cluster_gaussians_reach_ninety_percent() {
    manual_seed(9);
    let centers = [(-2.5f32, -2.5f32), (2.5, -2.5), (0.0, 2.5)];

    // Deterministic dataset: seeded randn noise around each center.
    let mut data: Vec<(Vec<f32>, Vec<f32>)> = Vec::new(); // (x [2], one-hot [3])
    for (ci, &(cx, cy)) in centers.iter().enumerate() {
        let noise = Tensor::<Cpu>::randn(&[30, 2]) * 0.4;
        let center = Tensor::<Cpu>::from_vec(vec![cx, cy], vec![2]);
        let pts = &noise + &center;
        let mut onehot = vec![0.0f32; 3];
        onehot[ci] = 1.0;
        for row in pts.data().as_chunks::<2>().0 {
            data.push((row.to_vec(), onehot.clone()));
        }
    }
    assert_eq!(data.len(), 90);

    let mut net = Network::<Cpu>::new()
        .add_layer(2, 8, Activation::ReLU)
        .add_layer(8, 3, Activation::Linear);
    let mut opt = Sgd::new(0.1);

    for _epoch in 0..10 {
        for (xv, yv) in &data {
            opt.zero_grad(&net.parameters());
            let x = Tensor::<Cpu>::from_vec(xv.clone(), vec![2]);
            let y = Tensor::<Cpu>::from_vec(yv.clone(), vec![3]);
            let logits = net.forward(&x);
            let probs = logits.softmax();
            let loss = Loss::CrossEntropy.compute(&probs, &y);
            loss.backward();
            opt.step(&net.parameters());
            net.end_iter();
        }
    }

    let mut correct = 0;
    for (xv, yv) in &data {
        let probs = no_grad(|| {
            let x = Tensor::<Cpu>::from_vec(xv.clone(), vec![2]);
            net.forward(&x).softmax().data()
        });
        if argmax(&probs) == argmax(yv) {
            correct += 1;
        }
    }
    let acc = correct as f32 / data.len() as f32;
    assert!(acc > 0.9, "cluster accuracy {acc} ({correct}/{}) too low", data.len());
}

// ---------------------------------------------------------------------------
// (d) Batched training: [batch, in] input, one forward, mean MSE over the
//     batch, one backward, one SGD step — loss must decrease.
// ---------------------------------------------------------------------------

#[test]
fn batched_training_reduces_loss() {
    manual_seed(5);
    let xs: Vec<f32> = (0..8).map(|i| -1.0 + (i as f32) * (2.0 / 7.0)).collect();
    let ys: Vec<f32> = xs.iter().map(|&x| 3.0 * x - 1.0).collect();

    let mut net = Network::<Cpu>::new()
        .add_layer(1, 4, Activation::ReLU)
        .add_layer(4, 1, Activation::Linear);
    let mut opt = Sgd::new(0.05);

    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..30 {
        let xb = Tensor::<Cpu>::from_vec(xs.clone(), vec![8, 1]);
        let yb = Tensor::<Cpu>::from_vec(ys.clone(), vec![8, 1]);
        opt.zero_grad(&net.parameters());
        let pred = net.forward(&xb); // [8, 1]
        let loss = Loss::Mse.compute(&pred, &yb); // mean over the batch
        let l = loss.item();
        if step == 0 {
            first = l;
        }
        last = l;
        loss.backward();
        opt.step(&net.parameters());
        net.end_iter();
    }

    assert!(first.is_finite() && last.is_finite(), "loss not finite: {first} -> {last}");
    assert!(last < first, "loss did not decrease: {first} -> {last}");
    assert!(
        last < 0.5 * first,
        "loss only decreased from {first} to {last} after 30 batched steps"
    );
}
