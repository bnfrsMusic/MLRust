//! Tests for the optimizer module (`src/optim`): the [`Optimizer`] trait,
//! [`Sgd`] with and without momentum, and [`Adam`].
//!
//! All tests are deterministic: they seed the RNG with `manual_seed(42)`
//! and optimise simple convex objectives built from raw leaf tensors
//! (no `Network` needed).  Objectives use the existing tensor ops —
//! `mse_loss` against a zero target gives `L = mean((p - t)²)` with
//! `∂L/∂p = 2(p - t)/n`.
//!
//! # Arena hygiene
//!
//! `ComputeGraph::backward` walks every recorded op and re-propagates the
//! gradient of any tensor that still holds one.  Real training loops never
//! see stale gradients because `Network::end_iter()` compacts the arena
//! between iterations, discarding transient tensors.  These tests build
//! raw tensors without a `Network`, so they emulate that cleanup: every
//! iteration clears the gradients left on the transient tensors created by
//! earlier iterations (see `iterate` / `clear_junk`).

use mlrust::prelude::*;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// A leaf parameter tensor that requires grad.
fn param(data: Vec<f32>, shape: Vec<usize>) -> Tensor<Cpu> {
    Tensor::from_vec(data, shape).requires_grad(true)
}

/// A constant (non-trainable) tensor.
fn konst(data: Vec<f32>, shape: Vec<usize>) -> Tensor<Cpu> {
    Tensor::from_vec(data, shape)
}

/// Clear the gradients of transient tensors created by earlier iterations
/// (see the module docs — stale loss tensors would otherwise be re-propagated
/// by every later `backward()`).
fn clear_junk(opt: &impl Optimizer<Cpu>, junk: &[Tensor<Cpu>]) {
    if junk.is_empty() {
        return;
    }
    let refs: Vec<&Tensor<Cpu>> = junk.iter().collect();
    opt.zero_grad(&refs);
}

/// One training iteration on `L = mean((p - t)²)`:
/// zero_grad → forward → backward → step.  Returns the loss value
/// *before* the step.  `junk` accumulates the transient tensors created so
/// far; their stale gradients are cleared each iteration (see `clear_junk`).
fn iterate(
    opt: &mut impl Optimizer<Cpu>,
    p: &Tensor<Cpu>,
    target: &Tensor<Cpu>,
    junk: &mut Vec<Tensor<Cpu>>,
) -> f32 {
    opt.zero_grad(&[p]);
    clear_junk(opt, junk);
    let loss = p.mse_loss(target);
    let l = loss.item();
    loss.backward();
    opt.step(&[p]);
    junk.push(loss);
    l
}

// ---------------------------------------------------------------------------
// plain SGD
// ---------------------------------------------------------------------------

#[test]
fn sgd_step_descends_and_reduces_loss() {
    mlrust::manual_seed(42);

    let mut opt = Sgd::new(0.1);
    let p = param(vec![1.5, -2.0], vec![2]);
    let target = konst(vec![0.0, 0.0], vec![2]);
    let mut junk = Vec::new();

    // One step must move every element toward the minimum (descent
    // direction): grad = p, so θ <- θ - 0.1*p shrinks |p| by 10%.
    let loss0 = iterate(&mut opt, &p, &target, &mut junk);
    assert!(loss0 > 0.0);
    let d = p.data();
    assert!(
        d[0].abs() < 1.5 && d[1].abs() < 2.0,
        "SGD step did not descend: {:?}",
        d
    );

    // ~50 steps on this well-conditioned quadratic collapse the loss
    // (0.9^49 ≈ 6e-5 of the initial value).
    let mut loss = loss0;
    for _ in 1..50 {
        loss = iterate(&mut opt, &p, &target, &mut junk);
    }
    assert!(
        loss < loss0 / 1000.0,
        "loss did not collapse: {} -> {}",
        loss0,
        loss
    );
}

// ---------------------------------------------------------------------------
// SGD momentum
// ---------------------------------------------------------------------------

#[test]
fn momentum_descends_faster_than_plain_sgd() {
    mlrust::manual_seed(42);

    // 20 steps of SGD on the well-conditioned quadratic L = mean(p²)
    // (grad = p exactly) with and without heavy-ball momentum.  With
    // lr = 0.01 and μ = 0.9 momentum accelerates early descent; the
    // discrete linear system stays damped enough not to overshoot.
    let run = |mu: f32| {
        let mut opt = Sgd::with_momentum(0.01, mu);
        let p = param(vec![1.5, -2.0], vec![2]);
        let target = konst(vec![0.0, 0.0], vec![2]);
        let mut junk = Vec::new();
        let loss0 = iterate(&mut opt, &p, &target, &mut junk);
        let mut loss = loss0;
        for _ in 1..20 {
            loss = iterate(&mut opt, &p, &target, &mut junk);
        }
        (loss0, loss)
    };

    let (l0_plain, plain) = run(0.0);
    let (l0_mom, mom) = run(0.9);

    assert!(
        (l0_plain - l0_mom).abs() < 1e-6,
        "runs start at different losses"
    );
    assert!(
        mom < l0_mom,
        "momentum SGD did not reduce loss: {} -> {}",
        l0_mom,
        mom
    );
    assert!(
        mom < plain,
        "momentum did not accelerate descent: mu=0.9 -> {}, mu=0 -> {}",
        mom,
        plain
    );
}

// ---------------------------------------------------------------------------
// Adam
// ---------------------------------------------------------------------------

#[test]
fn adam_reduces_loss_by_ten_times_in_100_steps() {
    mlrust::manual_seed(42);

    let mut opt = Adam::new(0.1);
    let p = param(vec![1.5, -2.0], vec![2]);
    let target = konst(vec![0.0, 0.0], vec![2]);
    let mut junk = Vec::new();

    let loss0 = iterate(&mut opt, &p, &target, &mut junk);
    let mut loss = loss0;
    for _ in 1..100 {
        loss = iterate(&mut opt, &p, &target, &mut junk);
    }
    assert!(
        loss < loss0 / 10.0,
        "Adam reduced the loss less than 10x: {} -> {}",
        loss0,
        loss
    );
}

/// Run `steps` optimizer steps on the 1-D quadratic L(x) = mean((0.1x)²)
/// (∂L/∂x = 0.02x — a small gradient scale) starting at x = 1, and return
/// the final loss (before the last step).
fn scaled_quadratic_final_loss<O: Optimizer<Cpu>>(mut opt: O, steps: usize) -> f32 {
    let p = param(vec![1.0], vec![1]);
    let target = konst(vec![0.0], vec![1]);
    let mut junk: Vec<Tensor<Cpu>> = Vec::new();
    let mut loss = f32::NAN;
    for _ in 0..steps {
        opt.zero_grad(&[&p]);
        clear_junk(&opt, &junk);
        let y = p.clone() * 0.1;
        let step_loss = y.mse_loss(&target);
        loss = step_loss.item();
        step_loss.backward();
        opt.step(&[&p]);
        junk.push(y);
        junk.push(step_loss);
    }
    loss
}

#[test]
fn adam_reaches_near_zero_faster_than_sgd() {
    mlrust::manual_seed(42);

    // Same lr, same 1-D quadratic, same start.  Plain SGD moves by
    // lr*grad — tiny when the gradient scale is small — while Adam's
    // scale-invariant update moves by ~lr every step and lands near the
    // minimum far sooner.
    let lr = 0.1;
    let steps = 100;
    let sgd_loss = scaled_quadratic_final_loss(Sgd::new(lr), steps);
    let adam_loss = scaled_quadratic_final_loss(Adam::new(lr), steps);

    assert!(
        adam_loss < sgd_loss,
        "Adam did not beat plain SGD: adam {:.8} vs sgd {:.8}",
        adam_loss,
        sgd_loss
    );
    // L starts at 0.01; Adam should be at least 100x below it.
    assert!(
        adam_loss < 1e-4,
        "Adam did not reach near-zero: {:.8}",
        adam_loss
    );
}

// ---------------------------------------------------------------------------
// state resizing + id churn
// ---------------------------------------------------------------------------

/// Step an optimizer over a two-parameter problem while shrinking the
/// params slice to one parameter for the middle iteration and growing it
/// back.  The optimizer's per-position state must resize without panicking.
/// Returns the loss before the first and the last step.
fn resize_run<O: Optimizer<Cpu>>(mut opt: O) -> (f32, f32) {
    let p0 = param(vec![1.0], vec![1]);
    let p1 = param(vec![-2.0], vec![1]);
    let target = konst(vec![0.0], vec![1]);
    let mut junk: Vec<Tensor<Cpu>> = Vec::new();

    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for i in 0..3 {
        // iteration shape: [p0, p1] -> [p0] -> [p0, p1]
        opt.zero_grad(&[&p0, &p1]);
        clear_junk(&opt, &junk);
        let l0 = p0.mse_loss(&target);
        let l1 = p1.mse_loss(&target);
        let loss = &l0 + &l1;
        let l = loss.item();
        loss.backward();
        let params: Vec<&Tensor<Cpu>> =
            if i == 1 { vec![&p0] } else { vec![&p0, &p1] };
        opt.step(&params);
        junk.push(l0);
        junk.push(l1);
        junk.push(loss);
        if i == 0 {
            first = l;
        }
        if i == 2 {
            last = l;
        }
    }
    (first, last)
}

#[test]
fn step_resizes_state_when_param_count_changes() {
    mlrust::manual_seed(42);

    let (first, last) = resize_run(Sgd::with_momentum(0.1, 0.9));
    assert!(
        last < first,
        "SGD state resize broke descent: {} -> {}",
        first,
        last
    );

    let (first, last) = resize_run(Adam::new(0.1));
    assert!(
        last < first,
        "Adam state resize broke descent: {} -> {}",
        first,
        last
    );
}

#[test]
fn state_survives_tensor_id_churn() {
    mlrust::manual_seed(42);

    // Simulates the id-remap hazard: `Network::end_iter()` moves every
    // parameter to a new TensorId each iteration.  Here we build *fresh*
    // parameter handles (hence fresh ids) for the same logical parameters
    // every iteration.  An optimizer that keys its state by TensorId
    // loses its history every step and degenerates to plain SGD; one
    // that keys by position keeps accumulating momentum.
    let run = |mu: f32| {
        let mut opt = Sgd::with_momentum(0.1, mu);
        let target = konst(vec![0.0, 0.0], vec![2]);
        let mut theta = vec![1.5f32, -2.0];
        let mut junk: Vec<Tensor<Cpu>> = Vec::new();
        let mut losses = Vec::new();
        for _ in 0..3 {
            // fresh handle -> fresh TensorId for the same logical params
            let p = param(theta.clone(), vec![2]);
            opt.zero_grad(&[&p]);
            clear_junk(&opt, &junk);
            let loss = p.mse_loss(&target);
            let l = loss.item();
            loss.backward();
            opt.step(&[&p]);
            theta = p.data();
            losses.push(l);
            junk.push(loss);
        }
        losses
    };

    let plain = run(0.0);
    let mom = run(0.9);

    // With momentum the loss strictly decreases across all 3 iterations...
    for w in mom.windows(2) {
        assert!(
            w[1] < w[0],
            "loss did not strictly decrease: {} -> {}",
            w[0],
            w[1]
        );
    }
    // ...and position-keyed state accumulates momentum across the id
    // churn, so by the third iteration it must be strictly ahead of the
    // (history-less) plain-SGD trajectory.
    assert!(
        mom[2] < plain[2],
        "momentum state did not survive id churn: {} vs {}",
        mom[2],
        plain[2]
    );
}