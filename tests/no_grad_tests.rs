//! `no_grad` semantics:
//!   * values extracted inside the region are valid and match grad-mode,
//!   * tensor handles created inside are invalidated on exit (use panics),
//!   * nested regions don't break anything,
//!   * the arena stays intact: training still works after many no_grad
//!     forwards.

use mlrust::prelude::*;

fn seeded_net() -> Network<Cpu> {
    manual_seed(21);
    Network::<Cpu>::new()
        .add_layer(2, 4, Activation::Tanh)
        .add_layer(4, 1, Activation::Linear)
}

#[test]
fn no_grad_values_match_grad_mode() {
    let net = seeded_net();
    let x = Tensor::<Cpu>::from_vec(vec![0.5, -0.3], vec![2]);

    let outside = net.forward(&x).item();

    let inside = no_grad(|| net.forward(&x).item());
    assert!(
        (inside - outside).abs() < 1e-6,
        "no_grad forward {inside} != grad-mode forward {outside}"
    );

    // vector extraction (softmax path) too
    let probs_out = net.forward(&x).softmax().data();
    let probs_in = no_grad(|| {
        let logits = net.forward(&x);
        logits.softmax().data()
    });
    assert_eq!(probs_out.len(), probs_in.len());
    for (i, (a, b)) in probs_out.iter().zip(&probs_in).enumerate() {
        assert!((a - b).abs() < 1e-6, "probs[{i}] {a} vs {b}");
    }
}

#[test]
fn extracted_values_remain_valid_after_exit() {
    let net = seeded_net();
    let x = Tensor::<Cpu>::from_vec(vec![-1.0, 2.0], vec![2]);

    // f32 extracted inside
    let scalar: f32 = no_grad(|| net.forward(&x).item());
    assert!(scalar.is_finite());

    // Vec<f32> extracted inside
    let vec_out: Vec<f32> = no_grad(|| net.forward(&x).data());
    assert_eq!(vec_out.len(), 1);

    // The same values recomputed outside must agree — proves the extracted
    // data survived the arena truncation.
    let vec_again = net.forward(&x).data();
    assert!((vec_out[0] - vec_again[0]).abs() < 1e-6);

    // The input tensor (created outside the region) is still usable.
    let again = net.forward(&x).item();
    assert!((scalar - again).abs() < 1e-6);
}

#[test]
#[should_panic]
fn tensor_handle_from_inside_panics_after_exit() {
    let x = Tensor::<Cpu>::from_vec(vec![1.0, -1.0], vec![2]);
    // The closure allocates inside the no_grad region; on exit that storage
    // is truncated, so the returned handle dangles. Using it must panic.
    let dangling = no_grad(|| x.relu());
    let _ = dangling.item();
}

#[test]
#[should_panic]
fn tensor_data_access_from_inside_panics_after_exit() {
    let x = Tensor::<Cpu>::from_vec(vec![1.0, 2.0], vec![2]);
    let dangling = no_grad(|| x.sigmoid());
    let _ = dangling.data();
}

#[test]
fn nested_no_grad_does_not_break() {
    let net = seeded_net();
    let x = Tensor::<Cpu>::from_vec(vec![0.25, 0.75], vec![2]);

    let result = no_grad(|| {
        // inner region only restores the flag; nothing is truncated early
        let inner = no_grad(|| net.forward(&x).item());
        let outer_val = net.forward(&x).item();
        // inner and outer must agree even though they ran in different regions
        assert!((inner - outer_val).abs() < 1e-6);
        outer_val
    });

    // After both regions exit, normal operation resumes.
    let after = net.forward(&x).item();
    assert!((result - after).abs() < 1e-6);
}

#[test]
fn no_grad_records_no_graph_history() {
    let net = seeded_net();
    let x = Tensor::<Cpu>::from_vec(vec![0.5, -0.3], vec![2]);
    let y = Tensor::<Cpu>::from_vec(vec![1.0], vec![1]);

    // Inside no_grad every op is recorded as a leaf: backward() must not
    // panic and must not populate gradients on the parameters.
    no_grad(|| {
        let pred = net.forward(&x);
        let loss = Loss::Mse.compute(&pred, &y);
        loss.backward(); // no-op: nothing to propagate through
    });
    for (i, p) in net.parameters().iter().enumerate() {
        assert!(p.grad().is_none(), "parameter {i} got a gradient inside no_grad");
    }

    // A normal (grad-mode) pass afterwards still produces gradients.
    let pred = net.forward(&x);
    let loss = Loss::Mse.compute(&pred, &y);
    loss.backward();
    for (i, p) in net.parameters().iter().enumerate() {
        assert!(p.grad().is_some(), "parameter {i} missing gradient after grad-mode pass");
    }
}

#[test]
fn training_still_works_after_many_no_grad_forwards() {
    // Arena integrity: hammer the arena with no_grad inference, then train.
    manual_seed(21);
    let mut net = Network::<Cpu>::new().add_layer(1, 1, Activation::Linear);
    let mut opt = Sgd::new(0.05);

    let eval_x: Vec<f32> = (0..50).map(|i| -1.0 + (i as f32) * 0.04).collect();
    for &xv in &eval_x {
        let v = no_grad(|| {
            let x = Tensor::<Cpu>::from_vec(vec![xv], vec![1]);
            net.forward(&x).item()
        });
        assert!(v.is_finite());
    }

    // Train y = 2x + 1 from here; convergence proves the arena, the graph
    // recording and the parameter handles are all intact after the region.
    let mut last = f32::NAN;
    for epoch in 0..120 {
        let mut total = 0.0f32;
        for &xv in &[-2.0f32, -1.0, 0.0, 1.0, 2.0] {
            opt.zero_grad(&net.parameters());
            let x = Tensor::<Cpu>::from_vec(vec![xv], vec![1]);
            let y = Tensor::<Cpu>::from_vec(vec![2.0 * xv + 1.0], vec![1]);
            let pred = net.forward(&x);
            let loss = Loss::Mse.compute(&pred, &y);
            total += loss.item();
            loss.backward();
            opt.step(&net.parameters());
            net.end_iter();
        }
        last = total / 5.0;
        // interleave inference while training
        if epoch % 20 == 0 {
            let v = no_grad(|| {
                let x = Tensor::<Cpu>::from_vec(vec![0.5], vec![1]);
                net.forward(&x).item()
            });
            assert!(v.is_finite());
        }
    }

    let w = net.parameters()[0].data()[0];
    let b = net.parameters()[1].data()[0];
    assert!((w - 2.0).abs() < 0.2, "post-no_grad training: w = {w}");
    assert!((b - 1.0).abs() < 0.2, "post-no_grad training: b = {b}");
    assert!(last.is_finite());
}

#[test]
fn no_grad_on_fresh_tensors_does_not_disturb_existing_ones() {
    // Tensors created before the region keep working; the region's
    // allocations are discarded without corrupting earlier storage.
    let net = seeded_net();
    let x = Tensor::<Cpu>::from_vec(vec![0.1, -0.9], vec![2]);
    let target = Tensor::<Cpu>::from_vec(vec![0.0], vec![1]);

    let before = net.forward(&x).data();

    let _ = no_grad(|| {
        // a few throwaway allocations of various shapes
        let a = Tensor::<Cpu>::randn(&[3, 4]);
        let b = a.relu().sigmoid();
        let c = (&b * &b).sum();
        c.item()
    });
    let _ = no_grad(|| {
        let t = Tensor::<Cpu>::zeros(&[2, 2, 2]);
        t.tanh().sum().item()
    });

    let after = net.forward(&x).data();
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        assert!((a - b).abs() < 1e-6, "value {i} changed across no_grad regions");
    }
    // a tensor created before the regions is untouched as well
    assert!(target.item().abs() < 1e-6);
}
