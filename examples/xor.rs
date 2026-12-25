//! Example 1 — XOR
//!
//! Trains a small MLP (2 → 8 ReLU → 1 sigmoid) on the XOR truth table
//! with BCE loss and plain SGD.
//!
//! Run with: `cargo run --example xor`

use mlrust::prelude::*;

///run one SGD step on a single (input, target) pair
fn train_step<B: Backend>(
    network: &mut Network<B>,
    optimizer: &mut Sgd,
    loss_fn: Loss,
    x_data: Vec<f32>,
    x_shape: Vec<usize>,
    y_data: Vec<f32>,
) -> f32 {
    optimizer.zero_grad(&network.parameters());

    let x    = Tensor::<B>::from_vec(x_data,  x_shape);
    let y    = Tensor::<B>::from_vec(y_data,  vec![1]);
    let pred = network.forward(&x);
    let loss = loss_fn.compute(&pred, &y);
    let l    = loss.item();

    loss.backward();
    optimizer.step(&network.parameters());
    network.end_iter();
    l
}

fn main() {
    manual_seed(42); // deterministic run

    println!("\n{}", "=".repeat(52));
    println!("  Example 1: XOR");
    println!("{}\n", "=".repeat(52));

    let inputs: Vec<Vec<f32>> = vec![
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 1.0],
    ];
    let targets: Vec<f32> = vec![0.0, 1.0, 1.0, 0.0];

    let mut network = Network::<Cpu>::new()
        .add_layer(2, 8, Activation::ReLU)
        .add_layer(8, 1, Activation::Sigmoid);

    network.print_summary();

    let mut optimizer = Sgd::new(0.1);
    let loss_fn   = Loss::Bce;

    for epoch in 0..3000 {
        let mut total = 0.0f32;
        for (x, &t) in inputs.iter().zip(targets.iter()) {
            total += train_step(
                &mut network, &mut optimizer, loss_fn,
                x.clone(), vec![2], vec![t],
            );
        }
        if epoch % 500 == 0 {
            println!("Epoch {:>4} | avg loss: {:.6}", epoch, total / 4.0);
        }
    }

    // Inference: no_grad keeps the arena flat (no graph history, no cleanup).
    println!("\n── Inference ──────────────────────────────────");
    println!("{:<20} {:>8} {:>10} {:>8}", "Input", "Target", "Pred", "Round");
    println!("{}", "-".repeat(50));

    let mut correct = 0;
    for (x, &t) in inputs.iter().zip(targets.iter()) {
        let p = no_grad(|| {
            let inp = Tensor::<Cpu>::from_vec(x.clone(), vec![2]);
            network.forward(&inp).item()
        });
        if (p >= 0.5) == (t >= 0.5) {
            correct += 1;
        }
        println!(
            "{:<20} {:>8.0} {:>10.4} {:>8}",
            format!("{:?}", x), t, p,
            if p >= 0.5 { "1" } else { "0" }
        );
    }
    println!("\nAccuracy: {}/{} ({:.0}%)", correct, 4, correct as f32 / 4.0 * 100.0);
}