use mlrust::prelude::*;
// use std::f32::consts::PI;
use image::{io::Reader as ImageReader, GenericImageView};
// use ndarray::Array1;
use std::path::Path;
use std::fs;

// ============================================================
//  Helpers
// ============================================================

///run one SGD step on a single (input, target) pair
fn train_step<B: Backend>(
    network: &mut Network<B>,
    optimizer: &Sgd,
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

// Encoder for jpeg images of apples and oranges as 32x32 RGB tensors (bitrate).
fn encode_image_to_bitstream<P: AsRef<Path>>(path: P) -> Vec<f32> {
    let img = ImageReader::open(path).unwrap().decode().unwrap();
    let img = img.resize_exact(32, 32, image::imageops::FilterType::Nearest);
    let mut bitstream = Vec::with_capacity(32 * 32 * 3);
    for pixel in img.pixels() {
        let rgb = pixel.2 .0;
        bitstream.push(rgb[0] as f32 / 255.0); // R
        bitstream.push(rgb[1] as f32 / 255.0); // G
        bitstream.push(rgb[2] as f32 / 255.0); // B
    }
    bitstream
}

// Function for loading and preparing the dataset of apple images
fn label_from_dirname(name: &str) -> f32 {
    if name.contains("Eaten") { 1.0 } else { 0.0 }
}

// Load the dataset of apple images from the specified directory
fn load_dataset<P: AsRef<Path>>(split_dir: P) -> Vec<(Vec<f32>, f32)> {
    let mut dataset = Vec::new();

    for class_entry in fs::read_dir(split_dir).unwrap().filter_map(|e| e.ok()) {
        let class_path = class_entry.path();
        if !class_path.is_dir() {
            continue; // skip stray files like README.dataset.txt
        }

        let label = label_from_dirname(class_path.file_name().unwrap().to_str().unwrap());

        for file_entry in fs::read_dir(&class_path).unwrap().filter_map(|e| e.ok()) {
            let path = file_entry.path();
            if path.extension().map_or(false, |ext| ext == "jpg" || ext == "png") {
                dataset.push((encode_image_to_bitstream(&path), label));
            }
        }
    }

    dataset
}


// ============================================================
//  Example 3 — Apple Classification
// ============================================================


// Apple Classification Function
fn apple_classification() {
    println!("\n{}", "=".repeat(52));
    println!("  Example 3: Apple Classification");
    println!("{}\n", "=".repeat(52));

    // -- Data -----------------------------------------------
    // Load the dataset of apple images
    let train_data = load_dataset("./Apple.v1i.folder/train");
    let valid_data = load_dataset("./Apple.v1i.folder/valid");
    //let test_data  = load_dataset("./Apple.v1i.folder/test");
    
    // -- Network --------------------------------------------
    let mut network = Network::<Cpu>::new()
        .add_layer(3072, 512, Activation::ReLU)
        .add_layer(512, 64, Activation::ReLU)
        .add_layer(64, 1, Activation::Sigmoid);
    
    network.print_summary();

    let optimizer = Sgd::new(0.001);
    let loss_fn   = Loss::Bce;


    // -- Training -------------------------------------------
    let epochs = 30;
    for epoch in 0..epochs {
        let mut total = 0.0f32;
        for (x, t) in train_data.iter() {
            total += train_step(
                &mut network, &optimizer, loss_fn,
                x.clone(), vec![3072], vec![*t],
            );
        }
        if epoch % 1 == 0 {
            println!("Epoch {:>4} | avg loss: {:.6}", epoch, total / train_data.len() as f32);
        }
    }

    // -- Evaluation -----------------------------------------
    println!("\n── Evaluation on validation set ──────────────────");
    println!("{:<20} {:>8} {:>10} {:>8}", "Input", "Target", "Pred", "Round");
    println!("{}", "-".repeat(50));
    for (i,(x, t)) in valid_data.iter().enumerate() {
        let inp  = Tensor::<Cpu>::from_vec(x.clone(), vec![3072]);
        let pred = network.forward(&inp);
        let p    = pred.item();
        network.end_iter();
        println!(
            "{:<20} {:>8.0} {:>10.4} {:>8}",
            i, t, p,
            if p >= 0.5 { "1" } else { "0" }
        );
    }

}

fn main() {
    apple_classification();
}