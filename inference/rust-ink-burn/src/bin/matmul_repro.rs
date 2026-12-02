//! Small programs around the fault this port works around: float32 matrix products through
//! Burn's public tensor API on the CUDA backend, with operands that are small whole numbers,
//! so that every product and every sum is exact in float32 (and in TF32) and the right
//! answer is known to the last bit.
//!
//!     matmul_repro M K N [guard|stale]     one product
//!     matmul_repro sequence                seven products one after another: those of the
//!                                          model's stem, level 0, down 0 and level 1, as
//!                                          the `matmul` convolution cuts them
//!
//! `stale`: before the product that is checked, the program computes and drops a product
//! of the same shape whose operands hold nothing but 1000.
//! `guard`: each operand is the first rows of a tensor 64 rows longer (`Tensor::slice`,
//! which shares the buffer), the further rows holding 1000.
//!
//! For each product it prints the first values beside the values computed on the host with
//! integers, and how many of the M x N values differ. Exit status 1 if any does.
//! It uses nothing of the port: `burn-tensor` and `burn-cuda` 0.21.0 only.
#[cfg(feature = "cuda")]
mod repro {
    use burn_cuda::{Cuda, CudaDevice};
    use burn_tensor::{Tensor, TensorData};
    type B = Cuda<f32, i32>;
    const GUARD_ROWS: usize = 64;

    /// One product of `[m, k]` by `[k, n]`, a[i][j] = (i + 3j) mod 7 and
    /// b[j][c] = (2j + c) mod 5, against integer arithmetic: how many values differ.
    fn product([m, k, n]: [usize; 3], mode: &str, device: &CudaDevice) -> usize {
        let a: Vec<i32> = (0..m * k)
            .map(|i| ((i / k + 3 * (i % k)) % 7) as i32)
            .collect();
        let b: Vec<i32> = (0..k * n)
            .map(|i| ((2 * (i / n) + i % n) % 5) as i32)
            .collect();
        let mut expected = vec![0i32; m * n];
        for i in 0..m {
            let sums = &mut expected[i * n..][..n];
            for j in 0..k {
                let x = a[i * k + j];
                for (sum, y) in sums.iter_mut().zip(&b[j * n..][..n]) {
                    *sum += x * y;
                }
            }
        }
        if mode == "stale" {
            let thousands = |rows: usize, columns: usize| -> Tensor<B, 2> {
                let values = vec![1000f32; rows * columns];
                Tensor::from_data(TensorData::new(values, [rows, columns]), device)
            };
            let first: Vec<f32> = thousands(m, k)
                .matmul(thousands(k, n))
                .into_data()
                .into_vec()
                .expect("float32 values");
            println!(
                "a product of thousands first: {} (expected {})",
                first[0],
                1e6 * k as f64
            );
        }
        let operand = |values: &[i32], rows: usize, columns: usize| -> Tensor<B, 2> {
            let mut values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
            if mode != "guard" {
                return Tensor::from_data(TensorData::new(values, [rows, columns]), device);
            }
            values.resize((rows + GUARD_ROWS) * columns, 1000.0);
            let longer = TensorData::new(values, [rows + GUARD_ROWS, columns]);
            Tensor::<B, 2>::from_data(longer, device).slice([0..rows, 0..columns])
        };
        let (lhs, rhs) = (operand(&a, m, k), operand(&b, k, n));
        let got: Vec<f32> = lhs
            .matmul(rhs)
            .into_data()
            .into_vec()
            .expect("float32 values");
        let wrong: Vec<usize> = (0..m * n)
            .filter(|&i| got[i] != expected[i] as f32)
            .collect();
        let greatest = wrong
            .iter()
            .map(|&i| (f64::from(got[i]) - f64::from(expected[i])).abs())
            .fold(0f64, f64::max);
        println!("float32 matmul of {m} x {k} by {k} x {n} on {device:?} {mode}");
        println!("expected, row 0: {:?}", &expected[..n.min(8)]);
        println!("got,      row 0: {:?}", &got[..n.min(8)]);
        println!(
            "values that differ: {} of {}; greatest difference {greatest}",
            wrong.len(),
            m * n
        );
        for &i in wrong.iter().take(6) {
            let (row, column) = (i / n, i % n);
            println!(
                "  row {row} column {column}: expected {}, got {}",
                expected[i], got[i]
            );
        }
        wrong.len()
    }

    pub fn main() {
        let arguments: Vec<String> = std::env::args().skip(1).collect();
        let device = CudaDevice::new(0);
        let wrong: usize = if arguments.first().is_some_and(|a| a == "sequence") {
            [
                [262_144, 27, 48],
                [49_152, 1296, 48],
                [16_384, 1296, 48],
                [49_152, 1296, 96],
                [16_384, 1296, 96],
                [24_576, 2592, 96],
                [16_384, 2592, 96],
            ]
            .into_iter()
            .map(|shape| product(shape, "", &device))
            .sum()
        } else {
            let mode = arguments
                .last()
                .map(String::as_str)
                .filter(|mode| matches!(*mode, "guard" | "stale"))
                .unwrap_or_default();
            let sizes: Vec<usize> = arguments
                .iter()
                .filter(|a| *a != "guard" && *a != "stale")
                .map(|a| a.parse().expect("M K N are whole numbers"))
                .collect();
            let [m, k, n] = sizes[..] else {
                panic!("usage: matmul_repro M K N [guard|stale] | matmul_repro sequence");
            };
            product([m, k, n], mode, &device)
        };
        if wrong > 0 {
            std::process::exit(1);
        }
    }
}

#[cfg(feature = "cuda")]
fn main() {
    repro::main()
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("matmul_repro is for the cuda backend (cargo feature `cuda`)");
    std::process::exit(2);
}
