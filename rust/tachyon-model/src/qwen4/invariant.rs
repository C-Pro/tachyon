//! Batch-invariant rows: `TACHYON_ROWS_PAD=P` with `P > 0`.
//!
//! A decode step multiplies one row by each quantized weight and a K-row
//! verification multiplies K rows. MLX's one-row kernel (`qmv`) and its
//! multi-row kernel (`qmm`) round a few outputs per thousand differently, so
//! a verification that keeps plain decoding's bits has to replay the one-row
//! arithmetic for every row (the exact rows kernels of
//! `TACHYON_VERIFY_EXACT`), several milliseconds a round more than the
//! batched products.
//!
//! In this mode the decode step changes instead: a product of fewer than `P`
//! rows runs as `P` rows (the row repeated, or zeros below), so decode and
//! verification take the same multi-row kernel, whose simdgroup-matrix tiles
//! never mix rows, and a row gets the same bits at every row count. Plain
//! decoding then rounds like the batched verification, not like `qmv`, and
//! costs the padded product.
//!
//! MLX picks its kernel by shape, so the first product of each weight shape
//! checks every row count from `P` to [`MAX_ROWS`] against [`MAX_ROWS`] rows
//! on fixed inputs; a shape where one differs pads to [`MAX_ROWS`] instead.
//! The check only looks for a kernel switch inside that range. It cannot
//! prove two different kernels equal: MLX's one-row and multi-row kernels
//! round alike on most rows of some shapes, so a sampled comparison passes
//! by chance and the real model then diverges. That is why a one-row
//! product is always padded, never trusted to round like several rows.

use std::cell::RefCell;
use std::collections::HashMap;

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::ops::reshape;
use super::weights::dtype_of_name as dtype_of;

type R<T> = Result<T, Error>;

/// Rows one invariant product covers: a decode step, or a verification of up
/// to this many positions.
pub(crate) const MAX_ROWS: usize = 16;

/// Inputs the shape check compares on.
const CHECK_INPUTS: u64 = 4;

/// Whether decode and verification use the batch-invariant products.
pub(crate) fn on() -> bool {
    super::rows::rows_pad() > 0
}

/// A quantized weight as `tachyon_mlx::qmm` takes it.
#[derive(Clone, Copy)]
pub(crate) struct Quant<'a> {
    pub weight: &'a MlxArray,
    pub scales: &'a MlxArray,
    pub biases: Option<&'a MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: &'a str,
}

impl Quant<'_> {
    fn product(&self, x: &MlxArray) -> R<MlxArray> {
        tachyon_mlx::qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            true,
            self.group_size,
            self.bits,
            self.mode,
        )
    }
}

/// A checked product: `(n, k, group_size, bits, hash of mode and dtype)`.
type Shape = (usize, usize, i32, i32, u64);

thread_local! {
    /// Rows each checked weight shape pads to.
    static PADS: RefCell<HashMap<Shape, usize>> = RefCell::new(HashMap::new());
    /// Zero rows that pad an input, by `(rows, k, dtype)`, kept across steps
    /// so a padded product adds no graph node for them.
    static ZEROS: RefCell<HashMap<(usize, usize, u64), MlxArray>> = RefCell::new(HashMap::new());
}

/// FNV-1a over `parts`, for small keys without an allocation.
fn fnv(parts: &[&str]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for part in parts {
        for &b in part.as_bytes().iter().chain(&[0xff]) {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// `x @ q^T` for `x` of 1 to [`MAX_ROWS`] rows, each row rounded as at any
/// other row count; `None` for more rows (a prefill keeps MLX's own
/// product).
pub(crate) fn qmm(q: &Quant, x: &MlxArray) -> R<Option<MlxArray>> {
    Ok(qmm_each(&[*q], x)?.map(|mut y| y.remove(0)))
}

/// [`qmm`] for several weights that take the same `x`: the padded input is
/// built once.
pub(crate) fn qmm_each(qs: &[Quant], x: &MlxArray) -> R<Option<Vec<MlxArray>>> {
    let base = super::rows::rows_pad().clamp(1, MAX_ROWS);
    qmm_each_from(base, qs, x)
}

fn qmm_each_from(base: usize, qs: &[Quant], x: &MlxArray) -> R<Option<Vec<MlxArray>>> {
    let shape = x.shape();
    let Some((&k, lead)) = shape.split_last() else {
        return Ok(None);
    };
    let m = lead.iter().product::<usize>();
    if k == 0 || m == 0 || m > MAX_ROWS || lead.is_empty() {
        return Ok(None);
    }
    let dtype = x.dtype();
    // The rows are the second-to-last axis of a `[.., 1, rows, k]` input; any
    // other layout is flattened to `[rows, k]` first.
    let rows_last = lead[..lead.len() - 1].iter().all(|&d| d == 1);
    let (xr, ndim) = if rows_last {
        (x.clone(), shape.len())
    } else {
        (reshape(x, &[m, k])?, 2)
    };
    let rows_of = |a: &MlxArray, from: usize, to: usize, width: usize| -> R<MlxArray> {
        let mut start = vec![0i32; ndim];
        let mut stop = vec![1i32; ndim];
        start[ndim - 2] = from as i32;
        stop[ndim - 2] = to as i32;
        stop[ndim - 1] = width as i32;
        a.slice(&start, &stop, &vec![1; ndim])
    };
    let mut padded: Vec<(usize, MlxArray)> = Vec::new();
    let mut out = Vec::with_capacity(qs.len());
    for q in qs {
        let n = q.weight.shape()[0];
        let p = pad_for(base, q, n, k, &dtype)?;
        let y = if m < p {
            let xp = match padded.iter().find(|(pp, _)| *pp == p) {
                Some((_, a)) => a.clone(),
                None => {
                    let a = pad_rows(&xr, ndim, m, p, k, &dtype)?;
                    padded.push((p, a.clone()));
                    a
                }
            };
            rows_of(&q.product(&xp)?, 0, m, n)?
        } else {
            q.product(&xr)?
        };
        out.push(if rows_last {
            y
        } else {
            let mut to = lead.to_vec();
            to.push(n);
            reshape(&y, &to)?
        });
    }
    Ok(Some(out))
}

/// `x` (`m` rows on axis `ndim - 2`) as `p` rows: one row repeated (one copy
/// when the product makes it contiguous), more rows with zeros below. Other
/// rows never change a row's bits, so either filler gives the same result.
fn pad_rows(x: &MlxArray, ndim: usize, m: usize, p: usize, k: usize, dtype: &str) -> R<MlxArray> {
    if m == 1 {
        let mut to = x.shape();
        to[ndim - 2] = p;
        return x.broadcast_to(&to);
    }
    let zeros = zeros(ndim, p - m, k, dtype)?;
    tachyon_mlx::concatenate(&[x, &zeros], ndim as i32 - 2)
}

/// `[1, .., 1, rows, k]` zeros of `ndim` axes, made once per shape.
fn zeros(ndim: usize, rows: usize, k: usize, dtype: &str) -> R<MlxArray> {
    let key = (rows, k, fnv(&[dtype]) ^ ndim as u64);
    if let Some(z) = ZEROS.with(|z| z.borrow().get(&key).cloned()) {
        return Ok(z);
    }
    let mut shape = vec![1usize; ndim];
    shape[ndim - 2] = rows;
    shape[ndim - 1] = k;
    let z = MlxArray::zeros(&shape, dtype_of(dtype)?)?;
    tachyon_mlx::eval(std::slice::from_ref(&z))?;
    ZEROS.with(|c| c.borrow_mut().insert(key, z.clone()));
    Ok(z)
}

/// The rows a product of `q` pads to: `base`, or [`MAX_ROWS`] when some row
/// count from `base` up rounds a row differently. Checked on first use.
fn pad_for(base: usize, q: &Quant, n: usize, k: usize, dtype: &str) -> R<usize> {
    if base >= MAX_ROWS {
        return Ok(MAX_ROWS);
    }
    let shape: Shape = (n, k, q.group_size, q.bits, fnv(&[q.mode, dtype]));
    if let Some(pad) = PADS.with(|p| p.borrow().get(&shape).copied()) {
        return Ok(pad);
    }
    let pad = match first_divergent(base, q, k, dtype)? {
        None => base,
        Some(rows) => {
            eprintln!(
                "tachyon: rows pad: a {n}x{k} product rounds {rows} rows unlike {MAX_ROWS}; \
                 it pads to {MAX_ROWS} rows"
            );
            MAX_ROWS
        }
    };
    PADS.with(|p| p.borrow_mut().insert(shape, pad));
    Ok(pad)
}

/// The first row count in `base..MAX_ROWS` whose rows differ from the same
/// rows of a [`MAX_ROWS`]-row product, on [`CHECK_INPUTS`] fixed
/// pseudo-random inputs of different scales.
fn first_divergent(base: usize, q: &Quant, k: usize, dtype: &str) -> R<Option<usize>> {
    let bits = |a: &MlxArray| -> R<Vec<u32>> {
        tachyon_mlx::eval(std::slice::from_ref(a))?;
        Ok(a.astype(DType::F32)?
            .to_vec_f32()?
            .iter()
            .map(|v| v.to_bits())
            .collect())
    };
    for input in 0..CHECK_INPUTS {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ k as u64 ^ input.wrapping_mul(0x5851_f42d);
        let scale = [3.0f32, 0.5, 12.0, 1.0][input as usize % 4];
        let values: Vec<f32> = (0..MAX_ROWS * k)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect();
        let x = MlxArray::from_f32(&[MAX_ROWS, k], &values)?.astype(dtype_of(dtype)?)?;
        let full = bits(&q.product(&x)?)?;
        let n = full.len() / MAX_ROWS;
        for rows in base..MAX_ROWS {
            let head = x.slice(&[0, 0], &[rows as i32, k as i32], &[1, 1])?;
            if bits(&q.product(&head)?)? != full[..rows * n] {
                return Ok(Some(rows));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qmm_from(base: usize, q: &Quant, x: &MlxArray) -> R<Option<MlxArray>> {
        Ok(qmm_each_from(base, &[*q], x)?.map(|mut y| y.remove(0)))
    }

    fn rand_bf16(seed: &mut u64, shape: &[usize], scale: f32) -> MlxArray {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect();
        MlxArray::from_f32(shape, &vals)
            .unwrap()
            .astype(DType::BF16)
            .unwrap()
    }

    fn bits(a: &MlxArray) -> Vec<u32> {
        tachyon_mlx::eval(std::slice::from_ref(a)).unwrap();
        a.astype(DType::F32)
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// For the dense shapes of the model (and a 32-output one, where MLX
    /// switches kernels inside the range), a row has the same bits at every
    /// row count from 1 to 16.
    #[test]
    fn rows_keep_their_bits_at_every_count() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for (n, k) in [
            (8192usize, 2048usize),
            (2048, 4096),
            (512, 2048),
            (32, 2048),
        ] {
            let (weight, scales, biases) =
                tachyon_mlx::quantize(&rand_bf16(&mut seed, &[n, k], 0.05), 64, 4, "affine")
                    .unwrap();
            let q = Quant {
                weight: &weight,
                scales: &scales,
                biases: biases.as_ref(),
                group_size: 64,
                bits: 4,
                mode: "affine",
            };
            let x = rand_bf16(&mut seed, &[1, MAX_ROWS, k], 3.0);
            let full = bits(&qmm_from(4, &q, &x).unwrap().expect("16 rows"));
            for rows in 1..MAX_ROWS {
                let head = x
                    .slice(&[0, 0, 0], &[1, rows as i32, k as i32], &[1, 1, 1])
                    .unwrap();
                let got = qmm_from(4, &q, &head).unwrap().expect("rows");
                assert_eq!(got.shape(), vec![1, rows, n]);
                assert!(
                    bits(&got) == full[..rows * n],
                    "n {n} k {k}: {rows} rows differ"
                );
            }
            let over = rand_bf16(&mut seed, &[MAX_ROWS + 1, k], 1.0);
            assert!(qmm_from(4, &q, &over).unwrap().is_none());
        }
    }

    /// Weights that share an input share its padding and give the bits each
    /// gives alone, at one row and at several.
    #[test]
    fn shared_input_keeps_each_products_bits() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut seed = 0x1234_5678_9abc_def1u64;
        let k = 2048;
        let quants: Vec<_> = [4096usize, 1024, 32]
            .iter()
            .map(|&n| {
                tachyon_mlx::quantize(&rand_bf16(&mut seed, &[n, k], 0.05), 64, 4, "affine")
                    .unwrap()
            })
            .collect();
        let qs: Vec<Quant> = quants
            .iter()
            .map(|(weight, scales, biases)| Quant {
                weight,
                scales,
                biases: biases.as_ref(),
                group_size: 64,
                bits: 4,
                mode: "affine",
            })
            .collect();
        for rows in [1usize, 3, 8, 13] {
            let x = rand_bf16(&mut seed, &[1, rows, k], 3.0);
            let each = qmm_each_from(4, &qs, &x).unwrap().expect("rows");
            for (q, y) in qs.iter().zip(&each) {
                let alone = qmm_from(4, q, &x).unwrap().expect("rows");
                assert_eq!(y.shape(), alone.shape());
                assert!(bits(y) == bits(&alone), "{rows} rows differ");
            }
        }
    }
}
