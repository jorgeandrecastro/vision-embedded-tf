//! Spatial filtering: 3×3 convolution, separable blurs, Sobel.
//!
//! All borders are handled by replicating the border pixel.

use super::{for_each_3x3, same_size};
use crate::{Error, ImageView, ImageViewMut};

// ---------------------------------------------------------------------------
// Convolution 3×3
// ---------------------------------------------------------------------------

/// Integer 3×3 convolution on an 8-bit image.
///
/// The kernel is applied as correlation (not flipped), row by row:
/// `[k0 k1 k2 / k3 k4 k5 / k6 k7 k8]`. The result is
/// `(sum + 2^(shift-1)) >> shift`, saturated to `[0, 255]`.
///
/// `shift` must be ≤ 16.
pub fn convolve3x3(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    kernel: &[i16; 9],
    shift: u32,
) -> Result<(), Error> {
    if shift > 16 {
        return Err(Error::InvalidParameter);
    }
    same_size(src, dst)?;
    let round = (1i32 << shift) >> 1;
    for_each_3x3(src, |x, y, n| {
        let mut acc = 0i32;
        for (p, k) in n.iter().zip(kernel.iter()) {
            acc += *p as i32 * *k as i32;
        }
        let v = ((acc + round) >> shift).clamp(0, 255);
        dst.set(x, y, v as u8);
    })
}

/// `f32` 3×3 convolution (no saturation, no normalization).
pub fn convolve3x3_f32(
    src: &ImageView<'_, f32>,
    dst: &mut ImageViewMut<'_, f32>,
    kernel: &[f32; 9],
) -> Result<(), Error> {
    same_size(src, dst)?;
    for_each_3x3(src, |x, y, n| {
        let mut acc = 0.0f32;
        for (p, k) in n.iter().zip(kernel.iter()) {
            acc += *p * *k;
        }
        dst.set(x, y, acc);
    })
}

// ---------------------------------------------------------------------------
// Separable blurs
// ---------------------------------------------------------------------------

/// Separable pass (horizontal then vertical) with an odd integer kernel.
///
/// `scratch` must contain at least `width × height` elements.
/// The kernel is normalized by `sum²`, with rounding to nearest.
fn separable(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    scratch: &mut [u16],
    kernel: &[u16],
) -> Result<(), Error> {
    same_size(src, dst)?;
    let w = src.width();
    let h = src.height();
    if scratch.len() < w * h {
        return Err(Error::BufferTooSmall);
    }
    let n = kernel.len();
    if n == 0 || n & 1 == 0 {
        return Err(Error::InvalidParameter);
    }
    let r = n / 2;
    let ksum: u32 = kernel.iter().map(|&k| k as u32).sum();
    // The horizontal pass must fit in a u16: 255 × sum ≤ 65535.
    if ksum == 0 || ksum * 255 > u16::MAX as u32 {
        return Err(Error::InvalidParameter);
    }

    // Horizontal pass: src (u8) → scratch (u16, not normalized).
    for y in 0..h {
        let s = src.row(y).ok_or(Error::InvalidDimensions)?;
        let t = &mut scratch[y * w..(y + 1) * w];
        for (x, o) in t.iter_mut().enumerate() {
            let mut acc = 0u32;
            for (k, &kw) in kernel.iter().enumerate() {
                let sx = (x + k).saturating_sub(r).min(w - 1);
                acc += kw as u32 * s[sx] as u32;
            }
            *o = acc as u16;
        }
    }

    // Vertical pass: scratch → dst, normalization by sum².
    let norm = ksum * ksum;
    let half = norm / 2;
    for y in 0..h {
        let d = dst.row_mut(y).ok_or(Error::InvalidDimensions)?;
        for (x, o) in d.iter_mut().enumerate() {
            let mut acc = 0u32;
            for (k, &kw) in kernel.iter().enumerate() {
                let sy = (y + k).saturating_sub(r).min(h - 1);
                acc += kw as u32 * scratch[sy * w + x] as u32;
            }
            *o = ((acc + half) / norm) as u8;
        }
    }
    Ok(())
}

const ONES: [u16; 129] = [1; 129];

/// Box blur of radius `radius` (window `(2·radius+1)²`).
///
/// `radius` must be in `1..=64`. `scratch`: at least `width × height` `u16`.
pub fn box_blur(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    scratch: &mut [u16],
    radius: usize,
) -> Result<(), Error> {
    if radius == 0 || radius > 64 {
        return Err(Error::InvalidParameter);
    }
    separable(src, dst, scratch, &ONES[..2 * radius + 1])
}

/// 3×3 Gaussian blur (binomial kernel `[1 2 1]`).
pub fn gaussian3(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    scratch: &mut [u16],
) -> Result<(), Error> {
    separable(src, dst, scratch, &[1, 2, 1])
}

/// 5×5 Gaussian blur (binomial kernel `[1 4 6 4 1]`).
pub fn gaussian5(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    scratch: &mut [u16],
) -> Result<(), Error> {
    separable(src, dst, scratch, &[1, 4, 6, 4, 1])
}

// ---------------------------------------------------------------------------
// Sobel
// ---------------------------------------------------------------------------

/// Sobel gradients `(gx, gy)` for a 3×3 neighborhood.
#[inline]
fn sobel_at(n: [u8; 9]) -> (i32, i32) {
    let p = |i: usize| n[i] as i32;
    let gx = (p(2) + 2 * p(5) + p(8)) - (p(0) + 2 * p(3) + p(6));
    let gy = (p(6) + 2 * p(7) + p(8)) - (p(0) + 2 * p(1) + p(2));
    (gx, gy)
}

/// Horizontal and vertical Sobel gradients, as `i16` (range ±1020).
pub fn sobel(
    src: &ImageView<'_, u8>,
    dst_gx: &mut ImageViewMut<'_, i16>,
    dst_gy: &mut ImageViewMut<'_, i16>,
) -> Result<(), Error> {
    same_size(src, dst_gx)?;
    same_size(src, dst_gy)?;
    for_each_3x3(src, |x, y, n| {
        let (gx, gy) = sobel_at(n);
        dst_gx.set(x, y, gx as i16);
        dst_gy.set(x, y, gy as i16);
    })
}

/// Approximate Sobel magnitude as `u8`: `(|gx| + |gy|) / 4`, saturated to 255.
///
/// Pure integer, suited to targets without an FPU.
pub fn sobel_magnitude(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
) -> Result<(), Error> {
    same_size(src, dst)?;
    for_each_3x3(src, |x, y, n| {
        let (gx, gy) = sobel_at(n);
        let m = ((gx.abs() + gy.abs() + 2) >> 2).min(255);
        dst.set(x, y, m as u8);
    })
}

/// Exact Sobel magnitude `sqrt(gx² + gy²)` as `f32` (not normalized, max ≈ 1442).
pub fn sobel_magnitude_f32(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, f32>,
) -> Result<(), Error> {
    same_size(src, dst)?;
    for_each_3x3(src, |x, y, n| {
        let (gx, gy) = sobel_at(n);
        dst.set(x, y, libm::sqrtf((gx * gx + gy * gy) as f32));
    })
}

/// Gradient magnitude (not normalized) and orientation.
///
/// The angle is in radians, in `(-π, π]`, measured from the x axis toward the y axis
/// (y pointing down). It is 0 when the gradient is zero.
pub fn sobel_polar(
    src: &ImageView<'_, u8>,
    dst_mag: &mut ImageViewMut<'_, f32>,
    dst_angle: &mut ImageViewMut<'_, f32>,
) -> Result<(), Error> {
    same_size(src, dst_mag)?;
    same_size(src, dst_angle)?;
    for_each_3x3(src, |x, y, n| {
        let (gx, gy) = sobel_at(n);
        dst_mag.set(x, y, libm::sqrtf((gx * gx + gy * gy) as f32));
        dst_angle.set(x, y, libm::atan2f(gy as f32, gx as f32));
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_kernel_with_shift() {
        let buf = [1u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut out = [0u8; 9];
        let k = [0i16, 0, 0, 0, 2, 0, 0, 0, 0];
        convolve3x3(
            &ImageView::new(&buf, 3, 3).unwrap(),
            &mut ImageViewMut::new(&mut out, 3, 3).unwrap(),
            &k,
            1,
        )
        .unwrap();
        assert_eq!(out, buf);
    }

    #[test]
    fn laplacian_saturates() {
        let buf = [0u8, 0, 0, 0, 100, 0, 0, 0, 0];
        let mut out = [9u8; 9];
        let k = [0i16, -1, 0, -1, 4, -1, 0, -1, 0];
        convolve3x3(
            &ImageView::new(&buf, 3, 3).unwrap(),
            &mut ImageViewMut::new(&mut out, 3, 3).unwrap(),
            &k,
            0,
        )
        .unwrap();
        assert_eq!(out, [0, 0, 0, 0, 255, 0, 0, 0, 0]);
    }

    #[test]
    fn convolve_rejects_big_shift() {
        let buf = [0u8; 9];
        let mut out = [0u8; 9];
        let r = convolve3x3(
            &ImageView::new(&buf, 3, 3).unwrap(),
            &mut ImageViewMut::new(&mut out, 3, 3).unwrap(),
            &[0; 9],
            17,
        );
        assert_eq!(r, Err(Error::InvalidParameter));
    }

    #[test]
    fn convolve_f32_scales() {
        let buf = [1.0f32, 2.0];
        let mut out = [0.0f32; 2];
        let k = [0.0f32, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        convolve3x3_f32(
            &ImageView::new(&buf, 2, 1).unwrap(),
            &mut ImageViewMut::new(&mut out, 2, 1).unwrap(),
            &k,
        )
        .unwrap();
        assert_eq!(out, [0.5, 1.0]);
    }

    #[test]
    fn blurs_preserve_constant_image() {
        let buf = [100u8; 30]; // 6x5
        let mut scratch = [0u16; 30];
        let mut out = [0u8; 30];
        let src = ImageView::new(&buf, 6, 5).unwrap();

        gaussian3(&src, &mut ImageViewMut::new(&mut out, 6, 5).unwrap(), &mut scratch).unwrap();
        assert!(out.iter().all(|&v| v == 100));

        out.fill(0);
        gaussian5(&src, &mut ImageViewMut::new(&mut out, 6, 5).unwrap(), &mut scratch).unwrap();
        assert!(out.iter().all(|&v| v == 100));

        out.fill(0);
        box_blur(&src, &mut ImageViewMut::new(&mut out, 6, 5).unwrap(), &mut scratch, 2).unwrap();
        assert!(out.iter().all(|&v| v == 100));
    }

    #[test]
    fn box_blur_spreads_impulse() {
        let mut buf = [0u8; 25]; 
        buf[12] = 90; 
        let mut scratch = [0u16; 25];
        let mut out = [0u8; 25];
        box_blur(
            &ImageView::new(&buf, 5, 5).unwrap(),
            &mut ImageViewMut::new(&mut out, 5, 5).unwrap(),
            &mut scratch,
            1,
        )
        .unwrap();
        assert_eq!(out[12], 10);
        assert_eq!(out[6], 10);
        assert_eq!(out[18], 10);
        assert_eq!(out[0], 0);
        assert_eq!(out[24], 0);
        assert_eq!(out[10], 0);
    }

    #[test]
    fn blur_parameter_and_scratch_errors() {
        let buf = [0u8; 9];
        let mut out = [0u8; 9];
        let src = ImageView::new(&buf, 3, 3).unwrap();
        let mut small = [0u16; 1];
        let mut dst = ImageViewMut::new(&mut out, 3, 3).unwrap();
        assert_eq!(gaussian3(&src, &mut dst, &mut small), Err(Error::BufferTooSmall));
        let mut scratch = [0u16; 9];
        assert_eq!(box_blur(&src, &mut dst, &mut scratch, 0), Err(Error::InvalidParameter));
        assert_eq!(box_blur(&src, &mut dst, &mut scratch, 65), Err(Error::InvalidParameter));
    }

    #[test]
    fn sobel_vertical_edge() {
        let buf = [0u8, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255]; // 4x3
        let mut gx = [0i16; 12];
        let mut gy = [0i16; 12];
        sobel(
            &ImageView::new(&buf, 4, 3).unwrap(),
            &mut ImageViewMut::new(&mut gx, 4, 3).unwrap(),
            &mut ImageViewMut::new(&mut gy, 4, 3).unwrap(),
        )
        .unwrap();
        assert_eq!(&gx[4..8], &[0, 1020, 1020, 0]);
        assert!(gy.iter().all(|&v| v == 0));
    }

    #[test]
    fn sobel_magnitude_u8_and_f32() {
        let buf = [0u8, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255];
        let src = ImageView::new(&buf, 4, 3).unwrap();

        let mut m8 = [0u8; 12];
        sobel_magnitude(&src, &mut ImageViewMut::new(&mut m8, 4, 3).unwrap()).unwrap();
        assert_eq!(&m8[4..8], &[0, 255, 255, 0]);

        let mut mf = [0f32; 12];
        sobel_magnitude_f32(&src, &mut ImageViewMut::new(&mut mf, 4, 3).unwrap()).unwrap();
        assert!(libm::fabsf(mf[5] - 1020.0) < 1e-3);
        assert_eq!(mf[4], 0.0);
    }

    #[test]
    fn sobel_polar_horizontal_edge() {
        let buf = [0u8, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255];
        let mut mag = [0f32; 12];
        let mut ang = [0f32; 12];
        sobel_polar(
            &ImageView::new(&buf, 3, 4).unwrap(),
            &mut ImageViewMut::new(&mut mag, 3, 4).unwrap(),
            &mut ImageViewMut::new(&mut ang, 3, 4).unwrap(),
        )
        .unwrap();
        assert!(libm::fabsf(mag[4] - 1020.0) < 1e-3);
        assert!(libm::fabsf(ang[4] - core::f32::consts::FRAC_PI_2) < 1e-5);
    }
}