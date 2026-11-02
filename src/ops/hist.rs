//! Histogramme, égalisation et seuil d'Otsu.
use super::lut;
use crate::{Error, ImageView, ImageViewMut};

/// Histogramme 8 bits (256 classes).
pub type Histogram = [u32; 256];

/// Calcule l'histogramme d'une image en niveaux de gris.
///
/// Un compteur `u32` suffit jusqu'à ~4 milliards de pixels.
pub fn histogram(src: &ImageView<'_, u8>) -> Histogram {
    let mut hist = [0u32; 256];
    for y in 0..src.height() {
        if let Some(row) = src.row(y) {
            for &p in row {
                hist[p as usize] += 1;
            }
        }
    }
    hist
}

/// Construit la LUT d'égalisation d'histogramme à partir d'un histogramme.
///
/// Si l'image est uniforme (un seul niveau), retourne la LUT identité.
pub fn equalize_lut(hist: &Histogram) -> [u8; 256] {
    let total: u64 = hist.iter().map(|&c| c as u64).sum();
    let cdf_min = hist.iter().find(|&&c| c > 0).map(|&c| c as u64).unwrap_or(0);
    let denom = total.saturating_sub(cdf_min);

    if denom == 0 {
        return core::array::from_fn(|i| i as u8);
    }

    let mut lut = [0u8; 256];
    let mut acc = 0u64;
    for (i, &c) in hist.iter().enumerate() {
        acc += c as u64;
        let num = acc.saturating_sub(cdf_min) * 255 + denom / 2;
        lut[i] = (num / denom).min(255) as u8;
    }
    lut
}

/// Égalisation d'histogramme : `src` → `dst`.
pub fn equalize(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
) -> Result<(), Error> {
    let lut = equalize_lut(&histogram(src));
    lut::apply_lut(src, dst, &lut)
}

/// Seuil d'Otsu à partir d'un histogramme.
///
/// Retourne `t` tel que les pixels `<= t` sont le fond et `> t` le premier plan
/// (compatible avec [`crate::ops::thresh::threshold`]).
pub fn otsu_from_hist(hist: &Histogram) -> u8 {
    let total: u64 = hist.iter().map(|&c| c as u64).sum();
    if total == 0 {
        return 0;
    }
    let sum_all: u64 = hist.iter().enumerate().map(|(i, &c)| i as u64 * c as u64).sum();

    let mut w_b = 0u64;
    let mut sum_b = 0u64;
    let mut best_var = -1.0f32;
    let mut best_t = 0u8;

    for (t, &c) in hist.iter().enumerate() {
        w_b += c as u64;
        if w_b == 0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0 {
            break;
        }
        sum_b += t as u64 * c as u64;
        let mean_b = sum_b as f32 / w_b as f32;
        let mean_f = (sum_all - sum_b) as f32 / w_f as f32;
        let d = mean_b - mean_f;
        let var = w_b as f32 * w_f as f32 * d * d;
        if var > best_var {
            best_var = var;
            best_t = t as u8;
        }
    }
    best_t
}

/// Seuil d'Otsu calculé directement sur une image.
pub fn otsu_threshold(src: &ImageView<'_, u8>) -> u8 {
    otsu_from_hist(&histogram(src))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_counts() {
        let buf = [0u8, 0, 5, 255];
        let v = ImageView::new(&buf, 2, 2).unwrap();
        let h = histogram(&v);
        assert_eq!((h[0], h[5], h[255]), (2, 1, 1));
        assert_eq!(h.iter().sum::<u32>(), 4);
    }

    #[test]
    fn equalize_two_levels() {
        let buf = [10u8, 10, 20, 20];
        let mut out = [0u8; 4];
        equalize(
            &ImageView::new(&buf, 4, 1).unwrap(),
            &mut ImageViewMut::new(&mut out, 4, 1).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [0, 0, 255, 255]);
    }

    #[test]
    fn equalize_uniform_is_identity() {
        let buf = [42u8; 4];
        let mut out = [0u8; 4];
        equalize(
            &ImageView::new(&buf, 4, 1).unwrap(),
            &mut ImageViewMut::new(&mut out, 4, 1).unwrap(),
        )
        .unwrap();
        assert_eq!(out, buf);
    }

    #[test]
    fn otsu_bimodal() {
        let mut buf = [10u8; 200];
        buf[100..].fill(200);
        let v = ImageView::new(&buf, 200, 1).unwrap();
        let t = otsu_threshold(&v);
        assert!((10..200).contains(&t));
    }
}