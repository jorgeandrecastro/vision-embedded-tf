//! Conversions de format de pixel.

use super::map_pixels;
use crate::{Error, ImageView, ImageViewMut};


#[inline]
fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((77 * r as u32 + 150 * g as u32 + 29 * b as u32 + 128) >> 8) as u8
}

/// RGB888 → niveaux de gris 8 bits (entier pur, sans flottant).
pub fn rgb888_to_gray(
    src: &ImageView<'_, [u8; 3]>,
    dst: &mut ImageViewMut<'_, u8>,
) -> Result<(), Error> {
    map_pixels(src, dst, |p| luma(p[0], p[1], p[2]))
}

/// RGB565 → niveaux de gris 8 bits (entier pur).
///
/// Les canaux sont étendus à 8 bits par réplication des bits de poids fort,
/// de sorte que `0xFFFF` donne bien 255.
pub fn rgb565_to_gray(
    src: &ImageView<'_, u16>,
    dst: &mut ImageViewMut<'_, u8>,
) -> Result<(), Error> {
    map_pixels(src, dst, |p| {
        let r5 = ((p >> 11) & 0x1F) as u8;
        let g6 = ((p >> 5) & 0x3F) as u8;
        let b5 = (p & 0x1F) as u8;
        let r = (r5 << 3) | (r5 >> 2);
        let g = (g6 << 2) | (g6 >> 4);
        let b = (b5 << 3) | (b5 >> 2);
        luma(r, g, b)
    })
}

/// Gris 8 bits → `f32` normalisé dans `[0, 1]`.
pub fn gray_to_f32(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, f32>,
) -> Result<(), Error> {
    const INV: f32 = 1.0 / 255.0;
    map_pixels(src, dst, |p| p as f32 * INV)
}

/// `f32` (valeurs attendues dans `[0, 1]`, saturées sinon) → gris 8 bits.
/// Les NaN donnent 0.
pub fn f32_to_gray(
    src: &ImageView<'_, f32>,
    dst: &mut ImageViewMut<'_, u8>,
) -> Result<(), Error> {
    // `as u8` sature et envoie NaN à 0 (sémantique Rust).
    map_pixels(src, dst, |v| (v * 255.0 + 0.5) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb888_known_values() {
        let src_buf = [[255u8, 255, 255], [0, 0, 0], [255, 0, 0]];
        let mut out = [0u8; 3];
        let src = ImageView::new(&src_buf, 3, 1).unwrap();
        let mut dst = ImageViewMut::new(&mut out, 3, 1).unwrap();
        rgb888_to_gray(&src, &mut dst).unwrap();
        assert_eq!(out, [255, 0, 77]);
    }

    #[test]
    fn rgb565_known_values() {
        let src_buf = [0xFFFFu16, 0x0000, 0xF800];
        let mut out = [0u8; 3];
        let src = ImageView::new(&src_buf, 3, 1).unwrap();
        let mut dst = ImageViewMut::new(&mut out, 3, 1).unwrap();
        rgb565_to_gray(&src, &mut dst).unwrap();
        assert_eq!(out, [255, 0, 77]);
    }

    #[test]
    fn size_mismatch_is_reported() {
        let src_buf = [0u16; 4];
        let mut out = [0u8; 2];
        let src = ImageView::new(&src_buf, 2, 2).unwrap();
        let mut dst = ImageViewMut::new(&mut out, 2, 1).unwrap();
        assert_eq!(rgb565_to_gray(&src, &mut dst), Err(Error::DimensionMismatch));
    }

    #[test]
    fn f32_roundtrip() {
        let g = [0u8, 1, 128, 254, 255];
        let mut f = [0f32; 5];
        let mut back = [0u8; 5];
        gray_to_f32(
            &ImageView::new(&g, 5, 1).unwrap(),
            &mut ImageViewMut::new(&mut f, 5, 1).unwrap(),
        )
        .unwrap();
        f32_to_gray(
            &ImageView::new(&f, 5, 1).unwrap(),
            &mut ImageViewMut::new(&mut back, 5, 1).unwrap(),
        )
        .unwrap();
        assert_eq!(g, back);
    }
}