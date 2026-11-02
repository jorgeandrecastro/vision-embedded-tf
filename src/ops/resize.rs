//! Redimensionnement : plus proche voisin, bilinéaire (virgule fixe), décimation ×2.

use crate::{Error, ImageView, ImageViewMut};

/// Dimension maximale supportée (évite les débordements en arithmétique 32 bits).
const MAX_DIM: usize = 32767;

fn check_dims<S: Copy, D: Copy>(
    src: &ImageView<'_, S>,
    dst: &ImageViewMut<'_, D>,
) -> Result<(), Error> {
    if src.width() > MAX_DIM
        || src.height() > MAX_DIM
        || dst.width() > MAX_DIM
        || dst.height() > MAX_DIM
    {
        return Err(Error::InvalidDimensions);
    }
    Ok(())
}

/// Redimensionnement au plus proche voisin, pour n'importe quel type de pixel.
///
/// Les centres de pixels sont alignés : à taille égale, c'est une copie.
pub fn resize_nearest<P: Copy>(
    src: &ImageView<'_, P>,
    dst: &mut ImageViewMut<'_, P>,
) -> Result<(), Error> {
    check_dims(src, dst)?;
    let (sw, sh) = (src.width(), src.height());
    let (dw, dh) = (dst.width(), dst.height());
    for dy in 0..dh {
        let sy = (2 * dy + 1) * sh / (2 * dh);
        let s = src.row(sy).ok_or(Error::InvalidDimensions)?;
        let d = dst.row_mut(dy).ok_or(Error::InvalidDimensions)?;
        for (dx, o) in d.iter_mut().enumerate() {
            *o = s[(2 * dx + 1) * sw / (2 * dw)];
        }
    }
    Ok(())
}

/// Calcule, pour l'indice destination `i`, les deux indices source voisins
/// et la fraction d'interpolation sur 8 bits (0..=255).
#[inline]
fn axis(i: usize, scale: u32, n: usize) -> (usize, usize, u32) {
    // Coordonnée source en 16.16, centrée sur le pixel (moins 0,5).
    let pos = (i as u32 * scale + scale / 2).saturating_sub(0x8000);
    let i0 = ((pos >> 16) as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    (i0, i1, (pos >> 8) & 0xFF)
}

/// Redimensionnement bilinéaire d'une image 8 bits, en entier pur (virgule fixe).
pub fn resize_bilinear(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
) -> Result<(), Error> {
    check_dims(src, dst)?;
    let (sw, sh) = (src.width(), src.height());
    let (dw, dh) = (dst.width(), dst.height());
    let scale_x = ((sw as u32) << 16) / dw as u32;
    let scale_y = ((sh as u32) << 16) / dh as u32;

    for dy in 0..dh {
        let (y0, y1, fy) = axis(dy, scale_y, sh);
        let r0 = src.row(y0).ok_or(Error::InvalidDimensions)?;
        let r1 = src.row(y1).ok_or(Error::InvalidDimensions)?;
        let d = dst.row_mut(dy).ok_or(Error::InvalidDimensions)?;
        for (dx, o) in d.iter_mut().enumerate() {
            let (x0, x1, fx) = axis(dx, scale_x, sw);
            let top = r0[x0] as u32 * (256 - fx) + r0[x1] as u32 * fx;
            let bot = r1[x0] as u32 * (256 - fx) + r1[x1] as u32 * fx;
            *o = ((top * (256 - fy) + bot * fy + 32768) >> 16) as u8;
        }
    }
    Ok(())
}

/// Décimation ×2 par moyenne 2×2.
///
/// `dst` doit mesurer exactement `(largeur / 2, hauteur / 2)`.
pub fn decimate2x(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
) -> Result<(), Error> {
    if dst.width() != src.width() / 2 || dst.height() != src.height() / 2 {
        return Err(Error::DimensionMismatch);
    }
    for dy in 0..dst.height() {
        let a = src.row(2 * dy).ok_or(Error::InvalidDimensions)?;
        let b = src.row(2 * dy + 1).ok_or(Error::InvalidDimensions)?;
        let d = dst.row_mut(dy).ok_or(Error::InvalidDimensions)?;
        for (dx, o) in d.iter_mut().enumerate() {
            let sum = a[2 * dx] as u32 + a[2 * dx + 1] as u32 + b[2 * dx] as u32 + b[2 * dx + 1] as u32;
            *o = ((sum + 2) >> 2) as u8;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_upscale_2x() {
        let buf = [1u8, 2, 3, 4];
        let mut out = [0u8; 16];
        resize_nearest(
            &ImageView::new(&buf, 2, 2).unwrap(),
            &mut ImageViewMut::new(&mut out, 4, 4).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4]);
    }

    #[test]
    fn nearest_same_size_is_copy() {
        let buf = [9u8, 8, 7, 6, 5, 4];
        let mut out = [0u8; 6];
        resize_nearest(
            &ImageView::new(&buf, 3, 2).unwrap(),
            &mut ImageViewMut::new(&mut out, 3, 2).unwrap(),
        )
        .unwrap();
        assert_eq!(out, buf);
    }

    #[test]
    fn bilinear_same_size_is_copy() {
        let buf = [9u8, 8, 7, 6, 5, 4];
        let mut out = [0u8; 6];
        resize_bilinear(
            &ImageView::new(&buf, 3, 2).unwrap(),
            &mut ImageViewMut::new(&mut out, 3, 2).unwrap(),
        )
        .unwrap();
        assert_eq!(out, buf);
    }

    #[test]
    fn bilinear_preserves_constant() {
        let buf = [77u8; 16];
        let mut out = [0u8; 35];
        resize_bilinear(
            &ImageView::new(&buf, 4, 4).unwrap(),
            &mut ImageViewMut::new(&mut out, 7, 5).unwrap(),
        )
        .unwrap();
        assert!(out.iter().all(|&v| v == 77));
    }

    #[test]
    fn bilinear_interpolates_ramp() {
        let buf = [0u8, 200];
        let mut out = [0u8; 4];
        resize_bilinear(
            &ImageView::new(&buf, 2, 1).unwrap(),
            &mut ImageViewMut::new(&mut out, 4, 1).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [0, 50, 150, 200]);
    }

    #[test]
    fn decimate_averages() {
        let buf = [10u8, 20, 30, 40, 50, 60, 70, 80]; 
        let mut out = [0u8; 2];
        decimate2x(
            &ImageView::new(&buf, 4, 2).unwrap(),
            &mut ImageViewMut::new(&mut out, 2, 1).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [35, 55]);
    }

    #[test]
    fn decimate_checks_size() {
        let buf = [0u8; 8];
        let mut out = [0u8; 3];
        let r = decimate2x(
            &ImageView::new(&buf, 4, 2).unwrap(),
            &mut ImageViewMut::new(&mut out, 3, 1).unwrap(),
        );
        assert_eq!(r, Err(Error::DimensionMismatch));
    }
}