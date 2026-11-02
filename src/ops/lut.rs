//! Tables de correspondance (LUT) 8 bits.

use super::map_pixels;
use crate::{Error, ImageView, ImageViewMut};

/// Applique une LUT : `dst[i] = lut[src[i]]`.
pub fn apply_lut(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    lut: &[u8; 256],
) -> Result<(), Error> {
    map_pixels(src, dst, |p| lut[p as usize])
}

/// Applique une LUT en place.
pub fn apply_lut_in_place(img: &mut ImageViewMut<'_, u8>, lut: &[u8; 256]) {
    for y in 0..img.height() {
        if let Some(row) = img.row_mut(y) {
            for p in row.iter_mut() {
                *p = lut[*p as usize];
            }
        }
    }
}

/// LUT de correction gamma : `out = 255 · (in / 255)^gamma`.
///
/// `gamma < 1` éclaircit, `gamma > 1` assombrit. `gamma` doit être fini et > 0.
/// À calculer une fois au démarrage (256 appels à `powf`), pas à chaque image.
pub fn gamma_lut(gamma: f32) -> Result<[u8; 256], Error> {
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(Error::InvalidParameter);
    }
    Ok(core::array::from_fn(|i| {
        let v = libm::powf(i as f32 / 255.0, gamma) * 255.0 + 0.5;
        v as u8
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_lut() {
        let lut: [u8; 256] = core::array::from_fn(|i| 255 - i as u8);
        let mut buf = [0u8, 10, 255];
        let mut img = ImageViewMut::new(&mut buf, 3, 1).unwrap();
        apply_lut_in_place(&mut img, &lut);
        assert_eq!(buf, [255, 245, 0]);
    }

    #[test]
    fn gamma_identity_and_bounds() {
        let id = gamma_lut(1.0).unwrap();
        assert!(id.iter().enumerate().all(|(i, &v)| v as usize == i));

        let g2 = gamma_lut(2.0).unwrap();
        assert_eq!((g2[0], g2[128], g2[255]), (0, 64, 255));
    }

    #[test]
    fn gamma_rejects_invalid() {
        assert_eq!(gamma_lut(0.0), Err(Error::InvalidParameter));
        assert_eq!(gamma_lut(-1.0), Err(Error::InvalidParameter));
        assert_eq!(gamma_lut(f32::NAN), Err(Error::InvalidParameter));
    }
}