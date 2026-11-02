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

/// LUT de correction gamma. `gamma` doit être > 0.
///
/// Nécessite `powf` ; à calculer une fois au démarrage, pas par image.
/// (version 0.2  `libm`.)
#[allow(dead_code)]
const _GAMMA_PLACEHOLDER: () = ();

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
}