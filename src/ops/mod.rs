//! Opérations de traitement d'image.

pub mod color;
pub mod hist;
pub mod lut;
pub mod thresh;

use crate::{Error, ImageView, ImageViewMut};

pub(crate) fn same_size<A: Copy, B: Copy>(
    a: &ImageView<'_, A>,
    b: &ImageViewMut<'_, B>,
) -> Result<(), Error> {
    if a.width() != b.width() || a.height() != b.height() {
        return Err(Error::DimensionMismatch);
    }
    Ok(())
}

/// Applique `f` à chaque pixel de `src` et écrit le résultat dans `dst`.
pub(crate) fn map_pixels<S: Copy, D: Copy, F: Fn(S) -> D>(
    src: &ImageView<'_, S>,
    dst: &mut ImageViewMut<'_, D>,
    f: F,
) -> Result<(), Error> {
    same_size(src, dst)?;
    for y in 0..src.height() {
        let s = src.row(y).ok_or(Error::InvalidDimensions)?;
        let d = dst.row_mut(y).ok_or(Error::InvalidDimensions)?;
        for (p, o) in s.iter().zip(d.iter_mut()) {
            *o = f(*p);
        }
    }
    Ok(())
}