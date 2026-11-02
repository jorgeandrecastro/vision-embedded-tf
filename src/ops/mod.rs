//! Opérations de traitement d'image.

pub mod color;
pub mod filter;
pub mod hist;
pub mod lut;
pub mod resize;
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

/// Parcourt chaque pixel avec son voisinage 3×3 (bords répliqués).
///
/// Le voisinage est ordonné ligne par ligne :
/// `[haut-gauche, haut, haut-droite, gauche, centre, droite, bas-gauche, bas, bas-droite]`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn for_each_3x3<S: Copy, F: FnMut(usize, usize, [S; 9])>(
    src: &ImageView<'_, S>,
    mut f: F,
) -> Result<(), Error> {
    let w = src.width();
    let h = src.height();
    for y in 0..h {
        let up = src.row(y.saturating_sub(1)).ok_or(Error::InvalidDimensions)?;
        let mid = src.row(y).ok_or(Error::InvalidDimensions)?;
        let down = src.row((y + 1).min(h - 1)).ok_or(Error::InvalidDimensions)?;
        for x in 0..w {
            let l = x.saturating_sub(1);
            let r = (x + 1).min(w - 1);
            f(
                x,
                y,
                [up[l], up[x], up[r], mid[l], mid[x], mid[r], down[l], down[x], down[r]],
            );
        }
    }
    Ok(())
}