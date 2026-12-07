//! Thresholding.

use super::map_pixels;
use crate::{Error, ImageView, ImageViewMut};

/// Binary threshold: `255` if `pixel > t`, otherwise `0`.
pub fn threshold(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    t: u8,
) -> Result<(), Error> {
    map_pixels(src, dst, |p| if p > t { 255 } else { 0 })
}

/// Inverted binary threshold: `0` if `pixel > t`, otherwise `255`.
pub fn threshold_inv(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    t: u8,
) -> Result<(), Error> {
    map_pixels(src, dst, |p| if p > t { 0 } else { 255 })
}

/// "To zero" threshold: keeps `pixel` if it is `> t`, otherwise `0`.
pub fn threshold_to_zero(
    src: &ImageView<'_, u8>,
    dst: &mut ImageViewMut<'_, u8>,
    t: u8,
) -> Result<(), Error> {
    map_pixels(src, dst, |p| if p > t { p } else { 0 })
}

/// In-place binary threshold.
pub fn threshold_in_place(img: &mut ImageViewMut<'_, u8>, t: u8) {
    for y in 0..img.height() {
        if let Some(row) = img.row_mut(y) {
            for p in row.iter_mut() {
                *p = if *p > t { 255 } else { 0 };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type ThreshFn = fn(&ImageView<'_, u8>, &mut ImageViewMut<'_, u8>, u8) -> Result<(), Error>;

    fn run(f: ThreshFn) -> [u8; 4] {
        let buf = [0u8, 100, 101, 255];
        let mut out = [0u8; 4];
        f(
            &ImageView::new(&buf, 4, 1).unwrap(),
            &mut ImageViewMut::new(&mut out, 4, 1).unwrap(),
            100,
        )
        .unwrap();
        out
    }

    #[test]
    fn binary() {
        assert_eq!(run(threshold), [0, 0, 255, 255]);
    }

    #[test]
    fn binary_inv() {
        assert_eq!(run(threshold_inv), [255, 255, 0, 0]);
    }

    #[test]
    fn to_zero() {
        assert_eq!(run(threshold_to_zero), [0, 0, 101, 255]);
    }

    #[test]
    fn in_place() {
        let mut buf = [0u8, 100, 101, 255];
        let mut img = ImageViewMut::new(&mut buf, 4, 1).unwrap();
        threshold_in_place(&mut img, 100);
        assert_eq!(buf, [0, 0, 255, 255]);
    }
}