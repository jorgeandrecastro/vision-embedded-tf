//! Vues sur des images stockées dans des slices (avec stride).

use crate::Error;

fn validate(len: usize, width: usize, height: usize, stride: usize) -> Result<(), Error> {
    if width == 0 || height == 0 || stride < width {
        return Err(Error::InvalidDimensions);
    }
    let needed = (height - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(width))
        .ok_or(Error::InvalidDimensions)?;
    if len < needed {
        return Err(Error::BufferTooSmall);
    }
    Ok(())
}

fn check_roi(
    img_w: usize,
    img_h: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> Result<(), Error> {
    if w == 0 || h == 0 {
        return Err(Error::InvalidDimensions);
    }
    let x_end = x.checked_add(w).ok_or(Error::OutOfBounds)?;
    let y_end = y.checked_add(h).ok_or(Error::OutOfBounds)?;
    if x_end > img_w || y_end > img_h {
        return Err(Error::OutOfBounds);
    }
    Ok(())
}

/// Vue en lecture seule sur une image (zéro copie, stride supporté).
///
/// Les pixels sont stockés ligne par ligne ; `stride` est le nombre
/// d'éléments entre le début de deux lignes consécutives.
#[derive(Clone, Copy)]
pub struct ImageView<'a, P> {
    data: &'a [P],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a, P: Copy> ImageView<'a, P> {
    /// Crée une vue compacte (`stride == width`).
    pub fn new(data: &'a [P], width: usize, height: usize) -> Result<Self, Error> {
        Self::with_stride(data, width, height, width)
    }

    /// Crée une vue avec un stride explicite.
    pub fn with_stride(
        data: &'a [P],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self, Error> {
        validate(data.len(), width, height, stride)?;
        Ok(Self { data, width, height, stride })
    }

    /// Largeur en pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Hauteur en pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Stride (éléments entre deux débuts de ligne).
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Ligne `y` (exactement `width` pixels), ou `None` si hors limites.
    pub fn row(&self, y: usize) -> Option<&'a [P]> {
        if y >= self.height {
            return None;
        }
        let data: &'a [P] = self.data;
        let start = y * self.stride;
        data.get(start..start + self.width)
    }

    /// Pixel `(x, y)`, ou `None` si hors limites.
    pub fn get(&self, x: usize, y: usize) -> Option<P> {
        self.row(y)?.get(x).copied()
    }

    /// Sous-vue (ROI) sans copie.
    pub fn sub_view(
        &self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
    ) -> Result<ImageView<'a, P>, Error> {
        check_roi(self.width, self.height, x, y, w, h)?;
        let data: &'a [P] = self.data;
        let off = y * self.stride + x;
        let sub = data.get(off..).ok_or(Error::BufferTooSmall)?;
        Ok(ImageView { data: sub, width: w, height: h, stride: self.stride })
    }
}

/// Vue mutable sur une image (zéro copie, stride supporté).
pub struct ImageViewMut<'a, P> {
    data: &'a mut [P],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a, P: Copy> ImageViewMut<'a, P> {
    /// Crée une vue compacte (`stride == width`).
    pub fn new(data: &'a mut [P], width: usize, height: usize) -> Result<Self, Error> {
        Self::with_stride(data, width, height, width)
    }

    /// Crée une vue avec un stride explicite.
    pub fn with_stride(
        data: &'a mut [P],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self, Error> {
        validate(data.len(), width, height, stride)?;
        Ok(Self { data, width, height, stride })
    }

    /// Largeur en pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Hauteur en pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Stride (éléments entre deux débuts de ligne).
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Vue en lecture seule sur les mêmes données.
    pub fn as_view(&self) -> ImageView<'_, P> {
        ImageView {
            data: &self.data[..],
            width: self.width,
            height: self.height,
            stride: self.stride,
        }
    }

    /// Ligne `y` en lecture, ou `None` si hors limites.
    pub fn row(&self, y: usize) -> Option<&[P]> {
        if y >= self.height {
            return None;
        }
        let start = y * self.stride;
        self.data.get(start..start + self.width)
    }

    /// Ligne `y` en écriture, ou `None` si hors limites.
    pub fn row_mut(&mut self, y: usize) -> Option<&mut [P]> {
        if y >= self.height {
            return None;
        }
        let start = y * self.stride;
        self.data.get_mut(start..start + self.width)
    }

    /// Lit le pixel `(x, y)`.
    pub fn get(&self, x: usize, y: usize) -> Option<P> {
        self.row(y)?.get(x).copied()
    }

    /// Écrit le pixel `(x, y)`. Retourne `false` si hors limites.
    pub fn set(&mut self, x: usize, y: usize, value: P) -> bool {
        match self.row_mut(y).and_then(|r| r.get_mut(x)) {
            Some(p) => {
                *p = value;
                true
            }
            None => false,
        }
    }

    /// Remplit toute l'image avec `value`.
    pub fn fill(&mut self, value: P) {
        for y in 0..self.height {
            if let Some(row) = self.row_mut(y) {
                row.fill(value);
            }
        }
    }

    /// Sous-vue mutable (ROI) sans copie.
    pub fn sub_view_mut(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
    ) -> Result<ImageViewMut<'_, P>, Error> {
        check_roi(self.width, self.height, x, y, w, h)?;
        let off = y * self.stride + x;
        let stride = self.stride;
        let sub = self.data.get_mut(off..).ok_or(Error::BufferTooSmall)?;
        Ok(ImageViewMut { data: sub, width: w, height: h, stride })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_dimensions() {
        let buf = [0u8; 4];
        assert_eq!(ImageView::new(&buf, 0, 2).err(), Some(Error::InvalidDimensions));
        assert_eq!(ImageView::with_stride(&buf, 3, 1, 2).err(), Some(Error::InvalidDimensions));
        assert_eq!(ImageView::new(&buf, 3, 2).err(), Some(Error::BufferTooSmall));
    }

    #[test]
    fn stride_last_row_needs_no_padding() {
        // 3x2, stride 4 : taille minimale = 1*4 + 3 = 7
        let buf = [0u8; 7];
        assert!(ImageView::with_stride(&buf, 3, 2, 4).is_ok());
    }

    #[test]
    fn sub_view_reads_roi() {
        let buf: [u8; 12] = core::array::from_fn(|i| i as u8);
        let v = ImageView::new(&buf, 4, 3).unwrap();
        let roi = v.sub_view(1, 1, 2, 2).unwrap();
        assert_eq!(roi.row(0), Some(&[5u8, 6][..]));
        assert_eq!(roi.row(1), Some(&[9u8, 10][..]));
        assert_eq!(v.sub_view(3, 0, 2, 1).err(), Some(Error::OutOfBounds));
    }

    #[test]
    fn mut_view_set_get_fill() {
        let mut buf = [0u8; 6];
        let mut v = ImageViewMut::new(&mut buf, 3, 2).unwrap();
        assert!(v.set(2, 1, 9));
        assert!(!v.set(3, 0, 1));
        assert_eq!(v.get(2, 1), Some(9));
        v.fill(7);
        assert_eq!(v.get(0, 0), Some(7));
    }
}