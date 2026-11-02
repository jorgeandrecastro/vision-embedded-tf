/// Erreurs possibles (aucune allocation).
/// Type d'erreur de la bibliothèque.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Largeur/hauteur nulle, ou stride inférieur à la largeur.
    InvalidDimensions,
    /// Le buffer est trop petit pour les dimensions annoncées.
    BufferTooSmall,
    /// Les images source et destination n'ont pas la même taille.
    DimensionMismatch,
    /// La région d'intérêt dépasse les limites de l'image.
    OutOfBounds,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::InvalidDimensions => "invalid dimensions",
            Error::BufferTooSmall => "buffer too small",
            Error::DimensionMismatch => "dimension mismatch",
            Error::OutOfBounds => "region out of bounds",
        })
    }
}

impl core::error::Error for Error {}