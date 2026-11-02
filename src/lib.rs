#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! # vision-embedded-tf
//!
//! Traitement d'images minimal pour microcontrôleurs (idéalement avec FPU).
//!
//! - `#![no_std]`, aucune allocation, aucun `unsafe`
//! - vues zéro copie avec stride (ROI, buffers DMA/caméra)
//! - buffers de sortie fournis par l'appelant
//!
//! ## Modules
//!
//! - [`image`] : vues [`ImageView`] / [`ImageViewMut`] (stride, ROI)
//! - [`ops::color`] : conversions RGB888 / RGB565 / gris / `f32`
//! - [`ops::filter`] : convolution 3×3, flous, Sobel
//! - [`ops::resize`] : plus proche voisin, bilinéaire, décimation ×2
//! - [`ops::hist`] : histogramme, égalisation, Otsu
//! - [`ops::thresh`] : seuillage
//! - [`ops::lut`] : tables de correspondance, gamma
//!
//! ## Exemple : détection de contours
//!
//! Chaîne complète RGB565 → gris → flou gaussien → Sobel → Otsu → binarisation,
//! avec des buffers distincts à chaque étape.
//!
//! ```
//! use vision_embedded_tf::{ImageView, ImageViewMut};
//! use vision_embedded_tf::ops::{color, filter, hist, thresh};
//!
//! const W: usize = 16;
//! const H: usize = 12;
//!
//! // Image RGB565 : moitié gauche noire, moitié droite blanche.
//! let mut frame = [0u16; W * H];
//! for row in frame.chunks_mut(W) {
//!     row[W / 2..].fill(0xFFFF);
//! }
//!
//! let mut gray = [0u8; W * H];
//! let mut blur = [0u8; W * H];
//! let mut edge = [0u8; W * H];
//! let mut bin = [0u8; W * H];
//! let mut scratch = [0u16; W * H];
//!
//! let src = ImageView::new(&frame, W, H).unwrap();
//! color::rgb565_to_gray(&src, &mut ImageViewMut::new(&mut gray, W, H).unwrap()).unwrap();
//!
//! let g = ImageView::new(&gray, W, H).unwrap();
//! filter::gaussian3(&g, &mut ImageViewMut::new(&mut blur, W, H).unwrap(), &mut scratch).unwrap();
//!
//! let b = ImageView::new(&blur, W, H).unwrap();
//! filter::sobel_magnitude(&b, &mut ImageViewMut::new(&mut edge, W, H).unwrap()).unwrap();
//!
//! let e = ImageView::new(&edge, W, H).unwrap();
//! let t = hist::otsu_threshold(&e);
//! thresh::threshold(&e, &mut ImageViewMut::new(&mut bin, W, H).unwrap(), t).unwrap();
//!
//! // Le contour vertical est détecté sur les colonnes 7 et 8.
//! assert_eq!(bin[6 * W + 7], 255);
//! assert_eq!(bin[6 * W + 8], 255);
//! assert_eq!(bin[6 * W], 0);
//! assert_eq!(bin[6 * W + 15], 0);
//! ```
//!
//! ## FPU
//!
//! La FPU dépend de la cible de compilation (`thumbv7em-none-eabihf`,
//! `thumbv8m.main-none-eabihf`), pas d'un feature Cargo. Les chemins critiques
//! sont en entier pur ; le `f32` n'est utilisé que là où il est utile.

pub mod error;
pub mod image;
pub mod ops;

pub use error::Error;
pub use image::{ImageView, ImageViewMut};