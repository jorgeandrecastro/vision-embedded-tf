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
//! ## Exemple
//!
//! ```
//! use vision_embedded_tf::{ImageView, ImageViewMut};
//! use vision_embedded_tf::ops::{color, thresh};
//!
//! let rgb = [[255u8, 255, 255], [0, 0, 0], [255, 0, 0], [0, 255, 0]];
//! let mut gray = [0u8; 4];
//! let mut bin = [0u8; 4];
//!
//! let src = ImageView::new(&rgb, 2, 2).unwrap();
//! let mut g = ImageViewMut::new(&mut gray, 2, 2).unwrap();
//! color::rgb888_to_gray(&src, &mut g).unwrap();
//!
//! let g = g.as_view();
//! let mut b = ImageViewMut::new(&mut bin, 2, 2).unwrap();
//! thresh::threshold(&g, &mut b, 100).unwrap();
//! ```

/// Type d'erreur de la bibliothèque.
pub mod error;
pub mod image;
pub mod ops;

pub use error::Error;
pub use image::{ImageView, ImageViewMut};