#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! # vision-embedded-tf
//!
//! Minimal image processing for microcontrollers (ideally with an FPU).
//!
//! - `#![no_std]`, no allocation, no `unsafe`
//! - zero-copy views with stride (ROI, DMA/camera buffers)
//! - output buffers provided by the caller
//!
//! ## Modules
//!
//! - [`image`]: [`ImageView`] / [`ImageViewMut`] views (stride, ROI)
//! - [`ops::color`]: RGB888 / RGB565 / gray / `f32` conversions
//! - [`ops::filter`]: 3×3 convolution, blurs, Sobel
//! - [`ops::resize`]: nearest neighbor, bilinear, ×2 decimation
//! - [`ops::hist`]: histogram, equalization, Otsu
//! - [`ops::thresh`]: thresholding operations
//! - [`ops::lut`]: lookup tables, gamma
//!
//! ## Example: edge detection
//!
//! Full pipeline RGB565 → gray → Gaussian blur → Sobel → Otsu → binarization,
//! with distinct buffers at each step.
//!
//! ```
//! use vision_embedded_tf::{ImageView, ImageViewMut};
//! use vision_embedded_tf::ops::{color, filter, hist, thresh};
//!
//! const W: usize = 16;
//! const H: usize = 12;
//!
//! // Image RGB565: black left half, white right half.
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
//! // The vertical edge is detected on columns 7 and 8.
//! assert_eq!(bin[6 * W + 7], 255);
//! assert_eq!(bin[6 * W + 8], 255);
//! assert_eq!(bin[6 * W], 0);
//! assert_eq!(bin[6 * W + 15], 0);
//! ```
//!
//! ## FPU
//!
//! The FPU depends on the compilation target (`thumbv7em-none-eabihf`,
//! `thumbv8m.main-none-eabihf`), not on a Cargo feature. The critical paths
//! are pure integer; `f32` is only used where it is useful.

pub mod error;
pub mod image;
pub mod ops;

pub use error::Error;
pub use image::{ImageView, ImageViewMut};