# vision-embedded-tf

Minimal image processing for microcontrollers, ideally with an FPU.
`#![no_std]`, no allocation, no `unsafe`.

[![crates.io](https://img.shields.io/crates/v/vision-embedded-tf.svg)](https://crates.io/crates/vision-embedded-tf)
[![docs.rs](https://docs.rs/vision-embedded-tf/badge.svg)](https://docs.rs/vision-embedded-tf)

## Table of contents

- [Purpose](#purpose)
- [Layout](#layout)
- [Features](#features)
- [Usage](#usage)
- [Targets and FPU](#targets-and-fpu)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Tests](#tests)
- [License](#license)

## Purpose

Provide simple, predictable and auditable vision building blocks for robotics
and drones, where `opencv` or `image` are unusable (no OS, no heap, a few tens
of KB of RAM).

Design principles:

- **Zero allocation**: the caller provides every buffer (source, destination, scratch).
- **Zero copy**: functions work on borrowed views with stride,
  which lets you process a ROI or read a DMA / camera buffer directly.
- **Zero `unsafe`**: `#![forbid(unsafe_code)]`.
- **Integer first, `f32` second**: the critical paths (gray, threshold,
  histogram, blurs, Sobel L1, resizing) are pure integer; `f32`
  is only used where it adds value. Never `f64`, which is
  emulated in software on Cortex-M4F/M7.
- **Explicit errors**: no function panics on invalid dimensions or
  parameters; they return `Result<_, Error>`.

## Layout

```text
vision-embedded-tf/
├── Cargo.toml
├── README.md
├── LICENSE
├── .github/
│   └── workflows/
│       └── ci.yml          # cargo test + build thumbv7em-none-eabihf + clippy
└── src/
    ├── lib.rs              # #![no_std], #![forbid(unsafe_code)], docs + example, re-exports
    ├── error.rs            # Error enum (Copy, no alloc, implements core::error::Error)
    ├── image.rs            # ImageView / ImageViewMut: stride, ROI, safe access
    └── ops/
        ├── mod.rs          # internal helpers (same_size, map_pixels, for_each_3x3)
        ├── color.rs        # RGB888/RGB565 → gray, gray ↔ f32
        ├── lut.rs          # 8-bit lookup tables, gamma
        ├── hist.rs         # histogram, equalization, Otsu threshold
        ├── thresh.rs       # binary threshold, inverse, to-zero, in place
        ├── filter.rs       # 3×3 convolution, box blur, 3/5 Gaussian, Sobel
        └── resize.rs       # nearest, bilinear (fixed point), ×2 decimation
```

## Features

| Module | Contents |
|---|---|
| `image` | `ImageView`, `ImageViewMut`, stride, `sub_view` / `sub_view_mut` (ROI), `get` / `set` / `fill` |
| `ops::color` | `rgb888_to_gray`, `rgb565_to_gray`, `gray_to_f32`, `f32_to_gray` |
| `ops::lut` | `apply_lut`, `apply_lut_in_place`, `gamma_lut` |
| `ops::hist` | `histogram`, `equalize_lut`, `equalize`, `otsu_from_hist`, `otsu_threshold` |
| `ops::thresh` | `threshold`, `threshold_inv`, `threshold_to_zero`, `threshold_in_place` |
| `ops::filter` | `convolve3x3`, `convolve3x3_f32`, `box_blur`, `gaussian3`, `gaussian5`, `sobel`, `sobel_magnitude`, `sobel_magnitude_f32`, `sobel_polar` |
| `ops::resize` | `resize_nearest`, `resize_bilinear`, `decimate2x` |

Conventions:

- **Borders**: always replicated (the border pixel is repeated).
- **Convolution**: correlation, the kernel is not flipped. For an
  antisymmetric kernel, reverse the kernel to get a true convolution.
- **Sobel**: gradients as `i16` (range ±1020), L1 magnitude as `u8`
  (`(|gx| + |gy|) / 4`), L2 magnitude and angle as `f32`. Angle in radians in
  `(-π, π]`, y pointing down.
- **Blurs**: separable, normalized with rounding. They require a `scratch: &mut [u16]`
  of at least `width × height` elements.

## Usage

```toml
[dependencies]
vision-embedded-tf = "0.3"
```

Binarization with Otsu's threshold:

```rust
use vision_embedded_tf::{ImageView, ImageViewMut};
use vision_embedded_tf::ops::{hist, thresh};

fn binarize(gray: &[u8], out: &mut [u8], w: usize, h: usize) {
    let src = ImageView::new(gray, w, h).unwrap();
    let t = hist::otsu_threshold(&src);
    let mut dst = ImageViewMut::new(out, w, h).unwrap();
    thresh::threshold(&src, &mut dst, t).unwrap();
}
```

Process a region of interest without copying:

```rust
let roi = src.sub_view(32, 24, 64, 48)?;
let t = hist::otsu_threshold(&roi);
```

Edge detection (RGB565 → gray → Gaussian → Sobel), distinct buffers:

```rust
use vision_embedded_tf::{ImageView, ImageViewMut};
use vision_embedded_tf::ops::{color, filter};

const W: usize = 160;
const H: usize = 120;

fn edges(frame: &[u16], gray: &mut [u8], blur: &mut [u8], edge: &mut [u8], scratch: &mut [u16]) {
    let src = ImageView::new(frame, W, H).unwrap();
    color::rgb565_to_gray(&src, &mut ImageViewMut::new(gray, W, H).unwrap()).unwrap();

    let g = ImageView::new(gray, W, H).unwrap();
    filter::gaussian3(&g, &mut ImageViewMut::new(blur, W, H).unwrap(), scratch).unwrap();

    let b = ImageView::new(blur, W, H).unwrap();
    filter::sobel_magnitude(&b, &mut ImageViewMut::new(edge, W, H).unwrap()).unwrap();
}
```

Downscale then blur (×2 decimation limits aliasing before a heavy resize):

```rust
decimate2x(&src, &mut half)?;   // (w/2, h/2)
resize_bilinear(&half, &mut small)?;
```

## Targets and FPU

The FPU is a property of the **compilation target**, not of a Cargo feature.

| Core | Rust target | FPU |
|---|---|---|
| Cortex-M4F / M7 (STM32F4/F7/H7…) | `thumbv7em-none-eabihf` | single precision |
| Cortex-M33 (RP2350, STM32L5/U5…) | `thumbv8m.main-none-eabihf` | single precision |
| Cortex-M0+ / M3 (RP2040, STM32F1…) | `thumbv6m-none-eabi` / `thumbv7m-none-eabi` | none |

```sh
rustup target add thumbv7em-none-eabihf
cargo build --release --target thumbv7em-none-eabihf
```

The library compiles on targets without an FPU, but the `f32` parts
(gray ↔ f32 conversions, Otsu, `sobel_magnitude_f32`, `sobel_polar`, `gamma_lut`)
then go through software emulation and are significantly slower.
Integer operations are not affected.

## Limitations

What the library does not do, and what you should know before using it:

- **Limited pixel formats**: `u8` (gray), `[u8; 3]` (RGB888), `u16` (RGB565),
  `i16` (gradients) and `f32`. No YUV/YUYV, Bayer, or sub-byte formats.
- **No camera driver or I/O**: the library processes buffers in memory.
  Acquisition (DCMI, PIO, SPI…) and display are up to you.
- **No hardware acceleration**: no SIMD, no Cortex-M4/M7 DSP instructions,
  no DMA2D.
- **Limited filtering**: generic 3×3 kernels, 3×3 / 5×5 blurs / box blur of radius
  1 to 64, borders always replicated (no mirror or constant mode).
- **`u16` scratch**: blurs require a `width × height` `u16` buffer
  provided by the caller (2 bytes per pixel, i.e. 38 KB for 160×120).
- **Resizing**: dimensions ≤ 32767, bilinear only in 8 bits,
  no antialiasing on strong downscaling (use `decimate2x` first).
- **Pixel-by-pixel access**: the 3×3 operations write via `set`, correct but
  not optimal; not measured on target.
- **A single output channel per call**: no multi-plane processing.
- **Histogram on `u32`**: a counter overflows beyond ~4.29 billion pixels.
  Irrelevant on an MCU.
- **Otsu in `f32`**: variances are computed in single precision; on very
  large images, the threshold may differ by one class from an `f64`
  implementation.
- **Synchronous only**: no multithreading or async, the functions are blocking.
- **Unmeasured performance**: no benchmark on real target yet.
- **No constant-time or WCET guarantee**: do not use as-is in
  a hard real-time control loop without prior measurement.
- **Edition 2024, Rust ≥ 1.85** required.

## Roadmap

### v0.1: foundations
- [x] Views with stride and ROI
- [x] RGB888 / RGB565 → gray conversions, gray ↔ f32
- [x] Thresholds, histogram, equalization, Otsu, LUT

### v0.2: spatial filtering (current)
- [x] Generic 3×3 convolution (kernel `[i16; 9]` or `[f32; 9]`)
- [x] Box blur and separable Gaussian (scratch buffer provided by the caller)
- [x] Sobel: gradient, magnitude and orientation (`libm` for `sqrt` / `atan2`)
- [x] Resizing: nearest, bilinear, ×2 decimation
- [x] Gamma LUT (`libm`)

### v0.3: analysis
- [ ] Integral image (SAT) and O(1) area sum
- [ ] 3×3 morphology: erosion, dilation, opening, closing
- [ ] Adaptive threshold (local mean via integral image)
- [ ] Image moments, centroid, bounding box
- [ ] Connected components (fixed-size stack provided by the caller)

### v0.4: geometry
- [ ] Affine and perspective warp
- [ ] Optional integration with `tiny-rodriguez-nostd` (feature `rodriguez`):
      camera projection, pose correction via SE(3)

### v0.5: detection and tracking (drone-oriented)
- [ ] FAST corner detector
- [ ] Harris / Shi-Tomasi
- [ ] Pyramidal Lucas-Kanade optical flow (ground speed estimation)
- [ ] Simple marker detection (circles, squares) for landing

### Later
- [ ] YUYV and Bayer formats
- [ ] Alternative border modes (mirror, constant)
- [ ] DSP-optimized paths for Cortex-M4/M7 (optional feature, behind safe code)
- [ ] On-target benchmarks (DWT cycle counter) published in the repository
- [ ] `alloc` feature for convenience APIs (`Vec`)
- [ ] Complete examples (RP2350, STM32H7)

## Tests

```sh
cargo test
cargo build --release --target thumbv7em-none-eabihf
cargo clippy --all-targets -- -D warnings
```


## 🛡️ License

Licensed under either of:

    MIT license (http://opensource.org/licenses/MIT)

    Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

at your option.

## 🦅 About

Developed by Jorge Andre Castro.
