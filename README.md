# vision-embedded-tf

Traitement d'images minimal pour microcontrôleurs, idéalement avec FPU.
`#![no_std]`, sans allocation, sans `unsafe`.

[![crates.io](https://img.shields.io/crates/v/vision-embedded-tf.svg)](https://crates.io/crates/vision-embedded-tf)
[![docs.rs](https://docs.rs/vision-embedded-tf/badge.svg)](https://docs.rs/vision-embedded-tf)

## Sommaire

- [But](#but)
- [Arborescence](#arborescence)
- [Fonctionnalités](#fonctionnalités)
- [Utilisation](#utilisation)
- [Cibles et FPU](#cibles-et-fpu)
- [Limites](#limites)
- [Roadmap](#roadmap)
- [Tests](#tests)
- [Licence](#licence)

## But

Fournir des briques de vision simples, prévisibles et auditables pour la
robotique et les drones, là où `opencv` ou `image` sont inutilisables
(pas d'OS, pas de heap, quelques dizaines de Ko de RAM).

Principes de conception :

- **Zéro allocation** : l'appelant fournit tous les buffers (source, destination, scratch).
- **Zéro copie** : les fonctions travaillent sur des vues empruntées avec stride,
  ce qui permet de traiter une ROI ou de lire directement un buffer DMA / caméra.
- **Zéro `unsafe`** : `#![forbid(unsafe_code)]`.
- **Entier d'abord, `f32` ensuite** : les chemins critiques (gris, seuil,
  histogramme, flous, Sobel L1, redimensionnement) sont en entier pur ; le `f32`
  n'est utilisé que là où il apporte quelque chose. Jamais de `f64`, qui est
  émulé en logiciel sur Cortex-M4F/M7.
- **Erreurs explicites** : aucune fonction ne panique sur des dimensions ou
  paramètres invalides, elles retournent `Result<_, Error>`.

## Arborescence

```text
vision-embedded-tf/
├── Cargo.toml
├── README.md
├── LICENSE
├── .github/
│   └── workflows/
│       └── ci.yml          # cargo test + build thumbv7em-none-eabihf + clippy
└── src/
    ├── lib.rs              # #![no_std], #![forbid(unsafe_code)], doc + exemple, ré-exports
    ├── error.rs            # enum Error (Copy, sans alloc, impl core::error::Error)
    ├── image.rs            # ImageView / ImageViewMut : stride, ROI, accès sûr
    └── ops/
        ├── mod.rs          # helpers internes (same_size, map_pixels, for_each_3x3)
        ├── color.rs        # RGB888/RGB565 → gris, gris ↔ f32
        ├── lut.rs          # tables de correspondance 8 bits, gamma
        ├── hist.rs         # histogramme, égalisation, seuil d'Otsu
        ├── thresh.rs       # seuil binaire, inverse, to-zero, en place
        ├── filter.rs       # convolution 3×3, box blur, gaussien 3/5, Sobel
        └── resize.rs       # nearest, bilinéaire (virgule fixe), décimation ×2
```

## Fonctionnalités

| Module | Contenu |
|---|---|
| `image` | `ImageView`, `ImageViewMut`, stride, `sub_view` / `sub_view_mut` (ROI), `get` / `set` / `fill` |
| `ops::color` | `rgb888_to_gray`, `rgb565_to_gray`, `gray_to_f32`, `f32_to_gray` |
| `ops::lut` | `apply_lut`, `apply_lut_in_place`, `gamma_lut` |
| `ops::hist` | `histogram`, `equalize_lut`, `equalize`, `otsu_from_hist`, `otsu_threshold` |
| `ops::thresh` | `threshold`, `threshold_inv`, `threshold_to_zero`, `threshold_in_place` |
| `ops::filter` | `convolve3x3`, `convolve3x3_f32`, `box_blur`, `gaussian3`, `gaussian5`, `sobel`, `sobel_magnitude`, `sobel_magnitude_f32`, `sobel_polar` |
| `ops::resize` | `resize_nearest`, `resize_bilinear`, `decimate2x` |

Conventions :

- **Bords** : toujours répliqués (le pixel de bord est répété).
- **Convolution** : corrélation, le noyau n'est pas retourné. Pour un noyau
  antisymétrique, inverser le noyau pour obtenir une vraie convolution.
- **Sobel** : gradients en `i16` (plage ±1020), magnitude L1 en `u8`
  (`(|gx| + |gy|) / 4`), magnitude L2 et angle en `f32`. Angle en radians dans
  `(-π, π]`, y vers le bas.
- **Flous** : séparables, normalisés avec arrondi. Ils exigent un `scratch: &mut [u16]`
  d'au moins `largeur × hauteur` éléments.

## Utilisation

```toml
[dependencies]
vision-embedded-tf = "0.2"
```

Binarisation avec seuil d'Otsu :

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

Traiter une région d'intérêt sans copie :

```rust
let roi = src.sub_view(32, 24, 64, 48)?;
let t = hist::otsu_threshold(&roi);
```

Détection de contours (RGB565 → gris → gaussien → Sobel), buffers distincts :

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

Réduction puis flou (la décimation ×2 limite l'aliasing avant un redimensionnement fort) :

```rust
decimate2x(&src, &mut half)?;   // (w/2, h/2)
resize_bilinear(&half, &mut small)?;
```

## Cibles et FPU

La FPU est une propriété de la **cible de compilation**, pas d'un feature Cargo.

| Cœur | Cible Rust | FPU |
|---|---|---|
| Cortex-M4F / M7 (STM32F4/F7/H7…) | `thumbv7em-none-eabihf` | simple précision |
| Cortex-M33 (RP2350, STM32L5/U5…) | `thumbv8m.main-none-eabihf` | simple précision |
| Cortex-M0+ / M3 (RP2040, STM32F1…) | `thumbv6m-none-eabi` / `thumbv7m-none-eabi` | aucune |

```sh
rustup target add thumbv7em-none-eabihf
cargo build --release --target thumbv7em-none-eabihf
```

La bibliothèque compile sur les cibles sans FPU, mais les parties en `f32`
(conversions gris ↔ f32, Otsu, `sobel_magnitude_f32`, `sobel_polar`, `gamma_lut`)
passent alors par l'émulation logicielle et sont nettement plus lentes.
Les opérations en entier ne sont pas concernées.

## Limites

Ce que la bibliothèque ne fait pas, et ce qu'il faut savoir avant de l'utiliser :

- **Formats de pixel limités** : `u8` (gris), `[u8; 3]` (RGB888), `u16` (RGB565),
  `i16` (gradients) et `f32`. Pas de YUV/YUYV, Bayer, ni de formats sous-octet.
- **Pas de pilote caméra ni d'E/S** : la bibliothèque traite des buffers en mémoire.
  Acquisition (DCMI, PIO, SPI…) et affichage sont à votre charge.
- **Pas d'accélération matérielle** : pas de SIMD, ni d'instructions DSP du Cortex-M4/M7,
  ni de DMA2D.
- **Filtrage limité** : noyaux 3×3 génériques, flous 3×3 / 5×5 / moyenneur de rayon
  1 à 64, bords toujours répliqués (pas de mode miroir ou constant).
- **Scratch en `u16`** : les flous exigent un buffer de `largeur × hauteur` `u16`
  fourni par l'appelant (2 octets par pixel, soit 38 Ko pour du 160×120).
- **Redimensionnement** : dimensions ≤ 32767, bilinéaire uniquement en 8 bits,
  pas d'antialiasing en forte réduction (utiliser `decimate2x` avant).
- **Accès pixel par pixel** : les opérations 3×3 écrivent via `set`, correct mais
  pas optimal ; non mesuré sur cible.
- **Un seul canal de sortie par appel** : pas de traitement multi-plans.
- **Histogramme sur `u32`** : un compteur déborde au-delà de ~4,29 milliards de pixels.
  Sans objet sur MCU.
- **Otsu en `f32`** : les variances sont calculées en simple précision ; sur de très
  grandes images, le seuil peut différer d'une classe de celui d'une implémentation `f64`.
- **Synchrone uniquement** : pas de multithread ni d'async, les fonctions sont bloquantes.
- **Performances non mesurées** : aucun benchmark sur cible réelle pour l'instant.
- **Pas de garantie de temps constant ni de WCET** : ne pas utiliser tel quel dans
  une boucle de contrôle temps réel dur sans mesure préalable.
- **Édition 2024, Rust ≥ 1.85** requis.

## Roadmap

### v0.1 : fondations
- [x] Vues avec stride et ROI
- [x] Conversions RGB888 / RGB565 → gris, gris ↔ f32
- [x] Seuils, histogramme, égalisation, Otsu, LUT

### v0.2 : filtrage spatial (actuelle)
- [x] Convolution 3×3 générique (noyau `[i16; 9]` ou `[f32; 9]`)
- [x] Box blur et gaussien séparable (buffer scratch fourni par l'appelant)
- [x] Sobel : gradient, magnitude et orientation (`libm` pour `sqrt` / `atan2`)
- [x] Redimensionnement : nearest, bilinéaire, décimation ×2
- [x] LUT gamma (`libm`)

### v0.3 : analyse
- [ ] Image intégrale (SAT) et somme de zone en O(1)
- [ ] Morphologie 3×3 : érosion, dilatation, ouverture, fermeture
- [ ] Seuil adaptatif (moyenne locale via image intégrale)
- [ ] Moments d'image, centroïde, boîte englobante
- [ ] Composantes connexes (pile de taille fixe fournie par l'appelant)

### v0.4 : géométrie
- [ ] Warp affine et perspective
- [ ] Intégration optionnelle avec `tiny-rodriguez-nostd` (feature `rodriguez`) :
      projection caméra, correction de pose via SE(3)

### v0.5 : détection et suivi (orienté drone)
- [ ] Détecteur de coins FAST
- [ ] Harris / Shi-Tomasi
- [ ] Flux optique Lucas-Kanade pyramidal (estimation de vitesse sol)
- [ ] Détection de marqueurs simples (cercles, carrés) pour l'atterrissage

### Plus tard
- [ ] Formats YUYV et Bayer
- [ ] Modes de bord alternatifs (miroir, constant)
- [ ] Chemins optimisés DSP pour Cortex-M4/M7 (feature optionnelle, derrière du code sûr)
- [ ] Benchmarks sur cible (compteur de cycles DWT) publiés dans le dépôt
- [ ] Feature `alloc` pour les API de confort (`Vec`)
- [ ] Exemples complets (RP2350, STM32H7)

## Tests

```sh
cargo test
cargo build --release --target thumbv7em-none-eabihf
cargo clippy --all-targets -- -D warnings
```

## Licence

GPL-2.0-or-later. Voir [LICENSE](LICENSE).

## Auteur

Jorge Andre Castro