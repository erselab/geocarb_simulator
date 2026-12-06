# GeoCarb echelle stray-light kernel

Parameter files for `geocarb_gert/stray_light.py`: an extended 1D instrument line shape that adds the
light the echelle grating scatters along the dispersion direction to the nominal Gaussian ILS. Used as
the truth (`--truth-stray`) and as the retrieval's stray-light model (`--retrieval-stray`, with
`--stray-amp`) in `scripts/gd_multiband_window.py`; results in `docs/CALIBRATION_EXPERIMENTS.md`
(experiments 3 and 4).

| File | What it is |
|---|---|
| `stray_light_fpa0.yml` | FPA0 (O2 A band, ~764 nm) kernel read off the EPT stray-light test data; the tail is refitted to its `ilsf_points` at load time |
| `stray_light_fpa0_wrongshape.yml` | a deliberately wrong kernel for robustness tests: half-strength ghosts, steeper, narrower, symmetric tail |

## Kernel

In detector-pixel offsets x (negative = shorter wavelength), relative to the core peak, as a
point-source profile (PSF):

```
K(x) = core(x)                                        Gaussian, FWHM core_fwhm_px
     + Σ_k g_k [core(x − k d) + core(x + k d)]        Rowland ghosts, period d = ghost_spacing_px
     + A (1 + (x/w)²)^(−p/2)                          tail; × tail_asym on the short-wavelength side,
                                                        Gaussian roll-off beyond tail_extent_px
```

The filled-slit ILSF is that PSF convolved with a slit top hat `slit_width_px` wide
(`stray_light.ilsf`). The retrieval experiments add only the scattered part (ghosts + tail) to the
simulator's own Gaussian ILS, which already plays the role of the filled-slit core.

## FPA0 values and provenance

- **Core:** 2.68 px FWHM, the simulator's nominal ν/R (13088 cm⁻¹ / 19000 at 0.257 cm⁻¹ px⁻¹).
- **Ghosts:** every 23.5 px, amplitudes 1.7e-3, 1.5e-4, 1.0e-4 of the peak (first three orders), read
  off the point-source high-dynamic-range profile (report slide 70) and the ILSF data-vs-simulation
  figure (slide 72).
- **Tail:** 15 levels digitised by eye between the ghosts, from −385 to +605 px (`ilsf_points`),
  refitted in log space (`stray_light_heliostat_check.fit_tail`): A ≈ 6.3e-4, w ≈ 10.2 px, p ≈ 0.59,
  short-wavelength asymmetry ≈ 1.25, rms residual 0.026 dex. Roll-off beyond 2048 px over 300 px.
- **Slit:** `slit_width_px: 2.0` is a PLACEHOLDER (it gives an ILSF ~11% wider than the core); the real
  spectral slit-image width is not yet known.
- **Energy:** 10.0% of the light is scattered out of the core (ghosts + tail).

## Other bands

`stray_light.scale_to_wavelength` carries the FPA0 kernel to another band of the same echelle
(m·λ ≈ constant to 3% across the GeoCarb bands, from the GD dispersion): ghost spacing and tail width
scale as λ in pixels, scattered energy as λ⁻², and each band keeps its own nominal core width. These are
extrapolations, not measurements:

| Band | Core FWHM (px) | Ghost spacing (px) | Ghost amplitudes | Tail A | Tail w (px) | Scattered energy |
|---|---|---|---|---|---|---|
| FPA0 | 2.68 | 23.5 | 1.7e-3, 1.5e-4, 1.0e-4 | 6.3e-4 | 10.2 | 10.0% |
| FPA1 | 2.61 | 49.4 | 3.8e-4, 3.4e-5, 2.3e-5 | 6.6e-5 | 21.4 | 2.5% |
| FPA2 | 2.50 | 63.6 | 2.3e-4, 2.1e-5, 1.4e-5 | 3.0e-5 | 27.5 | 1.5% |
| FPA3 | 4.14 | 71.5 | 1.8e-4, 1.6e-5, 1.1e-5 | 3.4e-5 | 31.0 | 1.2% |

FPA1's predicted 49.4 px ghost period matches the 49 px measured there. FPA2's laser data show a 170 px
pattern from a 2015 nm laser (off-chip for FPA2), which this scaling does not explain.

## Open questions

1. **Laser background.** Optical-spectrum-analyser scans of the O2A test lasers (765–770 nm) show a
   broadband background at about −40 dB per 0.05 nm, comparable to the measured far tail: beyond ~3 nm
   on the long-wavelength side it alone matches the tail, and about a third of the short-wavelength
   tail. If the test data were not corrected for it, the instrument's true far tail is lower. The 1.6 µm
   lasers are much cleaner (−57 to −59 dB).
2. **Slit width** (above).
3. **Order-sorting filter passband** beyond the chip edges, which sets how much off-chip light reaches
   the chip (the experiments use 0 and 400 reference-band px).
4. **Along-slit scatter:** a filled slit also collects the 2D PSF wings from neighbouring slit
   positions; not modelled.
