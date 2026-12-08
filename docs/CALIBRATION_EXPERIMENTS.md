# Instrument-calibration experiments (2026-12-04 to 12-05)

Can the joint-block native-grid retrieval carry per-band spectral-calibration terms as state elements,
what do they cost, and do they absorb calibration errors? Three experiments, all with the four-band
(FPA0–3) joint-block retrieval of `scripts/gd_multiband_window.py`.

| | Truth | Retrieval | Question |
|---|---|---|---|
| 1 | nominal instrument | nested sets of calibration terms | precision cost of floating the terms |
| 2 | known calibration error injected (`--truth-instrument`) | terms off and on | bias when ignored; recovery when fitted |
| 3 | echelle stray light (ghosts + tail) added (`--truth-stray`) | terms off and on | can the terms absorb an error outside their form? |
| 4 | as 3 (and nominal) | + a retrieved stray-light amplitude, correct or wrong kernel shape | does modelling the stray light remove what the terms leave? |
| 5 | stray light, nominal, noise ensemble, noiseless | whole slit and 10 noise draws | do the five-window results hold, and is σ honest? |
| 6 | stray light (+400 px) | amplitude with a wrong or one-parameter-perturbed kernel | how well must the kernel shape be known? |

Experiments 1 and 2 are identical-twin tests: the injected error has exactly the form the terms
retrieve. Experiment 3 is not.

## Calibration terms

One scalar per band per term (`geocarb_gert/instrument_state.py`), named `<term>_<band label>`:

| Term | Meaning | Prior | Prior σ |
|---|---|---|---|
| `disp_a0` | rigid wavenumber shift of every pixel's ILS centre | 0 | 0.2 cm⁻¹ |
| `disp_a1` | stretch: shift ∝ normalised detector column u ∈ [−1, 1] | 0 | 0.2 cm⁻¹ |
| `ils_scale` | multiplier on the Gaussian ILS width | 1 | 0.05 |
| `zlo` | additive zero-level offset, as a fraction of the band's median truth signal | 0 | 0.01 |

Jacobians are analytic (`gd_render._diagonal_ils_convolve_dnu`, `_dsig`) and were checked against
finite differences with `scripts/check_multiband_jacobian.py`.

Retrieval configurations: **A** none; **B** `disp_a0`, `disp_a1`; **C** B + `ils_scale`; **D** C + `zlo`.

## Setup

- **Tiles.** A subset spanning the keystone range, measured as rows crossed by a detector row's
  dispersion trace (`gd_polynomials.rows_crossed`, max over bands). Keystone tiles come from the automatic
  multi-band tiling (g_ratio 3, overlap 2). Each is paired with the no-keystone tile at the same slit
  position (`geometry_config_fpa0-1-2-3_nokeystone_rowbins3_w33.json`); tiles are compared by position,
  not bin for bin.

  | Keystone tile | η range | Rows crossed (mean over tile) | No-keystone tile |
  |---|---|---|---|
  | 12 | −0.262 … −0.225 | 3.9 (least) | 11 |
  | 18 | −0.013 … +0.037 | 5.3 | 15 |
  | 5 | −0.608 … −0.547 | 6.5 | 6 |
  | 28 | +0.589 … +0.666 | 8.5 | 25 |
  | 0 | −0.999 … −0.907 | 10.0 (slit edge) | 0 |

- **State and prior.** CO2, CH4, CO, surface pressure, H2O, temperature offset and albedo; realistic
  (ACOS-like) prior; albedo prior correlation length 1 km; single-scatter RT (no aerosol); spatial PSF
  1.5 px. These are the settings of the matched 1 km albedo-correlation runs (commit `3af0d48`).
- **Noise.** Seed 1, the same draw as those matched runs, so configuration A of experiment 1 *is* the
  existing run and every difference is due to the calibration terms alone.
- **Metrics.** Per tile: mean error against truth and mean posterior σ over the interior state
  positions; then mean (error, σ) or RMS (error) over the five tiles.
- **Compute.** One Slurm array task per (configuration, tile), at most four running at once
  (`--array=…%4`, i.e. at most four nodes); 16 cores and 180 GB each; 8–75 min per task.

## Experiment 1: cost of the terms with perfect calibration

Posterior σ / RMSE against truth, mean over five tiles.

| Terms | Geometry | CO2 (ppm) | CH4 (ppb) | CO (ppb) | Surface pressure (hPa) | T offset (K) |
|---|---|---|---|---|---|---|
| A: none | keystone | 0.17 / 0.15 | 1.5 / 2.1 | 1.5 / 1.3 | 0.12 / 0.12 | 0.03 / 0.03 |
| A: none | no keystone | 0.18 / 0.20 | 1.6 / 1.8 | 1.5 / 1.6 | 0.12 / 0.12 | 0.03 / 0.03 |
| B: dispersion | keystone | 0.17 / 0.15 | 1.5 / 2.1 | 1.5 / 1.3 | 0.12 / 0.12 | 0.03 / 0.03 |
| B: dispersion | no keystone | 0.18 / 0.20 | 1.6 / 1.8 | 1.5 / 1.6 | 0.12 / 0.12 | 0.03 / 0.03 |
| C: + ILS width | keystone | 0.17 / 0.15 | 1.5 / 2.1 | 1.5 / 1.3 | 0.12 / 0.12 | 0.03 / 0.03 |
| C: + ILS width | no keystone | 0.18 / 0.20 | 1.6 / 1.8 | 1.5 / 1.6 | 0.12 / 0.12 | 0.03 / 0.03 |
| D: + ZLO | keystone | 0.18 / 0.16 | 1.7 / 2.1 | 1.5 / 1.3 | 0.12 / 0.12 | 0.03 / 0.03 |
| D: + ZLO | no keystone | 0.18 / 0.20 | 1.7 / 1.9 | 1.5 / 1.6 | 0.13 / 0.12 | 0.03 / 0.03 |

- Dispersion and ILS width cost nothing measurable.
- The ZLO widens CH4 σ by about 10% (1.54 → 1.69 ppb on the keystone tiles) and CO2 σ by about 5%.
- The terms themselves are tightly determined within one tile: dispersion σ below 1e-4 cm⁻¹, ILS width
  0.01–0.03%, ZLO 0.01–0.02% of the signal. They retrieve to their nominal values.

## Experiment 2: injected calibration errors

The same error is applied to every band of the truth. Mean error against truth over five tiles.

| Injected error | Terms | Geometry | CO2 (ppm) | CH4 (ppb) | CO (ppb) | Surface pressure (hPa) | T offset (K) |
|---|---|---|---|---|---|---|---|
| Shift 0.05 cm⁻¹ | not fitted | keystone | +4.15 | −52.4 | −3.6 | +5.20 | −1.88 |
| | not fitted | no keystone | +3.95 | −49.7 | −2.8 | +5.45 | −1.81 |
| | fitted | keystone | −0.02 | −0.3 | −0.3 | +0.02 | 0.00 |
| | fitted | no keystone | −0.02 | +0.1 | 0.0 | 0.00 | 0.00 |
| Stretch 0.02 cm⁻¹ | not fitted | keystone | −0.21 | +3.3 | −1.3 | +0.20 | −0.02 |
| | not fitted | no keystone | −0.22 | +3.3 | −1.2 | +0.22 | −0.01 |
| | fitted | keystone | −0.03 | −0.1 | −0.3 | +0.02 | 0.00 |
| | fitted | no keystone | −0.02 | +0.1 | 0.0 | 0.00 | 0.00 |
| ILS 3% wider | not fitted | keystone | −5.08 | −14.2 | −1.4 | −0.77 | −0.42 |
| | not fitted | no keystone | −4.99 | −12.8 | −0.7 | −0.57 | −0.41 |
| | fitted | keystone | −0.03 | −0.2 | −0.3 | +0.02 | 0.00 |
| | fitted | no keystone | −0.02 | +0.1 | 0.0 | 0.00 | 0.00 |
| ZLO +0.5% | not fitted | keystone | +2.19 | +8.6 | −0.4 | −9.74 | +0.50 |
| | not fitted | no keystone | +1.92 | +7.3 | −0.4 | −9.33 | +0.45 |
| | fitted | keystone | −0.03 | −0.2 | −0.2 | +0.02 | 0.00 |
| | fitted | no keystone | −0.02 | +0.1 | 0.0 | 0.00 | 0.00 |
| All four combined | not fitted | keystone | −2.77 | −52.1 | −6.0 | −5.10 | −1.56 |
| | not fitted | no keystone | −3.02 | −50.2 | −5.6 | −4.83 | −1.57 |
| | fitted | keystone | −0.03 | −0.3 | −0.3 | +0.02 | 0.00 |
| | fitted | no keystone | −0.02 | +0.1 | 0.0 | 0.00 | 0.00 |

- **Fitted (D):** the gas errors are those of perfect calibration. The injected values are recovered in
  every band, at every tile, with and without keystone, consistently with their posterior σ: over all
  800 retrieved calibration values, |retrieved − injected| / σ has median 0.8, 95th percentile 2.1,
  maximum 2.8.
- **Not fitted (A), linearised sensitivities:** XCO2 about +0.8 ppm per 0.01 cm⁻¹ of shift, −1.7 ppm per
  1% of ILS width and +0.4 ppm per 0.1% of ZLO. Surface pressure is most sensitive to the ZLO, about
  −2 hPa per 0.1%. A shift drives CH4 hardest (about −10 ppb per 0.01 cm⁻¹).
- In the combined case the CO2 errors partly cancel (−2.8 ppm against +4.2 and −5.1 for shift and width
  alone) while CH4 and surface pressure stay badly biased: a small CO2 error does not by itself show the
  calibration is right.
- Keystone makes no material difference.

**Caveat.** This is the best case. The truth and the retrieval share the Gaussian ILS and the exact form
of each error, so the terms only have to fit something they can represent.

## Experiment 3: stray light outside the retrieved form

The truth is rendered with an extended instrument line shape; the retrieval still assumes the Gaussian.

- **Kernel** (`geocarb_gert/stray_light.py`): Gaussian core + Rowland ghosts at ±k·d + a power-law tail
  `A (1 + (x/w)²)^(−p/2)` with a short-wavelength asymmetry and a Gaussian roll-off, in detector-pixel
  offsets. Parameters come from a parameter file (`--truth-stray`); the one used
  (`input/stray_light/stray_light_fpa0.yml`) was fitted to the FPA0 point-source stray-light test data:
  2.68 px core, ghosts every 23.5 px with amplitudes 1.7e-3, 1.5e-4, 1.0e-4 of the peak, and the tail
  refitted to 15 digitised levels (A ≈ 6.3e-4, w ≈ 10 px, p ≈ 0.59, short-wavelength asymmetry 1.25).
  That tail is provisional: the O2A test lasers' own broadband background (optical spectrum analyser
  scans, about −40 dB per 0.05 nm) is comparable to the measured far tail, and whether the test data were
  corrected for it is still open.
- **Bands:** the reference kernel is carried to each band's centre wavelength by echelle scaling
  (`scale_to_wavelength`): one grating with m·λ ≈ constant, so ghost spacing and tail width scale as λ
  in pixels and scattered energy as λ⁻². Each band keeps its own nominal core width (ν/R).
- **Rendering** (`gd_render.predict_neighborhood`, truth only): each pixel's value is
  `core_frac × Gaussian(S_pixel) + scattered(S_row)`. The core is the exact per-pixel Gaussian
  convolution (keystone-correct); the scattered light (ghosts + tail, `split_kernel`) is convolved from
  the row's mean spectrum, since it varies slowly along the slit. The split reproduces the full
  convolution to 6e-13.
- **Off-chip light:** two truths. *On-chip only:* no light from beyond the band's hi-res grid. *Filter
  +400 px:* the order-sorting filter passes 400 reference-band pixels beyond each chip edge (scaled
  with the kernel per band); that light entered at the spectrum's continuum level (98th percentile)
  rather than from a computed off-chip spectrum. *Changed for experiment 4:* the percentile is not
  linear in the spectrum, so the Jacobian could not reproduce it; each side now continues at the mean
  of the outermost 2% of the band. The "+400 px" rows below use the old percentile level; experiment 4
  reruns that truth with the new one.
- **Not modelled:** slit top-hat broadening (a pure width change, which experiment 2 shows `ils_scale`
  absorbs); along-slit (2D) scatter from neighbouring scene points.
- **Runs:** both truths × configurations A and D × the five keystone tiles (20 tasks).

**Results.** Mean error against truth over the five keystone tiles (spread across tiles in brackets);
fit residual = RMS of the O2A residual, normalised as in the solver output.

| Truth | Terms | CO2 (ppm) | CH4 (ppb) | CO (ppb) | Surface pressure (hPa) | T offset (K) | O2A residual |
|---|---|---|---|---|---|---|---|
| Nominal (experiment 1) | not fitted | 0.00 | +0.0 | −0.2 | +0.01 | 0.00 | — |
| Nominal (experiment 1) | fitted | −0.02 | −0.2 | −0.3 | +0.02 | 0.00 | 0.18 |
| Stray light, on-chip only | not fitted | +39.9 (0.5) | +135 (2) | +6.5 | −58.5 (4.9) | +1.69 | 1.21 |
| Stray light, on-chip only | fitted | +0.51 (0.89) | −7.7 (4.5) | −0.3 | −0.69 (1.33) | −0.76 | 0.33 |
| Stray light, filter +400 px | not fitted | +56.9 (1.8) | +194 (4) | +9.3 | −83.7 (6.9) | +2.82 | 1.78 |
| Stray light, filter +400 px | fitted | −1.22 (0.44) | −12.2 (6.8) | −0.2 | +1.71 (1.07) | −0.88 | 0.38 |

Retrieved calibration terms (configuration D, mean over tiles):

| Truth | ZLO O2A / weak CO2 / strong CO2 / CH4-CO | ILS width O2A / weak / strong / CH4-CO | Dispersion |
|---|---|---|---|
| On-chip only | 3.30% / 1.11% / 0.54% / 0.08% | 1.021 / 0.999 / 0.997 / 1.000 | < 1e-4 cm⁻¹ |
| Filter +400 px | 5.07% / 1.47% / 1.02% / 0.43% | 1.021 / 1.000 / 0.997 / 1.000 | < 1e-4 cm⁻¹ |

- **Ignoring stray light is not an option.** It fills in the deep O2 A-band line cores, which the
  retrieval reads as too little O2: surface pressure −58 to −84 hPa, CO2 +40 to +57 ppm.
- **The ZLO does most of the correcting.** It settles at 3.3% (on-chip) and 5.1% (filter +400 px) of the
  O2A signal, consistent with the ~5% line-floor offset in the SZA 83 heliostat spectra. The O2A ILS width
  rises 2%, absorbing the ghosts and near tail; the dispersion terms stay at zero.
- **The window-mean bias is about ±1 ppm, but the error at each node is much larger** (correction,
  2026-12-07: the numbers above are means over each window's nodes, which hide errors that alternate in
  sign between neighbouring nodes). Node by node, XCO2 is off by 4.2 ppm RMSE on-chip and 6.7 ppm with
  off-chip light on these five tiles; over the whole slit (experiment 5) 17 ppm, with two windows
  converging to a 10% wider O2A line shape. CH4 −8 to −12 ppb (5–7σ) in window means, temperature
  offset −0.8 K, and the O2A residual roughly doubles. A constant offset plus a wider Gaussian cannot
  reproduce how the tail redistributes light between lines.
- **Caveats:** provisional tail (see above; if the laser background inflates it, these are upper bounds
  for the far-tail part); no along-slit scatter; off-chip light at the continuum level; one noise draw.

## Experiment 4: retrieving the stray-light amplitude

The retrieval gets its own stray-light model (`--retrieval-stray`, same echelle scaling to each band)
and a per-band amplitude `stray_amp` (`--stray-amp`): each pixel is
`(1 − a·(1 − core_frac))·core + a·scattered`, so a = 1 is the kernel as given, a = 0 the plain Gaussian,
and the image is linear in a (exact Jacobian column, mode `dstray` of `gd_render.predict_neighborhood`).
Prior a = 1, σ = 3 (loose, so a wrong kernel can be rescaled), bounds −1 to 10.

- **Kernels.** *Correct:* the truth's kernel. *Wrong* (`input/stray_light/stray_light_fpa0_wrongshape.yml`):
  half-strength ghosts and a steeper, narrower, symmetric tail (w 6 px, p 0.85, no asymmetry): 2.9% of
  the energy scattered instead of 10.0%, and a far tail 5× lower at 300 px.
- **Jacobian check** (`check_multiband_jacobian.py --retrieval-stray … --stray-amp`, at the prior and at a
  perturbed point): every column within 6e-4 of central differences, the amplitude to 1e-12. Getting
  there needed (a) the scattered light added on the whole row in sparse Jacobian columns, (b) the linear
  off-chip level above, (c) the ghosts' shift included in the dispersion derivative.
- **Runs:** 45 on the five keystone tiles (job 2660571): nominal truth with D + amplitude; each
  stray-light truth with amplitude only, D + amplitude, D + amplitude with the wrong kernel, and (for
  "+400 px", whose truth changed) fresh A and D baselines.

Mean error against truth over five tiles (spread across tiles in brackets).

| Truth | Retrieval | CO2 (ppm) | CH4 (ppb) | Surface pressure (hPa) | T offset (K) | O2A residual |
|---|---|---|---|---|---|---|
| Nominal | D (experiment 1) | −0.02 | −0.2 | +0.02 | 0.00 | 0.18 |
| Nominal | D + amplitude | −0.03 | −0.2 | +0.02 | 0.00 | 0.18 |
| Stray, on-chip | D (experiment 3) | +0.51 (0.89) | −7.7 (4.5) | −0.69 | −0.76 | 0.33 |
| Stray, on-chip | amplitude only | −0.03 | 0.0 | +0.04 | 0.00 | 0.18 |
| Stray, on-chip | D + amplitude | −0.03 | −0.2 | +0.03 | 0.00 | 0.18 |
| Stray, on-chip | D + amplitude, wrong kernel | −0.12 (0.19) | −1.3 (2.4) | +0.15 | −0.11 | 0.20 |
| Stray, +400 px | A | +56.8 (1.8) | +196 (4) | −83.0 | +2.81 | 1.77 |
| Stray, +400 px | D | −0.81 (1.16) | −11.4 (5.3) | +1.31 | −0.84 | 0.37 |
| Stray, +400 px | amplitude only | −0.03 | −0.1 | +0.04 | 0.00 | 0.18 |
| Stray, +400 px | D + amplitude | −0.03 | −0.2 | +0.02 | 0.00 | 0.18 |
| Stray, +400 px | D + amplitude, wrong kernel | −0.58 (0.28) | −1.9 (3.1) | +0.76 | −0.08 | 0.20 |

Retrieved amplitude (mean over tiles; posterior σ in brackets):

| Truth | Retrieval | O2A | weak CO2 | strong CO2 | CH4/CO |
|---|---|---|---|---|---|
| Nominal | D + amplitude | 0.00 (0.003) | 0.02 (0.05) | 0.02 (0.05) | 0.05 (0.13) |
| Stray, on-chip | D + amplitude | 1.00 (0.003) | 1.03 (0.05) | 1.02 (0.05) | 1.05 (0.13) |
| Stray, +400 px | D + amplitude | 1.00 (0.002) | 1.00 (0.05) | 1.02 (0.04) | 1.02 (0.12) |
| Stray, on-chip | wrong kernel | 1.88 (0.005) | 2.08 (0.11) | 1.51 (0.10) | 2.04 (0.23) |
| Stray, +400 px | wrong kernel | 1.99 (0.005) | 2.20 (0.11) | 1.73 (0.08) | 2.37 (0.23) |

- **No cost.** With no stray light in the truth the amplitude goes to zero and the gases and their σ are
  those of experiment 1.
- **Correct kernel: the bias is gone.** The amplitude returns 1.00 (O2A σ 0.002–0.003) and every gas,
  the temperature offset and the residual are back at perfect calibration. The amplitude alone does as
  well as with the other terms; with them, the ZLO and ILS width stay at nominal instead of standing in
  for stray light.
- **Wrong kernel: most of the error goes, but not all.** The amplitude rises to about 2 and the ZLO picks
  up 1.6–2.5% of the O2A signal to cover the shape it cannot. Window means are within −0.1 to −0.6 ppm
  CO2 and −1 to −2 ppb CH4, but node by node CO2 is off by 1.3–1.9 ppm RMSE (worst tile 3.2), surface
  pressure 1.8–2.7 hPa and CH4 5–7 ppb: about 4× better than the terms only, 10× worse than the correct
  kernel (0.16–0.17 ppm). The O2A residual is 10% above nominal. In the weaker bands the amplitude
  scatters from tile to tile (sd 0.4–0.9), which along a real slit would show as amplitude structure.
- **Caveat:** the correct-kernel case is the retrieval knowing the exact stray-light shape; the
  wrong-kernel case is the realistic bracket. The provisional-tail caveats of experiment 3 apply.

## Experiment 5: whole-slit and ensemble demonstrations

248 runs (job 2681093 on atmos, 2681113 on atmos2), same settings as above. Errors are scored per node
(the along-slit points where the retrieved fields are defined; `bin_centers` in the code) as well as by
window means. Figures in `plots/deck/` (`scripts/demo_deck_figures.py`).

| Run set | Result |
|---|---|
| Stray light, 400 px off-chip, whole slit (33 windows): calibration terms only | CO2 17.4 ppm RMSE, surface pressure 36.3 hPa, CH4 68 ppb. Window means about −1 ppm, but node errors 2–15 ppm (median 3.4) alternating between neighbours; windows 23 and 25 converge to O2A ILS width +10% and ZLO 3.5%, 60–68 ppm |
| Same truth, + stray-light amplitude (correct kernel) | CO2 0.27 ppm, surface pressure 0.16 hPa, CH4 2.7 ppb; O2A amplitude 1.00 in every window, ZLO and width nominal |
| Noise ensemble: 5 keystone + 5 no-keystone windows × seeds 1–10 | error/σ RMS 0.95–1.05 for every element; spread over draws 0.91–1.01 of σ; mean error over draws consistent with its standard error except surface pressure (1.25–1.5), a smoothing bias at the mountain |
| Noiseless twins, whole slit, keystone and no keystone | CO2 0.04 ppm, CH4 0.24 ppb, surface pressure 0.03 hPa RMSE (6–10× below the noise-driven 0.25, 2.5, 0.14), at the 10 km hot spots and the mountain slopes |
| Calibration terms (D) on the nominal instrument, whole slit | posterior σ ×1.03 (CO2), ×1.05 (CH4), ×1.015 (surface pressure) median; terms within 0.3×10⁻³ cm⁻¹, 0.1%, 0.1% of truth |

**Lesson:** a window mean can look fine while every node is wrong; report node-level RMSE alongside.

## Experiment 6: how well must the stray-light kernel shape be known?

83 runs (`--kernel`; job 2688299 on atmos, 2688300 on atmos2). Truth: the fitted FPA0 kernel with
400 px off-chip light, keystone. Retrieval: calibration terms + stray-light amplitude, with (a) the
wrong-shape kernel over the whole slit and (b) one parameter of the fitted kernel changed at a time
(`input/stray_light/sweep/`) on the five keystone tiles. Summary in
`results/summary/kernel_sweep_summary.pkl`; figures `plots/deck/d15_kernel_sweep.png`,
`d16_wrong_kernel_whole_slit.png`.

| Retrieval kernel | CO2 RMSE per node (ppm) | CO2 mean | Worst tile | Surface pressure (hPa) | CH4 (ppb) | O2A amplitude | O2A residual ÷ correct |
|---|---|---|---|---|---|---|---|
| unchanged (control) | 0.17 | −0.03 | 0.22 | 0.14 | 2.0 | 1.00 | 1.00 |
| tail asymmetry 1.25 → 1.5 | 0.35 | +0.30 | 0.44 | 0.47 | 2.1 | 0.90 | 1.02 |
| ghosts × 0.5 | 0.42 | +0.34 | 0.53 | 0.55 | 2.3 | 1.07 | 1.01 |
| tail width × 2 | 0.47 | +0.33 | 0.63 | 0.61 | 2.5 | 0.78 | 1.01 |
| tail width × 0.5 | 0.51 | −0.36 | 0.59 | 0.66 | 2.4 | 1.31 | 1.01 |
| tail asymmetry 1.25 → 1.0 | 0.52 | −0.45 | 0.64 | 0.73 | 3.1 | 1.09 | 1.03 |
| tail power × 0.8 | 0.72 | +0.04 | 1.01 | 0.93 | 3.7 | 0.85 | 1.04 |
| ghosts × 2 | 0.77 | −0.62 | 0.89 | 1.04 | 2.8 | 0.87 | 1.02 |
| tail power × 1.2 | 0.81 | −0.20 | 1.09 | 1.08 | 3.2 | 1.13 | 1.02 |
| tail power × 1.5 | 1.95 | −0.53 | 3.26 | 2.66 | 7.0 | 1.27 | 1.10 |
| wrong kernel, whole slit (33) | 3.00 | −0.61 | 8.94 | 3.89 | 9.3 | 2.1 ± 0.5 | 1.20 |

- Every single-parameter error tested exceeds the 0.17 ppm noise level; the errors are mostly one-signed
  biases within a tile, and the fit residual rises by at most 10%, so the shape cannot be found from the
  fit and must be characterized.
- First tolerances for ≤ 0.2 ppm added CO2 error (interpolated): tail power ~5%, ghost amplitudes ~20%,
  tail asymmetry ~±0.1, tail width ~35%.
- Wrong kernel over the whole slit: 3 ppm RMSE, 6 of 33 windows above 3 ppm (worst 8.9), no failures.
  The retrieved amplitude wanders along the slit (2.1 ± 0.5), highest (3.6) in windows 23 and 25, the two
  that fail with the calibration terms only: a varying amplitude is the visible sign of a wrong kernel.

## Reproducing

```bash
python scripts/make_calibration_experiment_tasks.py           # experiments 1-2 -> slurm_out/calexp_tasks.tsv (130 tasks)
sbatch --array=0-129%4 scripts/submit_calibration_experiments.sbatch
python scripts/summarize_calibration_experiments.py --job <jobid>

python scripts/make_calibration_experiment_tasks.py --exp3    # needs the private parameter file
TASKS=slurm_out/calexp3_tasks.tsv sbatch --export=ALL --job-name=calexp3 \
    --output='slurm_out/calexp3_%A_%a.out' --array=0-19%4 scripts/submit_calibration_experiments.sbatch
python scripts/summarize_calibration_experiments.py --job <jobid> --tasks slurm_out/calexp3_tasks.tsv \
    --log-prefix calexp3 --out results/summary/calibration_experiment3_summary.pkl

python scripts/make_calibration_experiment_tasks.py --exp4    # needs both private kernel files
TASKS=slurm_out/calexp4_tasks.tsv sbatch --export=ALL --job-name=calexp4 \
    --output='slurm_out/calexp4_%A_%a.out' --array=0-44%4 scripts/submit_calibration_experiments.sbatch
python scripts/summarize_calibration_experiments.py --job <jobid> --tasks slurm_out/calexp4_tasks.tsv \
    --log-prefix calexp4 --out results/summary/calibration_experiment4_summary.pkl
```

python scripts/make_calibration_experiment_tasks.py --demo    # experiment 5 -> slurm_out/demo_tasks.tsv
python scripts/demo_deck_figures.py setup keystone            # plus fig_* functions for the experiment-5 figures
```

Runs used here: experiments 1–2 job 2653338, experiment 3 job 2657175, experiment 4 job 2660571,
experiment 5 jobs 2681093 (atmos) and 2681113 (atmos2, 110 GB per task), experiment 6 jobs 2688299 and
2688300 (`--kernel`).

## Next steps

- Settle the tail: whether the measured far tail includes the test lasers' own background, and the
  slit width; then the wrong-kernel bracket can be tightened.
- Along-slit (2D) scatter from neighbouring scene points.
- An ILS asymmetry term, if inhomogeneous illumination calls for one.
