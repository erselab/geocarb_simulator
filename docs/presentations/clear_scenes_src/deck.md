# Cloud-free GeoCarb scenes: statistics and screening

**GeoCarb cloud-free sounding study · December 2026**

*Figure.* Share of ~6 km footprints that are fully clear in the GOES-16 ABI clear-sky mask (strict: every ABI pixel clear), July 2022, at four local solar times. Clear skies are most common in the morning: the southern Amazon dry season is >70 % clear at 08–11 LST but fills in with cloud by afternoon, while the ITCZ and the eastern Andes stay cloudy all day.

![](P/clear_map_6km_jul.png)

::: notes
Source: ABI ACM monthly x half-hour LST climatology, Dec 2021 - Nov 2022 (docs/CLOUD_EXPERIMENTS.md, Data and E1).
:::

# Question, data and definitions

- **Goal:** how many GeoCarb-size footprints (2–7 km) are clear enough to retrieve, hour by hour, over land in 35° S–20° N, 85–30° W
- **Truth:** OCO-3 v11r soundings (A-band cloud flag, Lite selection flag, XCO₂ quality flag); **scene:** GOES-16/19 ABI clear-sky mask (2 km, 10 min) and band-2 reflectance (0.64 µm, 0.5 km)
- **ABI footprint clear (strict):** all *k* ABI pixels clear, *k* pixels ≈ 2*k* km: $\;c=\prod_{j=1}^{k}\mathbb{1}\left[\mathrm{ACM}_j=0\right]$
- **OCO-3 window ≈ GeoCarb footprint:** 1×1, 1×2, 2×2, 3×4 soundings ≈ 2, 3, 4, 7 km; a window passes only if every sounding passes
- **Three nested targets:** $\;\mathcal{W}_{\mathrm{QF}=0}\subseteq\mathcal{W}_{\mathrm{selected}}\subseteq\mathcal{W}_{\mathrm{A\text{-}band\ clear}}$

::: notes
Training data: OCO-3 Dec 2021 - Dec 2024 (gap mid-Oct 2023 to mid-Jul 2024) with GOES-16, plus Feb-Sep 2026 with GOES-19; 38 months.
:::

# Clear fraction falls with footprint size

*Figure.* ABI clear-sky-mask climatology for four months of 2022 (daytime, SZA < 80°). Over land, the share of fully clear footprints falls from 36–53 % at 2 km to 23–38 % at 10 km. ISCCP-H (squares, 10 km) lies between strict and lenient over land, but well above ABI over ocean.

![](P/clear_fraction_vs_footprint_size.png)

# Named regions

:::::: columns
::: column
![](P/region_map.png)
:::
::: column
*Figure.* The six forest regions and the study domain used throughout. Green: MODIS evergreen broadleaf forest ≥ 70 %.

"Humid tropics" (blue, regions 2–5) is the grouping on the QF-attribution and threshold-sweep slides; the rest of the domain is "other land".

Forest statistics (diurnal cycle, Sentinel-2 comparison) use only the green cells inside each box. The humid-tropics split uses whole boxes.
:::
::::::

::: notes
Boxes: plot_tropical_forests_americas.REGIONS. Figure script: scripts/clouds/plot_region_map.py.
:::

# Clear skies peak in the morning over tropical forest

*Figure.* ABI 6 km clear fraction by local solar time, Dec 2021–Nov 2022, forest cells (evergreen broadleaf ≥ 70 %); line = strict, shading = up to lenient.

![](P/forest_americas_diurnal.png)

# OCO-3 clear soundings come in connected chunks

*Figure.* OCO-3 forest soundings in 2022, A-band cloud screen only. Left: 77–85 % of clear soundings lie in along-track clear runs ≥ 7 km (dotted line). Middle: the all-clear fraction drops from 20–42 % for single soundings to 8–24 % for 3×4 (~7 km) windows. Right: ABI 2 km strict matches single OCO-3 soundings, but ABI 6 km strict exceeds OCO-3 7 km windows by 1.3–1.45×.

![](P/oco3_contiguity_forest_abp.png)

# Clear windows get rarer as the footprint grows

:::::: columns
::: column
![](P/clear_rate_vs_size.png)
:::
::: column
*Figure.* Observed share of OCO-3 land windows passing each target, Dec 2021–Sep 2026; solid all land, dashed forest.

Every target falls with size, because every sounding in a window must pass.

Over forest only 1.6 % of ~7 km windows reach QF = 0, against 4.3 % of ~2 km footprints.
:::
::::::

# Screening model: P(pass | instantaneous ABI scene)

- Each OCO-3 window is matched to the nearest ABI full-disk scan ($|\Delta t|\le 6$ min): 2.18 M windows at 7 km (up to 41 M at 2 km), 38 months, GOES-16 + GOES-19
- **Inputs x:** ABI clear fractions in 3–21 pixel boxes, distance to cloud, mask quality, band-2 texture (std, CV, p90–p10 in 3.5–15.5 km boxes), MODIS albedo × cos SZA, land / water / forest fraction, geometry, month, satellite
- **Gradient-boosted trees** (≤ 400 trees, ν = 0.08, 63 leaves, log loss): $\;P(\mathrm{pass}\mid\mathbf{x})=\left[1+e^{-F(\mathbf{x})}\right]^{-1},\quad F(\mathbf{x})=F_0+\nu\sum_{m=1}^{M}h_m(\mathbf{x})$
- **Skill on held-out days** (5-fold CV grouped by overpass day), plus ROC AUC: $\;\mathrm{BSS}=1-\dfrac{\sum_i\left(p_i-o_i\right)^2}{\sum_i\left(\bar{o}-o_i\right)^2}$
- Three targets with resolution-dependent numbers of clear pixels required
    - ABP screened
    - Selected for retrievals
    - QF = 0

::: notes
scikit-learn HistGradientBoostingClassifier, max_leaf_nodes 63, min_samples_leaf 100, l2 1.0, early stopping. Saved models: results/clouds/models/window_inst_<target>_<size>_c02.joblib.
:::

# Each target is a block of OCO-3 soundings

*Figure.* OCO-3 has 8 footprints across track (~1.7 km each) in every ~2.3 km frame along track. Each GeoCarb-size target is a fixed, non-overlapping window of 1, 2, 4 or 12 soundings (~2, 3, 4, 7 km). A window is clear only if every sounding in it passes the screen. So the same illustrative cloud pattern (a–d) leaves 39 of 48 single soundings clear but 1 of 4 7 km windows. e) Training windows over land and the observed QF = 0 pass rate.

![](P/oco3_window_schematic.png)

::: notes
Windows: prototype_window_predictor.windows_of, fixed non-overlapping grid (frames 3k..3k+2, footprints 1-4 / 5-8 for 3x4); windows with any sounding missing are dropped. Counts from results/clouds/models/window_inst_qf0_all*_c02.json. Figure script: scripts/clouds/plot_oco3_window_schematic.py.
:::

# Features kept in the final model

*Figure.* The 49 inputs of every final model (all three targets, all four sizes), computed for each window from the ABI scan nearest in time and from fixed surface data. On held-out days the ABI mask matters most (AUC drop 0.025–0.071 when shuffled). Each target then leans on its own input: land fraction for A-band clear, 2.1 µm albedo × cos SZA for selected, and band-2 texture for QF = 0 (largest at 7 km).

![](P/feature_table_kept.png)

::: notes
Feature list read from results/clouds/models/window_inst_qf0_all_c02.joblib (identical for every target and size). Importances: grouped permutation importance on held-out days (E22). Figure script: scripts/clouds/plot_feature_table.py.
:::

# Inputs tried and not kept

*Figure.* Inputs tested and left out of the final models. The monthly ABI climatology was the first model's only cloud information; the scan at overpass replaced it. MERRA-2 adds little because ABI already sees the clouds, and its useful fields (surface pressure, OC/BC/dust AOD, T2M, TQV) mostly duplicate terrain and season. Dropping the wide-context ABI boxes (footprint-scale inputs only) cost 0.02–0.04 Brier skill, so they stay.

![](P/feature_table_dropped.png)

# The model keeps the diurnal cycle; raw ABI does not

*Figure.* Target: all 12 soundings of a ~7 km window A-band clear (GOES-16 model, Dec 2021–Dec 2024).

![](P/diag_inst_abp12.png)

# How accurate are the predicted probabilities?

![](P/reliability_window_models.png)

# Sentinel-2 cloud-free lies between A-band clear and QF = 0

*Figure.* Fully cloud-free 2 km footprints seen at 10 m by Sentinel-2 (Frankenberg et al. 2024, 2018–21), against single OCO-3 soundings over forest at 10–11 LST. Passing the A-band screen overstates cloud-free in every region-month (median 6.9×): Sentinel-2 catches shallow cumulus that the A-band test and the 2 km ABI mask miss. QF = 0 is below Sentinel-2 in 82 % of region-months, because it also removes scenes for aerosol and retrieval reasons. So we count usable scenes with the QF = 0 models.

![](P/sentinel2_bracket.png)

::: notes
Data: results/clouds/frankenberg_comparison.csv (scripts/clouds/frankenberg_comparison.py); figure scripts/clouds/plot_sentinel2_bracket.py. Right panel: 34 region-months with >= 5 OCO-3 overpass days. Seasonal patterns agree across all six regions (Spearman 0.57-0.82); full six-region comparison with 2-7 km windows: plots/clouds/frankenberg_comparison.png. Sentinel-2 years (2018-21) differ from OCO-3 (Dec 2021 onward), so single months can cross (Eastern Amazon May-June QF=0 above Sentinel-2). Median QF=0 / Sentinel-2 ratio 0.2.
:::

# Clear GeoCarb footprints through the day

*Figure.* 2022, one week per season, every ~6 km land footprint at every 10-min ABI scan. Top: expected number of clear footprints at one instant (UTC). Bottom: % clear by local time. Solid lines: clear; dotted: clear with strong-CO₂ SNR ≥ 100. Clear fraction peaks at 08–10 LST in every region and season and falls 2–5× by 13–15 LST (Eastern Amazon JJA: 64 % to 22 %). The SNR cut mainly removes early-morning and late-afternoon scenes.

![](P/geocarb_grid_hourly.png)

# Clear area grows outward from clear cores

:::::: columns
::: column
![](P/threshold_sweep_example.png)
:::
::: column
*Figure.* ~7 km QF = 0 model with texture, 2026-08-12 16:05 UTC. Colour: the highest threshold *t* at which a cell is still clear ($P\ge t$). Dark cores are clear at strict thresholds; lowering *t* adds cells around them.

Over all 87 days, 75–91 % of added cells touch the existing clear set, against 2–26 % for random placement.

The pattern persists when the model sees only footprint-scale inputs, so it is a property of the cloud field, not of the box-averaged inputs.
:::
::::::

# Hourly P(clear) maps over the GeoCarb box (QF = 0 target)

![](P/anim_seasons_qf0_c02_2026.gif)

# Combining clouds and retrieval precision

*Figure.* Median over days, 10 s integration. Top: share of 1° boxes with at least one usable sounding per look. Middle and bottom: 1° random error of one look for XCO₂ and XCH₄. At 09–14 LST, 16 / 24 / 30 / 35 % of land boxes have data at 7 / 4 / 3 / 2 km (Eastern Amazon 11 % to 67 %). Where a box has data, its error is ~0.1–0.3 ppm at every size, because more soundings offset noisier ones.

![](P/geocarb_precision_diurnal.png)

# &nbsp;

# QF = 0 becomes harder to predict at larger sizes

*Figure.* Held-out predictions of the final models. a) Windows that passed QF = 0 get confident probabilities at ~2 km (74 % at P ≥ 0.5) but hedged ones at ~7 km (40 %): all 12 soundings must clear sub-pixel cloud, aerosol and retrieval checks that the inputs barely see. b) A-band clear stays decisive at every size (85–86 % at P ≥ 0.5). c) Summed probabilities match observed totals within 3 %, so counts and coverage are unaffected.

![](P/sharpness_vs_size.png)

::: notes
Brier skill score, ABI mask only -> + band-2 texture (all land; forest EBF >= 70 in brackets). A-band clear: 2 km .652->.684 (.603->.663), 3 km .654->.688, 4 km .659->.697, 7 km .657->.699 (.617->.707). Selected: 2 km .637->.669, 7 km .606->.645 (.471->.557). QF=0: 2 km .529->.572 (.428->.513), 3 km .487->.530, 4 km .435->.480, 7 km .345->.387 (.350->.432). Texture adds most at 7 km and over forest. Forest QF=0 share of passing windows at P >= 0.5: 58 / 56 / 55 / 48 %; sum P / observed 0.94-1.00. Figures: scripts/clouds/plot_sharpness_vs_size.py (held-out CV predictions), plot_clear_rate_skill_vs_size.py.
:::

# Why selected OCO-3 soundings fail QF = 0

*Figure.* OCO-3 v11r soundings selected for retrieval, land in the GeoCarb box (5.6 M soundings, 956 days), grouped by Lite filter. Humid tropics (top): 52.5 % fail overall, 79 % at 06 LST and 45 % at 10 LST. Morning and evening failures are the CO₂/H₂O-ratio scattering pre-screens; midday failures are retrieved cloud and aerosol. Other land (bottom): ~46 % fail, flat through the day, led by retrieved cloud/aerosol and surface pressure.

![](P/qf_attribution.png)

# The models transfer from GOES-16 to GOES-19

*Figure.* GOES-16-trained models applied to Feb–Sep 2026 OCO-3 windows matched to GOES-19 (468 k windows). Discrimination holds (AUC 0.956–0.963), but clear windows are under-predicted by ~3 points (forest 2–6) because GOES-19's mask calls fewer forest scenes clear (next slide). Retraining on both satellites with a GOES-19 indicator removes the bias (7 km A-band clear: observed 28.5 %, predicted 28.3 %); those are the models used from here on.

![](P/goes19_transfer.png)

# GOES-19 is less sure of clear forest, not cloudier

*Figure.* OCO-3 windows matched to each satellite in the same months (Feb–Sep, GOES-16 weighted to GOES-19's month mix). OCO-3 sees the same sky under both (forest A-band clear 36 %). a) Over forest, "clear" falls from 33 % to 27 % and "probably clear" rises from 8 % to 13 %; the cloudy categories are unchanged (59–60 %). b) The change is confined to dark forest scenes of reflectance 0.07–0.20 (P(clear) at 0.125: 0.40 vs 0.16); other land is unchanged. c) Clear forest reads ~10 % darker in GOES-19 band 2. d) Texture at matched reflectance is not lower, so better SNR is not the cause: calibration plus mask thresholds over dark surfaces.

![](P/goes19_mask_diagnostic.png)

::: notes
1x1 matchups, SZA < 70, no glint, water < 10 %. QF = 0 forest scenes are flagged clear 99 % of the time on both satellites. Models trained on both satellites stay calibrated (forest JJAS 7 km: observed QF = 0 3.35 %, predicted 3.02 %). Script: scripts/clouds/goes19_mask_diagnostic.py; tables in results/clouds/goes19_mask/.
:::

# Signal model for every footprint and every scan

- Every land cell (0.05°, water < 10 %) in 35° S–20° N, 85–30° W, at every ABI scan with SZA < 80°, viewed from 85° W
- **Radiance per band** (O₂ A, weak CO₂, strong CO₂, CH₄/CO): $\;I=\dfrac{F_\odot\cos\theta_0\,A\,e^{-m\tau}}{\pi},\quad m=\sec\theta_0+\sec\theta_v,\quad \tau=\tau_{550}\left(\lambda/0.55\right)^{-\alpha}$
- **Noise and SNR** (GeoCarb noise model, 36 km², 10 s): $\;\sigma_I=\sqrt{N_0^2+N_1 I},\qquad \mathrm{SNR}=I/\sigma_I$
- *A*: MODIS MCD43 black-sky albedo; *τ*₅₅₀, *α*: MERRA-2 aerosol
- **Expected clear count:** $\;\mathbb{E}[N]=\sum_i P_i$; a P ≥ 0.5 threshold reproduces it within 4 %

# From clear scenes to random-error precision

- **Single sounding**, fitted to full-physics 1D GERT retrievals (profile state, ginput prior, aerosol scattering): $\;\sigma_{\mathrm{XCO_2}}\approx 40\,\mathrm{SNR}_{1.61}^{-0.73}$ ppm, $\;\sigma_{\mathrm{XCH_4}}\approx 333\,\mathrm{SNR}_{2.32}^{-0.77}$ ppb
    - Fitted over SNR ≈ 50–850 (1.61 µm) and 15–470 (2.32 µm); replaces the O'Brien et al. (2016) / Moore et al. (2018) curve
- **Photon-limited scaling** with area *A* and time *t*: $\;\mathrm{SNR}=\mathrm{SNR}_{\mathrm{ref}}\sqrt{A/36\ \mathrm{km}^2}\,\sqrt{t/10\ \mathrm{s}}$
- **Usable soundings** per cell: $\;n_u=P_{\mathrm{QF}=0}(\mathbf{x})\,n_{\mathrm{fp}}$; **one-look error** of a 1° box: $\;\sigma_{\mathrm{box}}=\left(\sum_i n_{u,i}/\sigma_i^2\right)^{-1/2}$
- Random error only, independent soundings; no correlated or systematic error and no scan schedule yet

# Single-sounding precision depends on area × time

*Figure.* Median random error of usable (QF = 0) soundings over the 87 days, against integration time; forest solid, other land dashed. Because SNR ∝ √(area · time), the error depends only on area × time. At 10 s: XCO₂ 0.5–0.6 ppm at ~7 km and 1.3–1.5 ppm at ~2 km; XCH₄ 5–10 ppb at ~7 km. Forest is noisier because the canopy is dark at 1.6 and 2.3 µm.

![](P/geocarb_precision_single.png)

# Precision maps by season and footprint size

:::::: columns
::: column
![](P/geocarb_precision_maps.png)
:::
::: column
*Figure.* Median 1° XCO₂ random error of one look, 08–16 LST, 10 s. Rows: DJF to SON; columns: ~7, 4, 3, 2 km. Grey: water, or more than half the looks empty.

At ~7 km much of the wet-season Amazon is grey (no usable soundings in most looks).

At 2–3 km nearly all land is covered. The cost is a somewhat higher error per look (darker blue) in the cloudy northwest Amazon.
:::
::::::

# Over forest a clear-sky image stays useful for ~1 h

*Figure.* Skill of the latest image, relative to the month × local-hour climatology, for the ~7 km QF = 0 probability, 2022–2025 hourly record (damped persistence, fitted on the other years). At 0.25°: all land 0.61 / 0.36 / 0.24 at 1 / 2 / 3 h; forest 0.38 / 0.12 / 0.04 (e-folding ~2 h); Atlantic Forest e-folding 4.6 h. 10-min scans: forest skill 0.92 at 10 min, 0.66 at 30 min. Dotted: plain persistence, worse than climatology after 1–2 h.

![](P/persistence_skill_record_p_qf0_all_c02.png)

::: notes
Smaller footprints persist longer: ~2 km forest 0.46/0.19/0.09 at 1/2/3 h (e-fold 149 min); extrapolated 1 km +0.01-0.02. Skill is the same in all four years (forest 0.34-0.42 at 1 h), no step at the GOES-19 switch (plots/clouds/persistence_by_year_*.png). Scripts: scripts/clouds/cloud_persistence*.py.
:::

# Fresh images raise the yield; cloud motion adds little

*Figure.* Gain in expected usable (QF = 0) soundings over a climatological schedule when the 1° forest boxes to observe are chosen from an image of the given age (10-min scans, Jan / Apr / Jul / Oct 2023). With 5 % of boxes observable and full re-targeting, a 10-min-old image gains 43 % (oracle 45 %), falling to 23 % at 1 h and 9 % at 2 h. Gains shrink as more boxes are observable (middle, right). Advecting the cloud field adds only 0.01–0.03 skill: forest clouds form and decay faster than they move (~6 m/s).

![](P/targeting_gain_10min_p_qf0_all_c02_1_forest.png)

::: notes
Line style = share of the schedule that can be re-targeted (10 / 30 / 100 %). Over all land a 2 h old image still gains 19-20 %. Advection: 2 deg tiles, integer shifts from the ABI clear mask; a third of tiles show no shift in 30 min; advecting P lowers skill by 0.02-0.09 (plots/clouds/advection_skill_10min.png). Slew time not included.
:::

# Going below the OCO-3 footprint: 1 km

*Figure.* Mean QF = 0 probability against footprint area, 2022–2025. Circles: the four trained window sizes (12, 4, 2, 1 OCO-3 soundings). Stars: 1 km², extrapolated per cell and scan with P(N) = P₁\^(N\^β), N = footprint area in OCO-3 soundings. All land rises from 13.4 % at ~2 km to 18.3 % at 1 km (×1.37), forest from 3.8 % to 5.8 % (×1.50); relative gains are largest where clear scenes are rarest (Guiana Shield and Mesoamerica ×1.8).

![](P/footprint_size_extrap_qf0.png)

::: notes
beta: forest 0.08, all land 0.19 (footprints in a window are strongly but not fully correlated). Holding out the 2 km model (fit on 12, 4, 2) predicts it without bias, RMSE 0.02-0.04. Footprint-area uncertainty (3-4 km2) +-3 %. Script: scripts/clouds/footprint_size_extrap.py.
:::

# Sentinel-2 confirms the 1 km gain on average

*Figure.* Sentinel-2 Cloud Score+ (~50 m) at 54 cells, 6165 cell-dates (2022, plus 2023 at 24 cells). Left: the 1 km clear fraction extrapolated from 2–8 km tiles against the observed one, by cell. Right: by how cloudy the date is. Regional means agree (south 20.8 % observed vs 21.8 % extrapolated; Atlantic 19.6 vs 21.1 %; north 6.8 vs 6.8 %), a gain of ×1.2–1.6 over 2 km, close to Frankenberg et al. (2024, Fig. 3: ×1.4). But 17–39 % of clear 1 km squares lie inside cloudy 2 km tiles, and the cloudiest cells are under-predicted 2–3×: read 1 km values as regional means, not maps.

![](P/s2_1km_extrapolation_test.png)

::: notes
Clear = < 0.2 % of ~50 m pixels with cs_cdf < 0.65. On dates with no clear 2 km tile, Sentinel-2 still finds 0.012 % of the area clear at 1 km. Script: scripts/clouds/csplus_1km_test.py; data results/clouds/csplus/s2_1km/.
:::

# Re-targeting gains most at 1 km in the wet season

*Figure.* Gain in expected usable (QF = 0) soundings over a fixed schedule built from the same month of 2022, 2024 and 2025, when the 5 % of 1° forest boxes observed every 10 min are re-chosen from an image of the given age. January 2023 (wet): +58 % at ~7 km rising to +110 % at 1 km with a 10-min image, +29 % to +72 % at 1 h. July 2023 (dry): +17 to +26 %, about the same at every size. A 10-min image is within 1–4 points of perfect knowledge; a schedule tuned to the month itself gains only 0–5 %.

![](P/targeting_resolution_forest_1deg_k5.png)

::: notes
Sizes: window models for 12 / 4 / 2 / 1 OCO-3 footprints (~6.5 / 3.7 / 2.6 / 1.9 km) plus the 1 km extrapolation (a lower bound in the cloudiest regions). Yield = box-mean P(QF=0) x land area / footprint area. Re-target score = climatology + rho (image anomaly), rho fitted on the other days of the month. "Perfect knowledge" is the model P at observation time, not real clouds, so it caps the gain at the model's skill. All land: +46 to +53 % (wet) and +25 to +37 % (dry) at 10 min. 0.25 deg boxes and 20 % of boxes give the same pattern (plots/clouds/targeting_resolution_*). Earlier 43 % (previous slide) averages four seasons against the all-year climatology. Script: scripts/clouds/cloud_targeting_resolution.py.
:::

# Where re-targeting sends the instrument: forest, 1 km

*Figure.* Expected clear 1 km soundings per day in each 1° forest box under the climatology schedule (left) and the change when boxes are re-chosen from a 10-min-old (middle) or 1-h-old (right) image. Wet season: the fixed schedule returns to the northern forest edge every day; re-targeting spreads across the whole basin, chasing short clear spells in the western Amazon and the southern edge (×2.1 in total). Dry season: both work the clear southern arc; re-targeting moves within it and adds 17 %.

![](P/targeting_resolution_map_forest_1km_k5.png)

::: notes
Totals per day: wet 1.94 M (climatology) -> 4.07 M (10 min) / 3.34 M (1 h); dry 8.61 M -> 10.1 M / 9.46 M. Same maps at 7 km: plots/clouds/targeting_resolution_map_forest_7km_k5.png (wet 10.8 k -> 17.1 k per day). Absolute counts assume each chosen box is fully scanned every 10 min; compare sizes and policies, not the totals themselves.
:::

# Where re-targeting sends the instrument: all land, 1 km

*Figure.* As before, choosing among all land boxes. In January the fixed schedule favours the dry Andean coast and northern Venezuela; re-targeting moves effort to clear spells over the Pampas, Paraguay and the Llanos (+46 %, +38 % with a 1-h image). In July it shifts from the cloud-free centre of the Cerrado to its edges, Bolivia and the east coast (+25 %, +19 %). Gains on land outside the forest come from catching passing weather, not from finding rare clear scenes.

![](P/targeting_resolution_map_all_1km_k5.png)

::: notes
Totals per day: wet 25.1 M -> 36.6 M (10 min) / 34.7 M (1 h); dry 31.9 M -> 39.8 M / 38.1 M. 7 km maps: plots/clouds/targeting_resolution_map_all_7km_k5.png.
:::

# Summary

- Clear footprints are a **morning** phenomenon: they peak at 08–10 LST and drop 2–5× by early afternoon; the dry-season southern Amazon dominates the yield
- A passing cloud screen is not cloud-free: Sentinel-2 cloud-free lies between OCO-3 A-band clear and QF = 0, so yields use QF = 0
- Clear fraction falls steadily with footprint size; usable (QF = 0) forest windows: **4.3 % at ~2 km vs 1.6 % at ~7 km**
- An instantaneous-ABI model gives calibrated P(pass) at 2–7 km (ECE 0.2–0.4 points, AUC ≈ 0.96) and transfers across years and from GOES-16 to GOES-19
- Expected usable soundings per cell and hour: $\;n_u=P_{\mathrm{QF}=0}(\mathbf{x})\,n_{\mathrm{fp}}$, so 1° coverage at 09–14 LST rises from 16 % (7 km) to 35 % (2 km) at a one-look error of $\sigma_{1^\circ}\approx 0.1$–$0.3$ ppm
- Single-sounding σ(SNR) now comes from full-physics 1D retrievals: XCO₂ 0.5–0.6 ppm (~7 km) and 1.3–1.5 ppm (~2 km) at 10 s

# Summary: timing, 1 km and GOES-19

- A recent image is worth using: forest clear-sky skill lasts ~1 h (e-folding ~2 h); targeting from a 10-min image gains 43 % usable soundings, 9 % at 2 h. Image freshness matters, cloud motion does not
- Re-targeting gains most where clear scenes are rarest: wet-season forest **+58 % at 7 km, +110 % at 1 km**; dry season ~+20 % at every size
- **1 km footprints:** ×1.4 (all land) to ×1.5 (forest) more clear scenes than ~2 km, confirmed on average by Sentinel-2 but not predictable cell by cell
- GOES-19's mask calls fewer dark forest scenes clear (calibration and thresholds, not noise); models trained on both satellites stay calibrated
- **Next:** simulated observations over the 2022–2025 record, correlated error and a scan schedule
