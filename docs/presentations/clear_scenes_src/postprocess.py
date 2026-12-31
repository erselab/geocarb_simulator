"""Replace picture descr (pandoc writes the file path) with real alt text; set document properties."""
import os, re, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omml_fallback import add_fallbacks
from layout_overrides import LAYOUT


def _xfrm(x, y, cx, cy):
    return f'<a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'


def _place(sp, box):
    """Set a shape's position and size (replace its xfrm, or add one to an empty or open spPr)."""
    if box is None:
        return sp
    if re.search(r"<a:xfrm>.*?</a:xfrm>", sp, re.S):
        return re.sub(r"<a:xfrm>.*?</a:xfrm>", _xfrm(*box), sp, count=1, flags=re.S)
    if re.search(r"<p:spPr\s*/>", sp):
        return re.sub(r"<p:spPr\s*/>", "<p:spPr>" + _xfrm(*box) + "</p:spPr>", sp, count=1)
    return re.sub(r"(<p:spPr[^>]*>)", r"\1" + _xfrm(*box), sp, count=1)


def apply_layout(s):
    """Reapply the hand layout of LAYOUT (layout_overrides.py) to a slide, matched by its title text."""
    shapes = re.findall(r"<p:sp>.*?</p:sp>|<p:pic>.*?</p:pic>", s, re.S)
    title = next((sp for sp in shapes if 'type="title"' in sp), None)
    key = "".join(re.findall(r"<a:t>([^<]*)</a:t>", title)).replace("\u00a0", " ").strip() if title else ""
    d = LAYOUT.get(key)
    if d is None:
        return s, None
    nid = max(int(v) for v in re.findall(r'<p:cNvPr[^>]* id="(\d+)"', s)) + 1
    for sp in shapes:
        new = sp
        if sp is title:
            new = _place(sp, d["title"])
        elif 'idx="2"' in sp and sp.startswith("<p:sp>"):
            new = _place(sp, d["caption"])
        if new != sp:
            s = s.replace(sp, new, 1)
    pics = re.findall(r"<p:pic>.*?</p:pic>", s, re.S)
    extra = ""
    if pics and d["pics"]:
        main = _place(pics[0], d["pics"][0][0])
        s = s.replace(pics[0], main, 1)
        for box, crop in d["pics"][1:]:
            dup = _place(main, box)
            dup = re.sub(r'(<p:cNvPr[^>]*?) id="\d+"', r'\1 id="%d"' % nid, dup, count=1)
            nid += 1
            if crop:
                dup = dup.replace("<a:stretch>", crop + "<a:stretch>", 1)
            extra += dup
    for bx in d["boxes"]:
        extra += bx.replace("{id}", str(nid))
        nid += 1
    s = s.replace("</p:spTree>", extra + "</p:spTree>", 1)
    return s, key
ALT = {
 "clear_map_6km_jul.png": "Four maps of the Americas showing the percentage of 6 km footprints clear in the ABI mask in July 2022 at 08-09, 10-11, 13-14 and 16-17 local time; the southern Amazon is most clear in the morning.",
 "clear_fraction_vs_footprint_size.png": "Line plots of clear footprint percentage against footprint size from 2 to 10 km, land and ocean panels, for four months and strict, lenient and buffer definitions, with ISCCP-H points at 10 km.",
 "forest_americas_diurnal.png": "Six panels, one per tropical forest region, of ABI 6 km clear percentage against local solar time for the four seasons.",
 "oco3_contiguity_forest_abp.png": "Three panels: share of clear OCO-3 soundings in along-track clear runs by run length; all-clear fraction by window size; bar chart of OCO-3 and ABI clear fractions by season.",
 "oco3_window_schematic.png": "Four panels of the same OCO-3 swath segment, 8 footprints across by 6 frames along, tiled into windows of 1, 2, 4 and 12 soundings with an illustrative pattern of failing soundings; and a bar chart of training windows per window size.",
 "region_map.png": "Map of Central and South America with six labelled forest region boxes (Mesoamerica, Choco, Guiana Shield, Western Amazon, Eastern Amazon, Atlantic Forest), evergreen forest shaded green, and the dashed study domain 35 S to 20 N, 85 to 30 W.",
 "feature_table_kept.png": "Table of the 49 model inputs in six groups (geometry and time, satellite, land cover, surface albedo, ABI cloud mask, ABI band-2 texture) with their names and meaning; all are in the final model.",
 "feature_table_dropped.png": "Table of inputs not in the final model: four ABI monthly climatology inputs, 27 MERRA-2 hourly fields, and stored position and timing columns that were never inputs.",
 "sentinel2_bracket.png": "Left: Eastern Amazon forest clear percentages by month for OCO-3 A-band clear, ABI 2 km, Sentinel-2 2 km cloud-free and OCO-3 QF=0; Sentinel-2 mostly lies between the two OCO-3 lines. Right: scatter of OCO-3 A-band clear and QF=0 against Sentinel-2 for all forest region-months, with a 1:1 line.",
 "clear_rate_vs_size.png": "Line plot of the observed percentage of OCO-3 land windows passing A-band clear, selected and QF=0 against footprint size 2 to 7 km, for all land and forest.",
 "sharpness_vs_size.png": "Stacked bars per footprint size showing how windows that passed are spread across predicted-probability bands, for QF=0 and A-band clear, and dots of expected over observed passes near 1.0 for both targets.",
 "diag_inst_abp12.png": "Eight panels of percent of windows all clear against local solar time, by season, all land and forest, comparing OCO-3 observed, model and raw ABI.",
 "reliability_window_models.png": "Reliability diagrams of predicted probability against observed rate for three targets and four footprint sizes, all land and forest, with histograms of the share of windows per bin.",
 "qf_attribution.png": "Six panels showing, for humid tropics and other land, the percent of selected OCO-3 soundings failing each Lite filter group by local time, stacked single-group failures, and failures by season.",
 "goes19_mask_diagnostic.png": "Four panels comparing GOES-16 and GOES-19 at OCO-3 matchups over forest: mask category shares by OCO-3 truth, probability of a clear flag against band-2 reflectance, clear-scene brightness, and clear-scene texture against reflectance.",
 "persistence_skill_record_p_qf0_all_c02.png": "Eight panels, one per region, of persistence skill over climatology against lead time in hours for 0.05, 0.25 and 1 degree boxes; skill falls fastest over forest.",
 "targeting_gain_10min_p_qf0_all_c02_1_forest.png": "Three panels of the percentage gain in usable forest soundings against image age in minutes, for 5, 20 and 50 percent of boxes observable, by season and re-targeting share.",
 "footprint_size_extrap_qf0.png": "Eight panels, one per region, of mean clear probability against footprint area from 1 to 42 square km by season; 1 square km values are extrapolated.",
 "targeting_resolution_forest_1deg_k5.png": "Four panels: percentage gain in usable forest soundings against footprint size from 7 km to 1 km, for images 10 to 120 minutes old, January and July 2023; and expected clear soundings per day for the climatology schedule, re-targeting and perfect knowledge.",
 "targeting_resolution_map_forest_1km_k5.png": "Six maps of South American forest boxes for January and July 2023: clear 1 km soundings per day under the climatology schedule, and the change with re-targeting from 10-minute and 1-hour-old images.",
 "targeting_resolution_map_all_1km_k5.png": "Six maps of South America for January and July 2023: clear 1 km soundings per day under the climatology schedule over all land, and the change with re-targeting from 10-minute and 1-hour-old images.",
 "s2_1km_extrapolation_test.png": "Two panels: extrapolated against observed Sentinel-2 1 km clear fraction by cell, and mean clear fraction at 1 km, extrapolated and at 2 km by how cloudy the date is.",
 "goes19_transfer.png": "Three panels for GOES-16-trained models applied to GOES-19: reliability diagram, observed and predicted clear percentage by month, and forest clear percentage by local hour.",
 "geocarb_grid_hourly.png": "Fourteen panels by region: expected number of clear GeoCarb footprints at one instant by UTC hour, and percent clear by local solar time, per season, with and without an SNR cut.",
 "anim_seasons_qf0_c02_2026.gif": "Animation of eight maps of South America, one week per season in 2026 (columns DJF, MAM, JJA, SON), of the modelled probability that a footprint passes QF = 0, for ~2 km (top row) and ~7 km (bottom row) footprints, stepping hour by hour through each day.",
 "threshold_sweep_example.png": "Map of the Amazon coloured by the highest probability threshold at which each cell is still clear, for the 7 km QF=0 model, 12 August 2026 16:05 UTC.",
 "geocarb_precision_single.png": "Two panels of median single-sounding random error for XCO2 and XCH4 against integration time from 5 to 40 s, for four footprint sizes, forest and other land.",
 "geocarb_precision_diurnal.png": "Twelve panels by region and local hour: share of 1 degree boxes with a usable sounding, and one-look XCO2 and XCH4 random error, for four footprint sizes.",
 "geocarb_precision_maps.png": "Sixteen maps of median 1 degree XCO2 random error of one look, by season (rows) and footprint size (columns).",
}
src, dst = sys.argv[1:3]
zin = zipfile.ZipFile(src); zout = zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED)
seen = set()
laid = set()
for it in zin.infolist():
    data = zin.read(it.filename)
    if it.filename.startswith("ppt/slides/slide") and it.filename.endswith(".xml"):
        s = data.decode("utf-8")
        def rep(m):
            name = m.group(1).rsplit("/", 1)[-1]
            seen.add(name)
            return f'descr="{ALT[name]}"'
        s = re.sub(r'descr="([^"]*\.(?:png|gif))"', rep, s)
        s, k = apply_layout(s)
        if k:
            laid.add(k)
        s = add_fallbacks(s)
        data = s.encode("utf-8")
    if it.filename == "docProps/core.xml":
        s = data.decode("utf-8")
        s = re.sub(r"<dc:title>.*?</dc:title>|<dc:title */>", "", s)
        s = s.replace("</cp:coreProperties>", "<dc:title>Cloud-free GeoCarb scenes: statistics and screening</dc:title></cp:coreProperties>")
        data = s.encode("utf-8")
    zout.writestr(it, data)
zout.close()
print("alt text set for", len(seen), "figures; missing:", sorted(set(ALT) - seen))
print("hand layout applied to", len(laid), "slides; missing:", sorted(set(LAYOUT) - laid))
