"""Page update for maxmatched_test v11 (v10 with the MINERVA v1.4 DETECTION_PARAMS; stamps with the segment outline
outside its pixels, from v11/stamps_outline), with the false detections of each signed image on the negated data next to
its 50% limits (the white-noise thresholds test the method; on the real noise they are not equally pure). Otherwise as
update_page_v10.py, on top of the v07 page: the max-matched bank with two SED-shape templates
(quiescent z = 3, LRD A2744-QSO1); max-matched and the NIRCam opt stack from the bands PSF-matched to F444W, each
template smoothed with the release Gaussian before the maximum; every detection image at its equal-purity threshold
(10 detections per section in white noise); injections of r_e = 0.07" exponentials; a fourth injected source type
(quiescent z = 3); stamps at the chi-mean 80% completeness limit (1.44" stamps, D032, segment outlines); the post-hoc
single-template selection; tables of differences from the chi-mean shaded blue (deeper) to red (shallower).
Rebuilds data_min.json from data.json (build_data.py, same bank as aperpy) plus the v10 injection results (one run per
source type: line/, cont/, lrd/, qg/); reads page_template_v07.html (the published v07 page, frozen), writes
page_template.html and index.html; copies the stamp PNGs. Rerunnable.
"""
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("update")
import os
HERE = Path(os.environ.get("DS_DATA", str(Path.home() / "data/minerva/kron_injections/detection_strategies/v01")))      # the detection page's working directory
V10 = HERE / "injection" / "v11"
STAMPS = V10 / "stamps_sepview"                     # v11 stamps as SEP thresholds them, segment outline outside its pixels
SCHEMES = ["chi_mean", "lw_stack", "nircam_opt", "max_matched"]
KEYS = {"line": "line_f335m", "cont": "continuum_z8", "lrd": "lrd_qso1", "qg": "quiescent_z3"}


def merged_results() -> dict:
    """The four runs (same section, positions, thresholds) as one results dict; fails if their thresholds differ."""
    runs = {k: json.loads((V10 / k / "results.json").read_text()) for k in KEYS}
    res = dict(runs["line"])
    for k, r in runs.items():
        if r["thresholds"] != res["thresholds"] or r["counts"] != res["counts"]:
            raise ValueError(f"run {k}: thresholds or counts differ from the line run")
    res["results"] = {KEYS[k]: r["results"][KEYS[k]] for k, r in runs.items()}
    return res


def deeper(x: float) -> str:
    """Difference in m50 from the chi-mean as words (positive = deeper)."""
    return f"{abs(x):.2f}&nbsp;mag {'deeper' if x >= 0 else 'shallower'}"


def replace_line(lines: list[str], prefix: str, new: str) -> None:
    """Replace the one line that starts with prefix; fail loudly otherwise."""
    hits = [i for i, x in enumerate(lines) if x.startswith(prefix)]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} lines start with: {prefix[:80]}")
    lines[hits[0]] = new


def main() -> None:
    res = merged_results()
    stamps = json.loads((STAMPS / "stamps.json").read_text())
    data = json.loads((HERE / "data.json").read_text())
    data["injection"] = {"section": res["section"], "n_positions": res["n_positions"], "k_eff": res["k_eff"],
                         "counts": res["counts"], **{k: res["results"][v] for k, v in KEYS.items()}}
    (HERE / "data_min.json").write_text(json.dumps(data))
    fit = {k: res["results"][v]["logistic"] for k, v in KEYS.items()}
    for k in KEYS:
        log.info("%s: m50 %s", k, {m: fit[k][m]["m50"] for m in SCHEMES})
        if any(fit[k][m]["m50"] is None for m in SCHEMES):
            raise ValueError(f"{k}: a detection image has no 50% limit")
    d = {k: fit[k]["max_matched"]["m50"] - fit[k]["chi_mean"]["m50"] for k in KEYS}
    thr = res["thresholds"]["equal_purity"]
    cn = res["counts"]
    neg = {k: 100 * cn[f"{k}_negated"] / cn[f"{k}_data"] for k in ("max_matched", "nircam_opt", "lw_stack")}
    log.info("negated over data detections (%%): %s", {k: round(v, 1) for k, v in neg.items()})
    log.info("equal-purity thresholds %s (release %s)", thr, res["thresholds"]["release"])
    mlim = {k: stamps[v]["mag"] for k, v in KEYS.items()}
    det = {k: stamps[v]["detected"] for k, v in KEYS.items()}
    log.info("K_eff %s; stamps at chi-mean 80%%: %s; detected of 10: %s", res["k_eff"], mlim, det)

    p = HERE / "page_template.html"
    L = (HERE / "page_template_v07.html").read_text().split("\n")
    replace_line(L, "<p>A template is an assumed SED:",
                 "<p>A template is an assumed SED: the expected flux in each band, up to a scale. For the 24 UDS bands max-matched uses 26: "
                 "a line at the center of each band (flux in every band that contains that wavelength, in proportion to 1/bandwidth, so a line in an MB "
                 "also counts in its BB; 22 distinct templates, since F850LP and F090W, and F356W and F360M, give the same one), a flat continuum, "
                 "a z&nbsp;=&nbsp;7 continuum (flat f<sub>ν</sub> in every band redward of F090W), and two SED shapes: a quiescent galaxy at z&nbsp;=&nbsp;3 (EAZY template) "
                 "and the little red dot A2744-QSO1 at z&nbsp;=&nbsp;7.04 (UNCOVER photometry). Each template gives one stack of all bands, weighted for "
                 "that SED: D<sub>k</sub> is the S/N image of a source with SED k. The detection image is the pixel-wise maximum:</p>")
    replace_line(L, "<p>No single stack is deep for every SED:",
                 "<p>No single stack is deep for every SED: a continuum stack dilutes a line with the noise of the bands that do not contain it, and a line "
                 "template misses most of the flux of a continuum source. Each D<sub>k</sub> is built from the bands PSF-matched to F444W (one PSF, as "
                 "for the total fluxes), smoothed with the release Gaussian (FWHM 3.5&nbsp;px) and divided by its smoothed noise; the maximum then keeps, at each pixel, the template that fits best, so a pixel passes the catalog threshold exactly "
                 "when it passes in at least one template. The maximum is rescaled to unit-normal noise (G), so detecting on G is the union of "
                 "the K single-SED detections, merged at the pixel level before SEP runs once, without a further filter: "
                 "one segmentation map, one catalog, and the winning template as a classification. "
                 "If every template were a single band, this would be the union of single-band catalogs; the multi-band line templates add "
                 "0.08–0.33&nbsp;mag for a line in two or three bands, the continuum templates 0.75&nbsp;mag at z&nbsp;=&nbsp;8, and the two shapes "
                 "0.06–0.11&nbsp;mag for quiescent galaxies at z&nbsp;=&nbsp;2–4 and 0.22–0.39&nbsp;mag for QSO1-like LRDs at z&nbsp;=&nbsp;5–9 (over the "
                 "bank without them). The price of several templates is a higher threshold, since noise has more chances to peak. Predicted at a typical "
                 "UDS position (23 distinct templates there; threshold for 23 independent trials, conservative):</p>")
    replace_line(L, "<li>lines: ", "<li>lines: 0.25&nbsp;mag deeper than the chi-mean and 0.22&nbsp;mag deeper than single-band catalogs; "
                 "0.12&nbsp;mag short of line-optimal detection;</li>")
    replace_line(L, "<li>z&nbsp;=&nbsp;7–11 continuum:", "<li>z&nbsp;=&nbsp;7–11 continuum: 0.21–0.25&nbsp;mag deeper than the chi-mean; "
                 "0.12–0.15&nbsp;mag short of the NIRCam opt stack.</li>")
    m = next(x for x in L if x.startswith("<p>Measured on UDS data"))
    tail = m[m.index(" Each D<sub>k</sub> is linear"):]
    replace_line(L, "<p>Measured on UDS data",
                 f"<p>Measured on UDS data at equal purity in white noise (Figure 3): {deeper(d['line'])} than the chi-mean for a line in F335M, "
                 f"{deeper(d['cont'])} for a z&nbsp;=&nbsp;8 continuum, {deeper(d['lrd'])} for the little red dot A2744-QSO1 and "
                 f"{deeper(d['qg'])} for a quiescent galaxy at z&nbsp;=&nbsp;3 (the last two injected with the band shapes of their own templates: "
                 f"the best case)." + tail)
    i = next(j for j, x in enumerate(L) if x.startswith("<p>Measured on UDS data"))
    sel = {k: res["results"][v]["selection"] for k, v in KEYS.items()}
    L.insert(i + 1, "<p>Selection with one template after the fact: for a sample defined by one template X (z&nbsp;=&nbsp;7 for high-z "
                    "galaxies, for example), aperpy also writes the smoothed image of X alone and sets bit i of the catalog column "
                    "<code>det_flag</code> where SEP's test (the single-template threshold and the minimum area) passes on it within 2.5&nbsp;px of "
                    "the source. A source can carry several bits. Every flagged source is in the one catalog, and the completeness of the sample "
                    "follows from injections through the full pipeline with the bit required. A shortcut, the test on X alone at the injected "
                    "position without the segmentation, is too optimistic: on the UDS section its 50% limit lies "
                    + ", ".join(f"{sel[k]['logistic']['single_template']['m50'] - sel[k]['logistic']['full_pipeline']['m50']:.2f}" for k in KEYS)
                    + "&nbsp;mag fainter than that of the full pipeline (max-matched catalog, then the flag) for the line, the "
                    "z&nbsp;=&nbsp;8 continuum, the LRD and the quiescent galaxy (selected on line_f335m, z7, lrd_qso1 and quiescent_z3), "
                    "since it ignores the sources that merge into a neighbor's segment. The full pipeline is still one simulation per sample, "
                    "and a cheap one: each D<sub>k</sub> is linear in flux, so only a window around each injection is rebuilt.</p>")
    replace_line(L, "<p>All four detection images built",
                 "<p>All four detection images built from the release mosaics of a 4096&nbsp;×&nbsp;4096&nbsp;px section in the F335M footprint "
                 "(background-subtracted science and weights, each band rescaled to its measured pixel noise). The chi-mean and the LW stack are the "
                 "release images on the native bands, filtered by SEP with the release Gaussian (FWHM 3.5&nbsp;px); max-matched and the NIRCam opt "
                 "stack (z&nbsp;=&nbsp;7 weights: every NIRCam band redward of F090W) are built from the bands PSF-matched to F444W and smoothed "
                 "with the same Gaussian before SEP. DETECTION_PARAMS of MINERVA v1.4 otherwise (minimum area 3&nbsp;px, 64 deblending levels, "
                 "contrast 10<sup>−5</sup>, no cleaning). Thresholds at equal purity in white noise: each image's threshold gives "
                 "10 detections in white noise of the measured pixel rms over the section, processed like the data. White noise tests the "
                 f"method; the real noise is correlated and has artifacts, and at these thresholds the negated data give {neg['max_matched']:.0f}% "
                 f"(max-matched), {neg['nircam_opt']:.0f}% (NIRCam opt stack) and {neg['lw_stack']:.0f}% (LW stack) as many detections as the "
                 "data (table above). A catalog takes its threshold from the negated data (Catalog depth, use flag and purity). Injected sources: "
                 "exponentials of half-light radius 0.07\" (the size of F444W&nbsp;~&nbsp;30 AB galaxies) convolved with the release PSFs, at "
                 "220 empty positions: a line in F335M (and in F356W at the bandwidth ratio), a "
                 "z&nbsp;=&nbsp;8 continuum (flat f<sub>ν</sub> redward of Lyman&nbsp;α), the little red dot A2744-QSO1 at z&nbsp;=&nbsp;7.04 (UNCOVER "
                 "photometry of images A&nbsp;+&nbsp;B: f<sub>ν</sub> rises 11× from F277W to F444W) and a quiescent galaxy at z&nbsp;=&nbsp;3 (oldest "
                 "EAZY template).</p>")
    fig = lambda i, lab: f'<div class="fig" id="f3{i}"><svg aria-label="{lab}"></svg><div class="tip"></div></div>'
    replace_line(L, '<div class="three inj">',
                 '<div class="two inj">' + fig("a", "Completeness of a line in F335M") + fig("b", "Completeness of a z = 8 continuum source")
                 + fig("c", "Completeness of the little red dot A2744-QSO1") + fig("d", "Completeness of a quiescent galaxy at z = 3") + "</div>")
    replace_line(L, '<p class="cap">Figure 3.',
                 '<p class="cap">Figure 3. Fraction of injected sources detected within 2.5&nbsp;px, against F335M magnitude for the line (top left) and '
                 'F444W magnitude for the z&nbsp;=&nbsp;8 continuum (top right), the LRD (bottom left) and the quiescent galaxy (bottom right); the gray '
                 'line marks 50%.</p>')
    replace_line(L, '<div class="scroll"><table class="stack"><thead><tr><th>Detection image</th><th class="n">Line in F335M</th>',
                 '<div class="scroll"><table class="stack"><thead><tr><th>Detection image</th><th class="n">Line in F335M</th>'
                 '<th class="n">z&nbsp;=&nbsp;8 continuum</th><th class="n">LRD (QSO1)</th><th class="n">Quiescent, z&nbsp;=&nbsp;3</th>'
                 '<th class="n">Detections in the section</th><th class="n">Negated / data</th></tr></thead><tbody id="tinj"></tbody></table></div>')
    replace_line(L, '<p class="cap">50% completeness limits (AB; logistic fit)',
                 '<p class="cap">50% completeness limits (AB; logistic fit) and, in parentheses, their difference from the chi-mean (mag, positive = '
                 f'deeper). Equal-purity thresholds: chi-mean {thr["chi_mean"]:.2f}, LW stack {thr["lw_stack"]:.2f} (release 1.2, SEP-filtered), '
                 f'NIRCam opt stack {thr["nircam_opt"]:.2f}σ and max-matched {thr["max_matched"]:.2f}σ of their smoothed noise; K<sub>eff</sub> of '
                 f'max-matched: {res["k_eff"]:.1f}. Script <code>maxmatched_injection.py</code>, run '
                 '<code>maxmatched_test/v11</code> on OzStar. Negated / data: detections on the negated data over detections on the data at the same '
                 'threshold, the false fraction on the real noise; not measurable for the sign-blind chi-mean. '
                 'Shading: blue deeper, red shallower than the chi-mean, full color at 0.6&nbsp;mag.</p>')
    replace_line(L, "<p>Ten point sources per source type",
                 "<p>Ten sources (r<sub>e</sub>&nbsp;=&nbsp;0.07\") per source type at the chi-mean's 80% completeness limit, the sources a catalog is used for "
                 f"(F335M&nbsp;=&nbsp;{mlim['line']:.2f} for the line; F444W&nbsp;=&nbsp;{mlim['cont']:.2f} for the z&nbsp;=&nbsp;8 continuum, "
                 f"{mlim['lrd']:.2f} for the LRD and {mlim['qg']:.2f} for the quiescent galaxy): five isolated (more than 1\" from any segment) and five "
                 "crowded (0.12–0.32\" outside a segment edge). Each row shows the science stamp of the injected band and the same injection in the four "
                 "detection images, with the D032 aperture (0.32\" diameter) and the outline of the segment of the matched detection.</p>")
    row = lambda lab, k: (f"<tr><td>{lab}</td>" + "".join(
        (f'<td class="n"><b>{det[k][x]}</b></td>' if det[k][x] == max(det[k].values()) else f'<td class="n">{det[k][x]}</td>')
        for x in SCHEMES) + "</tr>")
    replace_line(L, "<tr><td>Line in F335M</td>", "\n".join([row("Line in F335M", "line"), row("Continuum, z = 8", "cont"),
                                                             row("LRD, A2744-QSO1", "lrd"), row("Quiescent, z = 3", "qg")]))
    L = [x for x in L if not x.startswith(("<tr><td>Continuum, z = 8</td>", "<tr><td>LRD, A2744-QSO1</td>"))]
    replace_line(L, '<div class="tabs" role="tablist" id="stamp-tabs">',
                 '<div class="tabs" role="tablist" id="stamp-tabs"><button class="on" type="button" role="tab" aria-selected="true" data-img="st-line">Line in F335M</button>'
                 '<button type="button" role="tab" aria-selected="false" data-img="st-cont">Continuum, z = 8</button>'
                 '<button type="button" role="tab" aria-selected="false" data-img="st-lrd">LRD, A2744-QSO1</button>'
                 '<button type="button" role="tab" aria-selected="false" data-img="st-qg">Quiescent, z = 3</button></div>')
    i = next(j for j, x in enumerate(L) if x.startswith('<img id="st-lrd"'))
    L.insert(i + 1, '<img id="st-qg" class="stamps" src="stamps_quiescent_z3.png" alt="Stamps of ten injected z = 3 quiescent galaxies in the four detection images" hidden>')
    c = next(x for x in L if x.startswith('<p class="cap">Figure 4.'))
    for a_, b_ in (("Yellow: the segment of the matched detection.", "Yellow outline, just outside the segment pixels: the segment of the matched detection (gray: the segment of a neighbor that absorbed the source). Each detection image is drawn as SEP thresholds it: the chi-mean and the LW stack after SEP's filter (the release Gaussian, FWHM 3.5&nbsp;px), the NIRCam opt stack and max-matched as built (smoothed with the same Gaussian)."),
                   ("run <code>maxmatched_test/v07</code>", "run <code>maxmatched_test/v11/stamps_sepview</code>"),
                   ("Rows: isolated #1–5, crowded #1–5.", "Injections at the chi-mean 80% completeness limit; stamps 1.44\". Rows: isolated #1–5, crowded #1–5."),
                   ("S/N in a D020 aperture (0.20\" diameter, the circle), with the noise of 4000 empty D020 apertures", "S/N in a D032 aperture (0.32\" diameter, the circle), with the noise of 4000 empty D032 apertures"),
                   ("SEP thresholds each image at 1.2 in its own units: 0.8–1.0 times the measured pixel noise for the chi-mean, the NIRCam opt stack and max-matched, but 1.7 times for the LW stack, which keeps the release's weight-map noise (1.5 times its measured pixel noise); it therefore misses sources at S/N(D020) 5–6.",
                    "Each image at its equal-purity threshold (table above).")):
        if a_ not in c:
            raise ValueError(f"Figure 4 caption: missing {a_[:60]}")
        c = c.replace(a_, b_)
    replace_line(L, '<p class="cap">Figure 4.', c)
    # JS: injection table and the four completeness panels
    a = next(j for j, x in enumerate(L) if x.startswith("document.getElementById('tinj').innerHTML"))
    b = next(j for j, x in enumerate(L) if x.startswith("function chart3("))
    L[a:b] = ["const cell = (R, k, lab) => `<td class=\"n dlt\" data-v=\"${R.logistic[k].m50 - R.logistic.chi_mean.m50}\" data-l=\"${lab}\">${f2(R.logistic[k].m50)} <small>(${dl(R.logistic[k].m50, R.logistic.chi_mean.m50)})</small></td>`;",
              "document.getElementById('tinj').innerHTML = ['nircam_opt','max_matched','chi_mean','lw_stack'].map(k => { const sr = st(imap[k]);",
              " return `<tr><td data-l=\"Detection image\">${esc(sr.name)}</td>${cell(IJ.line, k, 'Line in F335M (AB)')}${cell(IJ.cont, k, 'z = 8 continuum (AB)')}` +",
              "  `${cell(IJ.lrd, k, 'LRD (AB)')}${cell(IJ.qg, k, 'Quiescent z = 3 (AB)')}<td class=\"n\" data-l=\"Detections\">${IJ.counts[k + '_data'].toLocaleString('en-US')}</td>` +",
              "  `<td class=\"n\" data-l=\"Negated / data\">${IJ.counts[k + '_negated'] == null ? 'n/a' : (100 * IJ.counts[k + '_negated'] / IJ.counts[k + '_data']).toFixed(0) + '%'}</td></tr>`; }).join('');"]
    replace_line(L, "const ro3 = new ResizeObserver(",
                 "const ro3 = new ResizeObserver(() => { chart3('f3a', IJ.line, 'f335m', 'Line in F335M (+F356W)'); chart3('f3b', IJ.cont, 'f444w', 'Continuum, z = 8'); "
                 "chart3('f3c', IJ.lrd, 'f444w', 'LRD, A2744-QSO1 (z = 7.04)'); chart3('f3d', IJ.qg, 'f444w', 'Quiescent, z = 3'); });")
    replace_line(L, "for (const id of ['f3a', 'f3b', 'f3c'])", "for (const id of ['f3a', 'f3b', 'f3c', 'f3d']) ro3.observe(document.querySelector(`#${id} svg`));")
    # purity paragraph (on the base page): the measured false detections of the signed images on the negated data
    c = res["counts"]
    i = next(j for j, x in enumerate(L) if x.startswith("<p>The negated test needs a signed detection image"))
    L[i] = L[i].replace("cannot be tied to a measured purity.</p>",
                        "cannot be tied to a measured purity. On the UDS section, at the equal-purity thresholds of the injection test, the negated "
                        f"data give {c['max_matched_negated']:,} detections for max-matched, {c['nircam_opt_negated']:,} for the NIRCam opt stack "
                        f"and {c['lw_stack_negated']:,} for the LW stack, against {c['max_matched_data']:,}, {c['nircam_opt_data']:,} and "
                        f"{c['lw_stack_data']:,} in the data ({neg['max_matched']:.0f}%, {neg['nircam_opt']:.0f}% and {neg['lw_stack']:.0f}%).</p>")
    # the shading itself (CSS, shade(), td.dlt in the other tables) is on the page already: shade_tables.py
    s = "\n".join(L)
    if "—" in s:
        raise ValueError("em dash in page")
    p.write_text(s)
    (HERE / "index.html").write_text(s.replace("__DATA__", (HERE / "data_min.json").read_text().replace("</", "<\\/")))
    for v in KEYS.values():
        (HERE / f"stamps_{v}.png").write_bytes((STAMPS / f"stamps_{v}.png").read_bytes())
    log.info("page updated")


if __name__ == "__main__":
    main()
