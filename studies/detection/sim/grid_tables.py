"""Grid tables of the detection-strategies study from the saved records of one run (v18 on): rows are the detection
schemes, columns the SED classes (depth) or the quality statistics, for the white-noise mock (ideal) and the UDS data.

Depth: m50 of every scheme minus that of the chi-mean smoothed first (mag, + deeper), from the per-injection records
(injections_<class>.fits; recovered = a detection within 2.5 px), logistic fit as in the simulation (m50_of).

Quality, per scheme, from the section catalogs of the flat f_nu job (section/cat_<scheme>_<data|negated>.fits) and the
records of all classes:
    n_data          detections in the section (v19: both regions; v20: one 8192^2) at the equal-purity threshold t
    n_neg           detections in the negated section (sign-blind schemes, chi-mean and chi-mean smoothed first: none)
    n_neg_bright    negated detections at 2 t or more (max-matched: single-template significance, as in the simulation)
    faint_false     n_neg / n_data between t and 2 t (percent)
    stack_lt_2 ...  onecat.qa photometric tests (percent failing) on the faintest 500 data detections (r = 4 px
                    apertures on the PSF-matched bands, empty-aperture errors)
    bright_comp     completeness of the injections at least 1 mag brighter than the scheme's m50, all classes (percent)

Usage: python grid_tables.py <run dir with data/ and mock/> <out dir>
Writes grid_tables.json, grid_tables.html (the tables as page fragments, shaded like the explainer's grid) and
grid_tables_page.html (a standalone page; <out dir>/notes.html, if present, goes above the tables and
<out dir>/compare.html, written by grid_compare.py, below them).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from maxmatched_injection import m50_of, single_snr

from onecat.qa import quality_summary, source_stats

log = logging.getLogger("grid_tables")

CLASSES = {"flat_fnu": "flat f<sub>ν</sub>", "lrd_qso1": "LRD<br>A2744-QSO1", "quiescent_z3": "quiescent<br>z = 3",
           "continuum_z8": "continuum<br>z = 8", "catalog": "catalog<br>population", "line_f335m": "one line<br>(F335M, in F356W)",
           "line_f410m": "one line<br>(F410M, in F444W)",
           "two_lines": "two lines<br>([O III], Hα; z = 6.5)", "random": "random<br>SED"}
ROWS = {"oracle": "Best possible (oracle)", "max_matched": "Max-matched, PSF-matched bands",
        "max_matched_native": "Max-matched, native bands",
        "nircam_opt": "NIRCam opt stack (flat f<sub>ν</sub> &gt; 1&nbsp;µm)", "chi_pos": "Positive-only chi-mean, native bands",
        "chi_pos_matched": "Positive-only chi-mean, PSF-matched bands",
        "lw_stack": "LW stack (release)", "union": "Union of single bands", "chi_smooth": "Chi-mean, smoothed first",
        "chi_mean": "Chi-mean (release)", "chi_pos_release": "Positive-only chi-mean (aperpy main)",
        "lang_union": "Exact filter, union (native bands)", "lang_weighted": "Exact filter, weighted union",
        "lang_bayes": "Exact filter, Bayesian mixture", "lang_union_prof": "Exact filter, source-profile kernels",
        "lang_union_corr": "Exact filter, union with band correlations"}
REF = "chi_smooth"
SIGN_BLIND = ("chi_mean", "chi_smooth")         # the negated image gives the same chi-mean
R_MATCH, N_FAINT, BRIGHT_OFFSET, EXPECTED_FALSE = 2.5, 500, 1.0, 10


def depth(cls_dir: Path, name: str) -> tuple[dict, dict, dict, Table]:
    """m50 per scheme from the records, a lower limit (the faintest magnitude) where the curve is still at 50% or
    more there, and the m50 of results.json (a check)."""
    t = Table.read(cls_dir / f"injections_{name}.fits")
    mags = np.unique(np.asarray(t["mag"], float))
    m50, lower = {}, {}
    for k in ROWS:
        if f"{k}_dist" not in t.colnames:
            continue
        hit = np.asarray(t[f"{k}_dist"], float) < R_MATCH
        comp = [float(np.mean(hit[t["mag"] == m])) for m in mags]
        m50[k] = m50_of(mags, comp)["m50"]
        if m50[k] is None and comp[-1] >= 0.5:
            lower[k] = float(mags[-1])
    res = json.loads((cls_dir / "results.json").read_text())["results"][name]["logistic"]
    return m50, lower, {k: v["m50"] for k, v in res.items()}, t


def bright_completeness(records: dict[str, Table], m50: dict[str, dict]) -> dict[str, float]:
    """Percent recovered among injections at least BRIGHT_OFFSET mag brighter than the scheme's m50 (per class), pooled."""
    out = {}
    for k in ROWS:
        hit = []
        for name, t in records.items():
            m = m50[name].get(k)
            if m is None or f"{k}_dist" not in t.colnames:
                continue
            sel = np.asarray(t["mag"], float) <= m - BRIGHT_OFFSET
            hit.append(np.asarray(t[f"{k}_dist"], float)[sel] < R_MATCH)
        out[k] = round(100 * float(np.mean(np.concatenate(hit))), 2) if hit else None
    return out


def section_quality(sec: Path, k_effs: dict[str, float]) -> dict[str, dict]:
    """False-detection counts and onecat.qa tests per scheme from the section catalogs; k_effs: K_eff of the
    max-matched images (their bright false detections count in single-template significance)."""
    out = {}
    for k in ROWS:
        if k == "oracle" or not (sec / f"cat_{k}_data.fits").exists():
            continue
        d, n = Table.read(sec / f"cat_{k}_data.fits"), Table.read(sec / f"cat_{k}_negated.fits")
        t = float(d.meta["THRESH"])
        s = (lambda c, ke=k_effs[k]: single_snr(c, ke)) if k in k_effs else (lambda c: np.asarray(c, float))
        ts = float(s(t))
        sd, sn = s(np.asarray(d["cpeak"], float)), s(np.asarray(n["cpeak"], float))
        faint_d, faint_n = int(np.sum(sd < 2 * ts)), int(np.sum(sn < 2 * ts))
        row = {"thresh": round(t, 4), "n_data": len(d)}
        if k not in SIGN_BLIND:
            row.update(n_neg=len(n), n_neg_bright=int(np.sum(sn >= 2 * ts)), n_neg_faint=faint_n, n_data_faint=faint_d,
                       faint_false=round(100 * faint_n / max(faint_d, 1), 2))
        faint = d[np.argsort(np.asarray(d["cpeak"], float), kind="stable")[:N_FAINT]]
        row.update(quality_summary(source_stats(faint)))
        out[k] = row
    return out


def build(run: Path) -> dict:
    out = {}
    for kind in ("mock", "data"):
        base = run / kind
        records, m50, dm, dm_lower, check = {}, {}, {}, {}, []
        for name in CLASSES:
            if not (base / name / f"injections_{name}.fits").exists():
                log.warning("%s/%s: no records", kind, name)
                continue
            m, lo, mres, t = depth(base / name, name)
            records[name], m50[name] = t, m
            check += [abs(m[k] - mres[k]) for k in m if m[k] is not None and mres.get(k) is not None]
            dm[name] = {k: (round(m[k] - m[REF], 3) if m[k] is not None and m[REF] is not None else None) for k in m}
            dm_lower[name] = {k: round(v - m[REF], 3) for k, v in lo.items() if m[REF] is not None}
        log.info("%s: m50 from the records vs results.json, max |difference| %.4f mag (%d values)", kind,
                 max(check) if check else float("nan"), len(check))
        res = json.loads((base / "flat_fnu" / "results.json").read_text())
        k_effs = {"max_matched": float(res["k_eff"])}
        if res.get("max_matched_native"):
            k_effs["max_matched_native"] = float(res["max_matched_native"]["k_eff"])
        q = section_quality(base / "flat_fnu" / "section", k_effs)
        bc = bright_completeness(records, m50)
        for k in q:
            q[k]["bright_comp"] = bc.get(k)
        out[kind] = {"delta_m50": dm, "delta_m50_lower_limit": dm_lower, "m50": m50, "quality": q, "bright_comp": bc,
                     "n_injections": {n: len(t) for n, t in records.items()}, "g_b": res.get("g_b"),
                     "noise_model": res.get("noise_model"),
                     "thresholds": res["thresholds"]["equal_purity"], "section": res["section"], "k_eff": k_effs,
                     "n_lines": sum(t.startswith("line_") for t in res["templates"]),
                     "n_seds": sum(not t.startswith("line_") for t in res["templates"])}
    return out


# ---- HTML: the explainer's grid (class grid, td.dlt with data-v; shade() colors data-v: + blue, - red)
def _fmt(v: float | None, nd: int = 2, sign: bool = True) -> str:
    if v is None:
        return "—"
    s = f"{v:+.{nd}f}" if sign and v != 0 else (f"{v:.{nd}f}" if v != 0 else "0")
    return s.replace("-", "−")


def _cell(text: str, score: float | None) -> str:
    v = "" if score is None else f' data-v="{score:.3f}"'
    return f'<td class="dlt"{v}>{text}</td>' if score is not None else f'<td class="dlt na">{text}</td>'


def depth_table(dm: dict, lower: dict) -> str:
    """Cells: m50 difference; '> x' where the scheme is still at 50% completeness at the faintest magnitude."""
    cols = [c for c in CLASSES if c in dm]
    h = "<thead><tr><th></th>" + "".join(f"<th>{CLASSES[c]}</th>" for c in cols) + "</tr></thead><tbody>"
    for k, lab in ROWS.items():
        if not any(k in dm[c] for c in cols):
            continue
        h += f'<tr><td class="row">{lab}</td>'
        for c in cols:
            v, lo = dm[c].get(k), lower.get(c, {}).get(k)
            h += _cell(_fmt(v), v) if v is not None or lo is None else _cell("&gt;&nbsp;" + _fmt(lo), lo)
        h += "</tr>"
        if k == "oracle":                                           # the oracle is a bound, not a scheme: rule it off
            h += f'<tr class="sep"><td colspan="{len(cols) + 1}"></td></tr>'
    return '<div class="scroll"><table class="grid">' + h + "</tbody></table></div>"


def _ratio_score(v: float, ref: float, floor: float, lower_better: bool = True) -> float:
    """log2 of the ratio to the reference (floored), scaled so that a factor 4 maps to the depth table's full color."""
    r = np.log2((ref + floor) / (v + floor)) / 2
    return float(np.clip(r if lower_better else -r, -1, 1)) * (0.36 if r > 0 else 0.64)


QA_COLS = {"n_data": ("detections<br>in section", None),
           "n_neg": ("negated<br>detections", "false"), "n_neg_bright": ("negated<br>≥ 2× threshold", "bright"),
           "faint_false": ("faint false<br>fraction (%)", None),
           "stack_snr_lt_2_pct": ("stack S/N &lt; 2<br>(%)", "ratio"), "no_band_gt_3sigma_pct": ("no band<br>&gt; 3σ (%)", "ratio"),
           "neg_bands_ge_40pct_pct": ("≥ 40% bands<br>negative (%)", "ratio"), "neg_share_gt_half_pct": ("negative S/N²<br>share &gt; ½ (%)", "ratio"),
           "bright_comp": ("bright-end<br>completeness (%)", "comp")}


def qa_table(q: dict, cols: list[str]) -> str:
    ref = q.get(REF, {})
    h = "<thead><tr><th></th>" + "".join(f"<th>{QA_COLS[c][0]}</th>" for c in cols) + "</tr></thead><tbody>"
    for k, lab in ROWS.items():
        if k not in q:
            continue
        h += f'<tr><td class="row">{lab}</td>'
        for c in cols:
            v, mode = q[k].get(c), QA_COLS[c][1]
            if v is None:
                h += _cell("n/a", None)
                continue
            text = f"{v:.0f}" if c.startswith("n_") else f"{v:.1f}"
            if mode is None:
                score = None
            elif mode == "false":                                   # against the calibration: 10 per section
                score = _ratio_score(v, EXPECTED_FALSE, 1.0)
            elif mode == "bright":                                  # against none
                score = _ratio_score(v, 0.0, 1.0)
            elif mode == "ratio":
                score = _ratio_score(v, ref[c], 0.5) if ref.get(c) is not None else None
            else:                                                   # completeness: percentage points, full color at 5
                score = float(np.clip((v - ref[c]) / 5.0, -1, 1)) * (0.36 if v >= ref[c] else 0.64) if ref.get(c) is not None else None
            h += _cell(text, score) if score is not None else f'<td class="dlt plain">{text}</td>'
        h += "</tr>"
    return '<div class="scroll"><table class="grid">' + h + "</tbody></table></div>"


CSS = """:root{color-scheme:light dark;--bg:light-dark(#dff1f7,#06222e);--ink:light-dark(#06222e,#e3f2f7);--mute:light-dark(#3d5964,#9fbcc6);--panel:light-dark(#ffffff,#0c2a35);--rule:light-dark(#b9d3dc,#24505f);--div-pos:light-dark(#1f63c0,#3a7fd9);--div-neg:light-dark(#c0392b,#d9503f);--div-mid:light-dark(#eeeded,#383835)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif}
h1,h2{font-family:"Space Grotesk",Inter,sans-serif;letter-spacing:-.02em}
h1{font-size:clamp(26px,3vw,36px);line-height:1.1;margin:0 0 12px}
h2{font-size:22px;margin:28px 0 8px}
.wrap{max-width:1240px;margin:0 auto;padding:clamp(22px,4vw,48px) max(5vw,16px)}
p{max-width:90ch;margin:0 0 12px}
.scroll{overflow-x:auto}
.cap{font-size:14px;color:var(--mute);margin:10px 0 14px}
.tt{font-size:15px;margin:4px 0 8px}
table.grid{border-collapse:separate;border-spacing:3px;width:auto;min-width:100%;font-size:15px}
.grid th{border:0;text-align:center;font-weight:500;font-size:13px;color:var(--mute);vertical-align:bottom;padding:4px 3px}
.grid td.row{text-align:right;font-size:15px;white-space:nowrap;padding-right:10px}
.grid td.dlt{text-align:center;padding:10px 6px;min-width:60px;font-size:14px;font-weight:600;font-variant-numeric:tabular-nums;background:var(--div-mid)}
.grid td.na{color:var(--mute);font-weight:400}
.grid td.plain{background:transparent;font-weight:400}
.grid tr.sep td{padding:0;height:3px;background:var(--ink)}"""

JS = """for (const td of document.querySelectorAll('td.dlt[data-v]')) {
  const v = parseFloat(td.dataset.v), q = Math.min(1, Math.abs(v) / (v >= 0 ? 0.36 : 0.64)) ** 0.75;
  td.style.background = `color-mix(in oklab, var(${v >= 0 ? '--div-pos' : '--div-neg'}) ${Math.round(100 * q)}%, var(--div-mid))`;
  td.style.color = q > 0.6 ? '#fff' : 'var(--ink)';
}"""


def page(html: dict, res: dict, notes: str = "") -> str:
    """A standalone page with the four tables; captions state what each cell is; notes (HTML) go first."""
    nd, nm = res["data"]["n_injections"], res["mock"]["n_injections"]
    gb = res["data"].get("g_b") or {}
    gtxt = f"{min(gb.values()):.2f}–{max(gb.values()):.2f}" if gb else "n/a"
    per = lambda n: (f"{min(n.values())}" if min(n.values()) == max(n.values()) else f"{min(n.values())}–{max(n.values())}") if n else "0"
    sec = res["data"].get("section") or {}
    rg = sec.get("regions") or []
    bands = f"{len(sec.get('bands', []))} bands used ({', '.join(b.upper() for b in sec.get('bands', []))})"
    if len(rg) == 1:                                                # v20: one section
        where = (f"one {rg[0][3]}×{rg[0][2]} px section of the UDS mosaics at (x0, y0) = ({rg[0][0]}, {rg[0][1]}), "
                 f"where every position has data in all {bands}")
        unit = f"{rg[0][2]}² section"
    elif rg:                                                        # v19: two regions on one canvas
        where = f"{len(rg)} disjoint {rg[0][3]}×{rg[0][2]} px regions of the UDS mosaics, each covered in all {bands}"
        unit = "canvas of both regions"
    else:
        where, unit = "the 4096² UDS section", "4096² section"
    noise = (f"the rms of each PSF-matched, smoothed band carries its correlation factor g<sub>b</sub> = {gtxt}." if gb else
             "the rms of each PSF-matched band is c<sub>b</sub>/sqrt(wht), with no correlation factor (c<sub>b</sub> only).")
    bank = f"{res['data'].get('n_seds', 4)} SEDs + {res['data'].get('n_lines', 17)} lines"
    native = ("max_matched_native" in res["data"]["m50"].get("flat_fnu", {}))
    pair = (" Native against PSF-matched: max-matched on the native bands uses the same bank, each template smoothed with "
            "the release kernel, the rms g<sub>n,b</sub>/sqrt(wht) with its own correlation factor and K<sub>eff</sub>; "
            "the positive-only chi-mean on the PSF-matched bands smooths each PSF-matched S/N image before combining, "
            "like its native partner.") if native else ""
    body = f"""<h1>Detection strategies: depth and catalog quality, white noise and UDS</h1>
<p>Rows: detection schemes. Depth tables: magnitude at 50% completeness relative to the chi-mean smoothed first (mag, + deeper), every detection image at equal purity (10 false detections per {unit} in calibration noise). Max-matched bank: {bank}.{pair} Shading: blue deeper or better, red shallower or worse, full color at +0.36 or −0.64&nbsp;mag (as on the explainer).</p>
{notes}
<h2>1. Depth in white noise (ideal)</h2>
{html["depth_mock"]}
<p class="cap">White-noise mock: injections ({per(nm)} records per class: 220 positions × 33–35 magnitudes) into white noise at the measured pixel rms of the section (the weight-map rms times the empty-sky noise factors), PSF-matched like the data; thresholds from white calibration noise; m50 from a logistic fit to the per-injection records (recovered: a detection within 2.5&nbsp;px). &gt;&nbsp;x: still at 50% completeness at the faintest magnitude of the grid. Every image is weighted by the weight-map noise, sqrt(1/wht), since v16; the explainer's v15 table used an empirical per-band σ.</p>
<h2>2. Depth on the UDS images (real)</h2>
{html["depth_real"]}
<p class="cap">UDS data: the same sources injected at empty positions of {where} ({per(nd)} records per class). Thresholds from calibration noise with each band's measured pixel correlations; {noise}</p>
<h2>3. Catalog quality on the UDS images (real)</h2>
{html["qa_real"]}
<p class="cap">Per scheme on the UDS section at its equal-purity threshold t. Negated: the same detection run on the negated bands (sign-blind chi-means: n/a). Negated ≥ 2× threshold: bright false detections (max-matched in single-template significance). Faint false fraction: negated over data detections between t and 2t. The four photometric tests (onecat.qa, percent failing) on the faintest 500 detections, r&nbsp;=&nbsp;4&nbsp;px apertures on the PSF-matched bands with empty-aperture errors; a real source seen in one band (max-matched line templates, union) fails "stack S/N &lt; 2" and "≥ 40% bands negative" as often as a noise peak does, and a faint source seen only in a deep stack fails "no band &gt; 3σ", so for these the negated counts are the purity test. Bright-end completeness: injections at least 1&nbsp;mag brighter than the scheme's m50, all classes. Shading: negated counts against the 10 of the calibration, bright false detections against 0, the photometric tests (log ratio, full color at a factor 4) and bright-end completeness (full color at 5 percentage points) against the chi-mean smoothed first; detection counts and the faint false fraction unshaded.</p>
<h2>4. Catalog quality in white noise (ideal)</h2>
{html["qa_mock"]}
<p class="cap">The mock section holds no sources: its detections and its negated detections are false by construction, 10 expected per image (Poisson scatter ±3, plus the scatter of the threshold calibrated on one noise image). Shading as in table 3.</p>"""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Detection strategies: grid tables</title>
<meta name="claude:search" content="Tables comparing detection images for a multi-band JWST imaging catalog: depth at 50% completeness for each detection scheme and source class, and catalog quality statistics, from injection simulations in white noise and in real survey images. Shaded grids, blue deeper or better, red shallower or worse, with findings above.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{CSS}</style></head>
<body><div class="wrap">{body}</div>
<script>{JS}</script></body></html>
"""


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    res = build(run)
    (out_dir / "grid_tables.json").write_text(json.dumps(res, indent=1))
    real_cols = list(QA_COLS)
    ideal_cols = ["n_data", "n_neg", "n_neg_bright", "bright_comp"]
    html = {"depth_real": depth_table(res["data"]["delta_m50"], res["data"]["delta_m50_lower_limit"]),
            "depth_mock": depth_table(res["mock"]["delta_m50"], res["mock"]["delta_m50_lower_limit"]),
            "qa_real": qa_table(res["data"]["quality"], real_cols), "qa_mock": qa_table(res["mock"]["quality"], ideal_cols)}
    (out_dir / "grid_tables.html").write_text("\n".join(f"<!-- {k} -->\n{v}" for k, v in html.items()))
    notes = (out_dir / "notes.html").read_text() if (out_dir / "notes.html").exists() else ""      # findings, written by hand
    extra = (out_dir / "compare.html").read_text() if (out_dir / "compare.html").exists() else ""  # grid_compare.py
    (out_dir / "grid_tables_page.html").write_text(page(html, res, notes).replace("</div>\n<script>", extra + "</div>\n<script>"))
    log.info("wrote %s", out_dir)


if __name__ == "__main__":
    main()
