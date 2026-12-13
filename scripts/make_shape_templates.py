"""Band values of onecat's SED-shape templates (writes src/onecat/data/shape_templates.json).

Run with an environment that has eazy-py and odyssey (e.g. ~/venvs/odyssey):
    python scripts/make_shape_templates.py <eazy-photoz dir>

For each shape: f_nu averaged over each band's transmission (EAZY FILTER.RES.latest; AB convention
<f_nu> = int f_nu T dlam / lam / int T dlam / lam), IGM of Inoue+14 (eazy.igm), normalized to F444W.
    quiescent_z3  EAZY corr_sfhz_13_bin3_av0.01 (oldest population) at z = 3.0
    dropout_<band>  a star-forming galaxy at the redshift where <band> has dropped out: Lyman alpha (1215.67 A) at
                  the band's red half-power edge (EAZY filter curve), for F090W, F115W, F150W, F200W and F277W
                  (z = 7.3, 9.6, 12.7, 17.3, 24.7; user, 2026-12-13, replacing the single sf_z7 template). SED: EAZY
                  corr_sfhz_13 bin0 (youngest SFH), the attenuation whose UV slope beta (1500-2500 A) is closest to
                  -2.1 at the F090W-dropout redshift, with H-beta + [O III] raised to a rest equivalent width of 800 A
                  (user, 2026-12-10; added as H-beta : [O III] 4959 : 5007 = 1 : 2 : 6); the lines fall inside the
                  NIRCam bands only for the F090W dropout
    lrd_z6        the average LRD SED of odyssey (odyssey.agn.lrd.average_lrd: fit to a photometric composite of
                  spectroscopic LRDs at 4.5 < z < 9) at z = 6.0
"""
import json
import sys
from datetime import date
from pathlib import Path

import astropy.units as u
import numpy as np
from eazy.filters import FilterFile
from eazy.igm import Inoue14
from eazy.templates import Template

FILTER_INDEX = {  # EAZY FILTER.RES.latest (ACS: the t81 curves)
    "f435w": 233, "f475w": 234, "f555w": 235, "f606w": 236, "f625w": 237, "f775w": 238, "f814w": 239, "f850lp": 240,
    "f070w": 362, "f090w": 363, "f115w": 364, "f140m": 368, "f150w": 365, "f162m": 369, "f182m": 370, "f187n": 373,
    "f200w": 366, "f210m": 371, "f250m": 379, "f277w": 375, "f300m": 380, "f335m": 381, "f356w": 376, "f360m": 382,
    "f410m": 383, "f430m": 384, "f444w": 377, "f460m": 385, "f470n": 390, "f480m": 386,
}


def band_values(wave_obs: np.ndarray, fnu: np.ndarray, filters: FilterFile) -> dict[str, float]:
    out = {}
    for band, i in FILTER_INDEX.items():
        f = filters[i]
        t = np.interp(wave_obs, f.wave, f.throughput, left=0.0, right=0.0)
        out[band] = float(np.trapezoid(fnu * t / wave_obs, wave_obs) / np.trapezoid(t / wave_obs, wave_obs))
    ref = out["f444w"]
    return {b: round(v / ref, 6) for b, v in out.items()}


def beta(wave_rest: np.ndarray, fnu: np.ndarray) -> float:
    sel = (wave_rest > 1500) & (wave_rest < 2500)
    return float(np.polyfit(np.log10(wave_rest[sel]), np.log10(fnu[sel] * wave_rest[sel] ** -2), 1)[0])


HB_OIII = ((4862.7, 1.0), (4960.3, 2.0), (5008.2, 6.0))   # rest vacuum wavelength (A), relative flux
DROPOUT_BANDS = ("f090w", "f115w", "f150w", "f200w", "f277w")
LYA = 1215.67                                             # A


def dropout_redshift(band: str, filters: FilterFile) -> float:
    """Redshift at which Lyman alpha sits at the band's red half-power edge: the band has dropped out."""
    f = filters[FILTER_INDEX[band]]
    half = f.wave[f.throughput >= 0.5 * f.throughput.max()]
    return round(float(half.max() / LYA - 1.0), 2)


def hb_oiii_ew(wave: np.ndarray, flam: np.ndarray) -> tuple[float, np.ndarray]:
    """Rest EW (A) of H-beta + [O III] 4959, 5007 over a continuum interpolated (in log f_lambda) between the medians
    of 4650-4800 A and 5060-5200 A; returns the EW and the continuum."""
    blue, red = (wave > 4650) & (wave < 4800), (wave > 5060) & (wave < 5200)
    lb, lr = np.median(wave[blue]), np.median(wave[red])
    fb, fr = np.log(np.median(flam[blue])), np.log(np.median(flam[red]))
    cont = np.exp(fb + (fr - fb) * (wave - lb) / (lr - lb))
    sel = (wave > 4800) & (wave < 5050)
    return float(np.trapezoid((flam[sel] - cont[sel]) / cont[sel], wave[sel])), cont


def with_hb_oiii(wave: np.ndarray, flam: np.ndarray, ew_total: float) -> tuple[np.ndarray, float]:
    """f_lambda with H-beta + [O III] raised to a rest EW of ew_total, the added EW split 1 : 2 : 6 and put into the
    nearest wavelength bin of each line; returns the new f_lambda and the EW before."""
    ew_now, cont = hb_oiii_ew(wave, flam)
    add = max(ew_total - ew_now, 0.0)
    out = flam.copy()
    norm = sum(r for _, r in HB_OIII)
    for lam0, r in HB_OIII:
        i = int(np.argmin(np.abs(wave - lam0)))
        dlam = 0.5 * (wave[i + 1] - wave[i - 1])
        out[i] += cont[i] * add * r / norm / dlam
    return out, ew_now


def eazy_shape(path: Path, z: float, filters: FilterFile, igm: Inoue14,
               ew_hb_oiii: float | None = None) -> tuple[dict[str, float], float, dict]:
    tp = Template(file=str(path))
    wave_rest = np.asarray(tp.wave, float)
    flam = np.asarray(tp.flux_flam(z=z, redshift_type="interp"), float)   # the template's SFH for this redshift
    info = {}
    if ew_hb_oiii is not None:
        flam, ew_before = with_hb_oiii(wave_rest, flam, ew_hb_oiii)
        info = {"ew_hb_oiii_template": round(ew_before, 1), "ew_hb_oiii": round(hb_oiii_ew(wave_rest, flam)[0], 1)}
    fnu = flam * wave_rest**2
    wobs = wave_rest * (1 + z)
    return band_values(wobs, fnu * igm.full_IGM(z, wobs), filters), beta(wave_rest, fnu), info


def main(eazy_dir: str) -> None:
    eazy_dir = Path(eazy_dir)
    filters = FilterFile(str(eazy_dir / "filters" / "FILTER.RES.latest"))
    igm = Inoue14()
    sfhz = eazy_dir / "templates" / "sfhz"
    out = {}
    q, _, _ = eazy_shape(sfhz / "corr_sfhz_13_bin3_av0.01.fits", 3.0, filters, igm)
    out["quiescent_z3"] = {"bands": q, "z": 3.0, "source": "EAZY corr_sfhz_13_bin3_av0.01.fits (oldest population)"}
    zdrop = {b: dropout_redshift(b, filters) for b in DROPOUT_BANDS}
    cands = {}
    for av in ("0.01", "0.25", "0.50"):
        _, b, _ = eazy_shape(sfhz / f"corr_sfhz_13_bin0_av{av}.fits", zdrop["f090w"], filters, igm, ew_hb_oiii=800.0)
        cands[av] = abs(b + 2.1)
        print(f"dropout candidate bin0 av{av}: beta {b:.2f} at z = {zdrop['f090w']}")
    av = min(cands, key=cands.get)
    for band, z in zdrop.items():
        vals, b, info = eazy_shape(sfhz / f"corr_sfhz_13_bin0_av{av}.fits", z, filters, igm, ew_hb_oiii=800.0)
        out[f"dropout_{band}"] = {"bands": vals, "z": z, "dropout_band": band, "beta_uv": round(b, 2), **info,
                                  "source": f"EAZY corr_sfhz_13_bin0_av{av}.fits (youngest SFH; UV slope closest to "
                                            "-2.1 at the F090W-dropout redshift), H-beta + [O III] raised to rest EW "
                                            "800 A (user, 2026-12-10), at the redshift where Lyman alpha is at the "
                                            f"red half-power edge of {band.upper()} (user, 2026-12-13)"}
    from odyssey.agn.lrd import average_lrd

    sed = average_lrd()
    wave_rest = np.geomspace(500.0, 12000.0, 20000)
    fnu = np.asarray(sed.fnu(wave_rest * u.AA), float)
    wobs = wave_rest * 7.0
    out["lrd_z6"] = {"bands": band_values(wobs, fnu * igm.full_IGM(6.0, wobs), filters), "z": 6.0,
                     "source": "odyssey.agn.lrd.average_lrd (fit to the photometric composite of spectroscopic LRDs, "
                               "data/agn/lrd_composite_v01.ecsv)"}
    for v in out.values():
        v.update(normalization="f_nu per band / f_nu(F444W)", igm="Inoue+14 (eazy.igm)",
                 filters="EAZY FILTER.RES.latest", made_by="scripts/make_shape_templates.py", date=str(date.today()))
    dest = Path(__file__).resolve().parents[1] / "src" / "onecat" / "data" / "shape_templates.json"
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)
    for k, v in out.items():
        print(k, {b: v["bands"][b] for b in ("f090w", "f115w", "f200w", "f277w", "f356w", "f410m", "f444w")})


if __name__ == "__main__":
    main(sys.argv[1])
