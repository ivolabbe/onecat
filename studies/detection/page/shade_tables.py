"""Shade every difference from the chi-mean on the page: blue deeper, red shallower, gray at zero, full color at 0.6 mag
(dataviz diverging pair). Cells carry class "dlt" (and data-v for the injection table); one JS pass, shade(), sets the
background. Applied to page_template.html in place; rebuilds index.html. Idempotent: refuses to run twice.
"""
import logging
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
import os
HERE = Path(os.environ.get("DS_DATA", str(Path.home() / "data/minerva/kron_injections/detection_strategies/v01")))      # the detection page's working directory


def main() -> None:
    p = HERE / "page_template.html"
    L = p.read_text().split("\n")
    if any(x.startswith("const shade = ") for x in L):
        raise RuntimeError("tables already shaded")
    i = next(j for j, x in enumerate(L) if x.startswith(".two{display:grid;"))
    L.insert(i + 1, ":root{--div-pos:light-dark(#2a78d6,#3987e5);--div-neg:light-dark(#d1453b,#e0564d);--div-mid:light-dark(#f0efec,#383835)}")
    i = next(j for j, x in enumerate(L) if x.startswith("const f2 = v =>"))
    L.insert(i + 1, "const shade = () => document.querySelectorAll('td.dlt').forEach(td => { const v = parseFloat(td.dataset.v ?? td.textContent.replace('−', '-'));"
                    " if (!isFinite(v)) return; const p = Math.min(1, Math.abs(v) / 0.6);"
                    " td.style.background = `color-mix(in oklab, var(${v >= 0 ? '--div-pos' : '--div-neg'}) ${Math.round(90 * p)}%, var(--div-mid))`;"
                    " td.style.color = p > 0.75 ? '#fff' : 'var(--ink)'; });")
    n = 0
    for j, x in enumerate(L):
        y = x.replace('<td class="n" data-l="Opt − chi-mean">', '<td class="n dlt" data-l="Opt − chi-mean">')
        y = y.replace('<td class="n" data-l="Ivar − chi-mean">', '<td class="n dlt" data-l="Ivar − chi-mean">')
        y = re.sub(r'<td class="n" data-l="vs chi-mean \(mag\)">\$\{dl\((\w+), (\w+)\)\}', r'<td class="n dlt" data-v="${\1 - \2}" data-l="vs chi-mean (mag)">${dl(\1, \2)}', y)
        if x.startswith('<div class="scroll"><table class="stack"><thead><tr><th>Field</th>'):
            for lab in ("NIRCam opt", "NIRCam ivar", "LW", "Lines: union"):
                y = y.replace(f'<td class="n" data-l="{lab}">', f'<td class="n dlt" data-l="{lab}">')
        n += y != x
        L[j] = y
    k = max(j for j, x in enumerate(L) if x.startswith("</script>"))
    if L[k - 1] != "}":
        raise ValueError("main script does not end with its block")
    L.insert(k - 1, "shade();")
    for j, x in enumerate(L):                                       # captions of the shaded tables
        if x.startswith('<p class="cap">50% completeness limits (AB) of the NIRCam opt stack') or x.startswith('<p class="cap">Depth gained over the chi-mean') \
                or x.startswith('<p class="cap">50% completeness limits (AB; logistic fit)'):
            L[j] = x.replace("</p>", " Shading: blue deeper, red shallower than the chi-mean, full color at 0.6&nbsp;mag.</p>", 1) if "Shading:" not in x else x
    s = "\n".join(L)
    p.write_text(s)
    (HERE / "index.html").write_text(s.replace("__DATA__", (HERE / "data_min.json").read_text().replace("</", "<\\/")))
    logging.info("shaded: %d lines changed", n)


if __name__ == "__main__":
    main()
