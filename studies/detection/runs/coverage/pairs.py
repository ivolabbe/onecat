"""Largest equal-size pair of disjoint windows (aspect <= 2) in which every band of a set is >= 99% covered."""
import json
from pathlib import Path

import numpy as np

B = 64
D = Path(__file__).parent
d = np.load(D / "coverage.npz")
ACS = ["f435w", "f606w", "f775w", "f814w", "f850lp"]
NRC = [k for k in d.files if k not in ACS]
FULL = 0.99
SETS = {
    "19": NRC,
    "18 (no F430M)": [k for k in NRC if k != "f430m"],
    "16 (no F335M, F430M, F480M)": [k for k in NRC if k not in ("f335m", "f430m", "f480m")],
}
SAT = {k: np.pad(d[k].astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1) for k in d.files}


def wmean(k: str, h: int, w: int) -> np.ndarray:
    s = SAT[k]
    return (s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]) / (h * w)


def valid(bands: list, h: int, w: int) -> np.ndarray:
    ok = np.ones((d[NRC[0]].shape[0] - h + 1, d[NRC[0]].shape[1] - w + 1), bool)
    for k in bands:
        ok &= wmean(k, h, w) >= FULL
        if not ok.any():
            break
    return ok


def has_pair(ok: np.ndarray, h: int, w: int) -> bool:
    ys, xs = np.nonzero(ok)
    return len(ys) > 1 and (np.ptp(ys) >= h or np.ptp(xs) >= w)


res = {}
for name, bands in SETS.items():
    best = None
    for h in range(4, 121, 2):
        for w in range(max(4, -(-h // 2)), min(2 * h, 200) + 1, 2):
            if best and h * w <= best[0]:
                continue
            ok = valid(bands, h, w)
            if has_pair(ok, h, w):
                best = (h * w, h, w, ok)
    _, h, w, ok = best
    nacs = sum((wmean(k, h, w) >= FULL).astype(int) for k in ACS)
    mincov = np.min([wmean(k, h, w) for k in bands], axis=0)
    score = np.where(ok, nacs * 10 + mincov, -1)
    ys, xs = np.nonzero(ok)
    idx = np.argsort(score[ys, xs])[::-1]
    pair = None
    for i in idx[:300]:
        for j in idx:
            if abs(ys[i] - ys[j]) >= h or abs(xs[i] - xs[j]) >= w:
                key = min(score[ys[i], xs[i]], score[ys[j], xs[j]])
                if pair is None or key > pair[0]:
                    pair = (key, (ys[i], xs[i]), (ys[j], xs[j]))
                break
    out = []
    for y0, x0 in pair[1:]:
        out.append({"x0": int(x0 * B), "y0": int(y0 * B), "w": int(w * B), "h": int(h * B),
                    "worst_nircam": round(float(mincov[y0, x0]), 4),
                    "acs": {k: round(float(wmean(k, h, w)[y0, x0]), 3) for k in ACS}})
    res[name] = {"bands": bands, "w": int(w * B), "h": int(h * B), "mpx_each": round(h * w * B * B / 1e6, 1),
                 "n_positions": int(ok.sum()), "pair": out}
    print(f"NIRCam {name}: 2 x {w*B}x{h*B} (w x h) = 2 x {h*w*B*B/1e6:.1f} Mpx")
    for r in out:
        print(f"   x0={r['x0']} y0={r['y0']} worst NIRCam band {r['worst_nircam']}; ACS {r['acs']}")
(D / "pairs.json").write_text(json.dumps(res, indent=1))
