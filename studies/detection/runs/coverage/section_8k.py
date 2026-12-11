"""The v20 default section: the 8192 px square nearest the middle of the 16-band NIRCam footprint in which each of the
19 detection bands (16 NIRCam, all but F335M/F430M/F480M, plus ACS F435W/F606W/F814W) is >= 97.5% covered and no
F335M pointing (18-band area) falls inside. Writes section_8k.json."""
import json
from pathlib import Path

import numpy as np

B, N = 64, 8192 // 64
D = Path(__file__).parent
d = np.load(D / "coverage.npz")
ACS = ["f435w", "f606w", "f775w", "f814w", "f850lp"]
NRC16 = [k for k in d.files if k not in ACS and k not in ("f335m", "f430m", "f480m")]
BANDS = NRC16 + ["f435w", "f606w", "f814w"]
THR = 0.975


def wmean(m: np.ndarray) -> np.ndarray:
    s = np.pad(m.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (s[N:, N:] - s[:-N, N:] - s[N:, :-N] + s[:-N, :-N]) / N ** 2


cov = np.stack([wmean(d[k]) for k in BANDS])
worst = cov.min(0)
f335m = wmean(d["f335m"] >= 0.5)
foot = np.all([d[k] >= 0.5 for k in NRC16], axis=0)
yy, xx = np.nonzero(foot)
cy, cx = yy.mean(), xx.mean()
Y, X = np.mgrid[0:worst.shape[0], 0:worst.shape[1]]
dist = np.hypot(Y + N / 2 - cy, X + N / 2 - cx) * B
ok = (worst >= THR) & (f335m < 0.001)
y, x = np.unravel_index(np.argmin(np.where(ok, dist, np.inf)), worst.shape)
out = {"x0": int(x * B), "y0": int(y * B), "w": N * B, "h": N * B, "footprint_center": [round(cx * B), round(cy * B)],
       "offset_px": round(float(dist[y, x])), "threshold": THR, "worst_band": BANDS[int(np.argmin(cov[:, y, x]))],
       "coverage": {k: round(float(cov[i, y, x]), 4) for i, k in enumerate(BANDS)},
       "best_8k_worst_band_anywhere": round(float(worst.max()), 4)}
(D / "section_8k.json").write_text(json.dumps(out, indent=1))
print(out)
