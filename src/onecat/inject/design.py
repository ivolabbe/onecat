"""Where injections go: uniform positions on valid pixels, empty positions away from segments, sky blocks and the
train/test checkerboard.

`uniform_positions`, `n_block_columns`, `block_ids` and `train_test_split` come from ABC-Kron
(github.com/ivolabbe/abckron, src/abckron/inject/design.py at commit 6e4572b, v0.6.1; `_positions` there), with plain
parameters instead of ABC-Kron's configuration; the random draws are made in the same order, so a seed gives
ABC-Kron's positions. The profile designs (ABC-Kron's G and R) stay in ABC-Kron.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

POSITION_ROUNDS = 100          # uniform_positions gives up after this many rounds of 4 n draws


def uniform_positions(rng: np.random.Generator, n: int, valid: np.ndarray, margin: int,
                      rounds: int = POSITION_ROUNDS) -> tuple[np.ndarray, np.ndarray]:
    """n uniform positions (x, y; zero-based pixel coordinates) on valid pixels at least `margin` px from the edges.

    Raises:
        ValueError: the image is not larger than twice the margin, no valid pixel lies inside the margins, or `rounds`
            rounds of 4 n draws do not give n positions.
    """
    ny, nx = valid.shape
    if nx <= 2 * margin or ny <= 2 * margin:
        raise ValueError(f"image {nx} x {ny} px is not larger than twice the margin {margin}")
    if not np.any(valid[margin:ny - margin, margin:nx - margin] > 0):
        raise ValueError(f"no valid pixel (valid > 0) lies {margin} px inside the image edges")
    xs: list[float] = []
    ys: list[float] = []
    for _ in range(rounds):
        if len(xs) >= n:
            break
        x = rng.uniform(margin, nx - margin, 4 * n)
        y = rng.uniform(margin, ny - margin, 4 * n)
        ok = valid[np.round(y).astype(int), np.round(x).astype(int)] > 0
        xs.extend(x[ok].tolist())
        ys.extend(y[ok].tolist())
    if len(xs) < n:
        raise ValueError(f"only {len(xs)} of {n} positions on valid pixels after {rounds} rounds")
    return np.array(xs[:n]), np.array(ys[:n])


def empty_positions(rng: np.random.Generator, segmap: np.ndarray, valid: np.ndarray, n: int, margin: int,
                    min_dist: float = 4.0) -> np.ndarray:
    """n random positions (x, y) on valid pixels, at least min_dist px from any segment and margin px from the edge."""
    free = valid & (ndimage.distance_transform_edt(segmap == 0) >= min_dist)
    free[:margin], free[-margin:], free[:, :margin], free[:, -margin:] = False, False, False, False
    ys, xs = np.nonzero(free)
    if len(ys) < n:
        raise ValueError(f"only {len(ys)} free pixels for {n} positions")
    pick = rng.choice(len(ys), n, replace=False)
    return np.stack([xs[pick], ys[pick]], axis=1).astype(float)


def n_block_columns(width_pix: int, block_pix: int) -> int:
    """Number of sky blocks per row of an image `width_pix` wide."""
    return -(-int(width_pix) // int(block_pix))


def block_ids(x: np.ndarray, y: np.ndarray, width_pix: int, block_pix: int) -> np.ndarray:
    """Sky block of each position: row * n_columns + column (unique for any image width)."""
    col = (np.asarray(x, float) // block_pix).astype(int)
    row = (np.asarray(y, float) // block_pix).astype(int)
    return row * n_block_columns(width_pix, block_pix) + col


def train_test_split(x: np.ndarray, y: np.ndarray, block_pix: int) -> np.ndarray:
    """Checkerboard of sky blocks: "train" where block row + column is even, else "test"."""
    return np.where(((np.asarray(y, float) // block_pix) + (np.asarray(x, float) // block_pix)) % 2 == 0,
                    "train", "test")
