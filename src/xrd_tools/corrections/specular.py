"""The specular incidence check (GI-CORRECTIONS-1222 C1a; DESIGN §3.6): advisory, it never changes a reduction.

A measured specular spot's direction k_s gives the reflection plane's normal along k_s - k_in, so the implied physical
incidence is asin(-k_in . n_s): half the spot's scattering angle. The check predicts the ray the recorded pose reflects
(pyFAI's lab frame: x, y on the detector, z along the beam; the documented sample normal after the orientation map),
projects it onto the detector to centre a search window, and looks for the spot in the accepted raw image: smoothing
over valid samples only, a valid peak core (a masked, invalid or natively saturated pixel in it vetoes the candidate,
however bright the valid shoulder), peak/median >= 10 on a positive background median, and a supported centroid (two
or more core pixels at that threshold, so a lone hot pixel is not a spot). It
reports the implied incidence and the signed offset (implied minus recorded physical incidence), or a named reason.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from xrd_tools.corrections.grazing import UNORIENT_DETECTOR_XY as _UNORIENT  # the one owner

#: Why no spot was accepted (persisted as these names; "found" when one was).
SPECULAR_REASONS = ("found", "off_detector", "empty_window", "zero_background", "below_threshold", "invalid_core",
                    "masked_core", "saturated_core", "unsupported_centroid")
#: The search window's half-width around the predicted projection, in pixels.
SPECULAR_WINDOW_PX = 15
#: The spot's smoothed peak over the window's background median.
SPECULAR_PEAK_RATIO = 10.0



@dataclass(frozen=True)
class SpecularResult:
    """One frame's check: the implied physical incidence and its offset from the recorded one (degrees), with the
    spot's centroid (row, column), or None for each and the reason none was accepted."""

    reason: str
    implied_incidence_deg: float | None = None
    offset_deg: float | None = None
    pixel: tuple[float, float] | None = None

    def record(self) -> dict[str, Any]:
        return {"reason": self.reason, "implied_incidence_deg": self.implied_incidence_deg,
                "offset_deg": self.offset_deg}


def reflected_direction(theta_deg: float, tilt_deg: float, sample_orientation: int) -> np.ndarray:
    """The unit ray a sample at pitch theta and tilt t reflects, in pyFAI's (x, y, z = beam) frame."""
    th, t = math.radians(float(theta_deg)), math.radians(float(tilt_deg))
    n_x, n_y = _UNORIENT[int(sample_orientation)](-math.sin(t), math.cos(th) * math.cos(t))
    normal = np.array([n_x, n_y, -math.sin(th) * math.cos(t)])
    beam = np.array([0.0, 0.0, 1.0])
    return beam - 2.0 * float(beam @ normal) * normal


def implied_incidence_deg(direction: np.ndarray) -> float:
    """Half the scattering angle, including the zero-angle limit on the direct beam."""
    x, y, z = direction
    return 0.5 * math.degrees(math.atan2(math.hypot(x, y), z))


def specular_check(image: np.ndarray, fi: Any, *, theta_deg: float, tilt_deg: float, sample_orientation: int,
                   geometric_mask: np.ndarray | None = None, invalid_mask: np.ndarray | None = None,
                   saturated_mask: np.ndarray | None = None, window_px: int = SPECULAR_WINDOW_PX,
                   peak_ratio: float = SPECULAR_PEAK_RATIO) -> SpecularResult:
    """The specular check of one accepted raw frame (``fi`` its integrator: the admitted detector geometry). Each mask
    is a full-frame array, None, or a callable giving the search window's mask from its (rows, cols) slices, so a
    caller need build nothing detector-sized."""
    data = np.asarray(image)  # native: only the search window is converted
    shape = data.shape
    target = reflected_direction(theta_deg, tilt_deg, sample_orientation)
    nearest_pixel = _nearest_pixel(fi, target, shape)
    if nearest_pixel is None:
        return SpecularResult("off_detector")
    row, col, _ = nearest_pixel
    r0, r1 = max(0, row - window_px), min(shape[0], row + window_px + 1)
    c0, c1 = max(0, col - window_px), min(shape[1], col + window_px + 1)
    rows_slice, cols_slice = slice(r0, r1), slice(c0, c1)
    window = np.asarray(data[rows_slice, cols_slice], dtype=np.float64)
    masked = _window_mask(geometric_mask, rows_slice, cols_slice, window.shape)
    invalid = ~np.isfinite(window) | _window_mask(invalid_mask, rows_slice, cols_slice, window.shape)
    saturated = _window_mask(saturated_mask, rows_slice, cols_slice, window.shape)
    valid = ~(masked | invalid | saturated)
    if not np.any(valid):
        return SpecularResult("empty_window")
    background = float(np.median(window[valid]))
    if not background > 0.0:
        return SpecularResult("zero_background")
    # 3 x 3 smoothing over valid samples only (an invalid sample neither adds nor counts)
    values = np.where(valid, window, 0.0)
    padded_values = np.pad(values, 1)
    padded_counts = np.pad(valid.astype(np.float64), 1)
    sums = sum(padded_values[1 + dr:1 + dr + window.shape[0], 1 + dc:1 + dc + window.shape[1]]
               for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    counts = sum(padded_counts[1 + dr:1 + dr + window.shape[0], 1 + dc:1 + dc + window.shape[1]]
                 for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = np.where(counts > 0, sums / counts, -np.inf)
    peak_at = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
    pr, pc = int(peak_at[0]), int(peak_at[1])
    core = (slice(max(0, pr - 1), pr + 2), slice(max(0, pc - 1), pc + 2))
    if np.any(saturated[core]):
        return SpecularResult("saturated_core")
    if np.any(masked[core]):
        return SpecularResult("masked_core")
    if np.any(invalid[core]):
        return SpecularResult("invalid_core")
    if not float(smoothed[pr, pc]) >= peak_ratio * background:
        return SpecularResult("below_threshold")
    # a supported spot spans more than one pixel at the threshold: a lone hot pixel (or a zinger) can lift the
    # smoothed peak over it by itself, a spot one pixel wide still reaches it on a neighbour
    if np.count_nonzero(valid[core] & (window[core] >= peak_ratio * background)) < 2:
        return SpecularResult("unsupported_centroid")
    # the background-subtracted centroid over the 7 x 7 around the peak, on valid samples above the background (a
    # 5 x 5 truncates a spot of 1.6 pixels' sigma enough to pull its centroid toward the peak pixel)
    rr = slice(max(0, pr - 3), min(window.shape[0], pr + 4))
    cc = slice(max(0, pc - 3), min(window.shape[1], pc + 4))
    weights = np.where(valid[rr, cc], window[rr, cc] - background, 0.0)
    weights = np.clip(weights, 0.0, None)
    if np.count_nonzero(weights) < 5 or not float(weights.sum()) > 0.0:
        return SpecularResult("unsupported_centroid")
    rows, cols = np.mgrid[rr, cc]
    centroid = (float((rows * weights).sum() / weights.sum()) + r0, float((cols * weights).sum() / weights.sum()) + c0)
    direction = _rays(fi, np.array([centroid[0]]), np.array([centroid[1]]))[0]  # the ray at the fractional pixel
    implied = implied_incidence_deg(direction)
    recorded = math.degrees(math.asin(math.sin(math.radians(float(theta_deg))) * math.cos(math.radians(float(tilt_deg)))))
    return SpecularResult("found", implied, implied - recorded, centroid)


#: Pixels per block of the whole-detector search (its temporaries about 100 B per pixel of the block: 6.5 MB).
_BLOCK_PIXELS = 1 << 16


def _window_mask(mask: Any, rows: slice, cols: slice, shape: tuple[int, int]) -> np.ndarray:
    """A mask's search-window part: none, a full-frame array's slice, or a callable's window."""
    if mask is None:
        return np.zeros(shape, dtype=bool)
    if callable(mask):
        return np.asarray(mask(rows, cols), dtype=bool).reshape(shape)
    return np.asarray(np.asarray(mask)[rows, cols], dtype=bool)


def _nearest_pixel(fi: Any, target: np.ndarray, shape: tuple[int, int]) -> tuple[int, int, float] | None:
    """The pixel whose centre's ray is nearest the ``target`` ray, with their cosine, or None when the ray meets a
    flat detector's plane behind the sample, never, or outside its edge. A flat detector (its centres affine in the
    pixel indices, checked at its far corner and centre) is solved directly: the ray's intersection with its plane,
    then the nearest centre by angle within a few pixels of it; any other is searched whole, in row blocks."""
    found = _nearest_on_plane(fi, target, shape)
    if found is not False:
        return found
    row, col, best = _nearest_by_search(fi, target, shape)
    # Without an affine intersection, use the local angular pixel step to bound the search result.
    nearest = math.acos(float(np.clip(best, -1.0, 1.0)))
    here = _rays(fi, np.array([float(row)]), np.array([float(col)]))[0]
    around = [(r, c) for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
              if 0 <= r < shape[0] and 0 <= c < shape[1]]
    neighbours = _rays(fi, np.array([float(r) for r, _ in around]), np.array([float(c) for _, c in around]))
    step = max((math.acos(float(np.clip(ray @ here, -1.0, 1.0))) for ray in neighbours), default=0.0)
    return (row, col, best) if nearest <= step else None


def _nearest_on_plane(fi: Any, target: np.ndarray, shape: tuple[int, int]):
    if getattr(fi, "parallax", None) is not None:
        return False  # sensor displacement makes the pixel coordinates nonaffine
    rows, cols = shape
    d1 = np.array([0.0, 1.0, 0.0, rows - 1.0, (rows - 1) / 2.0])
    d2 = np.array([0.0, 0.0, 1.0, cols - 1.0, (cols - 1) / 2.0])
    z, y, x = _pixel_positions(fi, d1, d2)
    centres = np.stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64),
                        np.asarray(z, dtype=np.float64)], axis=-1)
    origin, along_rows, along_cols = centres[0], centres[1] - centres[0], centres[2] - centres[0]
    pitch = min(float(np.linalg.norm(along_rows)), float(np.linalg.norm(along_cols)))
    for k in (3, 4):
        if np.linalg.norm(origin + d1[k] * along_rows + d2[k] * along_cols - centres[k]) > 1e-3 * pitch:
            return False  # not flat or not affine (a distortion, a curved detector): search it whole
    try:
        distance, u, v = np.linalg.solve(np.column_stack([target, -along_rows, -along_cols]), origin)
    except np.linalg.LinAlgError:
        return None  # the ray runs parallel to the detector's plane
    # Pixel centres use integer indices. The detector's outer edges are half a pixel farther out.
    if not distance > 0.0 or not (-0.5 <= u <= rows - 0.5 and -0.5 <= v <= cols - 0.5):
        return None
    r_lo, r_hi = max(0, int(np.floor(u)) - 2), min(rows, int(np.floor(u)) + 4)
    c_lo, c_hi = max(0, int(np.floor(v)) - 2), min(cols, int(np.floor(v)) + 4)
    if r_lo >= r_hi or c_lo >= c_hi:
        return None
    grid_rows, grid_cols = np.meshgrid(np.arange(r_lo, r_hi, dtype=np.float64),
                                       np.arange(c_lo, c_hi, dtype=np.float64), indexing="ij")
    cosine = _rays(fi, grid_rows, grid_cols) @ target
    at = int(np.argmax(cosine))
    return r_lo + at // (c_hi - c_lo), c_lo + at % (c_hi - c_lo), float(cosine.flat[at])


def _nearest_by_search(fi: Any, target: np.ndarray, shape: tuple[int, int]) -> tuple[int, int, float]:
    """The whole-detector search, in row blocks (no detector-sized ray array is held)."""
    cols = np.arange(shape[1], dtype=np.float64)
    rows_per_block = max(1, _BLOCK_PIXELS // max(1, shape[1]))
    best, row, col = -2.0, 0, 0
    for start in range(0, shape[0], rows_per_block):
        block = np.arange(start, min(shape[0], start + rows_per_block), dtype=np.float64)
        d1, d2 = np.meshgrid(block, cols, indexing="ij")
        z, y, x = _pixel_positions(fi, d1, d2)
        del d1, d2
        cosine = (np.asarray(x) * target[0] + np.asarray(y) * target[1] + np.asarray(z) * target[2]) / np.sqrt(
            np.asarray(x) ** 2 + np.asarray(y) ** 2 + np.asarray(z) ** 2)
        del x, y, z
        at = int(np.argmax(cosine))
        if float(cosine.flat[at]) > best:
            best = float(cosine.flat[at])
            row, col = start + at // shape[1], at % shape[1]
    return row, col, best


def _pixel_positions(fi: Any, d1: np.ndarray, d2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match pyFAI's integration positions, including sensor parallax when enabled."""
    return fi.calc_pos_zyx(d0=None, d1=d1, d2=d2, corners=False, do_parallax=True)


def _rays(fi: Any, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Unit rays to the (fractional) pixel centres, in the (x, y, z = beam) frame."""
    z, y, x = _pixel_positions(fi, d1, d2)
    rays = np.stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64),
                     np.asarray(z, dtype=np.float64)], axis=-1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


__all__ = ["SPECULAR_PEAK_RATIO", "SPECULAR_REASONS", "SPECULAR_WINDOW_PX", "SpecularResult", "implied_incidence_deg",
           "reflected_direction", "specular_check"]
