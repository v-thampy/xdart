"""A scan's hot and dead pixels, found frame by frame: one owner for RSM, Stitch and the direct-beam check.

HOT-PIXEL-MASK-1229 (maintainer, 2026-12-03): mask a pixel that, in at least 90 % of a scan's frames, is above the
hot-pixel cutoff and more than ten times brighter than every neighbour. Once a scan has the Unchanged frames (10 by
default), a pixel exactly unchanged and above the cutoff in every frame is masked too (RSM's All-frame hot rule before
1.2.29, which this extends), and so is a dead pixel: 0 in every frame while each of its eight neighbours totals at least
20 counts (the maintainer, 2026-12-04; fewer frames repeat a value by chance, and a dim pixel may count nothing). Nothing
is masked before two frames: one frame cannot tell a stuck pixel from a sharp feature. RSM and Stitch find a scan's
pixels once, from its first Unchanged frames (all of a shorter scan's), and mask them in every frame (``BadPixelPolicy``).

Frames are the caller's values (counts plus any Offset, before normalization). A value that is not finite (NaN, or a
floating source's infinity) and a pixel the caller names ``invalid`` (what its Run leaves out: the calibrated detector's
gaps, whatever they read) mark an invalid pixel, which is never hot or dead and is no one's neighbour (a neighbour
invalid in every frame counts nothing). A scan of grouped Difference points finds no dead pixels
(``BadPixelPolicy.for_points``). The direct-beam check uses the isolated part alone over every frame (``exact=False``):
there a stationary beam is unchanged too.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice
import math

import numpy as np

#: The rule's name in records; RSM's earlier exact-only rule was ``exact-all-selected-frames-static-hot-v1``.
HOT_PIXEL_RULE = "first-frames-hot-or-dead-pixels-v2"
#: The cutoff a page starts with (RSM's All-frame hot default since 1.2.0).
DEFAULT_HOT_PIXEL_CUTOFF = 100.0
#: The frames a scan's pixels are found from, and the frames the unchanged and dead rules need. Real bright Stitch scans
#: repeat 2,500-6,600 pixels' values in two frames, 40-200 in three, 0 or 1 in five and none in ten
#: (``1229/logs/short-scan-exact.txt``).
DEFAULT_UNCHANGED_FRAMES = 10
#: The fewest Unchanged frames a Run takes (the maintainer, 2026-12-04): at five, those scans repeat 0 or 1 pixels.
MIN_UNCHANGED_FRAMES = 5
#: The counts each neighbour of a dead pixel totals over those frames: a working pixel then reads 0 throughout with odds
#: of about e**-20. Real STO frames hold 1,352 zeros beside merely non-zero neighbours and none from 5 counts
#: (``1229/logs/dead-pixels-real.txt``).
DEAD_PIXEL_NEIGHBOUR_COUNTS = 20.0
#: Bytes a pixel the evidence holds (frame count, first frame, unchanged and zero flags, the counts total), and at most
#: while it adds a frame (``probe/hot_cost.py``): memory plans charge both.
HOT_PIXEL_STATE_BYTES = 18
HOT_PIXEL_ADD_BYTES = 11

_NEIGHBOURS = tuple((dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)


def _shifted(shape, dr, dc):
    """``(target, source)`` slices pairing each pixel with its neighbour at ``(dr, dc)``."""
    height, width = shape
    target = (slice(max(-dr, 0), height - max(dr, 0)), slice(max(-dc, 0), width - max(dc, 0)))
    source = (slice(max(dr, 0), height - max(-dr, 0)), slice(max(dc, 0), width - max(-dc, 0)))
    return target, source


def isolated_hot_pixels(frame, cutoff: float, valid=None) -> np.ndarray:
    """One frame's valid pixels above ``cutoff`` and more than ten times each valid 8-neighbour, each neighbour read as
    one shifted view of the frame: about 13 ms and 10 bytes a pixel on an Eiger 4M frame, 55 ms when invalid pixels
    could outshine one (``probe/hot_cost.py``). ``valid`` is the frame's finite pixels when None."""
    values = np.asarray(frame, dtype=float)
    if valid is None:
        valid = np.isfinite(values)
    # An invalid neighbour is skipped. One that is NaN, -inf or at most a tenth of the cutoff cannot outshine a pixel
    # above it, so a frame whose invalid pixels are all such (Auto's gaps, NaN) takes the plain pass.
    outshines = not valid.all() and bool(np.any(values[~valid] > cutoff / 10))
    brightest = np.full(values.shape, -np.inf)
    for dr, dc in _NEIGHBOURS:
        target, source = _shifted(values.shape, dr, dc)
        np.fmax(brightest[target], values[source], out=brightest[target],
                where=valid[source] if outshines else True)
    brightest *= 10  # an invalid neighbour was skipped; with none valid, -inf
    hot = values > brightest
    brightest = None  # before the cutoff's comparison: the add stays within HOT_PIXEL_ADD_BYTES
    hot &= valid
    hot &= values > cutoff
    return hot


def _weakest_neighbour(total: np.ndarray) -> np.ndarray:
    """Each pixel's smallest neighbour total (a pixel at the edge has fewer neighbours)."""
    weakest = np.full(total.shape, np.inf, dtype=total.dtype)
    for dr, dc in _NEIGHBOURS:
        target, source = _shifted(total.shape, dr, dc)
        np.fmin(weakest[target], total[source], out=weakest[target])
    return weakest


def _unchanged_frames(value) -> int:
    if type(value) is not int:
        raise ValueError("the Unchanged frames must be a whole number")
    if value < MIN_UNCHANGED_FRAMES:
        raise ValueError(f"the Unchanged frames must be at least {MIN_UNCHANGED_FRAMES}")
    return value


def _cutoff(value) -> float:
    if type(value) is bool or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("the hot-pixel cutoff must be finite and positive")
    return float(value)


class HotPixelEvidence:
    """One scan's evidence, a frame at a time; ``mask()`` is the rule's mask over the frames added so far. ``cutoff``
    None finds no hot pixels; ``dead`` finds dead pixels at ``floor`` (RSM's Offset); ``invalid`` (the caller's read-only
    boolean mask, held and not copied) names the pixels the Run leaves out. Holds, per pixel, an isolated
    frame count and, for the exact rule, the first frame (float64) and a flag; for dead pixels, a zero flag and a counts
    total (float32): 18 bytes a pixel at most, plus about 10 while a frame is added. ``complete`` says the Unchanged
    frames are in (RSM and Stitch add no more)."""

    __slots__ = ("cutoff", "exact", "dead", "floor", "unchanged_frames", "invalid", "frames", "_shape", "_first",
                 "_exact", "_isolated", "_zero", "_total")

    def __init__(self, cutoff: float | None, *, exact: bool = True, dead: bool = False,
                 unchanged_frames: int = DEFAULT_UNCHANGED_FRAMES, floor: float = 0.0, invalid=None) -> None:
        if cutoff is None and not dead:
            raise ValueError("the evidence finds hot or dead pixels")
        self.cutoff = None if cutoff is None else _cutoff(cutoff)
        self.exact = bool(exact)
        self.dead = bool(dead)
        self.unchanged_frames = _unchanged_frames(unchanged_frames)
        self.floor = float(floor)
        if not math.isfinite(self.floor):
            raise ValueError("a dead pixel's value must be finite")
        if invalid is not None and (type(invalid) is not np.ndarray or invalid.dtype != np.dtype(bool)
                                    or invalid.ndim != 2):
            raise ValueError("the pixels a Run leaves out are a 2-D boolean mask")
        self.invalid = invalid
        self.frames = 0
        self._shape = self._first = self._exact = self._isolated = self._zero = self._total = None

    def add(self, frame) -> None:
        values = np.asarray(frame, dtype=float)
        if values.ndim != 2:
            raise ValueError("a hot-pixel frame is 2-D")
        if self.invalid is not None and self.invalid.shape != values.shape:
            raise ValueError("the pixels a Run leaves out differ in shape from its frames")
        valid = np.isfinite(values)  # a floating source's infinity is invalid, as NaN is
        if self.invalid is not None:
            np.greater(valid, self.invalid, out=valid)  # valid and not left out
        if self._shape is None:
            self._shape = values.shape
            if self.cutoff is not None:
                self._isolated = np.zeros(values.shape, dtype=np.uint32)
                if self.exact:
                    self._first = np.array(values, dtype=float, copy=True, order="C")
                    self._exact = values > self.cutoff
                    self._exact &= valid
            if self.dead:
                self._zero = np.ones(values.shape, dtype=bool)
                self._total = np.zeros(values.shape, dtype=np.float32)
        elif values.shape != self._shape:
            raise ValueError("a scan's hot-pixel frames share one shape")
        elif self.cutoff is not None and self.exact:
            self._exact &= values == self._first
        if self.cutoff is not None:
            self._isolated += isolated_hot_pixels(values, self.cutoff, valid)
        if self.dead:  # one float buffer, and valid's reused: the add stays within HOT_PIXEL_ADD_BYTES
            counted = values - self.floor
            np.logical_not(valid, out=valid)
            np.copyto(counted, np.nan, where=valid)  # an invalid pixel: never 0, and counts nothing
            tolerance = 1e-9 * max(1.0, abs(self.floor))  # a point's averaged images carry the Offset with rounding
            zero = counted >= -tolerance
            zero &= np.less_equal(counted, tolerance, out=valid)
            self._zero &= zero
            zero = None
            np.fmax(counted, 0., out=counted)  # NaN and anything under the floor count nothing
            self._total += counted
        self.frames += 1

    @property
    def complete(self) -> bool:
        return self.frames >= self.unchanged_frames

    @property
    def nbytes(self) -> int:
        return sum(item.nbytes for item in (self._first, self._exact, self._isolated, self._zero, self._total)
                   if item is not None)

    def mask(self) -> np.ndarray | None:
        """The pixels masked so far (a new array), or None before two frames; the unchanged and dead rules count from
        the Unchanged frames."""
        if self.frames < 2:
            return None
        mask = np.zeros(self._shape, dtype=bool)
        if self.cutoff is not None:
            mask |= self._isolated >= -(-9 * self.frames // 10)
        if self.frames >= self.unchanged_frames:
            if self.cutoff is not None and self.exact:
                mask |= self._exact
            if self.dead:
                mask |= self._zero & (_weakest_neighbour(self._total) >= DEAD_PIXEL_NEIGHBOUR_COUNTS)
        return mask


def hot_pixel_mask(frames, cutoff: float | None = DEFAULT_HOT_PIXEL_CUTOFF, *, exact: bool = True,
                   dead: bool = False, unchanged_frames: int = DEFAULT_UNCHANGED_FRAMES,
                   floor: float = 0.0, invalid=None) -> np.ndarray | None:
    """The rule's mask over ``frames`` (an iterable of 2-D arrays, every one of them), or None for fewer than two."""
    evidence = HotPixelEvidence(cutoff, exact=exact, dead=dead, unchanged_frames=unchanged_frames, floor=floor,
                                invalid=invalid)
    for frame in frames:
        evidence.add(frame)
    return evidence.mask()


@dataclass(frozen=True, slots=True)
class BadPixelPolicy:
    """What a Run masks from each scan's first ``unchanged_frames`` frames: hot pixels above ``hot_cutoff`` (None keeps
    them) and, with ``dead``, dead pixels. Inactive (both off) masks nothing and changes no identity."""

    hot_cutoff: float | None = None
    dead: bool = False
    unchanged_frames: int = DEFAULT_UNCHANGED_FRAMES

    def __post_init__(self) -> None:
        object.__setattr__(self, "hot_cutoff", None if self.hot_cutoff is None else _cutoff(self.hot_cutoff))
        if type(self.dead) is not bool:
            raise ValueError("Mask dead pixels is on or off")
        _unchanged_frames(self.unchanged_frames)

    @property
    def active(self) -> bool:
        return self.hot_cutoff is not None or self.dead

    def identity(self) -> tuple[object, ...]:
        return (HOT_PIXEL_RULE, self.hot_cutoff, self.dead, self.unchanged_frames)

    def record(self) -> dict[str, object]:
        return {"rule": HOT_PIXEL_RULE, "hot_cutoff": self.hot_cutoff, "dead_pixels": self.dead,
                "unchanged_frames": self.unchanged_frames}

    def for_points(self, points) -> BadPixelPolicy:
        """What a scan of grouped ``points`` (its ``PointImagePolicy``; None for single images) looks for. A Difference
        point is Image 2 - Image 1, so a working pixel reading the same in both images reads 0 there, as a dead one does:
        a scan of them looks for its hot pixels only (the maintainer, 2026-12-04: "Skip for Difference"), and none when
        Mask hot pixels is off (``active`` False)."""
        if self.dead and points is not None and points.operation == "difference":
            return replace(self, dead=False)
        return self

    def evidence(self, *, floor: float = 0.0, invalid=None) -> HotPixelEvidence:
        """A scan's evidence; ``invalid`` names the pixels its Run leaves out (the calibrated detector's gaps)."""
        return HotPixelEvidence(self.hot_cutoff, dead=self.dead, unchanged_frames=self.unchanged_frames, floor=floor,
                                invalid=invalid)


#: CALIBRATION-HOT-PIXELS-1229: what the calibration window leaves out of its calibrant scan's automatic refinement and
#: Stitch preview (the maintainer, 2026-12-05: "Preview and refinement"): Stitch's defaults.
CALIBRATION_BAD_PIXELS = BadPixelPolicy(DEFAULT_HOT_PIXEL_CUTOFF, dead=True)


def first_frames_mask(policy: BadPixelPolicy, frames, *, invalid=None) -> np.ndarray | None:
    """``policy``'s mask from a scan's first Unchanged ``frames`` (an iterable of 2-D arrays, read lazily: no more are
    taken), or None when it masks none: a scan's pixels found once, as RSM and Stitch find them. ``invalid`` is the
    evidence's (the calibrated detector's gaps). An inactive policy reads no frame."""
    if not policy.active:
        return None
    evidence = policy.evidence(invalid=invalid)
    for frame in islice(frames, policy.unchanged_frames):
        evidence.add(frame)
    mask = evidence.mask()
    return mask if mask is not None and mask.any() else None


__all__ = [
    "BadPixelPolicy", "CALIBRATION_BAD_PIXELS", "DEAD_PIXEL_NEIGHBOUR_COUNTS", "DEFAULT_HOT_PIXEL_CUTOFF",
    "DEFAULT_UNCHANGED_FRAMES", "HOT_PIXEL_ADD_BYTES", "HOT_PIXEL_RULE", "HOT_PIXEL_STATE_BYTES", "HotPixelEvidence",
    "MIN_UNCHANGED_FRAMES", "first_frames_mask",
    "hot_pixel_mask",
    "isolated_hot_pixels",
]
