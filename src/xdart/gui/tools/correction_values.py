"""One Corrections row group for Stitch and RSM, in their Advanced dialogs (G8c unit 4c): Solid angle,
Polarization, Dark, Flat field, Flat cutoff, and HOT-PIXEL-MASK-1229's Mask hot pixels with its cutoff, Mask dead
pixels and Unchanged frames.

Qt-free, as ``normalization_values``: each page lays the rows out with its own row builder under its own path
(``("Stitch", key)``, ``("RSM", key)``) and parses them into its own plan; their labels, defaults, choices and tips
are declared here once. Both pages' dark and flat pass Int's admission (``stitch_native.capture_detector_image``);
a blank Polarization is none, a blank Flat cutoff Int's 10 %. Mask hot pixels and Mask dead pixels are on by default
(the maintainer, 2026-12-03 and 2026-12-04), the cutoff RSM's All-frame hot 100 and Unchanged frames 10;
``bad_pixel_values`` parses the four rows for either page.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from xrd_tools.corrections.hot_pixels import MIN_UNCHANGED_FRAMES

#: The group's keys, in their rows' order (each page prefixes its own path).
CORRECTION_KEYS = ("solid_angle", "polarization", "dark_path", "flat_path", "flat_cutoff", "hot_pixels", "hot_cutoff",
                   "dead_pixels", "unchanged_frames")
LABELS = {"solid_angle": "Solid angle", "polarization": "Polarization", "dark_path": "Dark",
          "flat_path": "Flat field", "flat_cutoff": "Flat cutoff (% of median)", "hot_pixels": "Mask hot pixels",
          "hot_cutoff": "Hot-pixel cutoff", "dead_pixels": "Mask dead pixels", "unchanged_frames": "Unchanged frames"}
#: Solid angle and polarization on (Stitch's, and RSM's decision 5), the flat cutoff Int's 10 % of the median, hot
#: pixels masked above 100 counts and dead pixels masked, both found from each scan's first ten frames.
DEFAULTS = {"solid_angle": "On", "polarization": "0.99", "dark_path": "", "flat_path": "", "flat_cutoff": "10",
            "hot_pixels": "On", "hot_cutoff": "100", "dead_pixels": "On", "unchanged_frames": "10"}
SOLID_ANGLE_CHOICES = ("On", "Off")
#: The rows that are a choice, and theirs.
CHOICES = {"solid_angle": SOLID_ANGLE_CHOICES, "hot_pixels": ("On", "Off"), "dead_pixels": ("On", "Off")}
#: The rows that browse for a correction image.
IMAGE_KEYS = ("dark_path", "flat_path")
TIPS = {
    "solid_angle": "Each pixel's solid angle, as pyFAI's: on by default.",
    "polarization": "Polarization factor from -1 to 1; leave blank for none.",
    "dark_path": "A dark image subtracted from every frame (Int's dark check admits it).",
    "flat_path": "A flat field dividing every frame (Int's flat check admits it).",
    "flat_cutoff": (
        "Flat pixels below this share of the flat's median are treated as dead and masked. Raise it to mask a "
        "region shadowed in the flat; lower it to keep weak but working pixels. 0 masks only zero, negative and "
        "non-finite pixels."),
    "hot_pixels": (
        "Masks a stuck or hot detector pixel in each scan: one above the Hot-pixel cutoff and more than ten times "
        "brighter than every neighbour in at least 90 % of the scan's first Unchanged frames, or exactly unchanged "
        "and above the cutoff in all of them. Each scan's pixels are found once, from those frames, and masked in "
        "all of its frames; a shorter scan is checked on all of its frames, by the first test alone. Live masks a "
        "scan once it has the Unchanged frames. On by default."),
    "hot_cutoff": "The counts a hot pixel must exceed, before normalization. 100 by default.",
    "dead_pixels": (
        "Masks a dead detector pixel in each scan: one that reads 0 in all of the scan's first Unchanged frames "
        "while each of its eight neighbours totals at least 20 counts over them. A shorter scan masks none, and so "
        "does a scan of grouped Difference points (Image 2 - Image 1 reads 0 wherever both images read the same). "
        "On by default."),
    "unchanged_frames": (
        "How many of each scan's first frames its hot and dead pixels are found from: at least 5, 10 by default. "
        "Fewer frames repeat a value by chance, so the unchanged and dead tests need this many."),
}
#: The Unchanged frames when neither mask is on (then never read).
_FRAMES = int(DEFAULTS["unchanged_frames"])


@dataclass(frozen=True, slots=True)
class CorrectionRow:
    """One row as a page builds it: a combo when it has choices, a file row when it browses."""

    key: str
    label: str
    value: str
    choices: tuple[str, ...] = ()
    browse: bool = False
    tip: str = ""


def correction_rows(notes: Mapping[str, str] | None = None) -> tuple[CorrectionRow, ...]:
    """The group's rows in order; ``notes`` adds a page's own sentence to a row's tip (Stitch's stacked arm)."""
    notes = dict(notes or {})
    unknown = sorted(set(notes) - set(CORRECTION_KEYS))
    if unknown:
        raise KeyError(f"no Corrections row {', '.join(unknown)}")
    return tuple(
        CorrectionRow(key, LABELS[key], DEFAULTS[key], CHOICES.get(key, ()),
                      key in IMAGE_KEYS, " ".join(text for text in (TIPS[key], notes.get(key, "")) if text))
        for key in CORRECTION_KEYS)


def hot_pixel_cutoff(mask, cutoff) -> float | None:
    """The hot-pixel cutoff the two rows ask for, or None when Mask hot pixels is Off; ValueError names a bad
    cutoff."""
    if mask != "On":
        return None
    try:
        value = float(str(cutoff).strip())
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Hot-pixel cutoff must be a positive number")
    return value


def bad_pixel_values(hot, cutoff, dead, frames) -> tuple[float | None, bool, int]:
    """What the four rows ask for, as both pages' forms take it: the hot-pixel cutoff (None when Mask hot pixels is
    Off), Mask dead pixels, and the Unchanged frames (read only when either mask is on); ValueError names a bad entry."""
    hot_cutoff = hot_pixel_cutoff(hot, cutoff)
    masked = dead == "On"
    if hot_cutoff is None and not masked:
        return None, False, _FRAMES
    try:
        count = int(str(frames).strip())
    except ValueError:
        count = 0
    if count < MIN_UNCHANGED_FRAMES:
        raise ValueError(f"Unchanged frames must be a whole number, at least {MIN_UNCHANGED_FRAMES}")
    return hot_cutoff, masked, count


def hot_pixel_text(pixels) -> str:
    """How many (x, y) pixels were masked, and up to five of them, as Stitch's page and the calibration window say
    them: ``(1): x 23, y 44``."""
    shown = ", ".join(f"x {x}, y {y}" for x, y in pixels[:5])
    return f"({len(pixels)}): {shown}" + (" …" if len(pixels) > 5 else "")


def row_column_pixel_text(pixels) -> str:
    """``hot_pixel_text`` for [row, column] pairs, the order the saved records and Stitch's table keep: named x, y
    and sorted, as Stitch's page names them."""
    return hot_pixel_text(sorted((int(column), int(row)) for row, column in pixels))


__all__ = [
    "CHOICES", "CORRECTION_KEYS", "CorrectionRow", "DEFAULTS", "IMAGE_KEYS", "LABELS", "SOLID_ANGLE_CHOICES", "TIPS",
    "bad_pixel_values", "correction_rows", "hot_pixel_cutoff", "hot_pixel_text", "row_column_pixel_text",
]
