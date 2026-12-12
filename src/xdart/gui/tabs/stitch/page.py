"""Native Stitch workspace over the existing finite operation owner.

Source admission, calibration, raw reads and publication stay with their shared
headless owners. This page queues their exact prepared requests and presents
the resulting curves and original contributing frames.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import functools
import json
import logging
import math
import time

import re

import numpy as np

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.analysis.fit_scope import RULE, fit_all_words
from xdart.gui.pages.handle import AppMenuHosts, PageHandle, RunBarWriteMode
from xdart.gui.pages.operation_owner import OperationTerminalStatus
from xdart.gui.pages.values import (
    ActionAccepted, ActionCompleted, ActionRefused, PageCleanup,
    RSM_TOOL_KEY, SCATTERING_PAGE_KEY, STITCH_TOOL_KEY,
)
from xdart.gui.tools.stitch_owner import (
    StitchOwnerAction, StitchOwnerFinalization, StitchOwnerOutcomeKind,
    StitchToolOwner,
)
from xdart.gui.tools import normalization_values as normalization
from xdart.gui.tools.correction_values import bad_pixel_values, correction_rows, hot_pixel_text
from xdart.gui.tools.page_settings import PageSettings
from xdart.gui.tools.stitch_values import StitchFrameSelector, StitchToolForm
from xdart.gui.widgets.controls_panel import (
    PROCESSING_ROW_GAP, PROCESSING_ROW_LABEL_WIDTH, ControlsPanel, FormRow, PillRow, RangeRow, SubsectionCard,
)
from xdart.gui.widgets.camera_editor import CAMERA_LABELS
from xdart.gui.widgets.read_only_text import ReadOnlyTextWindow
from xdart.gui.widgets.latest_request import LatestRequestOwner
from xdart.gui.widgets.run_controls import RunControlsBar
from xdart.gui.widgets.live_scan_watcher import LiveScanWatcher
from xdart.gui.widgets.live_preview import LivePreviewOwner
from xrd_tools.analysis.live_scans import LiveScanObserver
from xdart.gui.widgets.scientific_plot import scaled_intensity_label
from xdart.gui.tabs.scattering.advanced_editor import AdvancedDialog
from xdart.gui.tabs.scattering.controls_editing import processed_data_folder, save_path_follows_project
from xdart.gui.tabs.scattering.point_images_editor import PointImagesSettings
from xdart.gui.tabs.scattering.shell_projection import ScientificPreferences
from xdart.gui.tabs.scattering.shell_widgets import foldable
from xdart.gui.tabs.scattering.workspace_shell import _HugWidthScrollArea
from xdart.gui.tabs.stitch.settings import STITCH_SETTINGS, apply_page_settings, page_settings
from xrd_tools.analysis.angular_support import AngularSupportPolicy, DEFAULT_RECORD_ANGULAR_SUPPORT
from xrd_tools.core.angular_support import AngularSupportProfile, SupportReason
from xrd_tools.analysis.module_transaction import MetadataColumnSelector, ModuleDisposition
from xrd_tools.analysis.stitch_native import native_ceilings
from xrd_tools.analysis.stitch_operation import (
    StitchFoilNormalization, StitchGeometryKind, stitch_transmission_members)
from xrd_tools.corrections.normalization import transmission_phrase
from xrd_tools.core.geometry import ImageOrientation
from xrd_tools.core.geometry.stacked_arm import TURNED_DETECTOR_KEY
from xrd_tools.analysis.stitch_sources import StitchSourceSelection
from xrd_tools.integrate.stitch_conditioning import StitchConditioning
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, AnalysisArtifactPayload
from xrd_tools.session.readiness import (
    ControlAction, ControlActionSpec, ControlFieldKind, ControlFormField, SectionId,
)
from xrd_tools.sources.selection import (
    DATA_FORMAT_LABELS, DATA_FORMAT_PURPOSE, DATA_FORMATS, DEFAULT_DATA_FORMAT, INPUT_MODE_LABELS,
    INPUT_MODE_PURPOSE as _INPUT_MODE_TIP, INPUT_MODES, page_source_kind,
)
from xdart.gui.tabs.scattering.controls_inventory import (
    GI_CORRECTIONS_SUMMARY, GI_1D_AXES, GI_ENABLED, GI_MOTOR, GI_ORIENTATION, GI_THETA, INT_1D_AXIS, INT_1D_AZIM_AUTO, INT_1D_AZIM_HIGH,
    INT_1D_AZIM_LOW, INT_1D_POINTS, INT_1D_RADIAL_AUTO,
    MASK_FILE, PONI_FILE, RECORD_ANGULAR_SUPPORT,
    INT_1D_RADIAL_HIGH, INT_1D_RADIAL_LOW, INT_2D_AXIS, INT_2D_AZIM_AUTO, INT_2D_AZIM_HIGH, INT_2D_AZIM_LOW,
    INT_2D_AZIM_POINTS, INT_2D_RADIAL_AUTO, INT_2D_RADIAL_HIGH, INT_2D_RADIAL_LOW, INT_2D_RADIAL_POINTS,
    SOURCE_DIRECTORY, SOURCE_FILTER, SOURCE_RECURSIVE, STANDARD_1D_AXES, STANDARD_2D_AXES,
    THRESHOLD_ENABLED, THRESHOLD_MAX, THRESHOLD_MIN,
)
from xrd_tools.session.threshold_editing import (
    auto_ceiling_hint,
    ThresholdEditRefusal, ThresholdState, threshold_transition,
)

_FRAME_CHECKS = {"Exclude empty frames": "empty", "Exclude empty and partial frames": "partial",
                 "Keep all frames": "none"}
_SAMPLE_POSITIONS = {"As calibrated": "calibrated", "On rotation axis": "rotation_axis"}
#: A GI result's cut: its plot-axis key (Int's) and axis label and unit.
_CUT_AXES = {"q_ip": ("Qᵢₚ", "Å⁻¹"), "q_oop": ("Qₒₒₚ", "Å⁻¹")}
#: what a result not drawn cannot give Fit all (FIT-ALL-SELECTION-1230: "results not in the overlay are skipped with
#: a reason")
_FIT_ALL_SKIPS = ("With a slice or a display background on, a result not drawn in the Overlay is skipped, and the run "
                  "names it.")
#: the Peak Fitting tool's tip when it can open, and each fit window's own sentence after Fit all's words
_PEAK_FIT_TOOL_TIP = "Fit the current linear trace. {rule} " + _FIT_ALL_SKIPS
_FIT_ALL_DETAIL = {
    "peak": "Each result is fitted with these settings; the trend follows its values against the result order, a "
            "scan column or a typed value. " + _FIT_ALL_SKIPS,
    "phase": "Each result is fitted with these settings; the trend follows fractions and lattice against the result "
             "order or a scan column. " + _FIT_ALL_SKIPS,
}
#: The Axis choices: Q and 2θ, and in Grazing the GI cuts (named as Int's GI axes). A GI axis writes
#: I(q) and both cuts, which one pass gives (maintainer, 2026-09-29: "it will be good to save both by
#: default along with I(q)"); the choice is the cut a result opens on.
_STANDARD_AXES = tuple(label for label in STANDARD_1D_AXES if label != "χ (°)")  # Stitch makes no I(χ)
#: Grazing's Axis, Int's GI axes a Stitch makes: every Grazing Stitch writes I(q) and both cuts; the choice
#: is the one a result opens on.
_GI_AXES = {label: GI_1D_AXES[label] for label in ("Q", "Qip", "Qoop")}
#: The 2-D Axis, as Int's: Standard's Q-χ and 2θ-χ bin the map in Q or 2θ; a Grazing Stitch 2D writes
#: the (χ, q) and q_ip-q_oop maps, and the choice is the one a result opens on.
_STANDARD_MAP_AXES = tuple(STANDARD_2D_AXES)
_GI_MAP_AXES = ("Qip-Qoop", "Q-χ")
#: Axis names settings saved before Stitch took Int's GI names.
_LEGACY_AXES = {"Qip (Å⁻¹)": "Qip", "Qoop (Å⁻¹)": "Qoop"}
#: What Cores do on this page: each worker holds its frame's arrays (Codex terminal review); on the
#: xrayutilities backend its own work stays on one thread and the workers bin the frames (PERF-STITCH-3)
_CORES_TIP = "Frames stitched at once; each needs its frame's arrays in memory, so fewer use less"
#: The Processing fields, in their rows' order: (group, key, path, default). Int's paths take Int's
#: labels, rules and rows (``project_control_fields``, ``ControlsPanel.render_processing_rows``); Stitch's
#: own are its GI ranges and Monitor.
_PROCESSING = (
    ("1-D", "unit", INT_1D_AXIS, "Q (Å⁻¹)"),
    ("1-D", "npt_1d", INT_1D_POINTS, "1500"),
    ("1-D", "radial_auto", INT_1D_RADIAL_AUTO, True),
    ("1-D", "q_min", INT_1D_RADIAL_LOW, 0.0),
    ("1-D", "q_max", INT_1D_RADIAL_HIGH, 6.2),
    ("1-D", "chi1d_auto", INT_1D_AZIM_AUTO, True),
    ("1-D", "chi1d_min", INT_1D_AZIM_LOW, -180.0),
    ("1-D", "chi1d_max", INT_1D_AZIM_HIGH, 180.0),
    ("1-D", "gi_ip_auto", ("Stitch", "gi_ip_auto"), True),
    ("1-D", "gi_ip_min", ("Stitch", "gi_ip_low"), -2.0),
    ("1-D", "gi_ip_max", ("Stitch", "gi_ip_high"), 2.0),
    ("1-D", "gi_oop_auto", ("Stitch", "gi_oop_auto"), True),
    ("1-D", "gi_oop_min", ("Stitch", "gi_oop_low"), 0.0),
    ("1-D", "gi_oop_max", ("Stitch", "gi_oop_high"), 1.0),
    # Int's “Record angular coverage” toggle, its pill and tooltip (COVERAGE-SUPPORT-20261013 decision 6)
    ("1-D", "record_angular_support", RECORD_ANGULAR_SUPPORT, DEFAULT_RECORD_ANGULAR_SUPPORT),
    ("2-D", "map_axis", INT_2D_AXIS, "Q-χ"),
    ("2-D", "npt_rad_2d", INT_2D_RADIAL_POINTS, "1000"),
    ("2-D", "npt_azim_2d", INT_2D_AZIM_POINTS, "360"),
    ("2-D", "map_auto", INT_2D_RADIAL_AUTO, True),
    ("2-D", "map_min", INT_2D_RADIAL_LOW, 0.0),
    ("2-D", "map_max", INT_2D_RADIAL_HIGH, 6.2),
    ("2-D", "chi_auto", INT_2D_AZIM_AUTO, True),
    ("2-D", "chi_min", INT_2D_AZIM_LOW, -180.0),
    ("2-D", "chi_max", INT_2D_AZIM_HIGH, 180.0),
    ("Conditioning", "threshold_enabled", THRESHOLD_ENABLED, True),
    ("Conditioning", "threshold_min", THRESHOLD_MIN, 0.0),
    ("Conditioning", "threshold", THRESHOLD_MAX, None),
    # one Normalization group, RSM's too (``normalization_values``; decision 4's four choices)
    ("Conditioning", "normalization", ("Stitch", "normalization"), normalization.NONE),
    ("Conditioning", "monitor", ("Stitch", "monitor"), "None"),
    ("Conditioning", "foil_column", ("Stitch", "foil_column"), normalization.DEFAULT_FOIL_COLUMN),
    ("Conditioning", "exposure_column", ("Stitch", "exposure_column"), normalization.DEFAULT_EXPOSURE_COLUMN),
    ("Conditioning", "foil_lengths", ("Stitch", "foil_lengths"), normalization.DEFAULT_FOIL_LENGTHS),
)
#: A GI range's label: (the rows' label, what it bins and windows).
_GI_RANGES = {"gi_ip": ("Qip (Å⁻¹)", "Bins I(Qip) (Auto: the data's span) and is I(Qoop)'s window (Auto: every "
                                     "pixel); a Stitch 2D's q_ip-q_oop map spans both."),
              "gi_oop": ("Qoop (Å⁻¹)", "Bins I(Qoop) (Auto: the data's span) and is I(Qip)'s window (Auto: every "
                                       "pixel); a Stitch 2D's q_ip-q_oop map spans both.")}
#: Stitch's own sentence on the shared Corrections rows' tips (``correction_values``).
_CORRECTION_NOTES = {"solid_angle": "Keep on for a stacked-arm calibration with a sample offset: its frames sit "
                                    "at different distances."}


_LOG = logging.getLogger(__name__)
_PAIR_SEPARATOR = re.compile(r"[,;\n]+")


def _parse_pairs(text):
    """``name=value`` entries separated by commas, semicolons or lines, sorted."""
    pairs = []
    for token in _PAIR_SEPARATOR.split(str(text)):
        token = token.strip()
        if not token:
            continue
        left, separator, right = token.partition("=")
        if not separator or not left.strip() or not right.strip():
            raise ValueError("mapping entries must use name=value")
        pairs.append((left.strip(), right.strip()))
    return tuple(sorted(pairs))


#: A position's motor defaults to its name without one of these (del_value → del).
_POSITION_SUFFIX = re.compile(r"(?:_angle|_value|_deg|_pos|_position)$", re.IGNORECASE)


def _goniometer_record(path):
    """A pyFAI goniometer JSON with valid position names, or None when it cannot be read."""
    try:
        file = Path(str(path or "").strip())
        state = file.stat()
        if file.suffix.lower() != ".json" or state.st_size > 1 << 20:
            return None
        return _read_goniometer(str(file), state.st_mtime_ns, state.st_size)
    except OSError:
        return None


def _calibration_detector(path):
    """The calibration's detector (pyFAI's name), for decision 39's documented counter limit: a pyFAI
    goniometer JSON's, else an xrayutilities calibration's; None when unknown (read through the
    stat-keyed cache the readiness line uses)."""
    record = _goniometer_record(path)
    if record is None:
        record = _xu_calibration_record(path)
        detector = record.get("detector") if record is not None else None
        name = detector.get("detector_factory_name") if isinstance(detector, dict) else None
    else:  # a quarter-turned model is named beside pyFAI's generic detector (AUD-9 stage 2b item 8)
        turned = record.get(TURNED_DETECTOR_KEY)
        name = turned.get("detector") if isinstance(turned, dict) else record.get("detector")
    return name if isinstance(name, str) and name.strip() else None


def _xu_calibration_record(path):
    try:
        file = Path(str(path or "").strip())
        state = file.stat()
        if file.suffix.lower() != ".json" or state.st_size > 1 << 20:
            return None
        return _read_json(str(file), state.st_mtime_ns, state.st_size)
    except OSError:
        return None


@functools.lru_cache(maxsize=4)
def _read_json(path, _mtime_ns, _size):
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


@functools.lru_cache(maxsize=8)
def _container_ceiling(path, _state):
    """A NeXus container's (recorded saturation, data type), from its header alone; None unread."""
    from xrd_tools.io.image import read_detector_image_layout
    try:
        layout = read_detector_image_layout(path)
    except Exception:  # noqa: BLE001 - an unreadable container shows no hint
        return None
    return layout.saturation, layout.dtype


@functools.lru_cache(maxsize=4)
def _read_goniometer(path, _mtime_ns, _size):  # the readiness line asks on every edit
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        names = record["trans_function"]["pos_names"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if type(names) is not list or not names or any(type(name) is not str or not name.strip()
                                                   for name in names):
        return None
    return record


@functools.lru_cache(maxsize=8)
def _bound_arm(path, _mtime_ns, _size, bindings):
    """The detector circles a goniometer JSON moves and holds, as bound to the scan's
    motors: ("ok", moving, holds) or ("unknown", why)."""
    from xrd_tools.session.instrument import calibration_arm
    try:
        return ("ok", *calibration_arm(_read_goniometer(path, _mtime_ns, _size), dict(bindings)))
    except ValueError as error:
        return ("unknown", str(error))


@functools.lru_cache(maxsize=8)
def _spec_motor_names(path, _state, scan):
    """The real motors a SPEC scan records (its ``#O`` motors, the scanned one among them; no
    counters) from its header alone, or None when the scan cannot be read. ``scan`` None: the
    file's first. The only source read the page makes: on a committed source or scan edit (Codex
    audit G-F2; Preview decides everything else on the worker)."""
    from xrd_tools.io.spec import read_spec_scan_motor_names
    try:
        return read_spec_scan_motor_names(path, scan)
    except (OSError, ValueError, KeyError, IndexError):
        return None


#: Monitor lists every counter a scan records but what is clearly no monitor (maintainer, 2026-09-30:
#: "all the metadata columns that could be beam monitors of any kind listed (i0, i1, mon, monitor, bs,
#: beamstop, pd, photod, etc). if in doubt, list it"): the likely monitors first, in the file's order.
#: The whole-number rows (FormRow kind "int"): (minimum, maximum, blank allowed), as the form and plan bound them
#: (a refused text is kept as typed and named by Source's readiness, never reverted).
_INTEGER_FIELDS = {
    "detector_rows": (1, None, False), "detector_cols": (1, None, False),
    "raw_header_skip": (0, 1 << 30, False),
    "frame_start": (0, None, False), "frame_stop": (0, None, True), "frame_step": (1, None, False),
    "max_frame_mib": (1, 4096, False),
}


#: Signed-axis values stay in settings; the shared mounting captions are shown in the GUI.
CAMERAS = tuple(CAMERA_LABELS)


def camera_text(orientation, *, frame=None) -> str:
    """The camera ("rows, columns") whose images Stitch turns and mirrors by ``orientation``."""
    from xrd_tools.core.geometry.camera import stitch_camera
    camera = stitch_camera(orientation) if frame is None else stitch_camera(orientation, frame=frame)
    return f"{camera.rows}, {camera.columns}"


def _camera_field(field, value):
    """The camera field showing ``value``: a value no camera is (an invalid xrayutilities file's blank) stays shown."""
    return replace(field, value=value, choices=CAMERAS + (() if value in CAMERAS else (str(value),)))


def camera_orientation(text) -> ImageOrientation:
    """The turn and mirror bringing a camera's ("rows, columns") images into Stitch's frame."""
    from xrd_tools.core.geometry.camera import DetectorCamera, stitch_orientation
    parts = tuple(part.strip() for part in str(text or "").split(","))
    if len(parts) != 2:
        raise ValueError("choose the detector camera (Advanced): its rows' and columns' directions, e.g. x+, z-")
    return stitch_orientation(DetectorCamera(*parts))


#: The frames-per-scan tooltip's most lines; a longer selection's (Stitch All over a long file) ends "… N more".
_FRAME_TIP_LINES = 40


_UNREAD_CALIBRATION = object()


def _calibration_setup_job(request, _cancel=None, _progress=None):
    from xrd_tools.integrate.calibration_setup import read_calibration_setup

    if request is None:
        return None
    path, project, purpose = request
    if not path.is_file():
        return None
    return read_calibration_setup(path, project, purpose=purpose)


def _source_admission_job(request, _cancel, _progress):
    """The existing strict source binding, without image pixels, off the GUI thread."""
    from xrd_tools.analysis.stitch_sources import resolve_stitch_sources
    selection, options, _states = request
    # the Run's inventory: a typed group that cannot be lowered whole is recorded, not raised (SKIP-REFUSED-SCANS-1224)
    return resolve_stitch_sources(selection, dict(options), collect_refusals=True)


def _plan_stitch_job(request, cancel, progress):
    """A Run's or Preview's outputs, planned off the GUI thread before any is prepared (``plan_stitch_tool``,
    SKIP-REFUSED-SCANS-1224): the source search's names (the page's own search reused while current) and what every
    output shares. Each output is then checked, and on Run run, at its own turn."""
    from xrd_tools.analysis.stitch_values import plan_stitch_tool
    form, resolution, _then = request
    return plan_stitch_tool(form, resolution=resolution, cancelled=cancel.is_set,
                            progress=lambda done, total: progress("search", done, total))


#: Preflight refusals of what every output shares (the Project, the Save Path's folder, the calibration and its
#: runtime): each later output would be refused the same way, so a Run's queue stops there. The plan checks these
#: once before any output; every other refusal names its own output, which is skipped and named while the queue
#: goes on (the maintainer, 2026-12-01). Exact codes, never prefixes.
_SHARED_REFUSALS = frozenset({
    "PROJECT_UNAVAILABLE", "OUTPUT_PARENT_UNAVAILABLE", "CALIBRATION_BINDING_CHANGED", "GEOMETRY_IDENTITY_MISMATCH",
    # Run revalidates the shared receipts after preflight. A failed re-read can precede the identity comparison.
    "CALIBRATION_SETUP_INVALID", "GEOMETRY_UNAVAILABLE", "GEOMETRY_SYMLINK_REFUSED", "GEOMETRY_HASH_MISMATCH",
    "GEOMETRY_PARSE_FAILED", "GEOMETRY_BYTE_LIMIT_EXCEEDED", "GEOMETRY_CAMERA_MISMATCH", "GEOMETRY_MOTOR_MAPPING_MISMATCH",
    "XU_CALIBRATION_IDENTITY_MISMATCH", "XU_CALIBRATION_UNAVAILABLE", "XU_CALIBRATION_SYMLINK_REFUSED",
    "XU_CALIBRATION_NOT_REGULAR", "XU_CALIBRATION_PROJECT_INVALID", "XU_CALIBRATION_OUTSIDE_PROJECT",
    "XU_CALIBRATION_PARSE_FAILED", "XU_CALIBRATION_NOT_CANONICAL", "XU_CALIBRATION_SCHEMA_UNSUPPORTED",
    "XU_CALIBRATION_MIGRATION_REQUIRED",
    "MASK_IDENTITY_MISMATCH", "MASK_UNAVAILABLE", "MASK_SYMLINK_REFUSED", "MASK_SIZE_UNSUPPORTED",
    "DARK_IDENTITY_MISMATCH", "DARK_UNAVAILABLE", "DARK_SYMLINK_REFUSED", "DARK_SIZE_UNSUPPORTED",
    "DARK_FORMAT_UNSUPPORTED", "DARK_UNUSABLE",
    "FLAT_IDENTITY_MISMATCH", "FLAT_UNAVAILABLE", "FLAT_SYMLINK_REFUSED", "FLAT_SIZE_UNSUPPORTED",
    "FLAT_FORMAT_UNSUPPORTED", "FLAT_UNUSABLE",
    "XU_RUNTIME_CONFIG_RESTORE_FAILED", "XU_PLATFORM_UNVALIDATED", "XU_RUNTIME_UNSUPPORTED",
    # 1.2.25's: refraction held for every output, the GI calibration's setup or camera frame, the geometry changed
    "STITCH_GI_REFRACTION_HELD", "GI_CALIBRATION_SETUP_INVALID", "GI_CALIBRATION_PRE_FRAME", "GEOMETRY_REVISION_CHANGED",
})


def _file_states(*paths):
    """Each file's (mtime, size), or None when it is absent: a cache key that follows edits."""
    states = []
    for path in paths:
        try:
            state = Path(path).stat()
            states.append((state.st_mtime_ns, state.st_size))
        except OSError:
            states.append(None)
    return tuple(states)


@functools.lru_cache(maxsize=4)
def _xu_partner(path, project, _states):  # the readiness line asks on every edit
    """(the xrayutilities file Stitch reads for this pyFAI calibration, "") or ("", why none)."""
    from xrd_tools.integrate.stitch_calibration import xu_calibration_path
    try:
        return str(xu_calibration_path(path, project or None)), ""
    except ValueError as error:
        return "", str(error)


def _goniometer_positions(path) -> tuple[str, ...]:
    """The positions a pyFAI goniometer JSON declares, or () when it cannot be read."""
    record = _goniometer_record(path)
    return () if record is None else tuple(record["trans_function"]["pos_names"])


def _parse_references(text):
    return tuple((name, float(value)) for name, value in _parse_pairs(text))


def _choice(choices, value):
    return next(label for label, key in choices.items() if key == value)


def frame_screen_note(summary):
    """One status phrase for the frames the dropped-frame check excluded or flagged."""
    if not summary:
        return ""
    excluded, partial = list(summary["excluded"]), list(summary["partial"])
    flagged = [label for label in partial if label not in excluded]
    parts = []
    if excluded:
        parts.append(f"excluded dropped frames {', '.join(map(str, excluded))}")
    if flagged:
        parts.append(f"partial frames kept {', '.join(map(str, flagged))}")
    return " · ".join(parts)


def saved_frame_screen_note(records):
    """One status phrase for the frame check verdicts a saved result recorded."""
    if not records:
        return ""
    if any("screen" not in record for record in records):
        return "frame check not recorded"
    excluded = sum(record["excluded"] for record in records)
    partial = sum(record["screen"] == "partial" and not record["excluded"] for record in records)
    parts = []
    if excluded:
        parts.append(f"{excluded} dropped frame{'' if excluded == 1 else 's'} excluded")
    if partial:
        parts.append(f"{partial} partial frame{'' if partial == 1 else 's'} kept")
    return " · ".join(parts)


#: What a Stitch run is doing, by the operation's stage names.
_STAGE_TEXT = {"calibration": "Checking the calibration", "geometry": "Checking the geometry",
               "hot-pixels": "Masking hot pixels", "science": "Stitching", "projection": "Building the result",
               "publish": "Saving", "reload": "Checking the saved result"}


def _progress_text(stage, completed, total):
    """A run's progress in words. The operation counts steps, its frames plus four (the geometry,
    closing the stitch, saving, the check); its "science" stage reports 1 + the frames done. The
    "hot-pixels" pass before it reads only each scan's first Unchanged frames (HOT-PIXEL-MASK-1229),
    so, as RSM's mask pass, it names no frame count."""
    if stage == "science" and total > 4:
        return f"{_STAGE_TEXT[stage]} · frame {max(0, min(completed - 1, total - 4))} of {total - 4}"
    return f"{_STAGE_TEXT.get(stage, stage)}…"

#: The run bar's modes this page runs.
_STITCH_MODES = ("Stitch 1D", "Stitch 2D")


def _gi_motor(payload):
    """A GI result's incidence motor as its plan recorded it ("Manual" for a typed angle)."""
    gi = json.loads(payload.provenance_json).get("plan", {}).get("gi") or {}
    return str(gi.get("incidence_motor") or "Manual")


def _kind_name(payload):
    """A saved result's mode, as the run bar names it."""
    return ("Stitch 2D" if payload is not None and payload.kind is AnalysisArtifactKind.STITCH_2D
            else "Stitch 1D")


#: Recently shown results stay in memory within this many bytes, beside the shown ones (C12): about 55 Stitch 2D
#: results of 287 frames (4.65 MB each), far more Stitch 1D ones; least recently shown go first.
_RECENT_BYTES = 256 * 1024 * 1024

class StitchPage(QtWidgets.QWidget):
    """One retained page; one worker owns preview, science and strict reopen."""

    toolRequested = QtCore.Signal(str)
    #: (page key, processing mode): open that page in that mode (Codex audit G-F3)
    modeRequested = QtCore.Signal(str, str)

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self.setObjectName("stitchPage")
        self._services = services
        self._owner = StitchToolOwner()
        self._source_admission = None
        self._source_observer = LatestRequestOwner(_source_admission_job, self._source_admitted,
                                                  same=lambda a, b: a == b, parent=self)
        self._planner = LatestRequestOwner(_plan_stitch_job, self._planned, same=lambda a, b: a is b,
                                           progress=self._plan_progress, parent=self)
        self._setup_observer = LatestRequestOwner(_calibration_setup_job, self._calibration_setup_admitted,
                                                same=lambda a, b: a == b, parent=self)
        self._source_paths = ()
        self._source_shown = ""  # the source box's display of the selection ("3 files selected")
        self._paths_by_kind = {}
        self._range_rows = []
        self._range_keys = set()
        #: The toggles Int's composer lays out as pills (a PillRow), read and set by key as any row.
        self._pill_keys = set()
        #: The “Record angular coverage” policy frozen when Run is clicked, for each of its jobs.
        self._run_angular_support = None
        #: Each field's key by its path (Int's for the rows Int's composer builds).
        self._keys_by_path = {}
        self._threshold_state = ThresholdState()
        self._auto_threshold_max = None
        #: A Run's or Preview's planned outputs still to check (StitchPlannedOutput), each checked, and on Run
        #: run, at its own turn (SKIP-REFUSED-SCANS-1224); the one at its turn now; and what the queue has found
        self._queued_jobs = []
        self._job_output = None
        self._job_action = None
        self._job_form = None
        self._job_revision = None
        self._job_total = 0
        self._job_completed = 0
        self._job_failures = []
        self._job_refusals = []
        self._job_kept = []  # Append's up-to-date outputs, skipped
        self._pending_exports = []  # their XYE companions, written with the next run or reopen
        self._job_warnings = []
        self._job_ceilings = set()
        self._job_notes = []  # a committed output's finalization notes (XYE_EXPORT_FAILED, ...)
        self._preview_lines = []
        self._job_transmission = []  # each output's members as Preview checked or Run saved it (NORMALIZATION-TRANSM-1229)
        self._output_targets = ()  # each output's target, as the last Preview or Run checked them, in order
        self._plan_skipped = ()
        self._last_committed = None  # (target, status text) of the queue's latest saved output
        self._job_target = ""
        self._batch_started = None
        self._planning = None  # the plan request on the planner while a Run's or Preview's outputs are planned
        self._job_stopping = False  # Stop while an output is checked or run: nothing starts after it
        self._raw_revision = 0
        self._raw_request_revision = None
        self._raw_pending = False
        self._raw_frame_view = None
        self._calibration_dialog = None
        #: A released calibration window still closing (its ring worker returning): at most this one, retired on the
        #: authoring timer once CLEAN (_retire_calibration_dialog).
        self._calibration_retiring = None
        # Saved calibration-dialog inputs, applied when the dialog is created.
        self._calibration_settings = None
        self._calibration_setup = None
        self._calibration_problem = ""
        self._calibration_mask = None
        self._calibration_mask_overridden = False
        self._calibration_form_mask = None
        self._calibration_confirmed = None
        self._calibration_raw_initial = None
        self._native_calibration_draft = None
        self._calibration_xu = False
        self._setup_deferred = False
        self._setup_applying = False
        # (action, start directory) -> path for File ▸ Save/Load Settings; tests replace it.
        self._settings_path_chooser = self._choose_settings_path
        # File ▸ Save/Load Settings and the last session: the shared owner over Stitch's own part (.settings)
        self._saved_settings = PageSettings(self, STITCH_SETTINGS, document=page_settings,
                                            apply=apply_page_settings, busy=self._settings_busy,
                                            close=self.shutdown, snapshot=self._calibration_settings_snapshot,
                                            restore=self._restore_calibration_settings_snapshot)
        self._metadata_dialog = None
        self._metadata_plot_dialog = None
        self._metadata_request_dialog = None
        self._metadata_view_revision = None
        self._authoring_dialogs = []
        self._fields = {}
        self._rows = {}
        self._revision = 0
        self._prepared_revision = None
        # What the readiness line last asked the disk, reused while a value is typed (AUD-3R)
        self._drafting, self._disk_facts = False, None
        #: What follows the preflight: "preview" shows the plan, "run" continues into the jobs
        #: (Run prepares changed inputs itself), "stopped" does neither (Stop while preparing).
        self._after_prepare = None
        #: Skipped scans and warnings of the prepared plan, for the status line.
        self._prepared_notes = ""
        #: Int's readiness line: (summary, ready) from the section checks.
        self._readiness = ("", False)
        self._run_ready = False
        self._live_config = None
        self._live_reopen = None
        #: Older saved settings whose sources disagree on the Data format: why the user must choose it ("" none)
        self._format_choice = ""
        #: The source kind the Source rows and files last showed (a format edit swaps files only when it changes)
        self._source_kind_shown = None
        #: The committed SPEC selection and the frames its scans record (None: unknown), as Int's "N frames".
        self._frames = None
        self._action_revision = None
        self._view_revision = 0
        self._action_view_revision = None
        self._started = None
        self._closing = False
        #: The results in memory, by path: the shown ones (current, selected, holding a pin) and the most
        #: recently shown others within _RECENT_BYTES; the rest are listed by name and reloaded from their
        #: files when shown again (C12; a Stitch 2D of 287 frames holds 4.65 MB).
        self._payloads = {}
        #: Paths in the order they were last shown (the latest last), and each loaded result's bytes.
        self._recent, self._payload_bytes = [], {}
        #: Shown results not in memory, to reload in order, and the one reloading.
        self._reload_pending = []
        self._reloading = None
        self._open_completion = ("", True, "")
        self._diagnostic = "Intensity"
        #: One display key per result, created once: the view compares keys by identity.
        self._result_keys = {}
        #: The view's settings as Int keeps them: plot mode and axis, plot options, color map and log
        #: scale, and for a map its image axis, slice and pins.
        self._view = ScientificPreferences(share_axis=True)
        self._member_preferences = self._member_frame_view = self._member_key = None
        #: The last map projection shown (a pin takes its slice); None while a pattern shows.
        self._last_map_state = None
        # Only the shown linear traces, without a second hold on the map, for detached fit inputs.
        self._fit_projection = None
        self._fit_hosts = {}
        self._fit_context = None
        #: What a Run stitches: 'Stitch 1D' or 'Stitch 2D' (the run bar's modes).
        self._mode = "Stitch 1D"
        self._build_ui()
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._poll)
        self._authoring_timer = QtCore.QTimer(self)
        self._authoring_timer.setInterval(50)
        self._authoring_timer.timeout.connect(self._sync_actions)
        self._refresh_inputs_view()
        self._show_readiness()
        self._sync_actions()
        self._draw()  # the view takes Stitch's layout before the first result

    def _build_ui(self):
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(self.splitter)
        # Int's Data Browser (hard rule 14; Codex's Stitch/Int reuse audit R1): Stitch's File actions, Config and
        # Help for the host's menus, the Results (several selected for an overlay), each result's contributing
        # Frames, and Open… · Metadata · Raw image. Stitch publishes its results and frames to it and acts on
        # its commands, as the lists' own signals did.
        from xdart.gui.tabs.scattering.browser_view import BrowserProfile, BrowserView, ResultDirectoryBrowser
        from xdart.gui.tabs.scattering.tools_view import (PHASE_ANALYSIS_TOOLTIP, BrowserToolsColumn,
                                                            ToolsView)
        self.browser = BrowserView(profile=BrowserProfile(
            menus=(("File", ("Open Folder", "Open result…", "Integration workspace")), ("Config", ()), ("Help", ())),
            raw_resolution_menus=False, list_caption="Results", directory=True, frames=True,
            frames_caption="Frames", actions=("Open…", "Metadata", "Raw image"), date_sort=True, refresh=True,
            results=True, result_selection="extended", result_frames=True, nexpy_double_click=True,
        ))
        self.browser.commandRequested.connect(self._browser_command)
        self.browser.fitAllScopeChanged.connect(self._refresh_fit_words)
        self._listed = []  # the results listed, in the order they came
        self._result_browser = ResultDirectoryBrowser(self.browser, processing_mode=self._mode)
        self._result_browser.changed.connect(lambda: self._publish_results(self.browser.current_result()))
        self._result_browser.notice.connect(lambda text: self._status(text, ready=False))
        self.tools = ToolsView(page_tools=(
            ("peak_fit", "∧ Peak Fitting", _PEAK_FIT_TOOL_TIP.format(rule=RULE)),
            ("phase_analysis", "≈ Phase Analysis", PHASE_ANALYSIS_TOOLTIP + " Fit uses radial Intensity in Q or "
             f"2θ with its recorded wavelength. {RULE} {_FIT_ALL_SKIPS}"),
        ), external_viewers=False)
        self.tools.commandRequested.connect(self._view_command)
        self.splitter.addWidget(BrowserToolsColumn(self.browser, self.tools))

        # Int's scientific display, fed Stitch results: one pane for both pages, not a copy.
        from xdart.gui.tabs.scattering.scientific_view import ScientificView
        self.scientific = ScientificView()
        # A Stitch 1D shows in Int 1D's layout (Q or 2θ), a Stitch 2D in Int 2D's without the raw
        # detector pane (the map has no one detector image; the contributing frames open in the raw
        # popup). Stitch has no normalization channel or raw popup on this pane. Every plot mode Int has
        # (maintainer, 2026-09-30: Average/Sum/Waterfall "this should be straighforward"), and Int's display
        # background, Set BG ("would the plot only -set as background like in Int work here easily?": yes).
        self.scientific.set_hidden_tools("norm", "raw", "raw_pane")
        from xdart.gui.analysis.workflow_export import WorkflowExportActions
        self._workflow_export = WorkflowExportActions(self, capture=self._capture_run_workflow,
            source_root=lambda: str(self._value("project_root")), status=self._status)
        self._workflow_export.mount_help_menu(self.browser.menus["Help"])
        from xdart.gui.tabs.scattering.presentation_background import PresentationBackgroundOwner
        self._background = PresentationBackgroundOwner(capacity_bytes=536_870_912)
        self._background_context = None  # what the background was set on (_background_scope)
        self.scientific.commandRequested.connect(self._view_command)
        # a contributing frame opens in the view's own raw pop-up (Codex's Stitch/Int reuse audit R2)
        self.scientific.rawPopupClosed.connect(self._raw_closed)
        self.curve = self.scientific.curve
        self._install_diagnostic_option()
        self.splitter.addWidget(self.scientific)

        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.controls = ControlsPanel(experiment_title="Configuration", show_section_numbers=False)  # as Int's
        self.controls.experiment_card.title.setText("EXPERIMENT")
        self.controls.experiment_card.set_help_topic("calibration.multi-step")
        scroll = _HugWidthScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.controls)
        from xdart.gui.widgets.log_panel import mount_log_panel
        self.log_panel = mount_log_panel(scroll)  # Int's log under the controls, and its Show log row
        right_layout.addWidget(self.log_panel.column, 1)
        self._build_controls()
        self._source_changed()
        self._render_ranges()
        self.run_bar = RunControlsBar()
        # The same modes as Int: another one leaves for the integration workspace.
        from xdart.gui.tabs.scattering.run_mode_projection import (
            RUN_MODE_CHOICES, UNOWNED_RUN_MODE_REASONS,
        )
        # Int's Cores: the frames stitched at once, on either backend
        self.run_bar.apply_profile(modes=RUN_MODE_CHOICES, batch=False, cores=True, per_scan_live=True)
        self._live_watcher = LiveScanWatcher(self._dispatch_live, self._live_status, self._sync_actions, parent=self)
        self._live_preview = self._live_watcher.preview = LivePreviewOwner(
            self, self._live_watcher, foreground=lambda: self._owner.busy
            or self._owner.finalization is not StitchOwnerFinalization.NONE,
            present=self._present_live_preview, fallback=self._restore_live_result,
        )
        self._live_view_key = None
        self.run_bar.liveToggled.connect(lambda _checked: self._sync_actions())
        self.run_bar.set_unavailable_modes(UNOWNED_RUN_MODE_REASONS)
        self.run_bar.modeCombo.setCurrentText("Stitch 1D")
        self.run_bar.modeChanged.connect(self._mode_chosen)
        # Append skips an output already stitched with these settings; Replace stitches every one again
        # (maintainer, 2026-09-29: "skip if something has already been processed with the same
        # settings as before, else overwrite").
        self.run_bar.writeModeChanged.connect(self._write_mode_changed)
        self._write_mode_changed()
        self.run_bar.actionClicked.connect(self.begin_run)
        self.run_bar.stopClicked.connect(self.stop)
        right_layout.addWidget(self.run_bar)
        self.splitter.addWidget(right)
        # Int's columns (workspace_shell): the same proportions, so the two pages switch in place
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.setStretchFactor(2, 1)
        self.splitter.setSizes([289, 868, 323])

    def _control_action(self, action):
        """Int's action buttons on this page (``ControlsPanel.controlActionRequested``)."""
        if self._live_watcher.busy and action is not ControlAction.RETRY:
            return
        {ControlAction.CALIBRATE: self._calibrate, ControlAction.MAKE_MASK: self._make_mask,
         ControlAction.PREVIEW: self.begin_preview, ControlAction.RETRY: self._retry,
         ControlAction.ADVANCED_PROCESSING: self.advanced.show}.get(action, lambda: None)()

    def _write_mode_changed(self, _mode=None):
        self.run_bar.writeModeButton.setToolTip(
            "Append: skip each output already stitched from the same frames with the same settings, "
            "and stitch the rest" if self.run_bar.write_mode() == "Append" else
            "Replace: stitch every output again; each file is replaced once its new stitch is written")

    def _mode_chosen(self, mode):
        """Stitch 1D or 2D here; another mode leaves for its page (the host refuses while Stitch runs)."""
        if mode in _STITCH_MODES and self.select_mode(mode):
            return
        blocker = QtCore.QSignalBlocker(self.run_bar.modeCombo)
        self.run_bar.modeCombo.setCurrentText(self._mode)
        del blocker
        if mode in _STITCH_MODES or self._live_watcher.busy:
            self._status("Stitch is busy · change the mode once it is done", ready=False)
            return
        if mode == "RSM":
            self.toolRequested.emit(str(RSM_TOOL_KEY))
        else:  # the integration page, in the mode chosen here
            self.modeRequested.emit(str(SCATTERING_PAGE_KEY), str(mode))

    def select_mode(self, mode):
        """Stitch 1D or Stitch 2D (maintainer, 2026-09-29: a Stitch 2D shows as Int 2D does, without
        the raw pane): what a Run stitches, with Int 2D's rows for a map. Refused while Stitch is busy;
        returns whether the page took the mode."""
        if mode not in _STITCH_MODES or (mode != self._mode and self.active()):
            return False
        blocker = QtCore.QSignalBlocker(self.run_bar.modeCombo)
        self.run_bar.modeCombo.setCurrentText(mode)
        del blocker
        if mode != self._mode:
            self._mode = mode
            self.browser.set_filename_mode(mode)
            self._map_card.setVisible(mode == "Stitch 2D")
            self.advanced.setWindowTitle(f"Advanced — {mode}")
            self._edited()  # a prepared plan is another mode's; readiness checks this one
            self._draw()  # the mode's layout, as Int's follows its run-bar mode
        return True

    def _field(self, card, section, key, label, value="", *, choices=(), browse=False, choice_labels=None,
               path=None):
        field = self._new_field(section, key, label, value, choices=choices, browse=browse, path=path)
        row = FormRow(label=label, path=field.path, value=value, kind=field.kind.value,
                      choices=choices, browse=browse, minimum=field.minimum, maximum=field.maximum,
                      allow_blank=field.allow_blank, choice_labels=choice_labels)
        if card is not None:
            card.add_row(row)
        return self._bind(key, field, row)

    @staticmethod
    def _new_field(section, key, label, value="", *, choices=(), browse=False, path=None, choice_labels=None):
        """One of this page's fields; ``path`` Int's for a row Int's composer lays out."""
        kind = (ControlFieldKind.COMBO if choices else ControlFieldKind.BOOL if isinstance(value, bool)
                else ControlFieldKind.INT if key in _INTEGER_FIELDS else ControlFieldKind.LINE)
        if path is None:
            path = ("Project", "project_folder") if key == "project_root" else ("Stitch", key)
        minimum, maximum, allow_blank = _INTEGER_FIELDS.get(key, (None, None, False))
        return ControlFormField(section, label, path, value, kind, tuple(choices), browse,
                                minimum=minimum, maximum=maximum, allow_blank=allow_blank,
                                choice_labels=tuple((choice_labels or {}).items()))

    def _bind(self, key, field, row):
        """A row this page reads and edits by ``key``, built here or by Int's composer."""
        # The editor keeps the shared Controls object name, so Int's styling (one height
        # for every box) applies here too.
        row.editor.setProperty("stitchField", key)
        row.valueChanged.connect(self._edited)
        row.draftChanged.connect(self._draft_edited)
        row.browseRequested.connect(lambda _path, name=key: self._browse(name))
        self._fields[key], self._rows[key] = field, row
        self._keys_by_path[field.path] = key
        return row

    def _bind_pill(self, key, field, row):
        """A toggle Int's composer lays out as a pill (``PillRow``, with Int's tooltip): read and set by ``key``."""
        row.valueChanged.connect(self._edited)
        self._fields[key], self._rows[key] = field, row
        self._keys_by_path[field.path] = key
        self._pill_keys.add(key)
        return row

    def _tip(self, key, text):
        self._rows[key].set_purpose_tooltip(text)

    @staticmethod
    def _align_to_ranges(row):
        """As Int's Axis row: this box shares the range boxes' left edge."""
        row.label.setMinimumWidth(PROCESSING_ROW_LABEL_WIDTH)
        row.layout().setSpacing(PROCESSING_ROW_GAP)

    def _build_controls(self):
        project, experiment, source, processing = (
            self.controls.project_card, self.controls.experiment_card,
            self.controls.source_card, self.controls.processing_card,
        )
        self._field(project, SectionId.PROJECT, "project_root", "Folder", browse=True)
        self._rows["project_root"].valueChanged.connect(self._project_typed)
        self._rows["project_root"].valueChanged.connect(self._load_calibration_selection)
        self._field(project, SectionId.PROJECT, "output_path", "Save Path", browse=True)
        # One Data format for this page (LT-004; maintainer, October 14: Stitch and RSM each remember their own): the
        # Source rows and files, and the calibration window's calibrant and direct-beam sources, follow it
        self._field(project, SectionId.PROJECT, "data_format", "Data format", DEFAULT_DATA_FORMAT,
                    choices=DATA_FORMATS, choice_labels=DATA_FORMAT_LABELS, path=("Project", "data_format"))
        from xdart.gui.widgets.data_format_options import DataFormatOptions
        entry = self._field(None, SectionId.PROJECT, "nexus_entry", "Entry", path=("Project", "nexus_entry"))
        self.source_options = DataFormatOptions(self, entry)
        self._rows["data_format"].add_trailing_widget(self.source_options.button)
        self._rows["nexus_entry"].valueChanged.connect(self._data_format_changed)
        self._sync_format_tip()
        self._rows["data_format"].valueChanged.connect(self._data_format_changed)
        self._rows["data_format"].editor.activated.connect(self._data_format_chosen)
        # Int's EXPERIMENT rows, from its composer: Calibrate · Make Mask on top, the Detector subsection (the
        # calibration and mask), then Configuration (Grazing, below); every action button is Int's
        detector = {"geometry_path": self._new_field(SectionId.EXPERIMENT, "geometry_path", "Calibration",
                                                     browse=True, path=PONI_FILE),
                    "mask_path": self._new_field(SectionId.EXPERIMENT, "mask_path", "Mask File", browse=True,
                                                 path=MASK_FILE)}
        built = self.controls.render_experiment_rows(experiment, tuple(detector.values()), (
            ControlActionSpec(ControlAction.CALIBRATE, "Calibrate", SectionId.EXPERIMENT),
            ControlActionSpec(ControlAction.MAKE_MASK, "Make Mask", SectionId.EXPERIMENT)))
        for key, field in detector.items():
            self._bind(key, field, built[field.path])
        self._detector_card = self._rows["geometry_path"].parentWidget()
        while not isinstance(self._detector_card, SubsectionCard):
            self._detector_card = self._detector_card.parentWidget()
        self.calibrate_button, self.mask_button = built[ControlAction.CALIBRATE], built[ControlAction.MAKE_MASK]
        self.calibrate_button.setToolTip("Calibrate the detector arm from a calibrant scan: the pyFAI goniometer "
                                         "file and its xrayutilities file.")
        self.mask_button.setToolTip("Draw a detector mask on one of the scan's frames.")
        self.controls.controlActionRequested.connect(self._control_action)
        self._rows["geometry_path"].valueChanged.connect(self._load_calibration_selection)
        self._rows["mask_path"].valueChanged.connect(self._calibration_mask_edited)
        # Grazing incidence as Int sets it, in the Experiment section (maintainer, 2026-09-29):
        # Int's own rows, rebuilt from this page's values (_render_gi).
        # tilt_motor None: the default (chi, gonchi, else Manual) once the scan's motors are known
        self._gi = dict(enabled=False, motor=None, angle="0.1", orientation="2", tilt_motor=None, tilt_angle="0")
        self._gi_corrections_spec = None  # the GI corrections group's applied spec (GI-CORRECTIONS-1222 T1)
        self._gi_corrections_error = None  # an incomplete row's reason: Run waits for it (never a stale spec)
        self._gi_catalog = None
        self._gi_host = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self._gi_host).setContentsMargins(0, 0, 0, 0)
        experiment.add_row(self._gi_host)
        self.controls.fieldValueChanged.connect(self._gi_edited)
        # Int's Source rows, from its composer, grouped (LT-006, maintainer's layout, October 14): the Files/Folder
        # menu, the files or folder and (a folder only) Subdirs on one row, then the Filter as Int's Image Directory
        # (maintainer, 2026-09-30: "Directory mode should have subfolders option as well as filters like in Int
        # 2d"), Image Path, Image Stem, and Scans with its selection beside the menu. The Data format above makes
        # the source kind; every row is built once and a kind shows its own.
        fields = {
            "input_mode": self._new_field(SectionId.SOURCE, "input_mode", "SPEC File", "files", choices=INPUT_MODES,
                                          path=("Source", "input_mode"), choice_labels=INPUT_MODE_LABELS),
            "spec_path": self._new_field(SectionId.SOURCE, "spec_path", "SPEC File", browse=True,
                                         path=SOURCE_DIRECTORY),
            "subdirs": self._new_field(SectionId.SOURCE, "subdirs", "Subdirs", False, path=SOURCE_RECURSIVE),
            "name_filter": self._new_field(SectionId.SOURCE, "name_filter", "Filter", path=SOURCE_FILTER),
            "image_dir": self._new_field(SectionId.SOURCE, "image_dir", "Image Path", browse=True),
            # on the card, not in Advanced: a stem left from another dataset matches the wrong images
            "image_stem": self._new_field(SectionId.SOURCE, "image_stem", "Image Stem"),
            "scan_mode": self._new_field(SectionId.SOURCE, "scan_mode", "Scans", "Select Scans",
                                         choices=("Stitch All", "Select Scans"),
                                         choice_labels={"Stitch All": "All", "Select Scans": "Select"}),
            "scan": self._new_field(SectionId.SOURCE, "scan", "Selection", "1"),
        }
        rows = self.controls.render_source_rows(source, tuple(fields.values()), groups=(
            (fields["input_mode"].path, SOURCE_DIRECTORY, SOURCE_RECURSIVE),
            (fields["scan_mode"].path, fields["scan"].path)))
        for key, field in fields.items():
            self._bind(key, field, rows[field.path])
        self._tip("input_mode", _INPUT_MODE_TIP)
        self._tip("scan_mode", "All: every scan of the SPEC files, each its own output. Select: only the scans "
                               "typed beside it.")
        self._tip("subdirs", "Also the SPEC and NeXus files in the folder's subfolders.")
        self._tip("image_stem",
                  "The part of the image file names that identifies the scan; any prefix before it is "
                  "fine (b_thampy_R1C2_scan3_0000.raw has R1C2_scan3_). Blank: <SPEC name>_scan<N>_ for "
                  "each scan. {spec} and {scan} fill in the SPEC name and scan number.")
        self._tip("scan", "1,2,[2-5,8] produces three outputs. Brackets combine scans into one result.")
        self._rows["input_mode"].valueChanged.connect(self._source_changed)
        self._rows["scan_mode"].valueChanged.connect(self._source_changed)
        self._rows["spec_path"].valueChanged.connect(self._source_path_edited)
        self._rows["scan"].valueChanged.connect(self._source_committed)  # committed, not drafts
        # A calibration serves both backends (its xrayutilities file is saved beside it), so the
        # backend is a processing choice (maintainer, 2026-09-29).
        self._field(processing, SectionId.PROCESSING, "backend", "Backend",
                    "pyFAI MultiGeometry", choices=("pyFAI MultiGeometry", "xrayutilities histogram"))
        self._rows["backend"].setToolTip(
            "pyFAI MultiGeometry reads the Calibration's pyFAI file; xrayutilities histogram reads the "
            "xrayutilities file saved beside it (<name>.xu.json), or an xrayutilities calibration chosen "
            "directly.")
        self._rows["backend"].valueChanged.connect(self._backend_changed)
        # Int's Processing rows, from its composer (maintainer, 2026-09-30: "it still feels like the conventions
        # and rules that were implemented in int 2d for display etc are not being uniformly applied"): each
        # group's Axis with its Pts, a RangeRow per range and the Threshold, on Int's paths with Int's labels and
        # rules; Stitch's GI ranges and Monitor beside them. Built once: the mode shows the 2-D group (the map on
        # its own axis and ranges, as Int 2D's), Grazing the GI ranges.
        self._axis_q = self._map_q = True  # each radial range's unit: Q (every axis but 2θ, 2θ-χ)
        self._gi_axis = "Q"  # the Grazing axis last chosen: the one a loaded GI form opens on
        for _group, key, path, value in _PROCESSING:
            self._fields[key] = self._new_field(
                SectionId.PROCESSING, key, key, value, path=path,
                choices=(normalization.NORMALIZATION_CHOICES if key == "normalization"
                         else ("None",) if key in ("monitor", "foil_column", "exposure_column") else ()))
            if path[-1].endswith(("_auto", "_low", "_high")) or path[0] == "Mask":
                self._range_keys.add(key)
        fields = self._processing_fields()
        self._processing_cards = {}
        for name in ("1-D", "2-D", "Conditioning"):
            card = self._processing_cards[name] = SubsectionCard(name, accent="processing")
            processing.add_row(card)
            rows = self.controls.render_processing_rows(
                card, tuple(fields[key] for group, key, _path, _value in _PROCESSING if group == name))
            for group, key, path, _value in _PROCESSING:
                if group != name:
                    continue
                self._keys_by_path[path] = key
                row = rows[path]
                if key in self._range_keys:
                    if row not in self._range_rows:
                        row.valueChanged.connect(self._range_edited)
                        row.draftChanged.connect(self._edited)
                        self._range_rows.append(row)
                elif isinstance(row, PillRow):  # a toggle among Int's pills
                    self._bind_pill(key, fields[key], row)
                else:  # its projected field (a combo's kind and choices), which set_field applies
                    self._bind(key, fields[key], row)
        self._map_card = self._processing_cards["2-D"]
        range_row = {key: row for row in self._range_rows for path, key in self._keys_by_path.items()
                     if key in self._range_keys and path in (row._low_path, row._high_path)}
        self.radial_range, self.chi_range_1d, self.map_range, self.chi_range, self.threshold_range = (
            range_row[key] for key in ("q_min", "chi1d_min", "map_min", "chi_min", "threshold_min"))
        self._gi_rows = (range_row["gi_ip_min"], range_row["gi_oop_min"])
        for row, prefix in zip(self._gi_rows, _GI_RANGES):
            row.setToolTip(_GI_RANGES[prefix][1])
        self._tip("unit", "Grazing's Q, Qip and Qoop each write I(q) and both cuts (one pass gives both); the "
                          "result opens on the one chosen.")
        self._tip("map_axis", "The map's axes, as Int 2D's: Q-χ or 2θ-χ over the ranges below. Grazing writes "
                              "the (χ, q) map and the q_ip-q_oop map (over the Qip and Qoop ranges above); the "
                              "result opens on the one chosen.")
        self._tip("npt_rad_2d", "The map's radial points")
        self._tip("npt_azim_2d", "The map's χ points")
        self.map_range.setToolTip("The map's radial range (Auto: its frames' extent), its own as Int 2D's; "
                                  "I(q) beside it keeps the 1-D range.")
        self.chi_range.setToolTip("The map's χ range (Auto: its frames' extent). I(q) beside it takes the 1-D "
                                  "χ range, as a Stitch 1D.")
        self.chi_range_1d.setToolTip("I(q)'s χ window, as Int 1D's (Auto: every χ), in pyFAI's χ, which "
                                     "xrayutilities shares pixel for pixel. Grazing's cuts keep their Qip and "
                                     "Qoop windows; a Stitch 2D's map its own χ range.")
        for key in normalization.NORMALIZATION_KEYS:
            self._align_to_ranges(self._rows[key])
            self._tip(key, normalization.TIPS[key])
            self._rows[key].setVisible(fields[key].enabled)
        self._rows["normalization"].valueChanged.connect(self._normalization_edited)
        for key in ("unit", "map_axis"):
            self._rows[key].valueChanged.connect(self._processing_axis_changed)
        self._render_gi()
        self._map_card.setVisible(False)
        # Int's Advanced dialog, its groups the page's shared rows (Codex's reuse audits, 2026-10-01)
        self.advanced = AdvancedDialog(self, title="Advanced — Stitch 1D", object_name="stitchAdvancedDialog")
        recording = self.advanced.add_group("Integrate 1D", (self._rows["record_angular_support"],))
        recording.setToolTip("Recording options for the 1-D profiles written by Stitch 1D and Stitch 2D.")
        recording.title.setToolTip(recording.toolTip())
        self.point_images = PointImagesSettings()
        self.advanced.add_section(self.point_images)
        self.point_images.changed.connect(self._point_images_edited)
        advanced_card = self.advanced.add_group("Source and geometry")
        fields = (
            ("detector_rows", "Rows", "195"), ("detector_cols", "Columns", "1475"),
            ("raw_dtype", "Data type", "int32"), ("raw_header_skip", "Header bytes", "0"),
            ("source_motors", "Angle mapping", "del_angle=del, nu_angle=nu"),
            ("poni_references", "PONI reference", "del=0, nu=0"),
            ("camera", "Camera orientation", CAMERAS[0]),
            ("frame_start", "First frame", "0"), ("frame_stop", "Last frame", ""),
            ("frame_step", "Frame step", "1"), ("max_frame_mib", "Max frame MiB", "256"),
        )
        self._field(advanced_card, SectionId.EXPERIMENT, "geometry_kind", "Geometry",
                    "Goniometer JSON", choices=("Goniometer JSON", "PONI + offsets"))
        for key, label, value in fields:
            self._field(advanced_card, SectionId.SOURCE, key, label, value,
                        choices=CAMERAS if key == "camera" else (),
                        choice_labels=CAMERA_LABELS if key == "camera" else None)
        for key, which in (("detector_rows", "rows"), ("detector_cols", "columns")):
            self._tip(key, f"The stored images' {which} for headerless RAW frames. Follows the Calibration "
                           "and Camera orientation. Eiger and NeXus readers use their frames' own shape.")
        self._rows["camera"].editor.activated.connect(self._confirm_calibration_camera)
        self._camera_purpose = (
            "The detector's camera, as Calibrate ▸ 1 · Instrument ▸ Detector gives it: the lab directions the "
            "mounting looking downstream. Upright is stored rows x−, columns z+; rotation is clockwise, "
            "then horizontal flip reverses stored columns. Stitch converts every frame, its mask, dark and "
            "flat into the calibration's recorded frame (native pyFAI for new calibrations).")
        self._tip("camera", self._camera_purpose)
        self._field(advanced_card, SectionId.SOURCE, "output_family", "Result names")
        self._rows["output_family"].setToolTip(
            "Blank names are automatic: <file>-<scan> for one scan, and the scans listed for a "
            "combined result ([2-5,8] gives <file>-2-5_8). To override, enter one name, or names in "
            "output order separated by ; (a blank entry stays automatic). At most 80 characters; "
            "processing and frame selection keep the same name.")
        self._rows["geometry_kind"].valueChanged.connect(self._load_calibration_selection)
        self._rows["source_motors"].valueChanged.connect(self._mapping_edited)
        self._rows["source_motors"].setToolTip(
            "Which motor each calibration position reads. A position naming a circle (del_angle, "
            "nu_value; in fourc or twoc, del is the 2θ circle) follows that circle's motor under "
            "Calibrate ▸ 1 · Instrument, and editing it here renames that motor there. Any other "
            "position keeps the motor given here. An XU calibration defines its own.")
        frames_card = self.advanced.add_group("Frames and sample")
        self._field(frames_card, SectionId.PROCESSING, "frame_check", "Frame check",
                    "Exclude empty frames", choices=tuple(_FRAME_CHECKS))
        self._rows["frame_check"].setToolTip(
            "Compares each frame's counts with its neighbours on the same outer-circle row: "
            "below 1 % is an empty (dropped) frame, below 20 % a partial one.")
        self._field(frames_card, SectionId.PROCESSING, "xu_coverage", "XU calibration coverage",
                    "Validated angles only", choices=("Validated angles only", "Allow extrapolation (warn)"))
        self._rows["xu_coverage"].setToolTip(
            "Allow frames outside the motor poses checked at calibration export. Preview warns once and "
            "the output records the choice and affected frame count. Accuracy there is unverified; "
            "invalid geometry and metadata still refuse.")
        self._field(frames_card, SectionId.PROCESSING, "sample_position", "Sample",
                    "As calibrated", choices=tuple(_SAMPLE_POSITIONS))
        self._rows["sample_position"].setToolTip(
            "On rotation axis drops a stacked-arm calibration's fitted sample offset, "
            "for a sample aligned onto the axis (for example after GI alignment).")
        # Grazing incidence's tilt, read per frame like the incidence (maintainer, 2026-09-29): the
        # motor is psic's chi circle; Manual takes Int's one tilt angle for every frame (2026-09-30,
        # option (b): "okay with (b)"). Rendered from self._gi.
        self._tilt_rows = (
            FormRow(label="GI tilt motor", path=("Stitch", "gi_tilt_motor"), value="Manual", kind="combo",
                    choices=("Manual",)),
            FormRow(label="GI tilt angle (°)", path=("Stitch", "gi_tilt_angle"), value="0", kind="line"))
        self._tilt_rows[0].setToolTip(
            "Grazing incidence: the motor giving each frame's chi circle (psic's χ; 90° is level at a "
            "chi-90 mounting). With the incidence, mu and phi it sets the sample surface for both "
            "backends. Default: chi, then gonchi, else Manual (one tilt angle, as Int's).")
        self._tilt_rows[1].setToolTip("Manual tilt: Int's Tilt angle, pyFAI's tilt of the sample (0 is level), for "
                                      "every frame; the incidence still comes from the circles.")
        for row in self._tilt_rows:
            row.valueChanged.connect(self._tilt_edited)
            row.draftChanged.connect(self._edited)
            frames_card.add_row(row)
        self._render_tilt(self._gi_catalog)
        # GI-CORRECTIONS-1222 T1: Int's grazing-incidence corrections group (the shared owner), shown in Grazing; its
        # rows commit as they are edited and the page's GI value carries the spec (Int's specular check is Int's)
        from xdart.gui.tabs.scattering.advanced_editor import GICorrectionsGroup
        from xdart.gui.tools import gi_correction_values as gi_values
        self._gi_corrections = GICorrectionsGroup(
            self.advanced, keys=tuple(key for key in gi_values.GI_KEYS if key != "specular_check"),
            on_change=self._gi_corrections_edited)
        # its readouts: the calibration's energy, Manual angles, Stitch's total-q I(q) (``_refresh_gi_readouts``)
        self._gi_corrections.mode_1d, self._gi_corrections.energy_needed = "q_total", "choose a calibration"
        self._gi_corrections.context = self._gi_corrections_context()
        self._gi_corrections.load(gi_values.gi_values_from_spec(self._gi_corrections_spec))
        self._gi_corrections.card.setVisible(bool(self._gi["enabled"]))
        for key in ("geometry_path", "project_root"):  # the readouts' energy is the calibration's
            self._rows[key].valueChanged.connect(self._refresh_gi_readouts)
        self.corrections_card = self.advanced.add_group("Corrections")
        card = self.corrections_card
        # the shared Corrections rows, RSM's too (``correction_values``); Stitch's own Error model after Polarization
        for spec in correction_rows(_CORRECTION_NOTES):
            self._field(card, SectionId.PROCESSING, spec.key, spec.label, spec.value, choices=spec.choices,
                        browse=spec.browse)
            self._rows[spec.key].setToolTip(spec.tip)
            if spec.key == "polarization":
                self._field(card, SectionId.PROCESSING, "error_model", "Error model", "None",
                            choices=("None", "Poisson"))
        # Int's action row: Preview · Retry (after a failure) · Advanced
        buttons = self.controls.render_actions(processing, tuple(
            ControlActionSpec(action, label, SectionId.PROCESSING) for action, label in (
                (ControlAction.PREVIEW, "Preview"), (ControlAction.RETRY, "Retry"),
                (ControlAction.ADVANCED_PROCESSING, "Advanced"))), expand=True)
        self.preview_button, self.retry_button, self.advanced_button = (
            buttons[action] for action in (ControlAction.PREVIEW, ControlAction.RETRY, ControlAction.ADVANCED_PROCESSING))
        self.preview_button.setToolTip("Check the inputs and list what a Run stitches, without stitching.")
        self.retry_button.setToolTip("Retry the last result's saving or cleanup.")
        self.advanced_button.setToolTip("The integration, source, geometry, frame and correction settings.")
        # Preview's lines: the shared read-only text window (Codex's combined stage-2b review F2)
        self.preview_dialog = ReadOnlyTextWindow("Stitch preview", (680, 480), self)
        self.preview_text = self.preview_dialog.pane

    _GI_KEYS = {GI_ENABLED: "enabled", GI_MOTOR: "motor", GI_THETA: "angle", GI_ORIENTATION: "orientation"}

    def _gi_catalog_now(self):
        """The real motors of the first selected SPEC scan (Int's incidence choices), or None when
        the source does not say (another source kind, or an unreadable file)."""
        first = self._first_spec_scan()
        return None if first is None else _spec_motor_names(first[0], _file_states(first[0]), first[1])

    def _first_spec_scan(self):
        """(the first SPEC file, the first selected scan's N.M key, None: the file's first), or None
        for another source kind."""
        if self._value("source_kind") != "Spec" or not self._source_paths:
            return None
        first = re.search(r"\d+(?:\.\d+)?", str(self._value("scan") or ""))
        return self._source_paths[0], (None if self._value("scan_mode") == "Stitch All" or first is None
                                       else first[0] if "." in first[0] else f"{first[0]}.1")  # SPEC's N.M key

    def _monitor_choices(self, keep):
        """Monitor's choices: the first selected SPEC scan's counters (the shared group's
        ``monitor_choices``), and ``keep`` (the value chosen or restored) whatever that scan records."""
        first = self._first_spec_scan()
        counters = (None if first is None
                    else normalization.spec_counter_names(first[0], _file_states(first[0]), first[1]))
        choices = normalization.monitor_choices(counters or ())
        keep = str(keep or "").strip() or "None"
        return choices if keep in choices else (*choices, keep)

    def _scan_columns(self):
        """The first selected SPEC scan's counters, for the foil and exposure columns (all of them)."""
        first = self._first_spec_scan()
        return tuple((None if first is None else normalization.spec_counter_names(
            first[0], _file_states(first[0]), first[1])) or ())

    def _refresh_monitor_choices(self):
        """On a committed source or scan edit (Codex audit G-F2): the new scan's counters, for the whole
        Normalization group (the monitor, foil and exposure columns, and what the choice greys)."""
        fields = self._processing_fields()
        for key in normalization.NORMALIZATION_KEYS:
            self._fields[key] = fields[key]
            self._rows[key].apply_field(fields[key])
            self._rows[key].setVisible(fields[key].enabled)

    def _normalization_selection(self):
        """The Normalization group's selection (``normalization_values``); ValueError names what it needs."""
        value = self._value
        return normalization.normalization_selection(value("normalization"), value("monitor"), value("foil_column"),
                                                     value("exposure_column"), value("foil_lengths"))

    def _normalization_edited(self, *_args):
        """A new choice greys the rows it does not read (their values are kept)."""
        self._refresh_monitor_choices()

    def _gi_sample_motors(self):
        """The Geometry's other sample circles (mu, phi) by its motor names: both backends read them
        with the incidence and tilt. Preview decides from every selected scan (Codex review F3): a
        circle no scan records reads 0 and Preview says so; one only some scans record is refused."""
        from xrd_tools.integrate.stitch_gi import GI_SAMPLE_ROLES
        geometry = self._instrument()
        circles = {role: circle for circle, role in geometry.as_psic().items()}
        names = dict(geometry.motors)
        return tuple((role, names.get(circles.get(role, role))) for role in GI_SAMPLE_ROLES)

    def _gi_fields(self):
        """Int's GI fields (its paths and rows) for this page's values."""
        gi = self._gi
        fields = [ControlFormField(SectionId.EXPERIMENT, "Grazing", GI_ENABLED, gi["enabled"], ControlFieldKind.BOOL)]
        if not gi["enabled"]:
            return tuple(fields)
        # GI-CORRECTIONS-1222 T1: what the corrections do, read-only, as Int's Grazing row says it; Advanced edits them
        from xdart.gui.tools.gi_correction_values import gi_summary
        summary, summary_tip = gi_summary(self._gi_corrections_spec)
        motor = gi["motor"] or "Manual"
        catalog = self._gi_catalog
        choices = ("Manual", *(catalog if catalog is not None else (() if motor == "Manual" else (motor,))))
        fields.append(ControlFormField(SectionId.EXPERIMENT, "Incidence motor", GI_MOTOR, motor,
                                       ControlFieldKind.COMBO, tuple(dict.fromkeys(choices))))
        if motor == "Manual":
            fields.append(ControlFormField(SectionId.EXPERIMENT, "Incidence angle", GI_THETA, gi["angle"]))
        # the tilt is read per frame like the incidence: Advanced ▸ GI tilt motor
        fields.append(ControlFormField(SectionId.EXPERIMENT, "Sample orientation", GI_ORIENTATION, gi["orientation"]))
        fields.append(replace(ControlFormField(SectionId.EXPERIMENT, "GI corrections", GI_CORRECTIONS_SUMMARY, summary,
                                               reason=summary_tip), enabled=False))
        return tuple(fields)

    def _gi_status(self):
        """Int's fixed status (``ControlsPanel._experiment_status``): a longer one widened the panel (maintainer,
        2026-09-30); what a Q or 2θ Axis gives in Grazing is on the eliding readiness line."""
        return ControlsPanel._experiment_status(self._gi_fields())

    def _render_gi(self):
        """Int's GI rows in the Experiment section, rebuilt from this page's values; the incidence
        motor defaults as Int's does, in Stitch's order (eta, gonth, halpha, …), never to a motor
        the scan does not record."""
        from xrd_tools.session.gi_motor import (
            STITCH_GI_MOTOR_PREFERENCE, STITCH_TILT_MOTOR_PREFERENCE, pick_default_gi_motor,
        )
        self._gi_catalog = catalog = self._gi_catalog_now() if self._gi["enabled"] else None
        motor = self._gi["motor"]
        if catalog is not None and (motor is None or (motor != "Manual" and motor not in catalog)):
            self._gi["motor"] = pick_default_gi_motor(catalog, STITCH_GI_MOTOR_PREFERENCE)
        tilt = self._gi["tilt_motor"]
        if catalog is not None and (tilt is None or (tilt != "Manual" and tilt not in catalog)):
            self._gi["tilt_motor"] = pick_default_gi_motor(catalog, STITCH_TILT_MOTOR_PREFERENCE,
                                                           rotation_fallback=False)
        if hasattr(self, "_tilt_rows"):  # built with the Advanced dialog, after Experiment
            self._render_tilt(catalog)
        layout = self._gi_host.layout()
        while layout.count():
            widget = layout.takeAt(0).widget()
            if widget is not None:  # hidden, not orphaned: a parentless widget is a top-level window
                widget.hide()
                widget.deleteLater()
        # parented at birth: a parentless card is a top-level window until it is laid out
        self._gi_card = group = SubsectionCard(self.controls.experiment_title, self._gi_host,
                                               status=self._gi_status(), accent="experiment")
        self.controls.render_gi_rows(group, self._gi_fields())
        layout.addWidget(group)
        self._render_gi_axis()
        self._refresh_gi_readouts()

    def _calibration_energy_eV(self):
        """The selected calibration's energy (eV) for the GI corrections readouts, else None: an xrayutilities
        asset's acquisition energy, a goniometer record's recorded source energy, else its wavelength's (each
        frame still binds its optics at its own energy). Read once per file revision."""
        import json

        from xrd_tools.core.energy import calibration_recorded_energy_eV, wavelength_m_to_energy_eV
        named = str(self._value("geometry_path") or "").strip()
        project = str(self._value("project_root") or "").strip()
        if not named:
            return None
        path = Path(named).expanduser()
        if not path.is_absolute() and project:
            path = Path(project).expanduser() / path
        try:
            status = path.stat()
        except OSError:
            return None
        stamp = (str(path), status.st_mtime_ns, status.st_size)
        cached = getattr(self, "_calibration_energy_cache", None)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        energy = None
        try:
            if status.st_size <= 1 << 20:  # a calibration record, not a data file
                record = json.loads(path.read_text(encoding="utf-8"))
                acquisition = record.get("acquisition") if isinstance(record, dict) else None
                if isinstance(acquisition, dict) and acquisition.get("energy_eV") is not None:
                    energy = float(acquisition["energy_eV"])
                elif isinstance(record, dict) and record.get("wavelength") is not None:
                    energy = calibration_recorded_energy_eV(record) or wavelength_m_to_energy_eV(
                        float(record["wavelength"]))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            energy = None
        if energy is not None and not (math.isfinite(energy) and energy > 0):
            energy = None
        self._calibration_energy_cache = (stamp, energy)
        return energy

    def _gi_corrections_context(self):
        """Use the calibration energy for readouts. Physical incidence follows the frame's circle geometry."""
        return self._calibration_energy_eV(), "the calibration", None, 0.0

    def _refresh_gi_readouts(self, *_args):
        """The GI corrections group's read-only rows after a GI setting or the calibration changes."""
        group = getattr(self, "_gi_corrections", None)
        if group is None or self._closing:
            return
        group.context = self._gi_corrections_context()
        group.refresh()

    def _render_tilt(self, catalog):
        """The Advanced tilt rows from this page's values: the scan's motors as choices."""
        tilt = self._gi["tilt_motor"] or "Manual"
        choices = ("Manual", *(catalog if catalog is not None else (() if tilt == "Manual" else (tilt,))))
        motor, chi = self._tilt_rows
        motor.apply_field(ControlFormField(SectionId.PROCESSING, "GI tilt motor", motor._path, tilt,
                                           ControlFieldKind.COMBO, tuple(dict.fromkeys(choices))))
        chi.apply_field(ControlFormField(SectionId.PROCESSING, "GI tilt angle (°)", chi._path,
                                         self._gi["tilt_angle"], ControlFieldKind.LINE))
        chi.setVisible(tilt == "Manual")

    def _tilt_edited(self, path, value):
        key = {"gi_tilt_motor": "tilt_motor", "gi_tilt_angle": "tilt_angle"}[path[-1]]
        if self._gi[key] == str(value):
            return
        self._gi[key] = str(value)
        self._tilt_rows[1].setVisible((self._gi["tilt_motor"] or "Manual") == "Manual")
        self._refresh_gi_readouts()
        self._edited()

    def _render_gi_axis(self):
        """The Axis choices, as Int's: Standard's Q and 2θ (the 2-D Q-χ and 2θ-χ), Grazing's Q, Qip and
        Qoop (the 2-D Qip-Qoop and Q-χ); a choice Grazing lacks becomes its Q (its last axis for the 1-D), the
        GI ranges in Grazing, and the Experiment status."""
        grazing = self._gi["enabled"]
        for key, choices, fallback in (
                ("unit", tuple(_GI_AXES) if grazing else _STANDARD_AXES,
                 (self._gi_axis if self._gi_axis in _GI_AXES else "Q") if grazing else "Q (Å⁻¹)"),
                ("map_axis", _GI_MAP_AXES if grazing else _STANDARD_MAP_AXES, "Q-χ")):
            field, current = self._fields[key], self._value(key)
            if field.choices != choices or current not in choices:
                self._fields[key] = replace(field, choices=choices, value=current if current in choices else fallback)
                self._rows[key].apply_field(self._fields[key])
        for row in self._gi_rows:
            row.setVisible(grazing)
        if getattr(self, "_gi_corrections", None) is not None:  # the corrections group, in Grazing only
            self._gi_corrections.card.setVisible(grazing)
        status = self._gi_status()
        if getattr(self, "_gi_card", None) is not None:
            self._gi_card.status.setText(status)
            self._gi_card.status.setVisible(bool(status))
        self.controls.experiment_card.set_status_text(status)  # as Int's EXPERIMENT header
        self._processing_axis_changed()

    def _gi_edited(self, path, value):
        key = self._GI_KEYS.get(tuple(path))
        if key is None:
            return
        value = bool(value) if key == "enabled" else str(value)
        if self._gi[key] == value:
            return
        self._gi[key] = value
        if key in ("enabled", "motor"):  # the rows shown change
            self._render_gi()
        else:  # a Manual angle or the orientation: the corrections readouts follow
            self._refresh_gi_readouts()
        self._edited()

    def _gi_value(self):
        """The form's grazing incidence in Grazing (I(q) and both cuts, whichever axis it opens on, as Int's
        Grazing is a GI run), else None; refused while a GI corrections row is incomplete (never a stale spec)."""
        value = self._value
        if not self._gi["enabled"]:
            return None
        if self._gi_corrections_error:
            raise ValueError(f"Complete the GI corrections: {self._gi_corrections_error}")
        from xrd_tools.integrate.stitch_gi import GI_CUTS, StitchGI
        motor, tilt = self._gi["motor"] or "Manual", self._gi["tilt_motor"] or "Manual"
        ip, oop = ((None if value(f"{prefix}_auto") else (float(value(f"{prefix}_min")), float(value(f"{prefix}_max"))))
                   for prefix in ("gi_ip", "gi_oop"))
        sample_motors = self._gi_sample_motors()
        read = {None if motor == "Manual" else motor, None if tilt == "Manual" else tilt,
                *(name for _role, name in sample_motors)} - {None}
        geometry = self._instrument()  # the Diffractometer panel's motor zeros (item 7)
        zeros = tuple((name, geometry.zero(circle)) for circle, name in geometry.motors
                      if name in read and geometry.zero(circle) is not None)
        # and its senses: a circle turning opposite to psic's (maintainer, 2026-09-30)
        flipped = tuple(name for circle, name in geometry.motors if name in read and geometry.sense(circle) < 0)
        return StitchGI(
            GI_CUTS, incidence_motor=None if motor == "Manual" else motor,
            incident_angle_deg=float(self._gi["angle"]) if motor == "Manual" else None,
            tilt_motor=None if tilt == "Manual" else tilt,
            tilt_angle_deg=float(self._gi["tilt_angle"]) if tilt == "Manual" else None,
            sample_orientation=int(self._gi["orientation"]), sample_motors=sample_motors,
            ip_range=ip, oop_range=oop, motor_zeros=zeros, reversed_motors=flipped,
            corrections=self._gi_corrections_spec)

    def _apply_gi_corrections(self, spec):
        """A form's or settings' GI corrections onto the page and the shared group (None: none, its defaults); Int's
        specular check is not a Stitch option, so a spec carrying it keeps the rest."""
        from dataclasses import replace as _replace

        from xdart.gui.tools.gi_correction_values import gi_values_from_spec
        if spec is not None and spec.specular_check:
            spec = _replace(spec, specular_check=False)
        if spec is not None and not spec.active:
            spec = None
        self._gi_corrections_spec, self._gi_corrections_error = spec, None
        if getattr(self, "_gi_corrections", None) is not None:
            self._gi_corrections.load(gi_values_from_spec(spec))

    def _gi_corrections_edited(self):
        """The corrections group's rows commit as they are edited (Stitch's Advanced path): a complete spec joins the
        page's GI value and the Grazing row's summary; an incomplete one keeps the spec last applied, and the group's
        status names the row."""
        spec, self._gi_corrections_error = self._gi_corrections.validate(focus=False)
        if self._gi_corrections_error is None:
            self._gi_corrections_spec = spec
            self._render_gi()
        self._edited()  # the readiness line: Run waits for an incomplete row, with its reason

    def _load_gi(self, gi):
        """A form's (or settings') grazing incidence onto the page. A GI form writes both cuts; the cut a
        result opens on is the page's view (the GI axis last chosen, which settings keep), not the
        form's."""
        self._gi["enabled"] = gi is not None
        # the GI value's corrections onto the shared group (none: its defaults)
        self._apply_gi_corrections(None if gi is None else gi.corrections)
        if gi is not None:
            self._gi.update(motor=gi.incidence_motor or "Manual", tilt_motor=gi.tilt_motor or "Manual",
                            orientation=str(gi.sample_orientation))
            if gi.incident_angle_deg is not None:
                self._gi["angle"] = f"{gi.incident_angle_deg:g}"
            if gi.tilt_angle_deg is not None:
                self._gi["tilt_angle"] = f"{gi.tilt_angle_deg:g}"
            self._render_gi()  # Grazing's axis choices, before choosing one
            self.set_field("unit", self._gi_axis)  # the one it opens on: the Grazing axis last chosen
            for prefix, bounds in (("gi_ip", gi.ip_range), ("gi_oop", gi.oop_range)):
                self.set_field(f"{prefix}_auto", bounds is None)
                if bounds is not None:
                    self.set_field(f"{prefix}_min", bounds[0])
                    self.set_field(f"{prefix}_max", bounds[1])
        self._render_gi()
        self._edited()

    def _processing_fields(self):
        """This page's Processing fields by key, as Int projects them (``project_control_fields``: its labels,
        the range rows' following the axes, and its rules: a range's bounds are greyed under Auto, the
        Threshold's limits when it is off); Stitch's GI ranges and Monitor with Int's range rule."""
        from xdart.gui.tabs.scattering.controls_inventory import project_control_fields, recording_control_field

        def current(key):
            return self._value(key) if key in self._rows else self._fields[key].value
        values = {path: current(key) for _group, key, path, _value in _PROCESSING if path[0] != "Stitch"}
        # the 1-D range is I(q)'s whatever the Grazing axis; the 2-D ranges the (χ, q) map's
        values.update({("Int1D", "unit"): "2th_deg" if current("unit") == "2θ (°)" else "q_A^-1",
                       ("Int1D", "gi_mode"): "q_total",
                       ("Int2D", "unit"): STANDARD_2D_AXES.get(current("map_axis"), "q_A^-1"),
                       ("Int2D", "gi_mode"): "q_chi"})
        grazing = self._gi["enabled"]
        projected = {field.path: field for field in project_control_fields(values, {
            INT_1D_AXIS: tuple(_GI_AXES) if grazing else _STANDARD_AXES,
            INT_2D_AXIS: _GI_MAP_AXES if grazing else _STANDARD_MAP_AXES})}
        projected[RECORD_ANGULAR_SUPPORT] = recording_control_field(current("record_angular_support"))
        fields = normalization.normalization_fields(  # the Normalization group, shared with RSM
            {**self._fields, "monitor": replace(self._fields["monitor"],
                                               choices=self._monitor_choices(current("monitor")))},
            {key: current(key) for key in normalization.NORMALIZATION_KEYS}, self._scan_columns())
        for _group, key, path, _value in _PROCESSING:
            if path in projected:
                fields[key] = projected[path]
            elif key in fields:
                continue
            else:  # a GI range's bound or Auto, with Int's range rule
                prefix, part = key.rsplit("_", 1)
                label, auto = _GI_RANGES[prefix][0], bool(self._fields[f"{prefix}_auto"].value)
                fields[key] = replace(
                    self._fields[key], value=current(key),
                    label=f"{label} {dict(min='Low', max='High', auto='Auto')[part]}",
                    kind=ControlFieldKind.BOOL if part == "auto" else ControlFieldKind.LINE,
                    enabled=part == "auto" or not auto, reason="Disable Auto to edit this range." if (
                        part != "auto" and auto) else "")
        # the decision-39 hint: the automatic ceiling is the Max box's grey text, never its value
        fields["threshold"] = replace(fields["threshold"], placeholder=self._fields["threshold"].placeholder)
        return fields

    def _render_ranges(self):
        """Int's projection of the Processing fields onto their rows in place (Int's same-schema update):
        values, what is greyed, and the range rows' labels following the axes."""
        fields = self._processing_fields()
        by_path = {field.path: field for field in fields.values()}
        for row in self._range_rows:
            row.apply_fields(by_path)
            label = by_path[row._low_path].label
            row.label.setText("Threshold" if row._low_path == THRESHOLD_MIN else label.removesuffix(" Low"))

    def _show_auto_ceiling(self, ceilings):
        """The automatic ceiling (decision 39) as the Max box's grey hint, never its value: the one
        value every scan shares, else "per scan". The transitions' default maximum is the largest
        value it keeps; typing any number makes the threshold manual."""
        self._auto_threshold_max, hint = auto_ceiling_hint(ceilings)
        self._fields["threshold"] = replace(self._fields["threshold"], placeholder=hint)
        self._render_ranges()

    @property
    def _threshold_mode(self):
        state = self._threshold_state
        return "manual" if state.apply_threshold else "auto" if state.mask_saturation else "off"

    @property
    def _threshold_manual(self):
        state = self._threshold_state
        return state.apply_threshold or state.threshold_min is not None or state.threshold_max is not None

    def _range_edited(self, path, value):
        key = self._keys_by_path.get(tuple(path), path[-1])
        if key in {"threshold_min", "threshold", "threshold_enabled"}:
            result = threshold_transition(self._threshold_state,
                {"threshold_min": "min", "threshold": "max", "threshold_enabled": "enabled"}[key],
                value, self._auto_threshold_max)
            if isinstance(result, ThresholdEditRefusal):
                self._render_ranges()
                self._status(result.reason, ready=False)
                return
            if result is None:
                self._render_ranges()
                return
            self._threshold_state = result
            for name, projected in (
                    ("threshold_min", 0.0 if result.threshold_min is None else result.threshold_min),
                    ("threshold", result.threshold_max if result.threshold_max is not None or result.apply_threshold else None),
                    ("threshold_enabled", result.apply_threshold or result.mask_saturation)):
                self._fields[name] = replace(self._fields[name], value=projected)
            self._render_ranges()
            self._edited()
            return
        old = self._fields[key].value
        if not key.endswith("_auto"):
            try:
                value = None if value is None or not str(value).strip() else float(value)
            except ValueError:
                self._status("Enter a number or clear the threshold maximum for Auto", ready=False)
                return
        if value == old:
            return
        self._fields[key] = replace(self._fields[key], value=value)
        self._render_ranges()
        self._edited()

    def set_sources(self, paths):
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        self._adopt_sources(paths)
        count = len(self._source_paths)
        self._source_shown = "" if not count else self._source_paths[0] if count == 1 else f"{count} files selected"
        field = replace(self._fields["spec_path"], value=self._source_shown)
        self._fields["spec_path"] = field
        self._rows["spec_path"].apply_field(field)
        self._show_source_tip()
        self._edited()
        self._source_committed()

    def _source_path_edited(self, _path, value):
        """A committed edit of the source box. Only a typed path is a selection: the box's own
        display of the current one ("3 files selected") is not a path, and an empty box is no
        source (Codex R19-F1: it kept the previous one, and Run stayed ready)."""
        text = str(value or "").strip()
        if text == self._source_shown:
            return
        self._adopt_sources((text,) if text else ())
        self._source_shown = text
        self._show_source_tip()
        self._edited()  # the row's own edit signal refreshed readiness before the selection changed
        self._source_committed()

    def _adopt_sources(self, paths):
        """The selection Run, Preview and the saved settings use, with what depends on it."""
        self._show_auto_ceiling(())
        if not self._threshold_manual:
            self._fields["threshold"] = replace(self._fields["threshold"], value=None)
            self._render_ranges()
        paths = tuple(str(path) for path in paths)
        if self._value("source_kind") == "Spec" and paths != self._paths_by_kind.get("Spec", ()):
            for key, value in (("scan", "1"), ("image_stem", "")):
                self._fields[key] = replace(self._fields[key], value=value)
                self._rows[key].apply_field(self._fields[key])
        self._source_paths = paths
        self._paths_by_kind[self._value("source_kind")] = self._source_paths

    def _show_source_tip(self):
        row = self._rows["spec_path"]
        for widget in (row, row.editor, row.label):
            widget.setToolTip("\n".join(self._source_paths))

    def _source_changed(self, *_args):
        kind = self._value("source_kind")
        # the stem also names the images of the SPEC scans a Directory finds: shown for both, so no
        # hidden value governs them (Codex R20-F2); NeXus sources have no stem
        for key in ("image_dir", "image_stem", "scan_mode", "scan"):
            self._rows[key].setVisible(kind != "NeXus" and (key in ("image_dir", "image_stem") or kind == "Spec"))
        for key in ("subdirs", "name_filter"):
            self._rows[key].setVisible(kind == "Directory")
        self._rows["scan"].setVisible(kind == "Spec" and self._value("scan_mode") == "Select Scans")
        label = {"Spec": "SPEC File", "NeXus": "NeXus File", "Directory": "Folder"}[kind]
        self._rows["input_mode"].label.setText(label)  # the row's label; the path box keeps it as its name
        self._rows["spec_path"].label.setText(label)
        self._rows["spec_path"].editor.setAccessibleName(label)
        shown, self._source_kind_shown = self._source_kind_shown, kind
        if _args and shown is not None and kind != shown:  # each kind keeps its own files
            self.set_sources(self._paths_by_kind.get(kind, ()))
        self._source_committed()

    def _set_source_kind(self, kind):
        """An older document's or caller's source kind, as the Data format and Files/Folder it means: NeXus files are
        the NeXus format, Spec leaves NeXus for the default SPEC format, a Directory changes only the input."""
        if kind not in ("Spec", "NeXus", "Directory"):
            raise ValueError(f"Source: {kind!r} is not one of its choices")
        if kind == "NeXus":
            self.set_field("data_format", "nexus")
        elif kind == "Spec" and self._value("data_format") == "nexus":
            self.set_field("data_format", DEFAULT_DATA_FORMAT)
        self.set_field("input_mode", "directory" if kind == "Directory" else "files")

    def _data_format_changed(self, *_args):
        """The page's one Data format: its Source rows and files, then its calibration window's sources."""
        self._source_changed(self._fields["data_format"].path)
        self._project_data_format()

    def _data_format_chosen(self, *_args):
        """A choice made in the Data format menu, even of the format shown, settles older settings' conflict."""
        if self._format_choice:
            self._set_format_choice("")

    def _set_format_choice(self, reason):
        """Older settings' conflict for the user to settle, as a readiness need and in the Data format's tooltip
        ("" when there is none)."""
        self._format_choice = str(reason or "")
        self._sync_format_tip()
        self._edited()

    def _project_data_format(self):
        if self._calibration_dialog is not None:
            self._calibration_dialog.set_data_format(self._value("data_format"))
            self._calibration_dialog.set_nexus_entry(self._value("nexus_entry"))

    def _sync_format_tip(self, idle=True, authoring=False):
        """The Data format's purpose, an older document's conflict to settle, and why it waits while locked."""
        wait = ("" if idle else " It waits for the calibration window's job to finish." if authoring
                else " It waits for this page's work to finish.")
        self._tip("data_format", DATA_FORMAT_PURPOSE + (" " + self._format_choice if self._format_choice else "")
                  + wait)
        if hasattr(self, "source_options"):
            self.source_options.reconcile(self._value("data_format"), enabled=idle, reason=wait.strip())

    def _processing_axis_changed(self, *_args):
        """An Axis choice: a change of unit resets its range to the unit's defaults (every 1-D axis but 2θ
        bins I(q); a map Q-χ or 2θ-χ), and the range rows' labels follow."""
        if self._gi["enabled"] and self._value("unit") in _GI_AXES:
            self._gi_axis = self._value("unit")
        for axis, q, low, high in (("unit", self._value("unit") != "2θ (°)", "q_min", "q_max"),
                                   ("map_axis", self._value("map_axis") != "2θ-χ", "map_min", "map_max")):
            attribute = "_axis_q" if axis == "unit" else "_map_q"
            if q != getattr(self, attribute):
                setattr(self, attribute, q)
                self._fields[low] = replace(self._fields[low], value=0.)
                self._fields[high] = replace(self._fields[high], value=6.2 if q else 90.)
        self._render_ranges()

    def _project_typed(self, _path, value):
        """A typed Project commit takes the Save Path rule a set one does (C-6): the Save Path moves with the Project
        while it is that Project's default. The prior Project is the last one set, since the row already reads the
        typed text."""
        prior = str(self._fields["project_root"].value or "")
        value = str(value or "")
        self._fields["project_root"] = replace(self._fields["project_root"], value=value)
        if value != prior and save_path_follows_project(str(self._value("output_path") or ""), prior):
            self.set_field("output_path", processed_data_folder(value))

    def set_field(self, key, value):
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        prior_project = str(self._value("project_root") or "") if key == "project_root" else ""
        prior_output = str(self._value("output_path") or "") if key == "project_root" else ""
        # the Save Path rule every tool shares (C-6): it moves with the Project while it is that Project's default
        output_follows_project = key == "project_root" and save_path_follows_project(prior_output, prior_project)
        if key in self._range_keys:
            self._range_edited(self._fields[key].path, value)
            return
        if key == "source_kind":  # no row of its own: the Data format and Files/Folder make it
            self._set_source_kind(value)
            return
        if key == "unit":
            value = _LEGACY_AXES.get(value, value)
        field = replace(self._fields[key], value=value)
        if key == "camera":
            field = _camera_field(field, value)
        switch = None
        if key == "monitor":  # "" in older settings: none; any other name stays a choice
            value = str(value or "").strip() or "None"
            field = replace(field, value=value, choices=self._monitor_choices(value))
            # older settings and forms knew only the Monitor row: a monitor named under None is the Monitor
            # choice, and none under Monitor is None (Settings apply Normalization after, so it wins)
            choice = self._value("normalization")
            switch = (normalization.MONITOR if value != "None" and choice == normalization.NONE
                      else normalization.NONE if value == "None" and choice == normalization.MONITOR else None)
        self._fields[key] = field
        if key in self._pill_keys:  # Int's pill row applies all of its toggles at once
            row = self._rows[key]
            row.apply_fields({self._fields[name].path: field if name == key
                              else replace(self._fields[name], value=self._value(name))
                              for name in self._pill_keys if self._rows[name] is row})
        else:
            self._rows[key].apply_field(field)
        if self._setup_applying:
            return
        if key == "mask_path":
            self._calibration_mask_edited()
        if switch is not None:
            self.set_field("normalization", switch)
            return
        if key in normalization.NORMALIZATION_KEYS:
            self._refresh_monitor_choices()  # the rows the choice reads, the others greyed
        self._edited()
        if key == "backend":
            self._backend_changed()
        elif key == "spec_path":
            self._source_path_edited(field.path, value)
        elif key in {"data_format", "nexus_entry"}:
            self._data_format_changed(field.path, value)
        elif key in {"input_mode", "scan_mode"}:
            self._source_changed(field.path, value)
        elif key in {"scan", "image_dir", "image_stem", "detector_rows", "detector_cols",
                     "raw_dtype", "raw_header_skip"}:
            self._source_committed()
        elif key in {"unit", "map_axis"}:
            self._processing_axis_changed()
        elif key == "project_root" and output_follows_project:
            self.set_field("output_path", processed_data_folder(value))
        if key in {"geometry_path", "project_root", "geometry_kind"}:
            self._load_calibration_selection()
        if key in {"geometry_path", "project_root"}:
            self._refresh_gi_readouts()  # the GI corrections readouts take the calibration's energy (T1)

    def _value(self, key):
        if key in self._range_keys:
            return self._fields[key].value
        if key in self._pill_keys:
            return dict(self._rows[key].current_edits())[self._fields[key].path]
        if key == "source_kind":  # Spec, NeXus or Directory, the selection's unchanged tokens
            return page_source_kind(self._rows["data_format"].current_value(), self._rows["input_mode"].current_value())
        return self._rows[key].current_value()

    def _follow_save_path(self, *, again=False):
        """C-14/C-15: the Data Browser follows this tool's Save Path folder (``follow_project_save_path``)."""
        browser = getattr(self, "_result_browser", None)
        if browser is not None:
            browser.follow_project_save_path(self._value("output_path"), self._value("project_root"), again=again)

    def _edited(self, *_args):
        self._revision += 1
        self._prepared_revision = None
        self._queued_jobs.clear()  # the queue's later outputs were planned for the inputs before the edit
        if not self._drafting:
            self._follow_save_path()
        if (_args and not self._drafting and tuple(_args[0]) in {
                self._fields[key].path for key in ("image_dir", "image_stem", "detector_rows",
                                                   "detector_cols", "raw_dtype", "raw_header_skip")
                if key in self._fields}):
            self._observe_source()
        if hasattr(self, "run_bar"):
            self._refresh_inputs_view()
            self._show_readiness()
            self._sync_actions()

    def _draft_edited(self, *_args):
        """A keystroke: an edit like any other, except that the readiness line asks the disk nothing (AUD-3R,
        maintainer 2026-09-30: "yes for cheap fix"): its file checks and calibration reads stay those of
        the last committed values until the typed one is committed."""
        self._drafting = True
        try:
            self._edited()
        finally:
            self._drafting = False

    def _ask_disk(self, project, calibration, mask, sources, xu):
        """The readiness line's disk facts: (the Project exists, the calibration exists, the mask exists, why
        the calibration cannot drive the arm or None, the sources not found). A draft reuses the last ones."""
        if self._drafting and self._disk_facts is not None:
            return self._disk_facts
        project_ready = bool(str(project).strip()) and Path(str(project)).is_dir()
        calibration_found = bool(calibration) and self._calibration_path().is_file()
        mask_found = not mask or Path(mask).is_file()
        arm_problem = ((self._calibration_pair(str(self._calibration_path()), xu) or self._arm_problem())
                       if calibration_found and mask_found else None)
        gone = tuple(path.name for path in sources if not path.exists())
        self._disk_facts = (project_ready, calibration_found, mask_found, arm_problem, gone)
        return self._disk_facts

    def _source_committed(self, *_args):
        """A committed source or scan edit, never a draft (Codex audit G-F2: the page's source reads):
        the frames the selection's scans record, and the first scan's motors."""
        self._frames = (self._selection_key(), self._selection_frames())
        self._observe_source()
        if hasattr(self, "run_bar"):  # source admission may be pending even when the point count is unchanged
            self._refresh_inputs_view()
            self._show_readiness()
            self._sync_actions()
        self._refresh_gi_catalog()
        self._refresh_monitor_choices()
        self._show_early_ceiling()

    def _source_selection(self):
        value = self._value
        directory = value("source_kind") == "Directory"
        return StitchSourceSelection(value("source_kind"), self._source_paths,
            scans=str(value("scan")), stitch_all=value("scan_mode") == "Stitch All",
            image_dir=str(value("image_dir")), image_stem=str(value("image_stem")),
            recursive=directory and bool(value("subdirs")),
            name_filter=str(value("name_filter")).strip() if directory else "",
            point_image_choices=self.point_images.choices,
            nexus_entry=str(value("nexus_entry")).strip() if value("data_format") != "spec_series" else "")

    def _point_images_edited(self):
        self._source_admission = None
        self._observe_source()
        self._edited()

    def _observe_source(self):
        """Committed SPEC inputs only; edits to processing reuse the last admission."""
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        if self._closing or "raw_dtype" not in self._rows:
            return
        if self._value("source_kind") not in {"Spec", "NeXus"} or not self._source_paths:
            self._source_admission = None
            self._source_observer.release()
            return
        try:
            request = self._source_request()
        except (ValueError, TypeError, OSError) as error:
            self._source_observer.release()
            self._source_admission = None, None, str(error)
            return
        if self._source_admission is not None and self._source_admission[0] == request:
            return
        self._source_admission = None
        self._source_observer.forget()
        self._source_observer.ask(request)

    def _source_request(self):
        """(selection, read options, the files' states): the page's source search request, as edits commit it."""
        selection = self._source_selection()
        folders = (selection.image_dir,) if selection.image_dir else tuple(
            str(Path(path).parent) for path in selection.paths)
        options = (('detector_shape', tuple(int(str(self._value(key))) for key in
                                           ("detector_rows", "detector_cols"))),
                   ('raw_dtype', str(self._value("raw_dtype"))),
                   ('raw_header_skip', int(str(self._value("raw_header_skip")))), ('rotation', 0))
        return selection, options, _file_states(*selection.paths, *folders)

    def _admitted_resolution(self, form):
        """The page's own search of this exact selection while still current (the same fields, its files unchanged),
        for a Run's plan to reuse rather than search again; None otherwise."""
        admitted = self._source_admission
        if admitted is None or admitted[1] is None or admitted[2] or self._value("source_kind") not in {"Spec", "NeXus"}:
            return None
        try:
            current = self._source_request()
        except (ValueError, TypeError, OSError):
            return None
        return admitted[1] if admitted[0] == current and form.source_selection == current[0] else None

    def _source_admitted(self, request, terminal):
        problem = terminal.failure_message if terminal.status is OperationTerminalStatus.FAILED else ""
        resolution = terminal.payload
        if resolution is not None and resolution.pending:
            revision = self._revision

            def current():
                return not self._closing and self._revision == revision

            confirmed = self.point_images.confirm(resolution.pending, self, current=current)
            if not current():
                self.point_images.finish_run()
                return False
            if confirmed:
                self.point_images.finish_run()
                self._point_images_edited()
                return True
            problem = "Multiple images per point: grouping was not confirmed; scan unprocessed"
        self.point_images.finish_run()
        self._source_admission = request, terminal.payload, problem
        self._refresh_inputs_view()
        if not self._working() and self._action_revision != self._revision:
            self._show_readiness()
        self._sync_actions()
        return True

    def _calibration_path(self):
        path = Path(str(self._value("geometry_path") or "").strip()).expanduser()
        root = Path(str(self._value("project_root") or "")).expanduser()
        return path if path.is_absolute() else (root / path).absolute()

    @contextmanager
    def _defer_calibration_setup(self):
        prior = self._setup_deferred
        self._setup_deferred = True
        try:
            yield
        finally:
            self._setup_deferred = prior

    def _load_calibration_selection(self, *_args):
        if self._setup_deferred or self._setup_applying or self._closing:
            return
        request = self._calibration_request()
        # Preserve immediate local row commits. While another preview is being captured, or over a
        # network share, the same bounded read belongs to the latest-only worker.
        if request is not None and (self._working() or str(request[0]).startswith(("\\\\", "//"))):
            self._setup_observer.forget()
            self._setup_observer.ask(request)
            self._sync_calibration_window()
            self._edited()
            return
        self._refresh_calibration_setup()
        if self._value("geometry_kind") != "Goniometer JSON":
            self._sync_goniometer_mapping()
        self._sync_calibration_window()

    def _calibration_request(self):
        named = str(self._value("geometry_path") or "").strip()
        project = str(self._value("project_root") or "").strip()
        if not named or not (project or Path(named).expanduser().is_absolute()):
            return None
        path = self._calibration_path()
        return path, Path(project).expanduser() if project else path.parent, "xu" if self._calibration_xu else "native"

    def _calibration_setup_admitted(self, request, terminal):
        if self._closing or request != self._calibration_request():
            return False
        if terminal.status is OperationTerminalStatus.FAILED:
            self._calibration_problem = f"Calibration refused: {terminal.failure_message}"
            self._sync_calibration_window()
            self._edited()
            return False
        self._refresh_calibration_setup(setup=terminal.payload)
        self._sync_calibration_window()
        return True

    def _refresh_calibration_setup(self, *, preserve=False, restored=None, strict=False, setup=_UNREAD_CALIBRATION):
        """Adopt only a complete, current setup; repeated checks keep the operator's draft."""
        if self._setup_deferred or self._setup_applying or self._closing:
            return
        previous = self._calibration_setup
        if setup is _UNREAD_CALIBRATION:
            self._setup_observer.release()
            try:
                setup = _calibration_setup_job(self._calibration_request())
            except (OSError, ValueError, TypeError) as error:
                if strict:
                    raise
                self._calibration_problem = f"Calibration refused: {error}"
                self._edited()
                return
        problem = self._calibration_problem
        self._calibration_problem = ""
        self._calibration_setup = setup
        if restored is not None:
            identity = restored.get("identity")
            preserve = setup is not None and list(setup.identity) == identity
            if preserve:
                self._calibration_mask = restored.get("mask_default")
            self._calibration_mask_overridden = bool(preserve and restored.get("mask_overridden"))
            form_mask = restored.get("form_mask") if preserve else None
            self._calibration_form_mask = tuple(form_mask) if form_mask is not None else None
            self._calibration_confirmed = (setup.identity if preserve and restored.get("confirmed") else None)
            self._calibration_raw_initial = restored.get("raw_initial") if preserve else None
        same = setup is not None and previous is not None and setup.identity == previous.identity
        if not same and restored is None:
            self._calibration_form_mask = None
        if setup is None:
            if not preserve and self._calibration_mask == self._value("mask_path"):
                self.set_field("mask_path", "")
            self._calibration_mask = None
            self._calibration_confirmed = None
            self._calibration_mask_overridden = False
            self._calibration_raw_initial = None
            if self._calibration_xu:
                self._refresh_xu_geometry()
            if previous is not None or problem:
                self._edited()
            return
        draft = self._native_calibration_draft
        returning = (not self._calibration_xu and draft is not None
                     and list(setup.identity) == draft.get("identity") and not same and not preserve)
        changed = not same or restored is not None
        if changed or preserve:
            self._setup_applying = True
            try:
                if returning:
                    self._restore_calibration_draft(draft)
                elif not preserve:
                    self._apply_calibration_defaults(setup)
                elif self._calibration_xu:
                    self._show_xu_setup(setup)
            finally:
                self._setup_applying = False
            if not returning and not (preserve and self._calibration_raw_initial is not None):
                self._calibration_raw_initial = [str(self._value("raw_dtype")), str(self._value("raw_header_skip"))]
            self._source_committed()
            self._edited()
        elif problem or setup != previous:
            self._edited()

    def _apply_calibration_defaults(self, setup):
        self._calibration_confirmed = None
        if setup.instrument is not None:
            self._set_instrument(setup.instrument)
        if self._calibration_xu:
            self._show_xu_setup(setup)
        else:
            camera = setup.camera
            if camera is None and setup.native_orientation is not None and not setup.preframe:
                self.set_field("camera", camera_text(setup.native_orientation))
            elif camera is not None and not setup.preframe:
                self.set_field("camera", ", ".join(camera.to_xu()))
            if setup.source_motors:
                self.set_field("source_motors", ", ".join(f"{role}={motor}" for role, motor in setup.source_motors))
            else:
                self._sync_goniometer_mapping()
        if setup.detector is not None and setup.detector.raw_shape is not None:
            rows, columns = setup.detector.raw_shape
            self.set_field("detector_rows", str(rows))
            self.set_field("detector_cols", str(columns))
        if setup.raw_layout is not None:
            self.set_field("raw_dtype", setup.raw_layout.dtype)
            self.set_field("raw_header_skip", str(setup.raw_layout.header_bytes))
        mask = str(self._value("mask_path") or "")
        previous = self._calibration_mask
        self._calibration_mask = None
        self._calibration_mask_overridden = bool(mask and mask != previous)
        if not self._calibration_mask_overridden:
            self._calibration_mask = str(setup.mask.path or setup.mask.locator) if setup.mask is not None else None
            self.set_field("mask_path", self._calibration_mask or "")

    def _show_xu_setup(self, setup):
        self.set_field("geometry_kind", "Goniometer JSON")
        self.set_field("poni_references", "")
        self.set_field("camera", ", ".join(setup.camera.to_xu()) if setup.camera is not None else "")
        self.set_field("source_motors", ", ".join(f"{role}={motor}" for role, motor in setup.source_motors))
        for key in ("camera", "source_motors"):
            self._rows[key].setToolTip("Defined by the selected XU calibration; change it in Calibrate.")

    def _calibration_mask_edited(self, *_args):
        if not self._setup_deferred and not self._setup_applying:
            path = self._value("mask_path")
            if self._calibration_form_mask is not None and self._calibration_form_mask[0] != path:
                self._calibration_form_mask = None
            self._calibration_mask_overridden = path != self._calibration_mask
            if hasattr(self, "run_bar"):
                self._refresh_inputs_view()
                self._show_readiness()
                self._sync_actions()

    def _confirm_calibration_camera(self, *_args):
        setup = self._calibration_setup
        if not self._calibration_xu and setup is not None and setup.preframe:
            self._calibration_confirmed = setup.identity if self._image_orientation() == setup.native_orientation else None
            self._edited()

    def _calibration_feedback(self):
        if self._setup_observer.computing:
            return "Checking calibration setup…", ""
        if self._calibration_problem:
            return self._calibration_problem, ""
        setup = self._calibration_setup
        if setup is None:
            return "", ""
        if setup.mask is not None and setup.mask.problem and not self._calibration_mask_overridden:
            return setup.mask.problem, ""
        if setup.preframe and not self._calibration_xu and self._calibration_confirmed != setup.identity:
            turn = setup.native_orientation
            recorded = "" if turn is None else f" {turn.rotation}°"
            camera = "" if turn is None else f" (choose {self._camera_caption(turn)})"
            return (f"Pre-frame calibration: confirm the recorded image turn{recorded} in Camera orientation"
                    f"{camera}. Recalibrate in the current frame or choose the validated XU partner."), ""
        if not self._calibration_xu and setup.camera is not None:
            if self._image_orientation() != setup.native_orientation:
                return "", f"Camera edited; calibration records {self._camera_caption(setup.native_orientation)}."
        return "", setup.warning

    @staticmethod
    def _camera_caption(orientation):
        from xrd_tools.core.geometry.camera import mounting_description, stitch_camera

        return mounting_description(stitch_camera(orientation))

    def _calibration_for_capture(self, *, fit=True):
        if not self._setup_observer.computing:
            self._refresh_calibration_setup()
        problem, _warning = self._calibration_feedback()
        if fit and not problem:
            problem = self._calibration_fit_problem()
        if problem:
            self._owner.revoke_preflight()
            self._prepared_revision = None
            raise ValueError(problem)

    def _calibration_fit_problem(self):
        from xrd_tools.integrate.calibration_setup import calibration_motor_zeros_agree

        setup = self._calibration_setup
        if (setup is None or setup.instrument is None or self._calibration_xu
                or self._value("geometry_kind") != "Goniometer JSON"):
            return ""
        edited, fitted = self._instrument(), setup.instrument
        if ((edited.geometry, edited.plane, edited.arm_senses()) !=
                (fitted.geometry, fitted.plane, fitted.arm_senses())
                or not calibration_motor_zeros_agree(edited.arm_zeros(), fitted.arm_zeros())):
            return "The edited detector arm differs from the calibration. Restore its geometry or fit it in Calibrate."
        return ""

    def _form_with_calibration(self):
        form = self.build_form()
        setup = self._calibration_setup
        if setup is None:
            return form
        mask = setup.mask
        expected_mask = (mask.sha256 if mask is not None and not self._calibration_mask_overridden
                         and form.mask_path == self._calibration_mask else None)
        if self._calibration_form_mask is not None and self._calibration_form_mask[0] == form.mask_path:
            expected_mask = self._calibration_form_mask[1]
        return replace(form, expected_calibration_assets=setup.content_identity, expected_mask_sha256=expected_mask)

    def _calibration_document(self):
        setup = self._calibration_setup
        return {
            "identity": list(setup.identity) if setup is not None else None,
            "mask_default": self._calibration_mask,
            "mask_overridden": self._calibration_mask_overridden,
            "form_mask": list(self._calibration_form_mask) if self._calibration_form_mask is not None else None,
            "confirmed": setup is not None and self._calibration_confirmed == setup.identity,
            "raw_initial": self._calibration_raw_initial,
            "native_draft": self._native_calibration_draft,
        }

    def _calibration_settings_snapshot(self):
        return (
            self._calibration_setup, self._calibration_problem, self._calibration_mask,
            self._calibration_mask_overridden, self._calibration_form_mask,
            self._calibration_confirmed, self._calibration_raw_initial,
            self._native_calibration_draft, self._calibration_xu, self._revision, self._prepared_revision, self._setup_observer.wanted,
        )

    def _restore_calibration_settings_snapshot(self, snapshot):
        (
            self._calibration_setup, self._calibration_problem, self._calibration_mask,
            self._calibration_mask_overridden, self._calibration_form_mask,
            self._calibration_confirmed, self._calibration_raw_initial,
            self._native_calibration_draft, self._calibration_xu, self._revision, self._prepared_revision, pending,
        ) = snapshot
        if pending is not None:
            self._setup_observer.forget()
            self._setup_observer.ask(pending)
        self._refresh_inputs_view()
        self._show_readiness()
        self._sync_actions()

    def _save_native_calibration_draft(self):
        draft = self._calibration_document()
        draft.pop("native_draft")
        return {
            **draft,
            "fields": {key: self._value(key) for key in ("camera", "source_motors", "detector_rows",
                        "detector_cols", "raw_dtype", "raw_header_skip", "mask_path")},
            "instrument": self._instrument().to_record(),
        }

    def _restore_calibration_draft(self, draft):
        from xrd_tools.session.instrument import InstrumentGeometry

        self._set_instrument(InstrumentGeometry.from_record(draft["instrument"]))
        for key, value in draft["fields"].items():
            self.set_field(key, value)
        self._calibration_mask = draft["mask_default"]
        self._calibration_mask_overridden = draft["mask_overridden"]
        form_mask = draft.get("form_mask")
        self._calibration_form_mask = tuple(form_mask) if form_mask is not None else None
        self._calibration_confirmed = self._calibration_setup.identity if draft["confirmed"] else None
        self._calibration_raw_initial = draft.get("raw_initial")

    def _show_early_ceiling(self, *_args):
        """Threshold Auto's ceiling as soon as the selection is committed, as Int shows it (maintainer,
        2026-09-30: "the threshold Auto doesn't show the saturation value"): what the selection gives
        without reading its images (Codex audit G-F2), a NeXus container's recorded value and data type,
        else the calibration detector's documented counter limit. Preview's per-scan value replaces it."""
        from xrd_tools.core.invalid import resolve_detector_saturation
        recorded = dtype = None
        if self._value("source_kind") == "NeXus" and self._source_paths:
            first = self._source_paths[0]
            read = _container_ceiling(first, _file_states(first))
            if read is not None:
                recorded, dtype = read
        ceiling = resolve_detector_saturation(
            recorded=recorded, detector=_calibration_detector(self._calibration_path()), dtype=dtype)
        self._show_auto_ceiling(() if ceiling is None else (
            (ceiling.value, "data type" if ceiling.source == "dtype" else "saturation"),))

    def _selection_key(self):
        return (self._value("source_kind"), self._source_paths, self._value("scan_mode"), str(self._value("scan")))

    def _selection_frames(self):
        """Counts from the shared Stitch/RSM selection owner, on a committed source edit."""
        from xrd_tools.analysis.stitch_sources import stitch_selection_frames
        if not self._source_paths:
            return None
        try:
            return stitch_selection_frames(self._source_selection())
        except (TypeError, ValueError):
            return None

    def _committed_frames(self):
        """(total, lines) of the committed selection shown, else None (a draft, or unknown)."""
        if self._frames is None or self._frames[0] != self._selection_key():
            return None
        return self._frames[1]

    def _frames_text(self):
        """" · N frames" for the committed selection shown, else "" (a draft, or unknown)."""
        frames = self._committed_frames()
        if frames is None:
            return ""
        admitted = self._source_admission
        checked = admitted is not None and admitted[1] is not None and not admitted[1].skipped
        noun = "frame" if checked or self._value("source_kind") == "NeXus" else "SPEC point"
        return f" · {frames[0]} {noun}{'s' * (frames[0] != 1)}"

    def _frames_tooltip(self):
        """Each output's frames for the committed selection shown (maintainer, 2026-09-30: "a tooltip when
        hovering over it shows the number of images per scan"), else ""."""
        frames = self._committed_frames()
        if frames is None:
            return ""
        lines = frames[1][:_FRAME_TIP_LINES]
        more = len(frames[1]) - len(lines)
        admitted = self._source_admission
        checked = admitted is not None and admitted[1] is not None and not admitted[1].skipped
        if not checked and self._value("source_kind") == "Spec":
            lines = tuple(line.replace("frames", "SPEC points").replace("frame", "SPEC point") for line in lines)
        return "\n".join(["Frames per scan:" if checked or self._value("source_kind") != "Spec"
                         else "SPEC points per scan:", *lines]
                         + [f"… {more} more"] * (more > 0))

    def _refresh_gi_catalog(self, *_args):
        """On a committed source or scan edit, never a draft: another first scan's motors are the
        incidence and tilt choices (the page's one source read, Codex audit G-F2)."""
        if self._gi["enabled"] and self._gi_catalog_now() != self._gi_catalog:
            self._render_gi()
            self._edited()  # a default motor may have changed

    def _automatic_names(self, kind, sources):
        """The result names the selection gets when Result names is blank, as Int names results:
        a NeXus container's stem, _gi for grazing incidence. A SPEC scan's is its images' name, which
        only Preview reads (Codex audit G-F2: no folder is listed on an edit)."""
        from xrd_tools.analysis.stitch_sources import int_scan_name
        from xrd_tools.io.output_path import generated_artifact_family, scan_family
        gi = self._gi["enabled"]
        if kind == "Spec":
            return "auto · as Int names the scan's images" + (", with _gi" if gi else "")
        if kind != "NeXus" or not sources:
            return "automatic"
        try:
            return "auto · " + generated_artifact_family(
                scan_family([int_scan_name(path) for path in sources]), grazing_incidence=gi)
        except ValueError:
            return "automatic"

    def _refresh_inputs_view(self):
        """Int's section headers; the automatic image folder, stem and result names."""
        if "output_family" not in self._rows:  # the Advanced rows are still being built
            return
        from xrd_tools.sources.grouping import parse_stitch_scan_groups
        value = self._value
        kind = value("source_kind")
        sources = tuple(Path(path) for path in self._source_paths)
        spec = sources[0] if sources and kind == "Spec" else None
        scans = str(value("scan") or "")
        # a Directory stitches every scan it finds: its stem hint names no scan number
        first = re.match(r"\s*\[?\s*(\d+)", scans) if kind == "Spec" else None
        self._rows["image_dir"].editor.setPlaceholderText(
            f"auto · {spec.parent}" if spec else "auto · the SPEC file's folder")
        self._rows["image_stem"].editor.setPlaceholderText(
            f"auto · {spec.stem if spec else '<SPEC name>'}_scan{first[1] if first else '<N>'}_")
        self._rows["output_family"].editor.setPlaceholderText(self._automatic_names(kind, sources))
        self.controls.apply_card_visibility(str(value("project_root") or ""))  # Int's gate: a Project first
        calibration = str(value("geometry_path") or "").strip()
        mask = str(value("mask_path") or "").strip()
        xu = value("backend") == "xrayutilities histogram"
        project_ready, calibration_found, mask_found, arm_problem, gone = self._ask_disk(
            value("project_root") or "", calibration, mask, sources, xu)
        setup_problem, setup_warning = self._calibration_feedback()
        experiment_ready = bool(calibration) and calibration_found and mask_found
        arm_problem = setup_problem or arm_problem
        detector = ControlsPanel._detector_status(tuple(  # Int's Detector status: fitted, or a mask
            replace(self._fields[key], value=value(key)) for key in ("geometry_path", "mask_path")))
        self._detector_card.status.setText(detector)
        self._detector_card.status.setVisible(bool(detector))
        arm_problem = arm_problem if experiment_ready else None
        experiment_ready = experiment_ready and arm_problem is None
        present = bool(sources) and not gone
        try:
            groups = len(parse_stitch_scan_groups(scans)) if kind == "Spec" and value("scan_mode") != "Stitch All" else None
        except ValueError:
            groups = 0
        if kind == "Spec":
            text = f"{len(sources)} SPEC file{'s' * (len(sources) != 1)} · " + (
                "all scans" if groups is None else f"{groups} output{'s' * (groups != 1)}") + self._frames_text()
        elif kind == "Directory":
            text = (f"{sources[0].name} + subfolders" if value("subdirs") else sources[0].name) if sources else ""
            text += " · filtered" if sources and str(value("name_filter")).strip() else ""
        else:
            text = f"{len(sources)} {'NeXus file' if kind == 'NeXus' else f'{kind} source'}{'s' * (len(sources) != 1)}"
        source_ready = present and groups != 0
        source_problem = ""
        if kind == "Spec" and source_ready:
            if self._source_admission is None:
                source_ready, source_problem = False, "Checking detector images…"
            else:
                _request, resolution, source_problem = self._source_admission
                source_ready = resolution is not None and bool(resolution.groups)
                if resolution is not None and resolution.skipped:
                    path, scan, reason = resolution.skipped[0]
                    source_problem = f"{Path(path).name} · scan {scan}: {reason}"
                elif resolution is not None and resolution.refused:  # its output is refused at its turn; Run runs
                    from xrd_tools.analysis.stitch_sources import planned_group_label
                    _place, group, reason = resolution.refused[0]
                    source_problem = f"{planned_group_label(group)}: {reason}"
        refused = next((f"{self._fields[key].label}: {self._rows[key].refusal()}" for key in _INTEGER_FIELDS
                        if key in self._rows and self._rows[key].refusal()), "")
        self.controls.source_card.set_status_text(text if sources else "")
        self.controls.source_card.status.setToolTip(self._frames_tooltip() if sources else "")
        map_mode = self._mode == "Stitch 2D"
        try:
            processing_ready = all(int(str(value(key))) > 0 for key in (
                ("npt_1d", "npt_rad_2d", "npt_azim_2d") if map_mode else ("npt_1d",)))
        except ValueError:
            processing_ready = False
        try:
            self._normalization_selection()
            normalization_need = ""
        except ValueError as error:  # what the Normalization choice still reads
            normalization_need, processing_ready = str(error), False
        self.controls.processing_card.set_status_text(
            f"{self._mode.lower()} · " + ("xrayutilities" if xu else "multigeometry"))
        # What each input still needs, in a few words, as Int's "Needs …" (maintainer, 2026-09-30:
        # "slightly more descriptive (but brief) messages")
        needs = {}
        if not project_ready:
            needs["project"] = "an existing Project folder" if str(value("project_root")).strip() else "a Project folder"
        if self._format_choice:  # older settings disagree: one Data format now serves every source (its tooltip)
            needs["project"] = ", ".join(filter(None, (needs.get("project"), "a Data format choice")))
        if not experiment_ready and not arm_problem:
            needs["experiment"] = ("a calibration" if not calibration else
                                   f"the calibration {Path(calibration).name} (not found)"
                                   if not calibration_found
                                   else f"the mask {Path(mask).name} (not found)")
        if self._gi["enabled"] and self._gi_corrections_error:  # an incomplete corrections row, named
            needs["experiment"] = ", ".join(filter(None, (needs.get("experiment"),
                                                          f"complete GI corrections ({self._gi_corrections_error})")))
        elif (self._gi["enabled"] and self._gi_corrections_spec is not None
              and self._gi_corrections_spec.refraction):  # held in 1.2.25 (GI-CORRECTIONS-1222 event 4, B1)
            needs["experiment"] = ", ".join(filter(None, (
                needs.get("experiment"), "GI corrections without refraction (Stitch applies the intensity "
                                         "corrections; refraction comes in a later release)")))
        if not source_ready:
            needs["source"] = source_problem or ({"Spec": "SPEC files", "NeXus": "NeXus files", "Directory": "a source folder"}
                               .get(kind, "a source") if not sources else f"{gone[0]} (not found)" if gone
                               else "a scan selection such as 1,2,[3-5]")
        elif refused:  # an Advanced whole number (its row outlines it and says why)
            needs["source"] = refused
        if not processing_ready:
            needs["processing"] = normalization_need or "Pts above 0"
        checks = ((self.controls.project_card, "project"), (self.controls.experiment_card, "experiment"),
                  (self.controls.source_card, "source"), (self.controls.processing_card, "processing"))
        for card, key in checks:
            problem = f"Needs {needs[key]}" if key in needs else ""
            if key == "source" and source_problem:
                problem = source_problem
            elif key == "experiment" and arm_problem:
                problem = arm_problem
            card.set_valid_marker(not problem, problem)
        # As Int's readiness line; Run then checks the inputs in full (Preview's preflight).
        self._run_ready = not arm_problem and not needs
        if arm_problem:  # the calibration's arm and the Geometry disagree: a sentence of its own
            self._readiness = (arm_problem, False)
        elif any(key != "source" for key in needs):
            self._readiness = ("Needs " + ", ".join(needs.values()), False)
        elif source_problem:
            self._readiness = (source_problem, False)
        elif needs:
            self._readiness = ("Needs " + ", ".join(needs.values()), False)
        else:
            self._readiness = (f"Ready · {self._mode} · {self._ready_text(kind, sources, scans, groups)}", True)
        if setup_warning and self._readiness[1]:
            self._readiness = (" · ".join((self._readiness[0], setup_warning)), self._readiness[1])
        if not self._calibration_xu:
            self._tip("camera", " ".join(filter(None, (self._camera_purpose, setup_problem or setup_warning))))

    def _ready_text(self, kind, sources, scans, groups):
        """What a Run stitches, briefly: the SPEC file and scans (or the folder and its options, or the
        NeXus files), the backend, and grazing incidence when it is on."""
        value = self._value
        if kind == "Spec":
            label = sources[0].name if len(sources) == 1 else f"{len(sources)} SPEC files"
            shown = scans.strip()
            if groups is None:
                text = f"{label}, all scans"
            elif len(shown) <= 24:
                text = f"{label}, scan{'s' * any(mark in shown for mark in ',-[')} {shown}"
            else:
                text = f"{label}, {groups} scan groups"
            outputs = (groups or 0) * len(sources)
            text += (f" → {outputs} outputs" if outputs > 1 else "") + self._frames_text()
        elif kind == "Directory":
            text = f"every scan in {sources[0].name}" + (" and its subfolders" if value("subdirs") else "")
            name_filter = str(value("name_filter")).strip()
            text += f" matching “{name_filter}”" if name_filter else ""
        elif kind == "NeXus":
            text = (sources[0].name if len(sources) == 1 else f"{len(sources)} NeXus files") + " → 1 output"
        else:  # a kind a settings file names that this version lacks (it is refused before a Run)
            text = f"{len(sources)} {kind} source{'s' * (len(sources) != 1)}"
        text += " · " + ("xrayutilities" if value("backend") == "xrayutilities histogram" else "pyFAI MultiGeometry")
        if self._gi["enabled"]:
            text += f" · grazing {value('unit')}"
        return text

    def _backend_changed(self, *_args):
        xu = self._value("backend") == "xrayutilities histogram"
        if xu and not self._calibration_xu and not self._setup_deferred:
            self._native_calibration_draft = self._save_native_calibration_draft()
        self._calibration_xu = xu
        self._sync_advanced()
        self.set_field("q_max", "5.2" if xu else "6.2")
        self._load_calibration_selection()
        self._sync_actions()

    def _sync_advanced(self):
        """XU always applies its solid angle and has no uncertainty or sample-position
        model; polarization, dark, flat and the frame check apply to both backends."""
        xu = self._value("backend") == "xrayutilities histogram"
        for key, enabled in (("frame_check", True), ("xu_coverage", xu), ("sample_position", not xu),
                             ("solid_angle", not xu), ("error_model", not xu)):
            self._fields[key] = replace(self._fields[key], enabled=enabled)
            self._rows[key].apply_field(self._fields[key])

    def _sync_goniometer_mapping(self, *_args):
        """Bind every position the goniometer JSON declares (Angle mapping, Advanced) to the
        motor of its circle under Calibrate ▸ Geometry (del_value → the del motor; in fourc or
        twoc del is the 2θ circle), so a calibration file's position names never have to match
        the scan's. A position that names no circle keeps the motor the mapping gives it, else
        its name without its suffix. PONI + offsets keeps the del/nu positions its mapping
        names (a fresh one maps the Geometry's arm), one reference each. XU owns its mapping.
        """
        if not hasattr(self, "advanced") or self._value("backend") == "xrayutilities histogram":
            return
        geometry = self._instrument()
        try:
            given = dict(_parse_pairs(self._value("source_motors") or ""))
        except ValueError:
            given = {}
        if self._value("geometry_kind") == "Goniometer JSON":
            positions = _goniometer_positions(self._calibration_path())
        else:  # PONI + offsets: the circles the mapping names (a loaded form's, kept as it is);
            # a fresh mapping takes the Geometry's arm
            positions = tuple(name for name in ("del", "nu") if name in given) or tuple(
                circle for circle, motor in zip(("del", "nu"), geometry.stitch_arm()) if motor is not None)
            self._sync_poni_references(positions)
        if not positions:
            return
        pairs = []
        for name in positions:
            circle = geometry.circle_for_position(name)
            motor = geometry.motor(circle) if circle else given.get(name) or _POSITION_SUFFIX.sub("", name) or name
            pairs.append(f"{name}={motor}")
        if ", ".join(pairs) != self._value("source_motors"):
            self.set_field("source_motors", ", ".join(pairs))

    def _sync_poni_references(self, positions):
        """PONI + offsets: one reference angle per arm circle (0 unless one is given)."""
        try:
            given = dict(_parse_pairs(self._value("poni_references") or ""))
        except ValueError:
            given = {}
        text = ", ".join(f"{name}={given.get(name, '0')}" for name in positions)
        if text != self._value("poni_references"):
            self.set_field("poni_references", text)

    def _mapping_edited(self, *_args):
        """An edited Angle mapping: a circle's position renames that circle's motor under
        Geometry; any other position keeps the motor given here."""
        try:
            pairs = _parse_pairs(self._value("source_motors") or "")
        except ValueError as error:
            self._status(str(error), ready=False)
            return
        self._adopt_mapping(pairs)

    def _calibration_pair(self, calibration, xu):
        """Name the Calibration's files on its row; return why Backend xrayutilities cannot use
        it (a pyFAI file with no partner made from it), else None."""
        from xrd_tools.integrate.stitch_calibration import xu_partner_path
        path = Path(calibration)
        if _goniometer_record(path) is None:  # an xrayutilities calibration, or a PONI
            self._rows["geometry_path"].setToolTip("")
            return None
        partner_file = xu_partner_path(path)
        partner, problem = _xu_partner(str(path), str(self._value("project_root") or ""), _file_states(
            path, partner_file, partner_file.with_name(partner_file.name + ".provenance.json")))
        if problem:
            self._rows["geometry_path"].setToolTip(
                f"pyFAI MultiGeometry reads {path.name}; it has no xrayutilities file ({partner_file.name}).")
            return problem if xu else None
        self._rows["geometry_path"].setToolTip(
            f"pyFAI MultiGeometry reads {path.name}; xrayutilities histogram reads {Path(partner).name}, saved with it.")
        return None

    def _arm_problem(self):
        """Why the calibration cannot drive the Geometry's detector arm (None when it can):
        the circles it moves and holds come from what it is bound to — a goniometer JSON's
        transformation, a PONI + offsets form's del/nu mapping — never from position names."""
        geometry = self._instrument()
        try:
            bindings = tuple(_parse_pairs(self._value("source_motors") or ""))
        except ValueError:
            return None  # the form refuses a malformed mapping itself
        if self._value("backend") == "xrayutilities histogram":  # the XU calibration's own mapping
            moving = {name for name, _motor in bindings} & {"del", "nu"}
            if not moving:
                return None  # an unusable XU calibration is refused where it is read
            return geometry.arm_mismatch(moving, {"del", "nu"} - moving)
        if self._value("geometry_kind") != "Goniometer JSON":  # PONI + offsets: del and/or nu
            moving = {name for name, _motor in bindings} & {"del", "nu"}
            # a mapping naming neither is refused by the form itself
            return geometry.arm_mismatch(moving, {"del", "nu"} - moving) if moving else None
        path = self._calibration_path()
        if _goniometer_record(path) is None:
            return None  # an unreadable calibration is refused where it is read
        state = path.stat()
        found = _bound_arm(str(path), state.st_mtime_ns, state.st_size, bindings)
        if found[0] == "ok":
            return geometry.arm_mismatch(found[1], found[2])
        if None not in geometry.stitch_arm():
            return None  # psic holds no circle: the operation reads the calibration itself
        return (f"This calibration's detector arm cannot be established ({found[1]}), and "
                f"{geometry.geometry} holds a detector circle at zero. Choose psic under Calibrate ▸ "
                "1 · Instrument, or calibrate its 2θ arm.")

    def _instrument(self):
        """The diffractometer and motor names: Calibrate ▸ 1 · Instrument (saved with the
        settings); older settings name the del and nu motors, or the Angle mapping does. An older
        window's normal-incidence zero becomes its circle's motor zero (Codex review F1)."""
        from xrd_tools.session.instrument import InstrumentGeometry
        from xdart.gui.tabs.calibration.dialog import migrated_instrument
        if self._calibration_dialog is not None:
            return self._calibration_dialog.geometry_editor.value()
        saved = self._calibration_settings or {}
        try:
            return migrated_instrument(InstrumentGeometry.from_record(saved["instrument_geometry"]), saved)
        except (KeyError, ValueError, TypeError):
            pass
        fields = saved.get("fields") or {}
        motors = {circle: fields[f"{circle}_motor"] for circle in ("del", "nu")
                  if isinstance(fields.get(f"{circle}_motor"), str) and fields[f"{circle}_motor"].strip()}
        if not motors:
            try:
                pairs = _parse_pairs(self._value("source_motors") or "")
            except ValueError:
                pairs = ()
            default = InstrumentGeometry()
            motors = {circle: motor for position, motor in pairs
                      if (circle := default.circle_for_position(position)) in ("del", "nu")}
        return migrated_instrument(InstrumentGeometry("psic", tuple(motors.items())), saved)

    def _set_instrument(self, geometry):
        """Keep one geometry: the calibration window's, or the settings it will open with."""
        if self._calibration_dialog is not None:
            self._calibration_dialog.set_instrument(geometry)
            return
        saved = dict(self._calibration_settings or {"fields": {}, "choices": {}})
        saved["instrument_geometry"] = geometry.to_record()
        self._calibration_settings = saved
        self._instrument_changed()

    def _instrument_changed(self, *_args):
        """The mapping follows the new geometry, and readiness and any prepared plan are
        rechecked: the calibration may no longer drive its arm. The GI card shows nothing of the
        geometry (Preview decides the sample circles, G-F2), so it is not rebuilt: rebuilding it on
        every Diffractometer keystroke and on Read metadata closed the calibration window on macOS
        (maintainer, 2026-09-29)."""
        if not self._setup_applying and not self._setup_deferred:
            self._sync_goniometer_mapping()
            self._edited()

    def _adopt_mapping(self, pairs):
        """Explicit position → motor pairs (a loaded form) become the geometry's motors (its plane
        and motor zeros kept)."""
        geometry = self._instrument()
        motors = dict(geometry.motors)
        for position, motor in pairs:
            circle = geometry.circle_for_position(position)
            if circle is not None:
                motors[circle] = motor
        self._set_instrument(replace(geometry, motors=tuple(motors.items())))

    def _refresh_xu_geometry(self, *_args, calibration=None):
        """Present asset-owned settings through the existing strict admission owner."""
        if self._value("backend") != "xrayutilities histogram":
            return
        calibration_given = calibration  # a Preview's outcome passes the calibration it used
        from xrd_tools.analysis.xu_stitch_calibration import (
            XuStitchCalibrationInput, capture_xu_stitch_calibration,
        )
        try:
            if calibration is None:
                from xrd_tools.integrate.stitch_calibration import xu_calibration_path
                project = Path(self._value("project_root"))
                calibration = capture_xu_stitch_calibration(
                    XuStitchCalibrationInput(xu_calibration_path(self._calibration_path(), project)),
                    project_root=project)
            acquisition = calibration.projection.value["acquisition"]
        except (ValueError, TypeError, OSError):
            values = {"source_motors": "", "camera": ""}
            tip = "Select a valid XU calibration to inspect its angle mapping and camera."
        else:
            from xrd_tools.core.geometry.camera import DetectorCamera
            values = dict(source_motors=", ".join(  # a single 2θ arm's asset names no nu motor
                f"{name}={source}" for name, source in acquisition["source_motors"].items() if source),
                camera=camera_text(ImageOrientation(rotation=90 * acquisition["image_rotation_quarter_turns"],
                                                    flip_horizontal=acquisition.get("image_flip", False)),
                    frame=DetectorCamera(*calibration.projection.value["xrayutilities"]["camera"])))
            tip = "Defined by the selected XU calibration; change it in Calibrate."
        values.update(geometry_kind="Goniometer JSON", poni_references="")
        changed = False
        for key, value in values.items():
            field = replace(self._fields[key], value=value)
            if key == "camera":
                field = _camera_field(field, value)
            changed = changed or field.value != self._fields[key].value
            self._fields[key] = field
            self._rows[key].apply_field(field)
            self._rows[key].setToolTip(tip)
        # readiness rechecks the arm the calibration's own mapping names. A Preview's own outcome (its calibration
        # given) is no edit unless a row changed: one unprepared it and let a late source check replace its summary
        # (XU-QUEUE, maintainer 2026-10-09)
        if changed or calibration_given is None:
            self._edited()

    def _browse(self, key):
        """Browse as Int does: the last folder picked, the same file types for the same inputs."""
        if self._live_watcher.busy:
            return
        from xdart.gui.widgets import file_dialogs as dialogs
        kind = self._value("source_kind")
        folders = {"project_root": "Choose folder", "output_path": "Choose processed-data folder",
                   "image_dir": "Choose images folder"}
        files = {"geometry_path": ("Choose calibration", dialogs.CALIBRATION_FILTER),
                 "mask_path": ("Choose detector mask", dialogs.MASK_FILTER),
                 "dark_path": ("Choose dark", dialogs.CORRECTION_FILTER),
                 "flat_path": ("Choose flat field", dialogs.CORRECTION_FILTER)}
        current = self._source_paths[0] if key == "spec_path" and self._source_paths else self._value(key)
        common = dict(current=str(current or ""), fallback=str(self._value("project_root") or ""))
        if key in folders or key == "spec_path" and kind == "Directory":
            picks = dialogs.browse(self, folders.get(key, "Choose folder"), folder=True, **common)
        elif key == "spec_path":
            if kind == "Spec":  # SPEC files have no extension: only they are listed
                picks = dialogs.browse_spec(self, "Choose SPEC files", many=True, **common)
            else:
                picks = dialogs.browse(self, "Choose source files", many=True, **common,
                                       file_filter=dialogs.NEXUS_FILTER)
            if picks:
                self.set_sources(picks)
            return
        else:
            title, file_filter = files.get(key, ("Choose " + self._fields[key].label, dialogs.ANY_FILTER))
            picks = dialogs.browse(self, title, file_filter=file_filter, **common)
        if picks:
            self.set_field(key, picks[0])

    def build_form(self):
        problem = self._arm_problem()  # Run and Preview never stitch another instrument's arm
        if problem:
            raise ValueError(problem)
        value = self._value
        kind = (StitchGeometryKind.PYFAI_GONIOMETER_JSON if value("geometry_kind") == "Goniometer JSON"
                else StitchGeometryKind.PONI)
        orientation = camera_orientation(value("camera"))  # the detector camera's turn and mirror
        chosen = self._normalization_selection()  # decision 4's choice (ValueError: readiness names it)
        monitor = chosen.monitor or ""
        foil_normalization = None if chosen.foil is None else StitchFoilNormalization(
            MetadataColumnSelector(chosen.foil), chosen.lengths,
            None if chosen.exposure is None else MetadataColumnSelector(chosen.exposure),
            None if chosen.transmission is None else MetadataColumnSelector(chosen.transmission))
        selection = self._source_selection()
        conditioning = StitchConditioning(self._threshold_mode,
            value("threshold_min") if self._threshold_mode == "manual" else None,
            value("threshold") if self._threshold_mode == "manual" else None)
        native = dict(source_selection=selection,
            unit="2th_deg" if value("unit") == "2θ (°)" else "q_A^-1",
            conditioning=conditioning, mask_path=str(value("mask_path")) or None,
            output_family=str(value("output_family")).strip() or None,
            frame_screen=_FRAME_CHECKS[value("frame_check")])
        polarization = str(value("polarization")).strip()
        try:
            factor = float(polarization) if polarization else None
        except ValueError as error:
            raise ValueError("Polarization must be a number from -1 to 1, or blank") from error
        cutoff = str(value("flat_cutoff")).strip()
        try:
            fraction = float(cutoff) / 100.0 if cutoff else 0.1
        except ValueError as error:
            raise ValueError("Flat cutoff must be a percentage from 0 to below 100") from error
        hot, dead, frames = bad_pixel_values(value("hot_pixels"), value("hot_cutoff"), value("dead_pixels"),
                                             value("unchanged_frames"))
        native.update(polarization_factor=factor,
                      dark_path=str(value("dark_path")).strip() or None,
                      flat_path=str(value("flat_path")).strip() or None,
                      flat_min_fraction=fraction,
                      hot_pixel_cutoff=hot, dead_pixels=dead, unchanged_frames=frames)
        if value("backend") != "xrayutilities histogram":
            native.update(
                sample_position=_SAMPLE_POSITIONS[value("sample_position")],
                correct_solid_angle=value("solid_angle") == "On",
                error_model="poisson" if value("error_model") == "Poisson" else None)
        if ";" in str(value("output_family")):
            native.update(output_family=None,
                output_families=tuple(part.strip() for part in str(value("output_family")).split(";")))
        output = str(value("output_path"))
        if not output:
            output = processed_data_folder(value("project_root"))
        directory = Path(output)
        if not directory.is_absolute():
            directory = Path(value("project_root")) / directory
        map_mode = self._mode == "Stitch 2D"
        output = str(directory / ("stitch_stitch2d.nexus" if map_mode else "stitch_stitch1d.nexus"))
        if map_mode:  # the map on its own axis and ranges, as Int 2D's (Auto: the frames' own extent)
            native.update(mode="2d", npt_rad_2d=int(value("npt_rad_2d")), npt_azim_2d=int(value("npt_azim_2d")),
                          chi_range=None if value("chi_auto") else (float(value("chi_min")), float(value("chi_max"))),
                          map_unit=STANDARD_2D_AXES.get(value("map_axis"), "q_A^-1"),  # Grazing's maps: Q
                          map_radial_range=None if value("map_auto")
                          else (float(value("map_min")), float(value("map_max"))))
        if value("backend") == "xrayutilities histogram":
            native.update(allow_extrapolation=self._value("xu_coverage") == "Allow extrapolation (warn)")
        return StitchToolForm(
            project_root=value("project_root"),
            spec_path=self._source_paths[0], scan=value("scan"),
            image_dir=value("image_dir") or value("project_root"), image_stem=value("image_stem"),
            detector_shape=(int(value("detector_rows")), int(value("detector_cols"))),
            raw_dtype=value("raw_dtype"), raw_header_skip=int(value("raw_header_skip")),
            frame_selector=StitchFrameSelector(int(value("frame_start")),
                None if not str(value("frame_stop")).strip() else int(value("frame_stop")), int(value("frame_step"))),
            geometry_path=self._calibration_path() if value("geometry_path") else "", geometry_kind=kind,
            source_motors=_parse_pairs(value("source_motors")),
            poni_references=(_parse_references(value("poni_references"))
                             if kind is StitchGeometryKind.PONI else ()),
            image_rotation=orientation.rotation, image_flip=orientation.flip_horizontal,
            threshold=None if value("threshold") is None or not str(value("threshold")).strip() else float(value("threshold")),
            q_range=None if value("radial_auto") else (float(value("q_min")), float(value("q_max"))), npt_1d=int(value("npt_1d")),
            chi_range_1d=None if value("chi1d_auto") else (float(value("chi1d_min")), float(value("chi1d_max"))),
            output_path=output, monitor_selector=MetadataColumnSelector(monitor) if monitor else None,
            foil_normalization=foil_normalization,
            backend="xu_hist" if value("backend") == "xrayutilities histogram" else "multigeometry",
            max_frame_bytes=int(value("max_frame_mib")) * 1024 * 1024,
            gi=self._gi_value(),
            **native,
        )

    def load_form(self, form):
        """Restore a prepared form, including native source and conditioning intent. A GI form's
        results open on the GI axis this page last chose (view state, restored with the settings;
        Codex re-review R2-F3)."""
        if self._live_watcher.busy:
            return
        if form.source_selection is None:
            raise ValueError("the Stitch page takes a native source selection")
        setup = _UNREAD_CALIBRATION
        if form.expected_calibration_assets or form.expected_geometry_sha256 is not None:
            from xrd_tools.analysis.stitch_values import read_stitch_form_calibration

            setup = read_stitch_form_calibration(form)
            if (form.backend == "multigeometry" and form.expected_geometry_sha256 is not None
                    and setup.primary_sha256 != form.expected_geometry_sha256):
                raise ValueError("Calibration geometry changed since capture")
        if form.expected_mask_sha256 is not None:
            from xrd_tools.analysis.stitch_native import capture_mask

            capture_mask(form.mask_path, expected_sha256=form.expected_mask_sha256)
        self._setup_observer.release()
        with self._defer_calibration_setup():
            self._load_form_fields(form)
        self._refresh_calibration_setup(preserve=True, setup=setup)
        self._calibration_form_mask = ((form.mask_path, form.expected_mask_sha256)
                                       if form.expected_mask_sha256 is not None else None)
        accepted = self._calibration_setup if not self._calibration_problem else None
        if accepted is not None:
            if accepted.instrument is not None:
                with self._defer_calibration_setup():
                    self._set_instrument(accepted.instrument)
                    self._adopt_mapping(form.source_motors)
            default = accepted.mask
            self._calibration_mask = str(default.path or default.locator) if default is not None else None
            self._calibration_mask_overridden = form.mask_path != self._calibration_mask
            if accepted.preframe:
                self._calibration_confirmed = (accepted.identity
                                               if self._image_orientation() == accepted.native_orientation else None)
        self._edited()

    def _load_form_fields(self, form):
        fields = {key: getattr(form, key) for key in (
            "project_root", "spec_path", "scan", "image_dir", "image_stem", "raw_dtype",
            "raw_header_skip", "geometry_path", "threshold", "npt_1d", "output_path")}
        fields["threshold"] = "" if form.threshold is None else form.threshold
        fields.update(unit="Q (Å⁻¹)" if form.unit == "q_A^-1" else "2θ (°)",
            output_family=";".join(form.output_families) if form.output_families else form.output_family or "",
            mask_path=form.mask_path or "",
            geometry_kind="PONI + offsets" if form.geometry_kind is StitchGeometryKind.PONI else "Goniometer JSON",
            poni_references=", ".join(f"{key}={value}" for key, value in form.poni_references),
            backend="xrayutilities histogram" if form.backend == "xu_hist" else "pyFAI MultiGeometry",
            detector_rows=form.detector_shape[0], detector_cols=form.detector_shape[1],
            source_motors=", ".join(f"{key}={value}" for key, value in form.source_motors),
            camera=camera_text(ImageOrientation(rotation=form.image_rotation, flip_horizontal=form.image_flip)),
            frame_start=form.frame_selector.start_label,
            frame_stop="" if form.frame_selector.stop_label is None else form.frame_selector.stop_label,
            frame_step=form.frame_selector.step, radial_auto=form.q_range is None,
            frame_check=_choice(_FRAME_CHECKS, form.frame_screen),
            xu_coverage="Allow extrapolation (warn)" if form.allow_extrapolation else "Validated angles only",
            sample_position=_choice(_SAMPLE_POSITIONS, form.sample_position),
            solid_angle="On" if form.correct_solid_angle else "Off",
            polarization="" if form.polarization_factor is None else form.polarization_factor,
            error_model="Poisson" if form.error_model == "poisson" else "None",
            dark_path=form.dark_path or "", flat_path=form.flat_path or "",
            flat_cutoff=f"{100 * form.flat_min_fraction:g}",
            hot_pixels="Off" if form.hot_pixel_cutoff is None else "On",
            dead_pixels="On" if form.dead_pixels else "Off")
        if form.hot_pixel_cutoff is not None:  # Off keeps the page's cutoff for when it is turned on again
            fields.update(hot_cutoff=f"{form.hot_pixel_cutoff:g}")
        if form.bad_pixels.active:  # and its Unchanged frames
            fields.update(unchanged_frames=str(form.unchanged_frames))
        if form.q_range is not None:
            fields.update(q_min=form.q_range[0], q_max=form.q_range[1])
        fields.update(chi1d_auto=form.chi_range_1d is None)  # Auto is None: an explicit −180 to 180 stays
        if form.chi_range_1d is not None:
            fields.update(chi1d_min=form.chi_range_1d[0], chi1d_max=form.chi_range_1d[1])
        if form.mode == "2d":  # Auto is None, as saved: an explicit −180 to 180 stays explicit
            chi, radial = form.chi_range, form.map_radial_range
            if form.gi is None:  # a Grazing map's 2-D Axis is the one it opens on: the page's
                fields.update(map_axis="2θ-χ" if form.map_unit == "2th_deg" else "Q-χ")
            fields.update(npt_rad_2d=form.npt_rad_2d, npt_azim_2d=form.npt_azim_2d,
                          chi_auto=chi is None, map_auto=radial is None)
            if chi is not None:
                fields.update(chi_min=chi[0], chi_max=chi[1])
            if radial is not None:
                fields.update(map_min=radial[0], map_max=radial[1])
        foil = form.foil_normalization  # decision 4's choice, as the form holds it
        fields.update(monitor="None" if form.monitor_selector is None else form.monitor_selector.name)
        if foil is not None:
            fields.update(foil_column=foil.foil_selector.name,
                          exposure_column="None" if foil.exposure_selector is None else foil.exposure_selector.name,
                          foil_lengths=", ".join(f"{length:g}" for length in foil.absorption_lengths))
        fields.update(normalization=normalization.choice_from(
            fields["monitor"], fields.get("foil_column") if foil is not None else None,
            fields.get("exposure_column") if foil is not None else None))
        self.select_mode("Stitch 2D" if form.mode == "2d" else "Stitch 1D")
        for key, value in fields.items():
            self.set_field(key, value)
        # the form's own mapping and references, as saved: an earlier field change may have
        # synced them to the page's geometry meanwhile
        for key in ("source_motors", "poni_references"):
            self.set_field(key, fields[key])
        self._adopt_mapping(form.source_motors)  # the form's motors become the geometry's
        selection = form.source_selection
        # the form's own scan groupings; the files remembered for new scans (C-13) are the window's, kept
        self.point_images.restore({**self.point_images.document(),
                                   'choices': [dict(uri=uri, scan=scan, policy=policy.to_dict())
                                               for uri, scan, policy in selection.point_image_choices]})
        self.set_field("source_kind", selection.kind)
        self.set_sources(selection.paths)
        self.set_field("scan_mode", "Stitch All" if selection.stitch_all else "Select Scans")
        self.set_field("scan", selection.scans)
        self.set_field("output_path", str(Path(form.output_path).parent))
        self.set_field("image_dir", selection.image_dir)
        self.set_field("image_stem", selection.image_stem)
        self.set_field("subdirs", selection.recursive)
        self.set_field("name_filter", selection.name_filter)
        policy = form.conditioning or StitchConditioning()
        self._threshold_state = ThresholdState(policy.mode == "manual",
            policy.threshold_min, policy.threshold_max, policy.mode == "auto")
        for key, value in (("threshold_min", policy.threshold_min if policy.mode == "manual" else 0.),
                           ("threshold", policy.threshold_max), ("threshold_enabled", policy.mode != "off")):
            self._fields[key] = replace(self._fields[key], value=value)
        self._render_ranges()
        self._sync_advanced()
        self._load_gi(form.gi)

    def _commit_typing(self):
        """Commit a field still being typed in, before an action reads the inputs. A click on Run
        leaves the focus in the field on macOS, and disabling the controls for the action then
        committed it mid-check, which discarded the check as "Inputs changed" (live)."""
        focused = QtWidgets.QApplication.focusWidget()
        if isinstance(focused, QtWidgets.QLineEdit) and (self.isAncestorOf(focused)
                                                         or self.advanced.isAncestorOf(focused)):
            focused.clearFocus()  # the row commits on the focus-out, as Return or Tab would

    def _start(self, action, begin):
        if self._closing:
            return False
        if self._authoring_active():
            self._status("Finish the calibration or mask editor before starting another operation", ready=False)
            return False
        self._commit_typing()
        try:
            identity = begin()
        except (TypeError, ValueError, OSError) as error:
            self._queued_jobs.clear()
            self._status(str(error), ready=False)
            return False
        if identity is None:
            self._status("Finish the current operation first", ready=False)
            return False
        self._action_revision = self._revision
        self._action_view_revision = self._view_revision
        self._started = time.monotonic()
        self._status(action)
        self._timer.start()
        self._sync_actions()
        return True

    def begin_preview(self):
        if self._live_watcher.busy:
            return
        self._commit_typing()
        self._plan("preview")

    def _plan(self, then):
        """Plan this Preview's or Run's outputs off the GUI thread (``_plan_stitch_job``), then check, and on Run run,
        each at its own turn; one refused or failed is named and skipped and the next goes on (the maintainer,
        2026-12-01: "if one e scan is refused it should go on to the next", "per scan checks as they are processed").
        Run always plans and checks afresh: it does not reuse an earlier Preview's check."""
        if self._closing:
            return
        if self._authoring_active():
            self._status("Finish the calibration or mask editor before starting another operation", ready=False)
            return
        if (self._owner.busy or self._planning is not None or self._job_output is not None
                or self._owner.finalization is not StitchOwnerFinalization.NONE):  # a pending Retry keeps its result
            self._status("Finish the current operation first", ready=False)
            return
        self._commit_typing()
        try:
            if then == "preview":
                self._calibration_for_capture()
            form = self._form_with_calibration()
        except (TypeError, ValueError, OSError) as error:
            self._status(str(error), ready=False)
            return
        self._owner.set_form(form)
        self._owner.revoke_preflight()  # a new plan revokes the previous check at once, as a new preflight did
        self._prepared_revision = None
        self._job_form, self._job_revision = form, self._revision
        self._planning = (form, self._admitted_resolution(form), then)
        self._output_targets = ()
        self._after_prepare = then
        self._action_revision = self._revision
        self._action_view_revision = self._view_revision
        self._started = time.monotonic()
        self._planner.ask(self._planning)
        self._status("Preparing Preview…" if then == "preview" else "Checking the inputs…")
        self._sync_actions()

    def _plan_progress(self, request, progress):
        if request is self._planning:
            self._status(f"Finding the source's scans… {progress.completed} of {progress.total}")

    def _planned(self, request, terminal):
        """The plan returned: each output is then checked (and run) at its turn; a refusal of what every output
        shares (its paths, its names, its calibration) stops here, before any."""
        if request is not self._planning:
            return False
        self._planning = None
        then, self._after_prepare = self._after_prepare, None
        if self._closing:
            return False
        if then == "stopped" or terminal.status is OperationTerminalStatus.CANCELLED:
            self._status("Stopped before stitching", ready=False)
        elif terminal.status is OperationTerminalStatus.FAILED:
            self._status(terminal.failure_message or terminal.failure_type, ready=False)
        elif self._job_revision != self._revision:
            self._status("Inputs changed while checking · " + ("Run" if then == "run" else "Preview") + " again",
                         ready=False)
        else:
            self._start_outputs(terminal.payload, then)
        self._sync_actions()
        return True

    def _start_outputs(self, plan, then):
        self._plan_skipped = plan.skipped
        self._clear_outputs()
        self._job_action, self._job_total = then, len(plan.outputs)
        self._queued_jobs = list(plan.outputs)
        self._batch_started = time.monotonic()
        if not plan.outputs:
            self._finish_outputs()
            return
        self._prepare_next_output()

    def _clear_outputs(self):
        """The queue's state, emptied (Stop, an edit, a whole-run cause, or its end)."""
        self._queued_jobs.clear()
        self._job_output = None
        self._job_completed = 0
        self._job_failures, self._job_refusals, self._job_kept, self._pending_exports = [], [], [], []
        self._job_warnings, self._job_notes, self._preview_lines = [], [], []
        self._job_transmission = []
        self._job_ceilings = set()
        self._last_committed = None
        self._job_stopping = False

    def _output_name(self, output):
        """An output's file name, as its request will name it (its family's stable slot in the Save Path's folder)."""
        from xrd_tools.io.output_path import resolve_finite_output_target
        if not output.family:
            return output.label
        try:
            return resolve_finite_output_target(Path(self._job_form.output_path).parent, output.family,
                                                operation_token=f"stitch-{self._job_form.mode}").name
        except ValueError:
            return output.family

    def _queue_notes(self):
        """The skipped scans and warnings so far, and finalization notes, for the status line."""
        counts = ((len(self._plan_skipped), "scan skipped", "scans skipped"),
                  (len(self._job_warnings), "warning", "warnings"))
        notes = [f"{n} {one if n == 1 else many}" for n, one, many in counts if n]
        return ((f" · {', '.join(notes)} (Preview lists them)" if notes else "")
                + "".join(f" · {note}" for note in self._job_notes))

    def _skip_note(self):
        kept = len(self._job_kept)
        return f" · {kept} already stitched, skipped" if kept else ""

    def _prepare_next_output(self):
        """Check the queue's next output alone (its planned group, through the owner's one preflight); at the end,
        say what the queue did."""
        if self._closing:
            return
        while True:  # a loop, not recursion: a long run of unnamed refused outputs stays flat
            if self._job_stopping:  # Stop: the output at its turn settled, and nothing starts after it
                self._stop_outputs("Stopped")
                return
            if not self._queued_jobs:
                self._finish_outputs()
                return
            output = self._queued_jobs.pop(0)
            self._job_output = output
            if output.family:
                break
            # refused in the search before it could be named: refused at its turn, by its scans
            self._record_output_problem("Refused", output.refusal, name=output.label, advance=False)
        self._prepared_notes = self._queue_notes()
        if not self._start(f"Checking · {self._mode} · {output.index + 1}/{self._job_total}{self._skip_note()}"
                           f"{self._prepared_notes}",
                           lambda: self._owner.begin_preflight(planned_output=output)):
            self._clear_outputs()  # a whole-run cause (an open editor, a busy owner): the queue stops

    def _record_output_problem(self, kind, reason, name=None, advance=True):
        """Name the output at its turn as refused or failed (``kind``) with its reason, in the summary and the
        Preview, and (``advance``) go on to the next."""
        name = name or self._output_name(self._job_output)
        (self._job_refusals if kind == "Refused" else self._job_failures).append((name, reason))
        self._preview_lines.append(f"\n{self._job_output.index + 1}. {name} · {kind}: {reason}")
        if advance:
            self._prepare_next_output()

    def _working(self):
        """The owner works, or a Preview's or Run's queue is under way between its operations (its plan, or the output
        at its turn): what holds edits, settings and the calibration and mask windows (SKIP-REFUSED-SCANS-1224)."""
        return self._owner.busy or self._planning is not None or self._job_output is not None

    def _queue_current(self, update):
        return not update.stale and self._job_revision == self._revision and not self._closing

    def _stop_outputs(self, text):
        """A whole-run cause at an output's turn: the queue stops, saying what it had done."""
        done = self._summary() if (self._job_completed or self._job_failures or self._job_refusals) else ""
        self._clear_outputs()
        self._status(text + (f" · {done}" if done else ""), ready=False)

    def _summary(self):
        problems = [f"Refused: {'; '.join(f'{n}: {r}' for n, r in self._job_refusals)}"] if self._job_refusals else []
        if self._job_failures:
            problems.append(f"Failed: {'; '.join(f'{n}: {r}' for n, r in self._job_failures)}")
        return " · ".join([f"{self._job_completed} of {self._job_total} outputs saved", *problems])

    def _finish_outputs(self):
        """The queue's end. Preview shows every output's lines; Run says how many outputs were saved and names each
        refused or failed, the whole list in the run bar's tooltip."""
        action, total = self._job_action, self._job_total
        problems = [*(f"Refused: {name}: {reason}" for name, reason in self._job_refusals),
                    *(f"Failed: {name}: {reason}" for name, reason in self._job_failures)]
        sources = transmission_phrase(self._job_transmission)  # where each scan's transmission came from
        sources_note, sources_lines = (f" · {sources}", [sources]) if sources else ("", [])
        if action == "preview":
            done = len(self._job_kept)
            lines = [f"{total} stitched outputs"
                     + (f" · {done} already stitched with these settings (Append skips them)" if done else "")]
            if self._job_warnings:
                lines.extend(("\nWarnings", *self._job_warnings))
            lines.extend(self._preview_lines)
            if self._plan_skipped:
                lines.append("\nSkipped scans")
                lines.extend(f"{Path(path).name} · scan {scan}: {reason}" for path, scan, reason in self._plan_skipped)
            self.preview_text.setPlainText("\n".join(lines))
            counts = ((len(self._plan_skipped), "scan skipped", "scans skipped"),
                      (len(self._job_warnings), "warning", "warnings"),
                      (len(self._job_refusals), "refused", "refused"), (len(self._job_failures), "failed", "failed"))
            notes = [f"{n} {one if n == 1 else many}" for n, one, many in counts if n]
            self._prepared_notes = f" · {', '.join(notes)} (Preview lists them)" if notes else ""
            admitted = len(self._output_targets)
            self._clear_outputs()
            self.preview_dialog.show()
            self._status(f"Ready · {self._mode} · {total} outputs" + (f" · {done} already stitched" if done else "")
                         + self._prepared_notes + sources_note, ready=bool(admitted) and not problems,
                         tooltip="\n".join([*problems, *sources_lines] if problems else ()))
            return
        notes = self._queue_notes()
        if not total:
            self._clear_outputs()
            self._status("Nothing to stitch" + notes, ready=False)
            return
        elapsed = time.monotonic() - (self._batch_started or self._started)
        kept, pending, last = tuple(self._job_kept), tuple(self._pending_exports), self._last_committed
        if problems:
            text = (f"Complete · {self._job_completed} of {total} outputs · {elapsed:.2f} s{self._skip_note()} · "
                    + " · ".join(f"{kind}: {'; '.join(f'{n}: {r}' for n, r in items)}" for kind, items in (
                        ("Refused", self._job_refusals), ("Failed", self._job_failures)) if items) + sources_note)
            ready, tooltip = False, "\n".join([f"{self._job_completed} of {total} outputs saved", *problems,
                                               *sources_lines])
        elif last is None and kept:  # every output already stitched with these settings
            text = (f"Up to date · {len(kept)} {'output' if len(kept) == 1 else 'outputs'} already stitched "
                    "with these settings (Replace ⇄ stitches again)" + notes)
            current = self.browser.current_result()
            self._clear_outputs()
            self.open_result(next((target for target in kept if target == current), kept[0]),
                             completion_message=text, export_paths=kept)
            return
        else:
            text, ready, tooltip = (last[1] + self._skip_note() + notes + sources_note, "XYE_EXPORT_FAILED" not in notes,
                                    "")
        self._clear_outputs()
        if pending:  # outputs kept after the last saved one (or with none saved): their XYE companions now
            self.open_result(last[0] if last is not None else pending[-1], completion_message=text,
                             export_paths=pending, completion_ready=ready, completion_tooltip=tooltip)
            return
        self._status(text, ready=ready, tooltip=tooltip)

    def begin_run(self):
        if self._live_watcher.busy:
            return
        # Typing still in a field is part of this Run's inputs: committed first, it makes the check
        # below run again instead of Append reusing Preview's (Codex testing-fixes review F1).
        self._commit_typing()
        try:
            self._calibration_for_capture()
        except ValueError as error:
            self._status(str(error), ready=False)
            return
        # “Record angular coverage” is frozen here, at Run start, for every job of this Run (decision 6)
        self._run_angular_support = AngularSupportPolicy(enabled=bool(self._value("record_angular_support")))
        self._follow_save_path(again=True)  # C-15: the browser lists this Run's results as they finish
        if self.run_bar.is_live():
            self._begin_live()
            return
        self._plan("run")  # the outputs planned, then each checked and run at its own turn

    def _live_status(self, text, tooltip):
        self.run_bar.set_readiness_summary(text, ready=True, tooltip=tooltip, live=True)

    def _begin_live(self):
        from xrd_tools.sources.grouping import parse_stitch_scan_groups

        if self.active():
            return
        try:
            from xrd_tools.analysis.stitch_operation import _refuse_held_gi_refraction
            from xrd_tools.analysis.stitch_values import bind_stitch_form_assets

            form = self._form_with_calibration()
            _refuse_held_gi_refraction(form.gi)
            form = bind_stitch_form_assets(form)
            selection = form.source_selection
            if not Path(form.project_root).is_dir() or not Path(form.geometry_path).is_file():
                raise ValueError("Choose an existing Project and Calibration")
            static_single = selection.kind == "NeXus" or (
                selection.kind == "Spec" and not selection.stitch_all and len(selection.paths) == 1
                and len(parse_stitch_scan_groups(selection.scans)) == 1)
            if ((form.output_family or any(form.output_families))
                    and (not static_single or len(form.output_families) > 1)):
                raise ValueError("A custom result name in Live requires one static output group")
            read = dict(detector_shape=form.detector_shape, raw_dtype=form.raw_dtype,
                        raw_header_skip=form.raw_header_skip, rotation=0)
            observer = LiveScanObserver(selection, read, select_labels=form.frame_selector.select)
        except (OSError, ValueError, TypeError, IndexError) as error:
            self._status(f"Live refused: {error}", ready=False)
            return
        self._source_observer.release()
        self._prepared_revision = None
        self._live_config = (form, self.run_bar.get_cores(), self._run_angular_support,
                             self.run_bar.write_mode() == "Append")
        self._live_preview.start(observer, form, image_axis=(
            "qip_qoop" if self._value("map_axis") == "Qip-Qoop" else "q_chi"
        ))
        self._live_watcher.start(observer)

    def _dispatch_live(self, handoff):
        if (self._owner.busy or self._closing or self._authoring_active()
                or self._owner.finalization is not StitchOwnerFinalization.NONE):
            return False
        self._owner.set_form(self._live_config[0])
        identity = self._owner.begin_preflight(live_handoff=handoff)
        if identity is None:
            return False
        self._timer.start()
        return True

    def _accept_live(self, update, handoff):
        watcher = self._live_watcher
        command = update.identity.request
        reopen = update.identity is self._live_reopen
        if not reopen and command.live_handoff is not handoff and (
                command.execution is None or command.execution.request.live_handoff is not handoff):
            return False
        accepted = bool(command.execution is not None and command.execution.live_accepted)
        if accepted:
            watcher.accept(handoff)
        if update.progress is not None:
            return True
        outcome = update.outcome
        if reopen:
            self._live_reopen = None
            reason = ((outcome.finalization_message if outcome is not None else
                      f"Saved result readback failed: {update.failure_message}") or "Append-current skipped")
            watcher.settle(handoff, consumed=True, reason=reason)
        elif outcome is None:
            self._owner.retire_live_preflight(handoff)
            watcher.settle(handoff, consumed=accepted, reason=update.failure_message or "Stitch stopped")
        elif outcome.kind is StitchOwnerOutcomeKind.PREFLIGHT_READY:
            preflight = outcome.preflight
            if not watcher.watching or update.stale or len(preflight.requests) != 1:
                self._owner.retire_live_preflight(handoff)
                watcher.settle(handoff, consumed=False, reason="Live has no current Stitch preflight")
                return True
            request = preflight.requests[0]
            collision = watcher.reserve_request(handoff, request, stitch=True)
            if collision:
                self._owner.retire_live_preflight(handoff)
                watcher.settle(handoff, consumed=False, blocked=True, reason=collision)
            else:
                _form, cores, angular_support, append = self._live_config
                if self._owner.begin_run(workers=cores, angular_support=angular_support,
                                         live_append=append and 0 in preflight.unchanged) is None:
                    self._owner.retire_live_preflight(handoff)
                    watcher.refuse(handoff, "Stitch Run owner is busy", code="BUSY")
        elif outcome.kind is StitchOwnerOutcomeKind.LIVE_REFUSED:
            self._owner.retire_live_preflight(handoff)
            watcher.refuse(handoff, outcome.finalization_message, code=outcome.refusal_code,
                           target=outcome.live_blocked_target, assets=outcome.live_assets)
        elif outcome.kind is StitchOwnerOutcomeKind.LIVE_APPEND:
            self._owner.retire_live_preflight(handoff)
            watcher.accept(handoff, skipped=True)
            target = str(command.execution.request.module.output.target)
            self._live_reopen = self._owner.begin_reopen(target, export_paths=(target,))
            if self._live_reopen is None:
                watcher.settle(handoff, consumed=True, reason="Saved result readback could not start")
        elif outcome.kind is StitchOwnerOutcomeKind.RESULT:
            self._owner.retire_live_preflight(handoff)
            result = outcome.result
            terminal = result.terminal
            if terminal.disposition is ModuleDisposition.COMMITTED:
                target = str(result.request.module.output.target)
                if not self._closing:
                    self._mount_payload(target, result.payload,
                                        show=self._live_preview.native_saved(handoff.group, target))
                watcher.settle(handoff, consumed=True,
                               reason=outcome.finalization_message or f"Saved {Path(target).name}",
                               slot=watcher.committed_slot(handoff, terminal))
            elif accepted:
                watcher.settle(handoff, consumed=True, reason=terminal.diagnostic or terminal.code)
            else:
                watcher.refuse(handoff, terminal.diagnostic or terminal.code, code=terminal.code,
                               target=(result.request.live_target_revision
                                       if terminal.code.startswith("LIVE_OUTPUT_") else None),
                               assets=result.request.live_assets)
        else:
            message = outcome.finalization_message or "Saved result retained · Retry"
            watcher.accept(handoff, reason=message)
            self._status(message, ready=False)
        return True

    def open_result(self, path=None, *, completion_message="", export_paths=(),
                    completion_ready=True, completion_tooltip=""):
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        if path is None or isinstance(path, bool):
            from xdart.gui.widgets.file_dialogs import browse
            picks = browse(self, "Open stitched result", file_filter="NeXus (*.nexus)",
                           fallback=str(self._value("project_root") or ""))
            path = picks[0] if picks else ""
        if not path:
            return
        if not completion_message:  # Append follows the existing browser policy when the result is mounted.
            self._result_browser.set_directory(str(Path(path).absolute().parent))
        self._view_revision += 1
        if self._start("Opening saved result…", lambda: self._owner.begin_reopen(path, export_paths=export_paths)):
            self._open_completion = (completion_message, completion_ready, completion_tooltip)

    def stop(self):
        if self._live_watcher.busy:
            self._live_watcher.stop()
            self._owner.cancel()
            self._sync_actions()
            return ActionAccepted("stitch-live-stop")
        self._queued_jobs.clear()  # Stop stops the queue: the output at its turn is cancelled, the rest never start
        if self._job_output is not None:
            self._job_stopping = True
            self._status("Stopping…")
        if self._planning is not None:  # the plan is dropped: nothing is checked or stitched after it
            self._planning = None
            self._after_prepare = None
            self._planner.release()
            self._status("Stopped before stitching", ready=False)
        if self._after_prepare == "run":  # the check finishes; nothing is stitched after it
            self._after_prepare = "stopped"
            self._status("Stopping…")
        if self._owner.cancel():
            self._status("Stopping…")
        self._sync_actions()
        return ActionAccepted("stitch-stop")

    def _retry(self):
        begin = (self._owner.begin_retry_cleanup if self._owner.finalization is StitchOwnerFinalization.CLEANUP_PENDING
                 else self._owner.begin_retry_verification)
        self._start("Retrying finalization…", begin)

    def _status(self, text, *, ready=True, tooltip=""):
        self.run_bar.set_readiness_summary(str(text), ready=ready, tooltip=tooltip)

    def _show_readiness(self):
        """The readiness line; hovered, the full line and, when it counts the selection's frames, each scan's."""
        text, ready = self._readiness
        frames = self._frames_tooltip() if ready else ""
        self._status(text, ready=ready, tooltip=f"{text}\n\n{frames}" if frames else "")

    def _poll(self):
        update = self._owner.poll()
        if (update is not None and update.action is StitchOwnerAction.FRAME_READ
                and self._raw_request_revision != self._raw_revision):
            update = None  # cancelled/superseded frame work cannot repaint a newer frame or file
        handoff = self._live_watcher.handoff
        if update is not None and handoff is not None and self._accept_live(update, handoff):
            update = None
        if update is not None:
            if update.progress is not None:
                p = update.progress
                self._status(_progress_text(p.stage, p.completed, p.total))
            elif update.terminal_status is OperationTerminalStatus.FAILED:
                self._after_prepare = None
                reloading, self._reloading = self._reloading, None
                failure = update.failure_message or update.failure_type
                if update.action in (StitchOwnerAction.RUN, StitchOwnerAction.PREFLIGHT) and self._job_output is not None:
                    checking = update.action is StitchOwnerAction.PREFLIGHT
                    shared_setup = checking and update.failure_type == "StitchSharedSetupRefused"
                    refused = checking and update.failure_type == "StitchToolPreflightRefused"
                    if (not self._queue_current(update) or shared_setup
                            or (refused and failure.split(":", 1)[0] in _SHARED_REFUSALS)
                            or (checking and self._job_total == 1)):
                        self._stop_outputs(failure)  # a whole-run cause, or one output's own check, said as before
                    else:  # this output's own refusal or failure ("failed scans should be skipped")
                        self._record_output_problem("Refused" if refused else "Failed", failure,
                                                    name=Path(self._job_target).name if update.action is
                                                    StitchOwnerAction.RUN else None)
                else:
                    self._queued_jobs.clear()
                    self._status((f"Could not reload {Path(reloading).name}: " if update.action is StitchOwnerAction.REOPEN
                                  and reloading is not None else "") + failure, ready=False)
                if update.action is StitchOwnerAction.METADATA and self._metadata_current():
                    self._metadata_dialog.status.setText(update.failure_message or update.failure_type)
                if update.action is StitchOwnerAction.FRAME_READ and self._raw_request_revision == self._raw_revision:
                    self.scientific.show_raw_status("Image unavailable · " + (update.failure_message or update.failure_type))
                    if self._member_preferences is not None:
                        self._draw()
            elif update.terminal_status is OperationTerminalStatus.CANCELLED:
                self._clear_outputs()
                self._after_prepare = None
                self._reloading = None
                self._status("Cancelled")
            elif update.outcome is not None:
                self._accept_outcome(update)
        if not self._owner.busy:
            self._timer.stop()
            if self._raw_pending and self._job_output is None and self._planning is None:
                QtCore.QTimer.singleShot(0, self._request_raw)
            if self._reload_pending and self._job_output is None and self._planning is None:
                QtCore.QTimer.singleShot(0, self._request_reload)
        self._live_watcher.pump()
        self._sync_actions()

    def _accept_outcome(self, update):
        outcome = update.outcome
        if outcome.kind is StitchOwnerOutcomeKind.METADATA:
            if self._metadata_current():
                self._metadata_dialog.adopt_sources(outcome.metadata)
            self._status(f"Ready · saved {_kind_name(self._current_payload())} result")
        elif outcome.kind is StitchOwnerOutcomeKind.PREFLIGHT_READY:
            self._after_prepare = None
            if self._job_output is None:  # no queue asked for it (a check the queue's Stop or an edit retired)
                return
            if not self._queue_current(update):
                self._stop_outputs("Inputs changed while checking · " + (
                    "Run" if self._job_action == "run" else "Preview") + " again")
                return
            self._output_checked(outcome.preflight)
        elif outcome.kind is StitchOwnerOutcomeKind.FRAME_READ:
            if (self._raw_request_revision == self._raw_revision and not self._closing
                    and (self.scientific.raw_popup_shown() or self._member_preferences is not None)
                    and self._current_payload() is not None
                    and outcome.artifact_path == self._current_payload().inspection.path):
                if self._member_preferences is not None:
                    self._member_frame_view = outcome.frame_view
                    self._draw()
                else:
                    self._raw_frame_view = outcome.frame_view
                    self._render_raw()
                self._status(f"Ready · saved {_kind_name(self._current_payload())} result")
        elif outcome.kind is StitchOwnerOutcomeKind.REOPENED and self._reloading is not None:
            path, self._reloading = self._reloading, None
            if not self._closing and path in self._resident_paths():
                self._restore_payload(path, outcome.payload)
                self._status(f"Ready · saved {_kind_name(outcome.payload)} result")
        elif outcome.kind is StitchOwnerOutcomeKind.REOPENED:
            message, ready, tooltip = self._open_completion
            self._open_completion = ("", True, "")
            if self._action_view_revision == self._view_revision and not self._closing:
                self._mount_payload(outcome.artifact_path, outcome.payload)
                note = saved_frame_screen_note(outcome.payload.contributing_frames)
                if tooltip and outcome.finalization_message:
                    tooltip += f"\n{outcome.finalization_message}"
                self._status((message or (f"Ready · saved {_kind_name(outcome.payload)} result"
                                         + (f" · {note}" if note else "")))
                             + (f" · {outcome.finalization_message}" if outcome.finalization_message else ""),
                             ready=ready and not outcome.finalization_message, tooltip=tooltip)
        elif outcome.kind is StitchOwnerOutcomeKind.RESULT:
            result = outcome.result
            target = str(result.request.module.output.target)
            terminal = result.terminal
            current = self._job_output is not None and self._queue_current(update)
            if terminal.disposition is ModuleDisposition.COMMITTED:
                inputs_current = not update.stale and self._action_revision == self._revision
                if inputs_current and not self._closing:
                    self._mount_payload(target, result.payload)
                retry = update.action in (StitchOwnerAction.RETRY_CLEANUP, StitchOwnerAction.RETRY_VERIFICATION)
                elapsed = time.monotonic() - ((self._batch_started if not retry else None) or self._started)
                count = len(result.request.module.source.selected_labels)
                note = " · ".join(part for part in (
                    frame_screen_note(result.frame_screen),
                    result.bad_pixels and f"hot or dead pixels masked {hot_pixel_text(result.bad_pixels)}") if part)
                complete = f"Complete · {count} frames · {elapsed:.2f} s" + (f" · {note}" if note else "")
                if retry and inputs_current:
                    warning = outcome.finalization_message
                    self._status(complete + (f" · {warning}" if warning else ""), ready=not warning)
                    return
                self._job_completed += 1
                self._job_transmission.extend(stitch_transmission_members(result.request))
                self._pending_exports.clear()  # only a committed Run exports kept companions
                if outcome.finalization_message:
                    self._job_notes.append(outcome.finalization_message)
                self._last_committed = (target, complete)
                self._status(self._last_committed[1] + self._skip_note() + self._queue_notes(),
                             ready=not self._job_failures and not self._job_refusals)
                if current:
                    self._prepare_next_output()
                else:
                    self._stop_outputs(f"Saved {Path(target).name}, but the inputs changed: Run again")
                return
            notice = terminal.diagnostic or terminal.code
            if terminal.disposition is not ModuleDisposition.CANCELLED:  # "CODE: reason", as RSM's (D5)
                notice = terminal.code + (f": {terminal.diagnostic}" if terminal.diagnostic else "")
            if current and (terminal.disposition is ModuleDisposition.FAILED or (
                    terminal.disposition is ModuleDisposition.REFUSED and terminal.code not in _SHARED_REFUSALS
                    and self._job_total > 1)):
                # this output's own failure, or its own run's refusal (its output's Replace, its slot's lease):
                # named and skipped, and the queue goes on
                self._record_output_problem(
                    "Failed" if terminal.disposition is ModuleDisposition.FAILED else "Refused", notice,
                    name=Path(target).name)
            else:
                self._stop_outputs(f"{terminal.disposition.value}: {notice}")
        else:  # a retained result's Retry: the queue stops so the Retry is not lost
            self._stop_outputs(outcome.finalization_message or "Output retained · finalization retry required")

    def _output_checked(self, preflight):
        """The output at its turn checked: Preview lists it; Run skips it when Append finds it already stitched with
        these settings, and runs it otherwise."""
        output = self._job_output
        if self._job_action == "preview":  # a Run checks afresh each time: only a Preview's check is kept current
            self._prepared_revision = self._revision
        if self._job_stopping:  # Stop while it was checked: the check finished, and nothing is stitched after it
            self._stop_outputs("Stopped before stitching")
            return
        if not preflight.requests:  # its group found nothing to stitch at its turn
            self._record_output_problem("Refused", "STITCH_OUTPUT_EMPTY: nothing to stitch at its turn")
            return
        request = preflight.requests[0]
        target = str(request.module.output.target)
        if preflight.form.backend == "xu_hist" and not self._output_targets:  # the queue's first checked output
            self._refresh_xu_geometry(calibration=request.plan.calibration)
        self._job_ceilings |= {ceiling for request_, members in zip(preflight.requests, preflight.preview_members)
                               for ceiling in native_ceilings(request_, members)}
        self._show_auto_ceiling(set(self._job_ceilings))
        self._job_warnings.extend(warning for warning in preflight.warnings if warning not in self._job_warnings)
        current = 0 in preflight.unchanged
        self._output_targets += (target,)
        if self._job_action == "preview":
            count = len(request.module.source.selected_labels)
            self._preview_lines.append(f"\n{output.index + 1}. {Path(target).name} · {count} frames"
                                       + (" · already stitched" if current else ""))
            for member in preflight.preview_members[0]:
                identity = member["identity"]
                self._preview_lines.append(f"  {identity['scan_id']}-{identity['frame_index']} · {member['source_path']}")
            members = stitch_transmission_members(request)
            self._job_transmission.extend(members)
            sources = transmission_phrase(members)  # where this output's transmission came from
            if sources:
                self._preview_lines.append(f"  {sources}")
            if current:
                self._job_kept.append(target)
            self._prepare_next_output()
            return
        if self.run_bar.write_mode() == "Append" and current and Path(target).is_file():
            # Append: the output already holds this one with these settings, so it is skipped and counted
            self._job_kept.append(target)
            self._pending_exports.append(target)
            self._prepare_next_output()
            return
        exports = tuple(self._pending_exports)
        self._job_target = target
        self._prepared_notes = self._queue_notes()
        if not self._start(f"Running · {self._mode} · {output.index + 1}/{self._job_total}{self._skip_note()}"
                           f"{self._prepared_notes}",
                           lambda: self._owner.begin_run(job_index=0, workers=self.run_bar.get_cores(),
                                                         export_paths=exports,
                                                         angular_support=self._run_angular_support)):
            self._clear_outputs()  # a whole-run cause: the queue stops

    @property
    def results(self):
        """The Data Browser's Results list, Int's own widget. The rows read it and choose in it as a user
        does; the page fills it only through ``reconcile_results`` and moves it through the browser."""
        return self.browser.scans

    @property
    def frames(self):
        """The Data Browser's Frames pane for the current result, Int's own widget (``reconcile_result_frames``)."""
        return self.browser.result_frames

    @property
    def open_button(self):
        return self.browser.open_result

    @property
    def metadata_button(self):
        return self.browser.metadata

    @property
    def raw_button(self):
        return self.browser.raw_image

    def _browser_command(self, command):
        """The Data Browser's commands, as the lists' and buttons' own signals were handled: a new current result
        (its frames and the view), a new selection (the overlay), a frame for the raw image, the actions."""
        from xdart.gui.tabs.scattering.shell_values import ShellCommandKind
        if command.kind is ShellCommandKind.LAUNCH_EXTERNAL_VIEWER:  # a double-click, refused in words while busy
            from xdart.gui.tabs.scattering.external_tools import ExternalToolLaunchStatus, open_browsed_nexus
            identity = self._owner.current_identity
            receipt = open_browsed_nexus(self, command, writing=self._live_watcher.busy or (
                identity is not None and identity.request.action in {
                    StitchOwnerAction.RUN, StitchOwnerAction.RETRY_CLEANUP, StitchOwnerAction.RETRY_VERIFICATION}))
            self._status(receipt.diagnostic, ready=receipt.status is ExternalToolLaunchStatus.ACCEPTED)
            if receipt.status is not ExternalToolLaunchStatus.ACCEPTED:
                self.browser.show_refusal("NeXpy did not open", receipt.diagnostic)
            return
        if self._live_watcher.busy:
            return
        kind, value = command.kind, command.value
        if kind is ShellCommandKind.SELECT_SCAN and command.path == ("directory",):
            self._result_browser.set_directory(value)
        elif kind is ShellCommandKind.REFRESH_BROWSER:
            self._result_browser.refresh()
        elif kind is ShellCommandKind.SET_DATE_SORT:
            self._result_browser.set_date_sorted(value)
        elif kind is ShellCommandKind.MENU and value == "File:Open Folder":
            self._result_browser.request()
        elif kind is ShellCommandKind.SELECT_RESULT:
            self._update_residency()
            self._current_result_changed()
        elif kind is ShellCommandKind.SELECT_RESULTS:
            self._update_residency()
            self._draw()
        elif kind is ShellCommandKind.SELECT_RESULT_FRAME:
            self._frame_changed()
        elif kind is ShellCommandKind.SHOW_METADATA:
            self._show_metadata()
        elif kind is ShellCommandKind.SHOW_RAW_IMAGE:
            self._show_raw()
        elif kind is ShellCommandKind.OPEN_RESULT or (
                kind is ShellCommandKind.MENU and value == "File:Open result…"):
            self.open_result()
        elif kind is ShellCommandKind.MENU and value == "File:Integration workspace":
            self.toolRequested.emit(str(SCATTERING_PAGE_KEY))

    def _publish_results(self, current):
        """The Data Browser's Results: every result listed, ``current`` current (silent, as a blocked list)."""
        previous = self.browser.current_result()
        self.browser.directory_label.set_path(self._result_browser.directory or "")
        self.browser.reconcile_results(
            self._result_browser.entries(self._listed), current)
        if previous is not None and self.browser.current_result() is None:
            self._current_result_changed()

    def _current_payload(self):
        key = self.browser.current_result()
        return None if key is None else self._payloads.get(key)

    def _current_result_changed(self, *_args):
        if getattr(self, "_live_preview", None) is not None and self._live_preview.snapshot is not None:
            return
        if self._metadata_dialog is not None:
            self._metadata_dialog.close()
        self._view_revision += 1
        self._raw_revision += 1
        self._raw_frame_view = None
        self._member_preferences = self._member_frame_view = self._member_key = None
        from xdart.gui.tabs.scattering.browser_view import BrowserResult
        entries = []
        payload = self._current_payload()
        if payload is not None:
            entries.append(BrowserResult("Full", "Full", "The stitched result and selected file comparison"))
            records = payload.contributing_frames
            manifest = json.loads(payload.provenance_json).get("source", {}).get("input_manifest", {})
            sources = {entry["source"]["module_source_fingerprint"]: entry["source"]["relative_path"]
                for entry in manifest.get("members", (manifest,)) if "source" in entry}
            members = tuple(dict.fromkeys((row["identity"]["source_id"], row["identity"]["scan_id"]) for row in records))
            for record in records:
                identity = record["identity"]
                frame = identity["frame_index"]
                storage_scan = record["key"].split("/")[0][5:] if "/" in record["key"] else None
                scan = identity["scan_id"]
                # SPEC uses occurrence-qualified identities; the first occurrence
                # displays the familiar scan number, while the lookup stays exact.
                if scan.endswith(".1") and scan[:-2].isdecimal():
                    scan = str(int(scan[:-2]))
                if sum(member[1] == identity["scan_id"] for member in members) > 1:
                    path = Path(sources.get(identity["source_id"], record["source_path"]))
                    scan = f"{path.as_posix()} · {scan}"
                label = str(frame) if len(members) == 1 else f"{scan}-{frame}"
                screen = record.get("screen")
                if record.get("excluded"):
                    label += " · excluded"
                elif screen == "partial":
                    label += " · partial"
                check = ("not recorded" if screen is None
                         else f"{screen}, excluded from the result" if record["excluded"] else screen)
                # its identity is the (storage scan, frame) the raw read takes
                entries.append(BrowserResult(
                    json.dumps([storage_scan, frame]), label,
                    f"{record['source_path']}\nscan {identity['scan_id']} · frame {frame}\nFrame check: {check}",
                    muted=bool(record.get("excluded"))))
        self.browser.reconcile_result_frames(tuple(entries), entries[0].identifier if entries else None)
        if entries:
            self._frame_changed()  # the first frame current, as the list's own signal did
        else:
            self.scientific.show_raw_status("", clear_image=True)
            self._draw()
        if hasattr(self, "run_bar"):
            self._sync_actions()

    def _frame_changed(self, *_args):
        self._raw_revision += 1
        self._raw_frame_view = None
        self._member_frame_view = None
        identity = self._owner.current_identity
        if identity is not None and identity.request.action is StitchOwnerAction.FRAME_READ:
            self._owner.cancel()
        identifier = self.browser.current_result_frame()
        payload = self._current_payload()
        if identifier in {None, "Full"}:
            self._member_preferences = self._member_key = None
        elif payload is not None and payload.kind is AnalysisArtifactKind.STITCH_2D:
            if self._member_preferences is None:
                self._member_preferences = replace(self._view, plot_mode="Single", slice_enabled=False,
                                                   slice_pins=(), detector_mode="full", plot_axis="Q")
            scan, frame = json.loads(identifier)
            self._member_key = replace(self._result_key(self.browser.current_result()),
                source_scan=self.browser.current_result_frame_label(), artifact=payload.inspection.path,
                local_frame_label=frame, work_ordinal=frame + 1)
        if (identifier not in {None, "Full"}
                and (self._member_preferences is not None or self.scientific.raw_popup_shown())):
            self.scientific.show_raw_status("Loading selected frame…", clear_image=True)
            self._raw_pending = True
            QtCore.QTimer.singleShot(0, self._request_raw)
        else:
            self._raw_pending = False
        self._draw()
        if identifier not in {None, "Full"} and payload is not None and payload.kind is AnalysisArtifactKind.STITCH_1D:
            self._status("Contributor cake unavailable: no frozen 2D settings; Raw image reads the original contributor", ready=False)

    def _show_raw(self):
        """The current contributing frame in the view's own raw pop-up, in the mode it was last left in
        (Thumbnail at first)."""
        if self.browser.current_result_frame() == "Full" and self.frames.count() > 1:
            self.frames.setCurrentRow(1)
        if self._member_preferences is not None:
            self._frame_changed()
            return  # this contributor's full scientific raw already has Int's main detector pane
        self.scientific.show_raw_popup("Stitch contributing frame", mode=self.scientific.raw_popup_mode())
        self._frame_changed()

    def _request_raw(self):
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        if self._closing or (not self.scientific.raw_popup_shown() and self._member_preferences is None):
            self._raw_pending = False
            return
        if self._owner.busy or self._job_output is not None or self._planning is not None:
            return
        identifier, payload = self.browser.current_result_frame(), self._current_payload()
        if identifier in {None, "Full"} or payload is None:
            self._raw_pending = False
            return
        scan, frame = json.loads(identifier)
        self._raw_request_revision = self._raw_revision
        self._raw_pending = False
        self._start("Loading contributing frame…", lambda: self._owner.begin_frame_read(
            payload, frame, scan=scan, source_root=str(self._value("project_root")) or None,
            full_raw=self.scientific.raw_popup_mode() == "full", scientific=self._member_preferences is not None))

    def _render_raw(self):
        """The read frame in the raw pop-up: its full raw image when Full Raw is chosen and the original is
        readable, else its thumbnail, named with the reason."""
        if (not self.scientific.raw_popup_shown() or self._raw_frame_view is None
                or self.browser.current_result_frame() is None):
            return
        frame_view, label = self._raw_frame_view, self.browser.current_result_frame_label()
        full = self.scientific.raw_popup_mode() == "full"
        raw = frame_view.raw if full else None
        image = raw if raw is not None else frame_view.thumbnail
        if image is None:
            self.scientific.show_raw_status(f"{label} · Image unavailable", clear_image=True)
            return
        mode = "Full Raw" if raw is not None else (
            "Thumbnail · " + frame_view.extra.get("raw_unavailable_reason", "raw source unavailable") if full
            else "Thumbnail")
        self.scientific.show_raw_image(image, status=f"{label} · {mode}", color_map=self._view.color_map,
                                       log_scale=self._view.log_scale)

    def _raw_closed(self):
        self._raw_revision += 1
        self._raw_pending = False
        self._raw_frame_view = None

    def _source_spec_for_tools(self):
        from xrd_tools.core.scan import SourceSpec, SourceKind
        from xrd_tools.sources.grouping import parse_stitch_scan_groups
        if not self._source_paths or self._value("source_kind") == "Directory":
            return None
        path = self._source_paths[0]
        entry = str(self._value("nexus_entry")).strip() if self._value("data_format") != "spec_series" else ""
        if self._value("source_kind") == "NeXus":
            return SourceSpec(path, SourceKind.NEXUS_STACK, entry=entry or "entry",
                              options={"nexus_entry": entry} if entry else {})
        scan = parse_stitch_scan_groups(str(self._value("scan") or "1"))[0][0]
        stem = str(self._value("image_stem")).format(spec=Path(path).stem, scan=scan.split(".")[0], occurrence=scan)
        return SourceSpec(path, SourceKind.SPEC, options={
            "scan": scan, "image_dir": str(self._value("image_dir")),
            "image_stem": stem or None,
            "read_image_kwargs": dict(detector_shape=(int(self._value("detector_rows")), int(self._value("detector_cols"))),
                raw_dtype=str(self._value("raw_dtype")), raw_header_skip=int(self._value("raw_header_skip"))),
            **({"nexus_entry": entry} if entry else {})})

    def _calibrate(self):
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        from xdart.gui.tabs.calibration.dialog import CalibrationContext, CalibrationDialog
        if self._working() or self._closing or self._authoring_active():
            return
        try:
            project = str(self._value("project_root"))
            if not project:
                raise ValueError("Choose a Project folder first")
            if self._calibration_dialog is not None and self._calibration_project != project:
                self._calibration_settings = self._calibration_dialog.settings()
                self._release_calibration_dialog()
            self._retire_calibration_dialog()
            if self._calibration_dialog is None and self._calibration_retiring is not None:
                raise ValueError("The previous calibration window is still closing; press Calibrate again in a moment")
            # The processing scan only fills a new dialog with no calibration source: the
            # calibrant scan is usually another scan, and saved or edited inputs are kept.
            unconfigured = False
            if self._calibration_dialog is None:
                geometry = self._instrument()  # before the window exists: settings, or migrated
                self._calibration_dialog = CalibrationDialog(
                    CalibrationContext("Stitch", str(self._value("project_root"))), parent=self)
                self._project_data_format()  # bind shared options before source metadata work starts
                saved = self._calibration_settings or {}
                if saved:
                    self._calibration_dialog.apply_settings(saved)
                self._calibration_dialog.set_instrument(geometry)
                self._calibration_dialog.geometryChanged.connect(self._instrument_changed)
                # its jobs lock this page's inputs at once (the Data format among them), not at the next poll
                self._calibration_dialog.busyChanged.connect(lambda _busy: self._sync_actions())
                unconfigured = not (saved.get("fields") or {}).get("source")
                self._calibration_project = project
                self._calibration_dialog.calibrationSaved.connect(self._adopt_calibration)
                self._calibration_dialog.set_save_as_draft(self._calibration_save_as_draft)
                self._authoring_dialogs.append(self._calibration_dialog)
            source = self._source_spec_for_tools() if unconfigured else None
            if source is not None:  # the window names the motors from the geometry it was given
                orientation = self._image_orientation()
                self._calibration_dialog.set_source_context(source, image_rotation=orientation.rotation,
                    image_flip=orientation.flip_horizontal,
                    geometry_path=(self._value("geometry_path") or None
                                   if self._value("geometry_kind") == "Goniometer JSON" else None))
            self._project_data_format()
            self._load_calibration_selection()
            self._calibration_dialog.show()
            self._calibration_dialog.raise_()
            self._authoring_timer.start()
        except (TypeError, ValueError, OSError) as error:
            self._status(str(error), ready=False)

    def _sync_calibration_window(self, *_args):
        dialog = self._calibration_dialog
        if dialog is None:
            return
        if (self._value("geometry_kind") != "Goniometer JSON" or self._calibration_problem
                or not self._value("geometry_path") or self._setup_observer.computing
                or self._calibration_project != str(self._value("project_root"))):
            dialog.retire_linked_calibration()
            return
        setup = self._calibration_setup if not self._calibration_xu else None
        dialog.load_calibration(self._calibration_path(), setup=setup)

    def _release_calibration_dialog(self):
        """Let the retained calibration window go (a Project change, or a settings document with no window): it is
        hidden and no longer the page's. An idle window is shut down (its session recorded, as at close) and leaves the
        authoring windows, its memory with it, so repeated loads or Project changes do not pile up hidden windows: at
        once, or once its ring worker has returned (_retire_calibration_dialog); one still working stays among them,
        and ``shutdown`` shuts it down with the others."""
        dialog = self._calibration_dialog
        if dialog is None:
            return
        dialog.hide()
        self._calibration_dialog = None
        if not dialog.active():
            self._calibration_retiring = dialog
            self._retire_calibration_dialog()

    def _retire_calibration_dialog(self):
        """Shut down the released calibration window (GUI-PERF-02: its ring worker may still be returning): once its
        receipt is CLEAN it leaves the authoring windows and is deleted; until then the authoring timer asks again
        (``_sync_actions``), and Calibrate waits for it rather than opening another."""
        dialog = self._calibration_retiring
        if dialog is None:
            return
        if dialog.shutdown().status is PageCleanup.CLEAN:
            self._calibration_retiring = None
            self._authoring_dialogs.remove(dialog)
            dialog.deleteLater()
        else:
            self._authoring_timer.start()

    def _adopt_calibration(self, path, backend):
        if self._closing or self._calibration_project != str(self._value("project_root")):
            self._status(f"Calibration saved: {path} · Project changed; select the calibration to use it")
            return
        with self._defer_calibration_setup():
            self.set_field("geometry_kind", "Goniometer JSON")
            self.set_field("geometry_path", path)
        self._load_calibration_selection()

    def _calibration_save_as_draft(self):
        from xdart.gui.tabs.calibration.dialog import CalibrationSaveAsDraft
        from xrd_tools.core.geometry.camera import stitch_camera
        from xrd_tools.integrate.calibration_setup import RawLayout

        self._calibration_for_capture(fit=False)
        setup = self._calibration_setup
        if setup is None or self._calibration_xu:
            raise ValueError("Select the native calibration to save its edited setup")
        orientation = self._image_orientation()
        camera = (stitch_camera(orientation) if setup.camera is not None or setup.preframe
                  or setup.native_orientation is not None and orientation != setup.native_orientation else None)
        raw_fields = [str(self._value("raw_dtype")), str(self._value("raw_header_skip"))]
        options = {}
        if raw_fields != self._calibration_raw_initial:
            raw = RawLayout(raw_fields[0], int(raw_fields[1]))
            if raw != setup.raw_layout:
                options["raw_layout"] = raw
        if self._calibration_mask_overridden:
            options["mask_path"] = self._value("mask_path") or None
        return CalibrationSaveAsDraft(
            self._calibration_path(), identity=setup.identity, camera=camera, instrument=self._instrument(),
            source_motors=_parse_pairs(self._value("source_motors")),
            raw_shape=(int(self._value("detector_rows")), int(self._value("detector_cols"))), **options,
        )

    def _image_orientation(self):
        """The camera's turn and mirror into Stitch's frame (none while it is blank or malformed)."""
        try:
            return camera_orientation(self._value("camera"))
        except ValueError:
            return ImageOrientation()

    def _make_mask(self):
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        from xdart.gui.tabs.calibration.mask import MaskDialog
        if self._working() or self._closing or self._authoring_active():
            return
        self._commit_typing()
        try:
            self._calibration_for_capture(fit=False)
            source = self._source_spec_for_tools()
            dialog = MaskDialog(str(self._value("project_root")), source=source,
                rotation=self._image_orientation().rotation, reader_options=dict(
                    detector_shape=(int(self._value("detector_rows")), int(self._value("detector_cols"))),
                    raw_dtype=str(self._value("raw_dtype")), raw_header_skip=int(self._value("raw_header_skip")),
                    rotation=0), parent=self)
            self._authoring_dialogs.append(dialog)
            revision = self._revision
            dialog.maskSaved.connect(lambda path: self.set_field("mask_path", path)
                if revision == self._revision and not self._closing
                else self._status(f"Mask saved: {path} · Inputs changed; select the mask to use it"))
            dialog.show()
            self._authoring_timer.start()
        except (TypeError, ValueError, OSError) as error:
            self._status(str(error), ready=False)

    def _set_view(self, **changes):
        if self._member_preferences is not None:
            self._member_preferences = replace(self._member_preferences, **(changes | {"plot_mode": "Single", "slice_pins": ()}))
        else:
            self._view = replace(self._view, **changes)
            self.browser.set_result_plot_mode(self._view.plot_mode)

    def _mount_payload(self, path, payload, *, show=True):
        if type(payload) is not AnalysisArtifactPayload or payload.inspection.kind not in {
                AnalysisArtifactKind.STITCH_1D, AnalysisArtifactKind.STITCH_2D}:
            raise TypeError("Stitch page requires an admitted Stitch result")
        key = str(path)
        # a result replacing one listed under its key (a run that replaced the output, or the file opened again)
        # keeps the display background: it is subtracted from the new result's own arrays as drawn, never shown
        # in place of them (Codex round-2 review F1; LIVE-1218-VIEWER2D-BG)
        self._payloads[key] = payload
        self._payload_bytes[key] = payload.resident_bytes
        if key not in self._listed:
            self._listed.append(key)
            self._result_key(key)
        self._result_browser.follow_result(key)
        if not show:
            self._publish_results(self.browser.current_result())
            return
        self._live_view_key = None
        if payload.gi:  # a GI result opens on the axis Grazing chose (I(q) or a cut), else on a cut it has
            modes = {mode for mode, _cut in payload.gi}
            chosen = _GI_AXES.get(self._value("unit")) if self._gi["enabled"] else None
            if chosen == "q_total":
                self._set_view(plot_axis="Q")
            elif chosen in modes:
                self._set_view(plot_axis=chosen)
            elif self._view.plot_axis not in modes:
                self._set_view(plot_axis=payload.gi[0][0])
            if payload.gi_map is not None and self._gi["enabled"]:  # and on the map the 2-D Axis chose
                self._set_view(image_axis="qip_qoop" if self._value("map_axis") == "Qip-Qoop" else "q_chi")
        # shown once: selecting it would rebuild the frame list and redraw through the list's signals,
        # and again here (Codex testing-fixes review, startup recommendation 2)
        self._publish_results(key)
        self._update_residency()  # a run's outputs replace each other in memory as they are shown
        self._current_result_changed()

    def _selected(self):
        """The selected results in memory (a reloading one joins when it is back)."""
        keys = self.browser.selected_results()
        return [(key, self._payloads[key]) for key in keys if key in self._payloads]

    def _resident_paths(self):
        """The results shown: the current map, every explicitly selected curve and any slice pin."""
        paths = set(self.browser.selected_results())
        current = self.browser.current_result()
        if current is not None:
            paths.add(current)
        pinned = {id(pin.frame) for pin in self._view.slice_pins}
        return paths | {path for path, key in self._result_keys.items() if id(key) in pinned}

    def _update_residency(self, *_args):
        """C12 (STITCH-2D-20260930; Codex general audit AUD-5, narrowed by architecture invariant 12): the
        results shown stay in memory, and so do the most recently shown others within _RECENT_BYTES, so
        going back to one is immediate (maintainer, 2026-09-30: "can we hold more than one, say abot 20, or
        even 48 so browsing is smoother?"); another is dropped and read from its file again when shown (a
        processed file can always be read, or stitched again)."""
        resident = self._resident_paths()
        self._recent = [path for path in self._recent if path not in resident] + sorted(resident)
        kept, used = set(resident), 0
        for path in reversed(self._recent):  # the latest shown first
            if path not in resident and path in self._payloads:
                used += self._payload_bytes.get(path, 0)
                if used > _RECENT_BYTES:
                    break
                kept.add(path)
        for path in [path for path in self._payloads if path not in kept]:
            del self._payloads[path]
            self._payload_bytes.pop(path, None)
        self._recent = [path for path in self._recent if path in self._payloads or path in resident]
        self._reload_pending = [path for path in dict.fromkeys(self._reload_pending + self._listed + sorted(resident))
                                if path in resident and path not in self._payloads]
        if self._reload_pending:
            QtCore.QTimer.singleShot(0, self._request_reload)

    def _request_reload(self):
        """Read the next shown result back from its file, through the owner, between its other work:
        never inside a run's queue of outputs (a refused start would end the run's queue)."""
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        if (self._closing or self._owner.busy or self._job_output is not None or self._planning is not None
                or self._reloading is not None):
            return
        resident = self._resident_paths()
        self._reload_pending = [path for path in self._reload_pending
                                if path in resident and path not in self._payloads]
        if not self._reload_pending:
            return
        path = self._reload_pending[0]
        self._reloading = path
        if self._start(f"Loading {Path(path).name}…", lambda: self._owner.begin_reopen(path)):
            self._reload_pending.pop(0)
        else:  # refused (an open editor, a pending finalization): tried again once Stitch is idle
            self._reloading = None

    def _restore_payload(self, path, payload):
        """A reloaded result back in memory: the list and its selection stay as they are."""
        self._payloads[path] = payload
        self._payload_bytes[path] = payload.resident_bytes
        if path not in self._listed:
            self._listed.append(path)
            self._result_key(path)
        if self.browser.current_result() == path:
            self._current_result_changed()  # its frames, and the view
        else:
            self._draw()

    def _result_key(self, path):
        """The result's display key (one object per result; results share one run and one
        navigation artifact, so the footer steps through them)."""
        from xdart.gui.tabs.scattering.display_values import DisplayFrameKey
        from xdart.gui.tabs.scattering.events import RunIdentity
        key = self._result_keys.get(path)
        if key is None:
            number = len(self._result_keys) + 1
            key = DisplayFrameKey(RunIdentity(1, "stitch-page"), Path(path).name,
                                  "stitch-results", number, number)
            self._result_keys[path] = key
        return key

    def _draw(self, *_args):
        """Project the selected results into Int's scientific view in the mode's layout, as Int's follows
        its run-bar mode (maintainer, 2026-09-30: "see how this is done in int 2d"): Stitch 2D in Int 2D's
        (the map, with I(q) and its slices below; no map for a Stitch 1D result), Stitch 1D in Int 1D's
        (a Stitch 2D result's I(q), as Int 1D shows a 2-D record's)."""
        if not hasattr(self, "scientific"):
            return
        live = getattr(self, "_live_preview", None)
        if live is not None and live.snapshot is not None:
            self._present_live_preview(live.snapshot)
            return
        if self._member_preferences is not None:
            self._draw_member()
            return
        hidden = ("norm", "raw", "raw_pane")
        if self._mode == "Stitch 2D":
            hidden += ("share_axis",)
        self.scientific.set_hidden_tools(*hidden)
        self.scientific.set_plot_modes("Single", "Overlay", "Average", "Sum", "Waterfall")
        self._draw_projection("Int 2D" if self._mode == "Stitch 2D" else "Int 1D")
        self.curve.setLabel("left", scaled_intensity_label(self._diagnostic,
                                                           self._view.plot_options.intensity_scale))
        blocker = QtCore.QSignalBlocker(self._diagnostic_combo)
        self._diagnostic_combo.setCurrentText(self._diagnostic)
        del blocker

    def _present_live_preview(self, snapshot):
        from xrd_tools.core.frame_view import FrameView
        from xdart.gui.tabs.scattering.display_values import DisplayFrameKey, StandardDisplayPayload
        from xdart.gui.tabs.scattering.events import RunIdentity
        from xdart.gui.tabs.scattering.shell_projection import build_scientific_projection
        from xdart.gui.tabs.scattering.shell_values import FrameNavigationProjection

        product = snapshot.product
        pattern = product.payload if product.profile is None else product.profile[0]
        result_2d = None if product.profile is None else product.payload
        title = f"Provisional · scan {snapshot.points[-1][0]}"
        if self._live_view_key is None or self._live_view_key.source_scan != title:
            self._live_view_key = DisplayFrameKey(RunIdentity(1, "stitch-live-preview"), title,
                                                  "stitch-live-preview", 0, 1)
        key = self._live_view_key
        view = FrameView.from_results(label=0, result_1d=pattern, result_2d=result_2d)
        extras = {}
        options = replace(self._view, plot_mode="Single", slice_pins=())
        if product.gi_map is not None:
            gi = FrameView.from_results(label=0, result_2d=product.gi_map[0])
            motor = self._live_config[0].gi.incidence_motor or "Manual"
            extras = dict(measurement_mode="GI", gi_resolved_motor=motor, gi_mode_1d="q_total",
                          gi_mode_2d="q_chi", extra_views_2d={"qip_qoop": gi})
            options = replace(options, image_axis=(
                "qip_qoop" if self._value("map_axis") == "Qip-Qoop" else "q_chi"
            ))
        shown = StandardDisplayPayload(0, key, title, view, status="complete", **extras)
        navigation = FrameNavigationProjection((key,), key, (key,))
        mode = "Int 2D" if result_2d is not None else "Int 1D"
        state = build_scientific_projection((shown,), navigation, frozenset({key}), options, "",
                                            processing_mode=mode)
        state = replace(state, title=title, status=title, replace_trace_history=True)
        self._last_map_state = state if result_2d is not None else None
        self.scientific.reconcile(state, navigation, completed=1, total=1, detail="")

    def _restore_live_result(self, path):
        self._live_view_key = None
        if path is not None:
            self._publish_results(path)
        self._current_result_changed()

    def _draw_member(self):
        """Drive the whole Int scientific view with one contributor, independently of file comparisons."""
        from xdart.gui.tabs.scattering.display_values import StandardDisplayPayload
        from xdart.gui.tabs.scattering.shell_projection import build_scientific_projection
        from xdart.gui.tabs.scattering.shell_values import FrameNavigationProjection
        key, view = self._member_key, self._member_frame_view
        navigation = FrameNavigationProjection((key,), key, (key,))
        payloads = () if view is None else (StandardDisplayPayload(0, key, key.source_scan, view,
            status="complete", wavelength_m=view.extra["wavelength_m"]),)
        state = build_scientific_projection(payloads, navigation, frozenset((key,)), self._member_preferences,
                                            "", processing_mode="Int 2D")
        state = replace(state, retain_display=False, replace_trace_history=True)
        self._last_map_state = state
        self.scientific.set_hidden_tools("norm", "raw")
        self.scientific.set_plot_modes("Single")
        self.scientific.reconcile(state, navigation, completed=1, total=1, detail="")
        self._sync_fit_tools()

    def _navigation(self):
        """Every result's key, the current result's and the selected results' (the view's footer). With nothing
        highlighted the current result is the one drawn (FIT-ALL-SELECTION-1230: Clear keeps it shown, with its
        curve); a highlighted result still being read is not "nothing highlighted"."""
        from xdart.gui.tabs.scattering.shell_values import FrameNavigationProjection
        keys = tuple(self._result_key(path) for path in self.browser.listed_results())
        current = self.browser.current_result()
        if current is None:
            selected = ()
        elif self.browser.selected_results():
            selected = tuple(self._result_key(path) for path, _ in self._selected())
        else:
            selected = (self._result_key(current),)
        return keys, FrameNavigationProjection(
            frames=keys, current=None if current is None else self._result_key(current), selected=selected)

    def _display_payload(self, path, payload, with_map=True):
        """A result as Int's frame (``StandardDisplayPayload``), through Int's conversion
        (``FrameView.from_results``): a Stitch 2D's map and the I(q) beside it, a Stitch 1D's I(q); the
        Diagnostic shows their coverage or normalization instead. A GI result is a GI frame, as Int's: the
        GI cut the plot axis chooses as its pattern, and a Stitch 2D's q_ip-q_oop map beside the (χ, q) one."""
        from xrd_tools.core.containers import IntegrationResult1D, IntegrationResult2D
        from xrd_tools.core.frame_view import FrameView
        from xdart.gui.tabs.scattering.display_values import StandardDisplayPayload
        key = self._result_key(path)
        shown = self._diagnostic.lower()

        def as_2d(projection):
            (_q, x), (_chi, y) = projection.axes
            (_q, x_unit), (_chi, y_unit) = projection.axis_units
            return IntegrationResult2D(x, y, getattr(projection, shown), None, x_unit, y_unit)
        map_result, cut = None, dict(payload.gi).get(self._view.plot_axis)
        if payload.kind is AnalysisArtifactKind.STITCH_2D:
            if with_map:  # Int 1D's layout shows a map's I(q) alone
                (_q, q), (_chi, chi) = payload.axes
                (_q, q_unit), (_chi, chi_unit) = payload.inspection.axis_units
                map_result = IntegrationResult2D(q, chi, getattr(payload, shown), None, q_unit, chi_unit)
            pattern = payload.profile if cut is None else cut
        else:
            pattern = payload if cut is None else cut
        if pattern is payload:
            radial, unit = payload.axis("q"), payload.native_unit
        else:
            (_q, radial), = pattern.axes
            (_q, unit), = pattern.axis_units
        # the I(q)'s saved angular coverage; the Diagnostic's pixel counts or normalization and a GI cut have none
        support = (AngularSupportProfile.unavailable(SupportReason.DIAGNOSTIC_TRACE) if shown != "intensity"
                   else AngularSupportProfile.unavailable(SupportReason.NOT_RADIAL_PROFILE) if pattern is cut
                   else payload.angular_support)
        view = FrameView.from_results(label=key.local_frame_label,
                                      result_1d=IntegrationResult1D(radial, getattr(pattern, shown), None, unit),
                                      result_2d=map_result, angular_support=support)
        gi = {}
        if payload.gi_map is not None or payload.gi:
            gi = dict(measurement_mode="GI", gi_resolved_motor=_gi_motor(payload),
                      gi_mode_2d="" if map_result is None else "q_chi",
                      gi_mode_1d="q_total" if cut is None else self._view.plot_axis)
        if payload.gi_map is not None and map_result is not None:
            gi["extra_views_2d"] = {"qip_qoop": FrameView.from_results(
                label=key.local_frame_label, result_2d=as_2d(payload.gi_map))}
        return StandardDisplayPayload(0, key, Path(path).name, view, status="complete",
            wavelength_m=None if payload.wavelength_A is None else float(payload.wavelength_A) * 1e-10, **gi)

    def _draw_projection(self, processing_mode):
        """Int's projection of the selected results (``build_scientific_projection``) in Int 2D's layout
        (the map as the cake, I(q) below, its slices and pins as Int 2D makes them from the same map) or
        Int 1D's (each result's I(q), or the GI cut the plot axis chooses), with Int's axis rules: Q and 2θ
        from one axis and the wavelength, and the Q the shown results have when they lack the axis chosen
        (the choice stays, Codex terminal review F2)."""
        from xdart.gui.tabs.scattering.shell_projection import build_scientific_projection
        map_mode = processing_mode == "Int 2D"
        keys, navigation = self._navigation()
        items = {id(self._result_key(path)): (path, payload) for path, payload in self._selected()}
        current = self.browser.current_result()
        if current is not None and current in self._payloads:
            items.setdefault(id(self._result_key(current)), (current, self._payloads[current]))
        if map_mode:
            # a pinned result's map gives its pinned slice; Int's projection keeps it out of the selection
            # (Codex terminal review F1: the pin stayed while its trace vanished)
            pinned = {id(pin.frame) for pin in self._view.slice_pins}
            for path in self._listed:
                key = self._result_key(path)
                if id(key) in pinned and path in self._payloads:
                    items.setdefault(id(key), (path, self._payloads[path]))
        if self._background.phase == "ACTIVE" and self._background_scope(navigation) != self._background_context:
            self._release_background()  # another layout or Diagnostic lets it go
        shown = tuple(self._display_payload(path, payload, with_map=map_mode) for path, payload in items.values())
        state = build_scientific_projection(
            shown, navigation, frozenset(keys), self._view, "", processing_mode=processing_mode)
        names = {id(key): (key.source_scan, f"{key.source_scan}_{key.local_frame_label}") for key in keys}

        def named(trace):  # the result's name, as the list shows it, before any slice note
            name, prefix = names[id(trace.frame)]
            return replace(trace, title=name + trace.title[len(prefix):]) if trace.title.startswith(prefix) else trace
        cuts = tuple(mode for mode in _CUT_AXES
                     if any(mode in dict(payload.gi) for _path, payload in items.values()))
        traces = tuple(named(trace) for trace in state.traces)
        label = self.browser.current_result_label()  # the current result's name, as the list shows it
        status = label
        if self._view.plot_mode in {"Average", "Sum"} and not foldable(traces):
            # Int's view folds results on one axis (on different grids, on one grid spanning them), else
            # shows the first: said, not silent
            status = f"{self._view.plot_mode} needs the results on one axis: showing {traces[0].title}"
        state = replace(state, traces=traces,
                        pinned_traces=tuple(replace(pinned, trace=named(pinned.trace)) for pinned in state.pinned_traces),
                        gi_modes_1d=("q_total", *cuts) if state.measurement_mode == "GI" else (),
                        title=label or "Current", status=status)
        from xdart.gui.tabs.scattering.context_projection import apply_presentation_background
        # the background follows every result drawn, as Int's (LIVE-1218-VIEWER2D-BG): a map here, a pattern in the
        # view, which subtracts it from every curve it draws
        state = apply_presentation_background(
            state, self._background.projection(), self._background.frame_values, view_follows_traces=True)
        if (state.heavy is not None and map_mode and self._diagnostic == "Intensity"
                and state.image_axis in {"Q-Chi", "q_chi"} and not state.derived_2d):
            # Stored counts already have the result's (q, chi) axes; Int renders (chi, q).
            payload = items.get(id(state.heavy.frame))
            if payload is not None and payload[1].kind is AnalysisArtifactKind.STITCH_2D:
                state = replace(state, heavy=replace(state.heavy, cake_coverage=payload[1].coverage.T))
        self._last_map_state = state if map_mode else None
        fit_traces = state.traces
        # Int removes an identical live slice from the overlay when it is already pinned. That pin is
        # still the current displayed slice; a different pinned slice must never stand in for it.
        from xdart.gui.tabs.scattering.scientific_axes import shown_slice_pin
        pin = shown_slice_pin(state)
        if pin is not None and not any(trace.frame is navigation.current for trace in fit_traces):
            fit_traces += tuple(item.trace for item in state.pinned_traces
                                if item.pin.projection_id == pin.projection_id)
        self._fit_projection = replace(state, traces=fit_traces, heavy=None, pinned_traces=(),
                                       browse_trace_snapshot=None)
        context = self._fit_scope()
        if context != self._fit_context:
            self._fit_context = context
            for host in self._fit_hosts.values():
                host.invalidate()
        self.scientific.expect_display_background(self._background.active_key)
        self.scientific.follow_display_background(self._background.follow_trace)
        self.scientific.reconcile(state, navigation, completed=self.browser.current_result_row() + 1,
                                  total=len(keys), detail="")
        self._sync_fit_tools()

    def _fit_selection(self):
        state = self._fit_projection
        coordinate = self._view.plot_axis if state is None else state.plot_axis
        background_key = self._background.active_key
        background_sources = () if background_key is None else background_key[-1]
        return tuple(sorted(dict(coordinate=coordinate, requested_coordinate=self._view.plot_axis,
                                 diagnostic=self._diagnostic, mode=self._mode,
                                 image_axis=self._view.image_axis, slice_enabled=self._view.slice_enabled,
                                 slice_center=self._view.slice_center, slice_width=self._view.slice_width,
                                 selected_results=tuple(map(str, self.browser.selected_results())),
                                 background_sources=background_sources,
                                 meaning="radial" if coordinate in {"Q", "2theta"} else coordinate).items()))

    def _fit_scope(self):
        """Already admitted facts only: no disk read, hashing or numerical copy on the GUI thread."""
        path = self.browser.current_result()
        payload = self._payloads.get(path)
        return (path, None if payload is None else payload.result_fingerprint, self._view_revision,
                tuple(self.browser.selected_results()), self._fit_selection(), self._background.active_key,
                str(self._value("project_root")))

    def _fit_reason(self, kind):
        if self._member_preferences is not None:
            return "Return to Full to fit the saved stitched result"
        path = self.browser.current_result()
        payload = self._payloads.get(path)
        if self._closing or self._working():
            return "Stitch is busy or closing"
        if payload is None or self._fit_projection is None:
            return "Open and select a processed Stitch result"
        if self._diagnostic != "Intensity":
            return "FIT_INTENSITY_REQUIRED: coverage and normalization are diagnostics"
        current = self._result_keys.get(path)
        traces = tuple(trace for trace in self._fit_projection.traces if trace.frame is current)
        if kind == "phase":
            from xdart.gui.tabs.scattering.scientific_axes import plot_axis_choice
            if plot_axis_choice(traces, self._fit_projection.plot_axis) not in {"Q", "2theta"}:
                return "PHASE_RADIAL_INTENSITY_REQUIRED: select Q or 2θ, not a GI cut or χ"
            if payload.wavelength_A is None:
                return "PHASE_WAVELENGTH_REQUIRED: the result has no recorded wavelength"
        if len(traces) != 1:
            return "FIT_CURRENT_SELECTION_UNAVAILABLE: an exact current displayed trace is required"
        return ""

    def _phase_fit_reason(self):
        """Why the Phase Analysis window cannot fit now; its list stays editable (PHASE-ANALYSIS-128)."""
        if any(dialog.active() for dialog in self._authoring_dialogs):
            return "Stitch's calibration or mask window is working; fit once it is done"
        return self._fit_reason("phase")

    def _sync_fit_tools(self):
        button, reason = self.tools.page_tool("peak_fit"), self._fit_reason("peak")
        button.setEnabled(not reason and not self._authoring_active())
        if reason:
            button.setToolTip(reason)
        else:
            button.setToolTip(_PEAK_FIT_TOOL_TIP.format(rule=RULE))
        # Phase Analysis opens whenever asked, as Reference Phases did: Fit and Batch carry the reason instead
        host = self._fit_hosts.get("phase")
        if host is not None:
            host.dialog.set_fit_reason(self._phase_fit_reason())

    def _fit_target(self, path, kind, *, current=False):
        """Capture immutable selectors/references now; copies, source reads and trend means run in the host."""
        from xdart.gui.analysis.snapshot_fit_host import FitTarget, FitTargetRefused
        from xdart.gui.tabs.scattering.analysis_mount import displayed_trace_input
        from xdart.gui.tabs.scattering.context_projection import followed_traces
        from xdart.gui.tabs.scattering.scientific_axes import plot_axis_choice
        from xrd_tools.analysis.fit_snapshot import FitInputKey
        payload = self._payloads.get(path)
        selection = dict(self._fit_selection())
        background_active = self._background.active_key is not None
        frame = self._result_keys.get(path)
        projection = self._fit_projection
        matches = () if projection is None else tuple(trace for trace in projection.traces if trace.frame is frame)
        if len(matches) == 1:
            followed = followed_traces(matches, self._background.follow_trace)
            projected_background = followed[0] is not matches[0]
            projection = replace(projection, traces=followed)
        else:
            projection = None
            projected_background = False
        background = "presentation" if projected_background else "none"
        if not projected_background:
            selection["background_sources"] = ()
        coordinate = plot_axis_choice(matches, selection["coordinate"])
        selection.update(coordinate=coordinate, meaning="radial" if coordinate in {"Q", "2theta"} else coordinate,
                         phase=kind == "phase")
        selection = tuple(sorted(selection.items()))
        key = FitInputKey(str(path), str(path), "" if payload is None else payload.result_fingerprint,
                          self._view_revision, selection, background)
        # A native GI cut is a native profile too. χ and any enabled map slice need the actual trace.
        native = not self._view.slice_enabled and coordinate in {"Q", "2theta", *_CUT_AXES}
        project_root = str(self._value("project_root")) or None
        captured = payload if current else None
        reference = None
        if (payload is not None and native and background == "none"
                and (current or not background_active)
                and (coordinate not in _CUT_AXES or coordinate in dict(payload.gi))):
            from xrd_tools.notebooks.inputs import SourceReference
            source_path = Path(path)
            if project_root is not None:
                try:
                    source_path = source_path.relative_to(project_root)
                except ValueError:
                    pass  # an explicitly external result keeps its absolute path
            reference_selection = tuple((name, False if name == "phase" else value)
                                        for name, value in selection)
            reference = SourceReference(str(source_path), "stitch", str(path), payload.result_fingerprint,
                                        payload.inspection.request_fingerprint, reference_selection,
                                        original_path=str(path))

        def load():
            from xrd_tools.io.analysis_artifact import read_analysis_artifact
            from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputSnapshot
            from xrd_tools.analysis.fit_sources import stitch_fit_snapshot, phase_fit_snapshot
            source = captured if captured is not None else read_analysis_artifact(path)
            if key.fingerprint and source.result_fingerprint != key.fingerprint:
                raise ValueError("FIT_RESULT_CHANGED_REOPEN_REQUIRED: reopen the replaced result")
            admitted = replace(key, fingerprint=source.result_fingerprint)
            if projection is None:
                if (background_active or not native
                        or (coordinate in _CUT_AXES and coordinate not in dict(source.gi))):
                    raise FitTargetRefused("FIT_BATCH_SELECTION_UNAVAILABLE: select this result in Overlay to "
                                           "capture its displayed slice/background")
                return stitch_fit_snapshot(source, admitted, coordinate=coordinate,
                                           diagnostic=dict(selection)["diagnostic"])
            if dict(selection)["diagnostic"] != "Intensity":
                raise ValueError("FIT_INTENSITY_REQUIRED: coverage and normalization are diagnostics")
            trace = displayed_trace_input(projection, frame)
            # The scientific projection already owns the coordinate conversion and slice reduction.
            # Its linear trace has no propagated uncertainty after a slice or presentation background.
            sigma = (stitch_fit_snapshot(source, admitted, coordinate=coordinate).sigma
                     if native and background == "none" else None)
            snapshot = FitInputSnapshot(admitted, (FitAxis(coordinate, trace.axis_unit or "", trace.axis),),
                                        trace.intensity,
                                        wavelength_angstrom=source.wavelength_A, sigma=sigma)
            return snapshot  # the shared fit owner converts only for solving, retaining the native display axis

        def trend(column):
            from xrd_tools.io.analysis_artifact import read_analysis_artifact
            from xrd_tools.analysis.trend_values import read_trend_values
            source = read_analysis_artifact(path)
            if key.fingerprint and source.result_fingerprint != key.fingerprint:
                raise ValueError("FIT_RESULT_CHANGED_REOPEN_REQUIRED: reopen the replaced result")
            return read_trend_values(((path, source),), column, source_root=project_root)[0][1]

        return FitTarget(Path(path).name, load, trend=trend, reference=reference)

    def _fit_current(self, kind):
        reason = self._fit_reason(kind)
        if reason:
            raise ValueError(reason)
        return self._fit_target(self.browser.current_result(), kind, current=True)

    def _fit_batch(self, kind):
        """Fit all's results by the browser's rule (FIT-ALL-SELECTION-1230): two or more highlighted, else every
        listed one."""
        return tuple(self._fit_target(path, kind) for path in self.browser.fit_all_scope().results)

    def _fit_words(self, kind):
        """Fit all's words in the Peak Fit and Phase Analysis windows: what it will fit, and the window's sentence."""
        results, selected = self.browser.fit_all_scope()
        return fit_all_words(len(results), selected, "Stitch", _FIT_ALL_DETAIL[kind])

    def _refresh_fit_words(self):
        """The highlight or the list changed: each open fit window says what Fit all now fits."""
        for host in getattr(self, "_fit_hosts", {}).values():
            host.refresh_batch_words()

    def _open_fit(self, kind):
        if kind == "peak" and (self._fit_reason(kind) or self._authoring_active()):
            return
        host = self._fit_hosts.get(kind)
        if host is None:
            from xdart.gui.analysis.snapshot_fit_host import SnapshotFitHost
            host = SnapshotFitHost(kind=kind, parent=self, current=lambda: self._fit_current(kind),
                                   scope=self._fit_scope, batch=lambda: self._fit_batch(kind),
                                   source_root=lambda: str(self._value("project_root")) or None,
                                   batch_words=lambda: self._fit_words(kind))
            self._fit_hosts[kind] = host
            if kind == "phase":  # an ordinary close detaches its list; opening it again reattaches it
                host.dialog.finished.connect(
                    lambda _result, binding=host.dialog.phase_binding: self.scientific.detach_phase_list(binding))
        if kind == "phase":
            # the window's list is this view's reference phases (PHASE-ANALYSIS-128)
            self.scientific.attach_phase_list(host.dialog.phase_binding)
            host.dialog.set_fit_reason(self._phase_fit_reason())
        host.reload()
        host.dialog.show()
        host.dialog.raise_()
        self._authoring_timer.start()
        self._sync_actions()

    def _background_scope(self, navigation):
        """What a display background belongs to: the layout and the Diagnostic (what the values are), whose change
        lets it go. Another selection, current result or plot axis keeps it: it follows every result drawn, each
        pattern or map on its grid, others (another quantity, unit or map axes) drawn as they are
        (LIVE-1218-VIEWER2D-BG; his words: "the whole idea is to apply it across frames", "In fact this should work
        in all modes, int 1d, stitch, RSM")."""
        del navigation
        return (self._mode, self._diagnostic)

    def _toggle_background(self):
        """Int's Set BG and Clear BG, display only: the selected results' mean subtracted from every result shown
        after it (a pattern on another grid takes it interpolated, as Int's; in Stitch 2D the maps of its shape
        and axes, from the selected maps of its shape), through Int's background owner, run here at once
        (Stitch's results are small). Clear BG drops it; so does another layout or Diagnostic."""
        from xdart.gui.tabs.scattering.operation_values import OperationContextStamp
        from xdart.gui.tabs.scattering.presentation_background import prepare_background_plan
        owner = self._background
        if owner.phase not in {"EMPTY", "RELEASED"}:
            self._release_background()
            self._draw()
            return
        map_mode = self._mode == "Stitch 2D"
        domain = "integrated_2d" if map_mode else "integrated_1d"
        _keys, navigation = self._navigation()
        selected = self._selected()
        payloads = tuple(self._display_payload(path, payload, with_map=map_mode) for path, payload in selected)
        # a map taken as Int's page takes it, through the map the view draws, so its axes are known at Set and
        # every map shown after it on those axes is subtracted (LIVE-1218-VIEWER2D-BG)
        prepared = (None if not payloads or navigation.current is None else
                    prepare_background_plan(payloads, domain, navigation.current, contributor_count=len(payloads),
                                            image_axis=self._view.image_axis if map_mode else None))
        if prepared is None:
            self._status("Select the results to take as the background: Overlay, then the results"
                         + (" (maps of one shape, the current among them)" if map_mode else ""))
            return
        plan, contributors, projection_keys, targets, facts = prepared
        sources = tuple((str(path), payload.result_fingerprint) for path, payload in selected)
        reservation = owner.reserve(plan, contributors, stamp=OperationContextStamp(self._revision),
                                    active_key=("stitch-background", self._view_revision, domain,
                                                plan.contributor_ids, facts, sources),
                                    projection_keys=projection_keys,
                                    projection_shapes=tuple(target[0].shape for target in targets))
        if reservation is None:
            self._status("The background exceeds its 512 MiB display allowance")
            return
        try:
            receipt = owner.run_and_stage(reservation, None)
        except (ValueError, RuntimeError) as error:
            owner.abort(reservation, "FAILED")
            self._status(f"The background was not set: {error}")
            return
        if not owner.promote(receipt, targets):
            owner.abort(reservation, "ADOPTION_FAILED")
            self._status("The background was not set: the results shown changed")
            return
        self._background_context = self._background_scope(navigation)
        self._draw()

    def _release_background(self):
        """Drop the display background: the view lets go of what it drew with it, then the owner of it."""
        owner = self._background
        key = owner.active_key
        receipt = None if key is None else self.scientific.release_display_background(key)
        owner.release(receipt)
        self._background_context = None

    def _view_command(self, command):
        """The view's typed commands for the Stitch results it shows: the preference fields each changes are
        Int's reducer's (``scientific_preference_updates``: a pin lives in Overlay, a plot axis carries its
        pins, Share axis follows the map shown), with this page's own side effects."""
        from xdart.gui.tabs.scattering.scientific_axes import shown_slice_pin
        from xdart.gui.tabs.scattering.scientific_preferences import scientific_preference_updates
        from xdart.gui.tabs.scattering.shell_values import ShellCommandKind
        kind, view = command.kind, self._member_preferences or self._view
        if self._live_preview.snapshot is not None and kind in {
                ShellCommandKind.PAGE_TOOL, ShellCommandKind.SET_BACKGROUND, ShellCommandKind.PIN_SLICE,
                ShellCommandKind.SET_DETECTOR_MODE, ShellCommandKind.SELECT_FRAME, ShellCommandKind.HYDRATE_FRAME}:
            return
        if self._member_preferences is not None and kind in {
                ShellCommandKind.PIN_SLICE, ShellCommandKind.SET_PLOT_MODE, ShellCommandKind.SET_BACKGROUND}:
            return
        if kind is ShellCommandKind.PAGE_TOOL and command.value == "export-run":
            self._workflow_export.choose()
            return
        if kind is ShellCommandKind.PAGE_TOOL and command.value in {"peak_fit", "phase_analysis"}:
            self._open_fit("peak" if command.value == "peak_fit" else "phase")
            return
        if kind in {ShellCommandKind.SELECT_FRAME, ShellCommandKind.HYDRATE_FRAME}:
            path = next((path for path, key in self._result_keys.items() if key is command.frame), None)
            if path in self._listed and path != self.browser.current_result():
                # Single visits replace; Overlay visits add this result through Int's browser owner.
                self.browser.set_current_result(path, keep_selection=view.plot_mode != "Single")
            return
        if kind is ShellCommandKind.SET_BACKGROUND:
            self._toggle_background()
            return
        if kind is ShellCommandKind.SET_DETECTOR_MODE:  # the raw pop-up's Thumbnail / Full Raw
            if command.path == ("popup",):
                self._frame_changed()  # read the frame again in that mode
            return
        if kind is ShellCommandKind.CLEAR_1D:
            self.clear_plot()
            return
        if kind is ShellCommandKind.PIN_SLICE:  # the slice shown, on the current result's map
            pin = shown_slice_pin(self._last_map_state)
            current = self.browser.current_result()
            if (pin is None or current is None or pin.frame is not self._result_key(current)
                    or pin.projection_id in {other.projection_id for other in view.slice_pins}):
                return
            self._set_view(slice_pins=(*view.slice_pins, pin))
            self._draw()
            return
        updates = scientific_preference_updates(view, command, shown_image_axis=(
            None if self._last_map_state is None else self._last_map_state.image_axis))
        if updates is None:
            return
        self._set_view(**updates)
        if kind is ShellCommandKind.SET_PLOT_MODE:
            if command.value == "Single" and view.plot_mode != "Single":
                self.browser.set_current_result(self.browser.current_result(), keep_selection=False)
            self._update_residency()
        elif kind in {ShellCommandKind.SET_COLOR_MAP, ShellCommandKind.SET_LOG_SCALE}:
            self._render_raw()  # the raw popup's image too
        self._draw()

    def _capture_run_workflow(self):
        from xrd_tools.analysis.stitch_values import bind_stitch_form_assets
        from xrd_tools.notebooks.workflow import WorkflowRecipe
        from xrd_tools.notebooks.operation_replay import capture_stitch_form

        self._commit_typing()
        self._calibration_for_capture()
        return WorkflowRecipe("stitch", capture_stitch_form(bind_stitch_form_assets(self._form_with_calibration())))

    def _install_diagnostic_option(self):
        """Stitch's Diagnostic (Intensity, Coverage or Normalization) as a row of the view's
        own plot-options dialog."""
        dialog = self.scientific.plot_options_dialog
        self._diagnostic_combo = dialog.add_choice(
            "Diagnostic", ("Intensity", "Coverage", "Normalization"), self._diagnostic)
        # read before the view's own option commands redraw (and so reset) the row
        self.scientific.plotOptionsAccepted.connect(self._diagnostic_accepted)
        dialog.rejected.connect(lambda: self._diagnostic_combo.setCurrentText(self._diagnostic))

    def _diagnostic_accepted(self):
        if self._diagnostic_combo.currentText() != self._diagnostic:
            self._diagnostic = self._diagnostic_combo.currentText()
            self._draw()

    def clear_plot(self):
        """Int's Clear (FIT-ALL-SELECTION-1230, the maintainer's "shown stays", "the same should apply to stitch as
        well"): the highlight empties, the overlaid curves and the slice pins go, and the current result stays shown
        with its map and curve. Open fit windows read its trace again (Codex's review 1, finding 3)."""
        self._view_revision += 1
        self._set_view(slice_pins=())
        self.browser.clear_result_highlight(self.browser.current_result())
        self._update_residency()
        self._draw()
        for host in self._fit_hosts.values():
            if host.dialog is not None and host.dialog.isVisible():
                host.reload()

    def _show_metadata(self):
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        payload = self._current_payload()
        if payload is None or self._working() or self._closing:
            return
        from .metadata import StitchMetadataDialog
        if self._metadata_dialog is not None:
            self._metadata_dialog.close()
        dialog = StitchMetadataDialog(payload.provenance_json, self)
        from xdart.gui.tabs.scattering.analysis_mount import open_metadata_plot
        dialog.plotRequested.connect(lambda source: open_metadata_plot(self, source))
        self._metadata_dialog = self._metadata_request_dialog = dialog
        self._metadata_view_revision = self._view_revision
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda _result: self._metadata_closed(dialog))
        dialog.status.setText("Loading experimental metadata…")
        dialog.show()
        if not self._start("Loading experimental metadata…", lambda: self._owner.begin_metadata(
                payload, source_root=str(self._value("project_root")) or None)):
            dialog.status.setText("Metadata reader is busy; close and retry")

    def _metadata_current(self):
        return (not self._closing and self._metadata_dialog is not None
                and self._metadata_dialog is self._metadata_request_dialog
                and self._metadata_view_revision == self._view_revision)

    def _metadata_closed(self, dialog):
        if self._metadata_dialog is dialog:
            self._metadata_dialog = None
            identity = self._owner.current_identity
            if identity is not None and identity.request.action is StitchOwnerAction.METADATA:
                self._owner.cancel()

    def _sync_actions(self):
        busy, final = self._owner.busy or self._planning is not None or self._job_output is not None, self._owner.finalization
        authoring = self._authoring_active()
        watcher = getattr(self, "_live_watcher", None)
        preview = getattr(self, "_live_preview", None)
        live = watcher is not None and watcher.busy or preview is not None and (preview.working or preview.draining)
        idle = not live and not busy and not authoring and final is StitchOwnerFinalization.NONE and not self._closing
        # the editors lock and the action row stays usable: a pending result's Retry (Codex's RSM review F2)
        self.controls.set_editors_enabled(idle)
        self.run_bar.set_mode_row_enabled(idle)  # as Int's: the mode and Append/Replace hold during a run
        for widget in (self.run_bar.coresSpin, self.run_bar.coresLabel):
            widget.setToolTip(_CORES_TIP)
        for dialog in self._authoring_dialogs:
            dialog.setEnabled(not busy and not self._closing and (not authoring or dialog.active()))
        self._retire_calibration_dialog()
        if (not any(dialog.isVisible() or dialog.active() for dialog in self._authoring_dialogs)
                and not any(host.dialog.isVisible() or host.computing for host in self._fit_hosts.values())
                and self._calibration_retiring is None):
            self._authoring_timer.stop()
        self._sync_fit_tools()
        for row in self._rows.values():
            row.setEnabled(idle)
        self._sync_format_tip(idle, authoring)
        if self._value("backend") == "xrayutilities histogram":
            locked = ("geometry_kind", "source_motors", "poni_references", "camera")
            for key in locked:
                self._rows[key].setEnabled(False)
        elif self._value("geometry_kind") != "PONI + offsets":
            self._rows["poni_references"].setEnabled(False)
        for row in self._range_rows:
            row.setEnabled(idle)
        self.calibrate_button.setEnabled(idle)
        self.mask_button.setEnabled(idle)
        self.browser.set_action_enabled("Raw image", self.browser.result_frame_count() > 0 and not self._closing)
        self.advanced.set_editors_enabled(idle)
        self.browser.set_action_enabled("Open…", idle)
        self.browser.set_action_enabled("Metadata", idle and self._current_payload() is not None)
        self.preview_button.setEnabled(idle)
        self.advanced_button.setEnabled(idle)
        if preview is not None:
            self.run_bar.set_live_preview_editable(idle)
        self.run_bar.liveButton.setEnabled(idle)
        self.run_bar.startButton.setEnabled(idle and (self.run_bar.is_live() or self._run_ready))  # partial selections still run their admitted groups
        action = self._owner.current_identity.request.action if self._owner.busy else None
        self.run_bar.set_stop_enabled((watcher is not None and watcher.watching) or action is StitchOwnerAction.RUN or (
            action is StitchOwnerAction.PREFLIGHT and self._after_prepare == "run")
            or self._planning is not None or (self._job_output is not None and not self._job_stopping))
        self.retry_button.setVisible(final is not StitchOwnerFinalization.NONE)
        self.retry_button.setEnabled(not busy)
        if idle and self._live_config is not None:
            self._live_config = None
            QtCore.QTimer.singleShot(0, self._source_committed)
        if idle and self._reload_pending and self._reloading is None and self._job_output is None:
            QtCore.QTimer.singleShot(0, self._request_reload)

    def _authoring_active(self):
        return (any(dialog.active() for dialog in self._authoring_dialogs)
                or any(host.computing for host in self._fit_hosts.values()))

    def _settings_busy(self):
        """Whether a settings load waits, and why (the shared owner's ``busy``): while a run works, and while the
        calibration or mask window works, whose inputs the load would change mid-job (G12's finding: a fit)."""
        if self._live_watcher.busy or self._working():
            return True
        if any(host.computing for host in self._fit_hosts.values()):
            return "Stitch's fit window is working; load settings when it is done"
        for dialog in self._authoring_dialogs:
            if dialog.active():
                what = "calibration" if dialog is self._calibration_dialog else "mask"
                return f"Stitch's {what} window is working; load settings when it is done"
        return False

    def active(self):
        return (getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy
                or getattr(self, "_live_preview", None) is not None
                and (self._live_preview.working or self._live_preview.draining)
                or self._owner.busy or self._owner.finalization is not StitchOwnerFinalization.NONE or self._closing or self._authoring_active()
                or self._planning is not None or self._job_output is not None)

    def shutdown(self):
        self._closing = True
        self._queued_jobs.clear()
        self._reload_pending.clear()
        self._raw_closed()
        self._view_revision += 1
        self._timer.stop()
        self._authoring_timer.stop()
        receipt = self._owner.close()
        child_receipts = [dialog.shutdown() for dialog in self._authoring_dialogs]
        child_receipts.append(self._source_observer.shutdown())
        child_receipts.append(self._planner.shutdown())
        child_receipts.append(self._setup_observer.shutdown())
        child_receipts.append(self._live_watcher.shutdown())
        child_receipts.append(self._live_preview.shutdown())
        child_receipts.append(self.scientific.shutdown_phase_overlays())
        child_receipts.extend(host.shutdown() for host in self._fit_hosts.values())
        if not self._result_browser.close():
            from xdart.gui.pages.values import CloseReceipt
            return CloseReceipt(PageCleanup.PENDING, "Stitch browser is closing")
        if any(child.status is PageCleanup.PENDING for child in child_receipts):
            from xdart.gui.pages.values import CloseReceipt
            return CloseReceipt(PageCleanup.PENDING, "Stitch analysis window is closing")
        if receipt.status is PageCleanup.CLEAN:
            self._release_background()  # its owner and the view's hold on it (Codex round-2 review F2)
            for dialog in self.findChildren(QtWidgets.QDialog):
                dialog.close()
            self.curve.clear()
            self.scientific.cake.render_coverage(None)
            self._payloads.clear()
            self._payload_bytes.clear()
            self._recent.clear()
            self._fit_projection = None
        return receipt

    # -- saved settings (File ▸ Save/Load Settings and the last session) -----------------

    def settings(self):
        """Every input, the source files, the threshold policy and the calibration dialog."""
        return self._saved_settings.settings()

    def apply_settings(self, document):
        """Restore a settings document; one that cannot apply leaves the inputs as they were."""
        self._saved_settings.apply(document)

    def _calibration_settings_now(self):
        dialog = self._calibration_dialog
        return dialog.settings() if dialog is not None else self._calibration_settings

    def _set_calibration_settings(self, values):
        """A document's calibration window: its settings, applied to the window when it exists; None (a document
        saved with no window, ``calibration: null``) lets a retained window go, so the next Calibrate opens a new
        one on the defaults (Codex's combined stage-2b review F3). A load waits while the window works."""
        self._calibration_settings = values if isinstance(values, dict) else None
        if values is None:
            self._release_calibration_dialog()
        elif self._calibration_dialog is not None and self._calibration_settings:
            self._calibration_dialog.apply_settings(self._calibration_settings)
            self._project_data_format()

    def _choose_settings_path(self, action, start):
        return self._saved_settings.choose_path(action, start)

    def save(self):
        """File ▸ Save Settings."""
        return self._saved_settings.save()

    def load(self):
        """File ▸ Load Settings."""
        return self._saved_settings.load()

    def restore_last_settings(self):
        """Restore the settings the last session left (nothing in a fresh session)."""
        self._saved_settings.restore_last()

    def close_and_remember(self):
        """Close the page and keep its settings for the next session once it is clean."""
        return self._saved_settings.close_and_remember()

    def mount_points(self):
        return AppMenuHosts(self.browser.menus["Config"], self.browser.menus["Help"],
                            tool_requested=self.toolRequested, mode_requested=self.modeRequested)

    def request(self):
        if self._live_watcher.busy:
            return
        return self._result_browser.request()

    def run_pause(self):
        self.begin_run()
        return ActionAccepted("stitch-run")


class _StitchProcessingMode:
    """Another page's request for Stitch 1D or 2D (Int's run bar), through the page's own mode choice;
    completed only when the page took it."""

    def __init__(self, page):
        self._page = page

    def select(self, mode):
        from xdart.gui.pages.values import MODE_REFUSED
        if self._page.select_mode(str(mode)):
            return ActionCompleted(f"processing-mode-{mode}")
        return ActionRefused(MODE_REFUSED)


def build_stitch_page(services, parent):
    from xdart.gui.pages.project_defaults import ProjectDefaults
    page = StitchPage(services, parent)
    page.restore_last_settings()
    project = ProjectDefaults(page._value, page.set_field)
    root, directory = project.location()
    if root and directory:
        page._result_browser.set_directory(directory, explicit=False)
    return PageHandle(key=STITCH_TOOL_KEY, widget=page, close=page.close_and_remember,
                      open_folder=page, browser_directory=page._result_browser,
                      project_location=project,
                      settings_io=page, run_control=page, activity=page,
                      app_menus=page, processing_mode=_StitchProcessingMode(page),
                      write_mode=RunBarWriteMode(page.run_bar))
