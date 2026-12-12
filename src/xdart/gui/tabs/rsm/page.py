"""Native RSM workspace page (AUD-9, stage 1) over the RSM v2 owner.

The maintainer, 2026-09-30: "Can you start aud 9 in a separate branch". The page is the classic RSM dialog's
workflow in the main workspace, on the shared components as the Stitch page has them: Int's Controls panel
and run bar, its section actions (Preview · Retry · Advanced), and its scientific panes for the six
products. The RSM v2 owner (``tools.rsm_owner.RSMToolOwner.v2``) is the one operation owner: the page builds
its exact ``RSMToolFormV2`` and shows what the owner returns; it holds no operation state or science of
its own. A saved result is reopened on the shared single-worker owner, off the GUI thread.

Stage 2 (the maintainer, 2026-10-01: "This should have the same replace append option like stitch"): the
run bar's Append ⇄ Replace is Stitch's. The operation replaces its same-kind ``_rsm.nexus`` in place (a
foreign or other-kind file there stays refused), and a Run in Append skips an output already gridded with
the same settings over the same frames. Preview creates no folder: the run makes the output's.

Stage 2b (design §2; the maintainer, 2026-10-01: "the control panel can be almost identical to the stitch control
panel"): Experiment is Stitch's (Calibrate · Make Mask in the shared windows, Calibration, Mask File), and Source
is Stitch's rows over Stitch's own source owner (``rsm_member_groups``), its scans found on the shared single
worker before Preview and Run. The classic dialog was retired at the end of stage 2b (G10).

Saved settings (G12, as Stitch's): File ▸ Save/Load Settings and the last session keep every input, the threshold
policy, the calibration window's settings and Append ⇄ Replace, through the shared settings owner
(``tools/page_settings``) over RSM's own part (``settings``). A fresh start neither reads nor writes them.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from collections import Counter
import logging
import math
import os
from os.path import dirname
from pathlib import Path
import re

import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.pages.handle import AppMenuHosts, PageHandle, RunBarWriteMode
from xdart.gui.pages.operation_owner import OperationCancelled, OperationTerminalStatus, SingleWorkerOwner
from xdart.gui.pages.values import (
    ActionAccepted, ActionCompleted, ActionRefused, CloseReceipt, PageCleanup,
    RSM_TOOL_KEY, SCATTERING_PAGE_KEY, STITCH_TOOL_KEY,
)
from xdart.gui.tabs.rsm.display import (
    RSM_PLOT_MODES, rsm_empty_projection, rsm_keyed_projection, rsm_panel_coordinates, rsm_slice_normals,
)
from xdart.gui.tabs.rsm.settings import RSM_SETTINGS, apply_page_settings, page_settings
from xdart.gui.tabs.scattering.point_images_editor import PointImagesSettings
from xrd_tools.sources.point_images import PointImagesRequired
from xdart.gui.tabs.rsm.tool_windows import RSMCustomSliceWindow, RSMVolumeWindow
from xdart.gui.tabs.scattering.advanced_editor import AdvancedDialog
from xdart.gui.tabs.scattering.browser_view import BrowserProfile, BrowserResult, BrowserView, ResultDirectoryBrowser
from xdart.gui.tabs.scattering.context_projection import apply_keyed_presentation_background
from xdart.gui.tabs.scattering.controls_editing import (
    _same_folder, processed_data_folder, save_path_follows_project,
)
from xdart.gui.tabs.scattering.operation_values import OperationContextStamp
from xdart.gui.tabs.scattering.presentation_background import PresentationBackgroundOwner
from xdart.gui.tabs.scattering.scientific_view import ScientificView
from xdart.gui.tabs.scattering.controls_inventory import (
    MASK_FILE, PONI_FILE, SOURCE_DIRECTORY, SOURCE_FILTER, SOURCE_RECURSIVE,
    THRESHOLD_ENABLED, THRESHOLD_MAX, THRESHOLD_MIN,
)
from xdart.gui.tabs.scattering.controls_readiness import SectionHeaderProjection
from xdart.gui.tabs.scattering.shell_values import ShellCommandKind
from xdart.gui.tabs.scattering.shell_widgets import apply_section_header
from xdart.gui.tabs.scattering.workspace_shell import _HugWidthScrollArea
from xdart.gui.tools.rsm_owner import (
    RSMOwnerAction, RSMOwnerFinalization, RSMOwnerOutcomeKind, RSMOwnerUpdate, RSMToolOwner,
)
from xdart.gui.tools.rsm_values import (
    MAX_RSM_MEMBERS, RSMToolFormV2, format_rsm_angle_mapping, parse_rsm_angle_mapping, parse_rsm_ub_rows, rsm_frame_selector,
    rsm_preflight_summary_lines, rsm_tool_preset, rsm_transmission_members,
)
from xdart.gui.tools import normalization_values as normalization
from xdart.gui.tools.correction_values import bad_pixel_values, correction_rows
from xdart.gui.tools.page_settings import PageSettings
from xdart.gui.widgets.controls_panel import ControlsPanel, FormRow, SubsectionCard
from xdart.gui.widgets.latest_request import LatestRequestOwner
from xdart.gui.widgets.read_only_text import ReadOnlyTextWindow
from xdart.gui.widgets.run_controls import RunControlsBar
from xdart.gui.widgets.live_scan_watcher import LiveScanWatcher
from xdart.gui.widgets.live_preview import LivePreviewOwner
from xrd_tools.analysis.live_scans import LiveScanHandoff, LiveScanObserver, require_current_handoff
from xrd_tools.analysis.module_transaction import MetadataColumnSelector, ModuleDisposition
from xrd_tools.corrections.normalization import transmission_phrase
from xrd_tools.analysis.rsm_geometry_asset import (
    RSMGeometryAssetRefused, capture_rsm_calibration_geometry, rsm_calibration_geometry_input,
    rsm_calibration_project_file, _FOURC_ROLES, _PSIC_ROLES,
)
from xrd_tools.analysis.rsm_operation import (
    RSMFrameCorrections, RSMImageConditioning, RSMNormalizationMode, RSMNormalizationPolicy, RSMOperationResultV2,
    RSMUBOverride,
)
from xrd_tools.io.analysis_artifact import AnalysisArtifactOverwrite
from xrd_tools.integrate.calibration_setup import CalibrationSetup
from xrd_tools.rsm.coordinate_frame import RSMCoordinateFrame
from xrd_tools.session.readiness import (
    ControlAction, ControlActionSpec, ControlFieldKind, ControlFormField, SectionId,
)
from xrd_tools.sources.selection import (
    DATA_FORMAT_LABELS, DATA_FORMAT_PURPOSE, DATA_FORMATS, DEFAULT_DATA_FORMAT, INPUT_MODE_LABELS,
    INPUT_MODE_PURPOSE, INPUT_MODES, page_source_kind,
)
from xrd_tools.session.rsm_viewer_model import RSMViewerModel, RSMViewerRefused, make_rsm_viewer_values
from xrd_tools.session.display_logic import PanelRole
from xrd_tools.session.threshold_editing import (
    ThresholdEditRefusal, ThresholdState, auto_ceiling_hint, threshold_transition,
)

_AUTO_HINT = "Auto · the detector's saturation"  # before a Preview resolves each member's ceiling

_LOG = logging.getLogger(__name__)
_MIB = 1024 * 1024
#: The grids the scan-43 preset offers (quick and full), as the classic RSM dialog did.
_GRIDS = {"Quick 40×40×40": (40, 40, 40), "Full 200×200×200": (200, 200, 200)}
_FRAMES = {frame.display_name: frame for frame in RSMCoordinateFrame}
#: The run bar's modes this page runs.
_RSM_MODES = ("RSM",)
#: Int's Data Browser as a results profile: the page's File actions, Config and Help for the host's menus, the
#: Results list and Open… (hard rule 14; Codex's RSM reuse audit R1)
_BROWSER = BrowserProfile(
    menus=(("File", ("Open Folder", "Open result…", "Integration workspace")), ("Config", ()), ("Help", ())),
    raw_resolution_menus=False, list_caption="Results", directory=True, frames=False, actions=("Open…", "Metadata"),
    date_sort=True, refresh=True, results=True, nexpy_double_click=True,
    result_selection="extended",  # Int's Overlay gestures (RSM-STITCH-OVERLAY-1228)
)
#: The operation's stages in words (its progress counts frames plus the masks and four steps).
_STAGE_TEXT = {"revalidate": "Checking the inputs", "static-mask": "Masking hot pixels", "science": "Gridding",
               "projection": "Projecting", "publish": "Saving", "reload": "Checking the saved result"}
#: Results kept in memory at once (the maintainer, 2026-10-01: "I'm happy keeping even more, about 4-5 for
#: quick access"): float32, 32 MB each at Full 200³ and 160 MB for five; the shown one's viewer values share
#: its buffer, and its six products are 0.5 MB (probe 3). Another is read again from its file, off the GUI
#: thread, when it is shown.
_RESIDENT_RESULTS = 5
#: What an Overlay keeps in memory and draws of the other selected results, in viewer-value bytes
#: (RSM-STITCH-OVERLAY-1228): an RSM is 0.25 MB at 40³ and 32 MB at the 8,000,000-voxel limit. Results past it are
#: left out of the Overlay, said, and are not read.
_OVERLAY_BYTES = 1 << 30
#: The detector and camera RSM's calibration window starts on when the page has no saved window settings
#: (AUD-9 stage 2b item 10; the maintainer: "is this the camera orientation that works for the test data? If yes,
#: then start with this orientation"): the canonical geometry's (ssrl17_2_psic_pilatus300k_sto_v1: 195 × 487 at
#: 0.172 mm, the Pilatus 100K, camera z−, x−), with which row C reproduces scan 43's reference.
_CALIBRATION_DETECTOR = "Pilatus100k"
_CALIBRATION_CAMERA = ("z-", "x-")
#: The page's fields: (card, key, label, default, choices, browse).
_FIELDS = (
    (SectionId.PROJECT, "project_root", "Folder", "", (), True),
    (SectionId.PROJECT, "output_path", "Save Path", "", (), True),
    (SectionId.PROCESSING, "coordinates", "Coordinates", RSMCoordinateFrame.HKL.display_name, tuple(_FRAMES),
     False),
)
_GRID_FIELDS = ("grid_h", "grid_k", "grid_l")
#: RSM-HKL-GRID-RANGE-1228: each axis's grid range as Int's range rows hold one, (low, high, auto) under ("RSM", key)
_GRID_RANGE_KEYS = tuple((f"{axis}_range_low", f"{axis}_range_high", f"{axis}_range_auto") for axis in "hkl")
_GRID_RANGE_FIELDS = frozenset(key for keys in _GRID_RANGE_KEYS for key in keys)
#: The Conditioning rows Int's processing composer lays out (design §2; the maintainer: "Other processing
#: options like thresholding, monitor etc should also apply"): Int's Threshold (its RangeRow; "High → NaN" is
#: its Manual maximum now) and the one Normalization group Stitch has (``normalization_values``; decision 4's four
#: choices). Offset is Advanced's, and the hot- and dead-pixel rows are its Corrections' (HOT-PIXEL-MASK-1229).
#: (key, path, label, default).
_CONDITIONING = (
    ("threshold_enabled", THRESHOLD_ENABLED, "Threshold", True),
    ("threshold_min", THRESHOLD_MIN, "Threshold Low", 0.0),
    ("threshold", THRESHOLD_MAX, "Threshold High", None),
    ("normalization", ("RSM", "normalization"), "Normalization", normalization.FOIL_EXPOSURE),
    ("monitor", ("RSM", "monitor"), "Monitor", "None"),
    ("foil_column", ("RSM", "foil_column"), "Foil column", normalization.DEFAULT_FOIL_COLUMN),
    ("exposure_column", ("RSM", "exposure_column"), "Exposure column", normalization.DEFAULT_EXPOSURE_COLUMN),
    ("foil_lengths", ("RSM", "foil_lengths"), "Foil absorption", normalization.DEFAULT_FOIL_LENGTHS),
)
#: The Normalization group's choices as RSM's modes (decision 4).
_NORMALIZATION_MODES = {normalization.NONE: RSMNormalizationMode.IDENTITY,
                        normalization.MONITOR: RSMNormalizationMode.MONITOR,
                        normalization.FOIL_EXPOSURE: RSMNormalizationMode.FOIL_TRANSMISSION_EXPOSURE,
                        normalization.MONITOR_FOIL: RSMNormalizationMode.MONITOR_FOIL_TRANSMISSION}
#: The whole-number rows (FormRow kind "int"): (minimum, maximum, blank allowed). The row outlines a refused
#: text; ``rsm_values`` stays the authority that refuses it (Codex's stage-1 review F1). The frame range is
#: Stitch's one range for every member, in Advanced (design §2).
_INTEGER_FIELDS = {"frame_first": (0, None, False), "frame_last": (0, None, True), "frame_step": (1, None, False),
                   **{key: (2, 1_000_000, False) for key in _GRID_FIELDS},
                   # Advanced (the classic RSM dialog's spin-box ranges, as rows)
                   "adv_rows": (2, 1_000_000, False), "adv_columns": (2, 1_000_000, False),
                   "adv_header": (0, 1 << 30, False),
                   "adv_foil_occurrence": (0, 1024, False), "adv_exposure_occurrence": (0, 1024, False),
                   "adv_monitor_occurrence": (0, 1024, False),
                   "adv_chunk": (1, 1024, False), "adv_max_frame_mib": (1, 4096, False),
                   "adv_max_chunk_mib": (1, 4096, True)}
#: Stitch's Source kinds (the maintainer: "nexus files as source as well. And directory mode just like stitch").
_SOURCE_KINDS = ("Spec", "NeXus", "Directory")
#: One RSM per run for now (Stitch queues one output per group; the RSM page does not yet).
_NATIVE_RAW_DTYPES = ("int32", "uint16", "float32", "float64")
_RAW_DTYPES = (*_NATIVE_RAW_DTYPES, "|i1", "|u1", *(
    order + kind + str(size) for order in ("<", ">") for kind in "iuf" for size in (2, 4, 8)
))
_SETUP_ROWS = ("geometry_path", "adv_rows", "adv_columns", "adv_dtype", "adv_header", "adv_angle_mapping", "mask_path")


@dataclass(frozen=True)
class _CalibrationSelection:
    setup: CalibrationSetup
    motor_aliases: tuple[tuple[str, str], ...] = ()
    geometry_problem: str = ""


def _read_calibration_selection(request, _cancel=None, _progress=None):
    from xrd_tools.integrate.calibration_setup import read_calibration_setup

    path, root = request
    try:
        receipt = capture_rsm_calibration_geometry(path, project_root=root)
    except RSMGeometryAssetRefused as error:
        project, named = rsm_calibration_project_file(path, project_root=root)
        try:
            setup = read_calibration_setup(named, project, purpose="native")
        except (OSError, ValueError, TypeError):
            raise error from None
        if setup.path != named or setup.partner_path is not None:
            raise
        # The native record can decode frames and supply a mask while RSM geometry is unavailable.
        return _CalibrationSelection(setup, geometry_problem=f"Calibration refused: {error}")
    return _CalibrationSelection(receipt.setup, receipt.motor_aliases)
#: The UB matrix group's choices (the maintainer, 2026-10-01: "For files with no ub matrix, a warning with a chance
#: to enter the ub matrix manually or through a spec file can be offered"): the source's own, nine typed numbers,
#: or a SPEC scan's ``#G3``; ``RSMToolFormV2.ub``, for an HKL map only.
_UB_SOURCE, _UB_TYPED, _UB_SPEC = "The source's", "Typed", "A SPEC scan's"
_UB_KEYS = ("ub_from", "ub_row1", "ub_row2", "ub_row3", "ub_spec_path", "ub_scan")
#: What an HKL map of a source with no UB needs (the brief's words; design "A source with no UB"), after the members
#: that record none (``no_ub_warning``)
_NO_UB_CHOICES = "Enter one, or take it from a SPEC scan, or choose Q coordinates."
#: The members a no-UB warning names before it counts the rest
_NO_UB_NAMED = 3


def no_ub_warning(members) -> str:
    """The Source header's warning for an HKL map of ``members`` that record no UB, in order, naming them (the
    maintainer, 2026-10-01: "will be better if it does name the scan"): a SPEC scan as a selection names it, as
    Stitch's frame counts do (N for its first run, N.2 for a later one), with its file's name when the scans named
    come from several files; a NeXus stack by its file's name, with its entry when not ``entry``; the first three,
    then how many more. One SPEC scan: "Scan 44 records no UB matrix. Enter one, or take it from a SPEC scan, or
    choose Q coordinates" (the maintainer's example)."""
    members = tuple(members)
    if not members:
        raise ValueError("a no-UB warning names the members that record none")
    files = {Path(member.spec_path).name for member in members if not hasattr(member, "nexus_path")}
    spec_only = not any(hasattr(member, "nexus_path") for member in members)
    names = []
    for member in members:
        if hasattr(member, "nexus_path"):
            entry = "" if member.entry == "entry" else f" ({member.entry})"
            names.append(f"{Path(member.nexus_path).name}{entry}")
        else:
            number = member.scan[:-2] if member.scan.endswith(".1") else member.scan
            of = f" of {Path(member.spec_path).name}" if len(files) > 1 else ""
            names.append(f"{'' if spec_only else 'scan '}{number}{of}")
    more = len(names) - _NO_UB_NAMED
    items = [*names[:_NO_UB_NAMED], f"{more} more"] if more > 0 else names
    listed = items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"
    if spec_only:
        listed = ("Scans " if len(names) > 1 else "Scan ") + listed
    elif listed.startswith("scan "):
        listed = "S" + listed[1:]
    return f"{listed} {'records' if len(names) == 1 else 'record'} no UB matrix. {_NO_UB_CHOICES}"


def _resolve_rsm_groups(arguments, cancel, _progress):
    """The member groups of a source selection (``rsm_member_groups``: Stitch's own discovery, the Selection
    syntax and Directory mode), off the GUI thread: it reads SPEC files and lists images. The search and its UB
    lookups share one SPEC capture (RSM-APPEND-FAST-SKIP-1228: each SPEC file read once, not once per scan's UB)."""
    from xrd_tools.io.spec import spec_capture_scope
    if cancel.is_set():
        raise OperationCancelled("the scan search was stopped")
    if type(arguments) is _AppendCheck:  # a listed RSM at its turn: its record against the Run's listing
        from xrd_tools.analysis.rsm_append import (
            rsm_append_file_revisions, rsm_append_listed_current, rsm_append_reference_current,
        )
        if rsm_append_file_revisions(arguments.shared_paths) != arguments.shared_revisions:
            return ("shared file",)  # a calibration, mask, dark or flat file changed since the reference was made
        reason = rsm_append_listed_current(arguments.form, selection=arguments.selection,
                                           reference=arguments.reference, folders=arguments.folders,
                                           names=arguments.names)
        if reason is None and arguments.reference_request is not None and (
                not rsm_append_reference_current(arguments.reference_request)
                or rsm_append_file_revisions(arguments.shared_paths) != arguments.shared_revisions):
            return ("shared file",)  # the snapshot must still name the generation the preflight actually read
        return (reason,)
    with spec_capture_scope():
        return _resolve_rsm_groups_once(arguments, cancel, _progress)


def _listed_slots(queue, hits):
    """RSM-APPEND-FAST-SKIP-1228: for an Append Run, the planned groups whose output slot is in the Save Path folder's
    one listing (``listed`` for ``rsm_member_groups``; each one counted in ``hits[0]``), or None when the folder lists
    no file."""
    from xrd_tools.core.scan import SourceKind
    project, folder = queue
    try:
        with os.scandir(folder) as listing:
            existing = {os.path.normcase(entry.name) for entry in listing}
    except OSError:
        return None
    if not existing:
        return None

    def listed(group):
        pairs = tuple((member.path, member.key if member.kind is SourceKind.SPEC else None)
                      for member in group.members)
        try:
            (_family, output), = queue_output_slots(project, folder, (pairs,))
        except (TypeError, ValueError, OSError):
            return False
        hit = os.path.normcase(Path(output).name) in existing
        hits[0] += hit
        return hit
    return listed


def _resolve_rsm_groups_once(arguments, cancel, _progress):
    from xdart.gui.tools.rsm_values import rsm_member_groups
    from xrd_tools.analysis.stitch_sources import SourceSearchCancelled
    if len(arguments) == 5:  # one planned group: Live's handoff, or a finite Run's RSM at its turn
        selection, options, queue, values, handoff = arguments
        live = isinstance(handoff, LiveScanHandoff)
        try:
            if live:
                require_current_handoff(handoff, cancelled=cancel.is_set)
            groups, _ = rsm_member_groups(selection, **options, cancelled=cancel.is_set,
                                          planned_group=handoff.group if live else handoff)
            members, = groups
            (family, output), = queue_output_slots(*queue, groups, cancel=cancel)
            form = RSMToolFormV2(members=members, output_path=output, output_family=family, **values)
            return form if live else (form, _source_ubs(groups, cancel))
        except InterruptedError as error:
            raise OperationCancelled("the Live scan search was stopped") from error
    from xrd_tools.analysis.rsm_append import rsm_append_found_names
    from xrd_tools.io.image import shared_folder_entries, shared_image_listings
    selection, options, queue, *append = arguments
    # RSM-APPEND-FAST-SKIP-1228: an Append Run finds an RSM whose output exists from its image names alone, from one
    # listing of each image folder kept for the queue's checks; every other RSM is found as before
    hits = [0]
    listed = _listed_slots(queue, hits) if append and append[0] and queue is not None else None
    try:  # C-16: Stop is checked between scans, and the scans searched are counted
        with shared_image_listings(folder_entries=True if listed is not None else None):
            found = rsm_member_groups(
                selection, **options, cancelled=cancel.is_set, collect_refusals=True, listed=listed,
                progress=lambda done, total: _progress(_SEARCHING, done, total))
            if listed is not None and len(found[0]) < 2 and any(found[4]):
                # one RSM is not a queue: it is found in full, as before (its preflight decides Append)
                listed = None
                found = rsm_member_groups(selection, **options, cancelled=cancel.is_set, collect_refusals=True,
                                          progress=lambda done, total: _progress(_SEARCHING, done, total))
            groups, skipped, places, refused = found[:4]
            folders, names = {}, []
            if listed is not None:
                for group, flag, planned in zip(groups, found[4], found[5], strict=True):
                    for member in group if flag else ():
                        folder = os.fspath(Path(member.image_dir))
                        folders[folder] = shared_folder_entries(folder)
                    names.append(rsm_append_found_names(group, selection, planned=planned) if flag else None)
        ubs = _source_ubs(groups, cancel)
    except PointImagesRequired as error:
        if cancel.is_set():
            raise OperationCancelled("the scan search was stopped") from error
        return _PendingGroupings(error.pending)  # every grouped scan, asked about together (C-13)
    except SourceSearchCancelled as error:
        raise OperationCancelled(str(error)) from error
    if listed is None:
        return groups, skipped, ubs, places, refused
    return groups, skipped, ubs, places, refused, (found[4], folders, tuple(names), hits[0], found[5])


_SEARCHING = "Finding the source's scans"
#: the reasons ``rsm_append_listed_current`` gives, as the log counts them (any other is "check failed")
_APPEND_REASONS = frozenset({"record", "settings", "members", "member", "frame range", "unlisted", "unused image",
                             "new image", "removed", "changed", "shared file"})


class _RefusedRSM:
    """An RSM the scan search could not lower whole (SKIP-REFUSED-SCANS-1224): its planned group, why, and its output's
    name. At its turn it gets one more try through the one-group branch, the seam Live uses; still refused, it is
    named and skipped."""

    def __init__(self, planned, reason, output):
        self.planned, self.reason, self.output = planned, reason, output


class _QueueTurn:
    """A finite queue's one-group search for a refused RSM at its turn, tied to the form revision."""

    def __init__(self, job, revision):
        self.job, self.revision = job, revision


class _ListedRSM:
    """RSM-APPEND-FAST-SKIP-1228: an RSM of an Append Run whose output exists, found from its image names alone. At its
    turn its record is checked against the Run's listing and the reference settings (``_AppendCheck``): it holds this
    RSM, and it is skipped with no source opened; else it is prepared and gridded as any other."""

    def __init__(self, form, names, planned):
        self.form, self.names, self.planned = form, names, planned

    @property
    def output_path(self):
        return self.form.output_path


class _AppendCheck:
    """A listed RSM's check, for the shared worker (``rsm_append_listed_current``)."""

    def __init__(self, form, selection, reference, folders, names, shared, reference_request):
        self.form, self.selection, self.reference, self.folders = form, selection, reference, folders
        self.names = names
        self.shared_paths, self.shared_revisions = shared
        self.reference_request = reference_request


class _ListedTurn(_QueueTurn):
    """A listed RSM's check at its turn, tied to the form revision."""


class _PendingGroupings(tuple):
    """The scans a search found that need their images-per-point grouping confirmed (C-13: the maintainer, 2026-11-13,
    "so it's not waiting every time"): one question covers them all, and the scans are found once more after it."""


def queue_output_slots(project, folder, groups, *, cancel=None):
    """Each queued RSM's (family, output) in the Save Path's folder (``<folder>/<family>_rsm.nexus``, the
    family's stable slot): what ``build_forms`` writes to, and Live's one RSM's output. Each RSM's own preflight
    checks its output at its turn; no output is read ahead (SKIP-REFUSED-SCANS-1224)."""
    from xrd_tools.io.output_path import resolve_finite_output_target
    slots = []
    for members in groups:
        if cancel is not None and cancel.is_set():
            raise OperationCancelled("the scan search was stopped")
        family = suggested_family(project, members)
        slots.append((family, resolve_finite_output_target(folder, family, operation_token="rsm")))
    return tuple(slots)


def _output_key(path):
    """The form's absolute, normcased output path, used for both queue lookup and inspection."""
    from xrd_tools.analysis.rsm_values import _absolute_path
    return _absolute_path(path, "output path")


def _member_fingerprints(members):
    return tuple(member.fingerprint for member in members)


#: Preflight and run refusals of what every queued RSM shares (the Project, the calibration or geometry asset, the
#: xrayutilities runtime, the Save Path's folder): each later RSM would be refused the same way, so the queue stops
#: there. Every other refusal names its own RSM, which is skipped and named while the queue goes on (the maintainer,
#: 2026-12-01: "if one e scan is refused it should go on to the next"). Exact codes, never prefixes (Codex review).
_SHARED_REFUSALS = frozenset({
    "PROJECT_UNAVAILABLE", "PROJECT_BINDING_MISMATCH", "OUTPUT_PARENT_UNAVAILABLE", "RSM_CALIBRATION_UNSUPPORTED",
    "RSM_CANONICAL_ASSET_UNAVAILABLE", "RSM_GEOMETRY_UNAVAILABLE", "RSM_GEOMETRY_PARSE_FAILED",
    "RSM_GEOMETRY_PROJECT_INVALID", "RSM_GEOMETRY_SYMLINK_REFUSED", "RSM_GEOMETRY_INSTALL_CONFLICT",
    "RSM_GEOMETRY_INSTALL_FAILED", "RSM_ALLOCATOR_PRESSURE_UNAVAILABLE", "XU_PLATFORM_UNVALIDATED",
    "XU_RUNTIME_UNSUPPORTED", "XU_RUNTIME_CONFIG_RESTORE_FAILED",
    # Refraction held for every RSM, changed pinned assets, or geometry without a surface normal.
    # A mask whose shape disagrees with one RSM remains a local RSM_MASK_INVALID.
    "RSM_GI_REFRACTION_GATED", "RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH", "RSM_GI_SURFACE_NORMAL_UNDEFINED",
    "RSM_CORRECTION_ASSET_CHANGED",
})


def _shared_refusal(code, form):
    return code in _SHARED_REFUSALS or (
        form.ub is not None and code in {"RSM_UB_INVALID", "RSM_UB_MISSING"}
    )


def _source_ubs(groups, cancel=None):
    """Every RSM's members' own UBs, in order (``rsm_member_source_ub``: None where a member records none), for
    the Source header's warning and Run's wait: a queue of RSMs waits while any of its members needs a UB. A
    member whose UB cannot be read counts as recording one: Preview names what is wrong."""
    from xdart.gui.tools.rsm_values import rsm_member_source_ub

    def own(member):
        try:
            return rsm_member_source_ub(member)
        except (OSError, KeyError, ValueError):
            return ()
    def checked(member):
        if cancel is not None and cancel.is_set():
            raise OperationCancelled("the scan search was stopped")
        return own(member)
    return tuple(checked(member) for group in groups for member in group)


def _read_rsm_record(path, cancel, _progress):
    """A saved RSM record, strictly admitted and detached (the shared reader's runner)."""
    from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, read_analysis_artifact
    if cancel.is_set():
        return None
    return read_analysis_artifact(Path(path), expected_kind=AnalysisArtifactKind.RSM)


def _progress_text(stage, completed, total):
    """A run's progress in words."""
    if stage == "science" and total > 4:
        return f"Gridding · {completed} of {total - 4}"
    return f"{_STAGE_TEXT.get(stage, stage)}…"


def _read_rsm_metadata(arguments, cancel, _progress):
    """Reuse the experimental-table reader on the ordinary worker; no detector pixels."""
    from xrd_tools.analysis.stitch_metadata import read_stitch_metadata, StitchMetadataTable
    from xrd_tools.analysis.scan_operations import MetadataTablePlan, run_metadata_table
    from xrd_tools.core.scan import SourceSpec
    source, root = arguments
    if type(source) is SourceSpec:
        table = run_metadata_table(MetadataTablePlan(source), cancel_token=cancel)
        label = f"{Path(source.uri).name} · scan {source.options.get('scan') or 'first'}"
        return (StitchMetadataTable(label, table.labels, tuple(str(x) for x in table.labels), table),)
    return read_stitch_metadata(source, source_root=root, cancel_token=cancel)


def _family_pair(root, member):
    """A member's (source path, scan or None) as the slot policy names one: a SPEC scan's file and key, a NeXus
    stack's file alone (stage 2b C5c)."""
    if isinstance(member, tuple):
        path, scan = member
    elif hasattr(member, "nexus_path"):
        path, scan = member.nexus_path, None
    else:
        path, scan = member.spec_path, member.scan
    return Path(root) / path, scan


def suggested_family(project_root, members):
    """The family a page suggests for its ordered members (forms of either kind, or (path, scan) pairs), as the
    slot policy derives it from them (``rsm`` when it cannot)."""
    from xrd_tools.io.output_path import automatic_artifact_family, is_artifact_family
    root = Path(project_root)
    if not members:
        return "rsm"
    try:
        family = automatic_artifact_family(tuple(_family_pair(root, member) for member in members), root)
    except (ValueError, OSError):
        family = ""
    return family if is_artifact_family(family) else "rsm"


class RSMPage(QtWidgets.QWidget):
    """The native RSM workspace."""

    toolRequested = QtCore.Signal(str)
    #: (page key, processing mode): open that page in that mode
    modeRequested = QtCore.Signal(str, str)

    def __init__(self, services, parent=None, *, owner=None, reader=None, resolver=None):
        super().__init__(parent)
        self.setObjectName("rsmPage")
        self._services = services
        self._gi_corrections_spec = None  # the GI corrections group's applied spec (GI-CORRECTIONS-1222 M1)
        self._gi_corrections_error = None  # an incomplete row's reason: Run waits for it (never a stale spec)
        self._owner = RSMToolOwner.v2() if owner is None else owner
        self._reader = SingleWorkerOwner(_read_rsm_record) if reader is None else reader
        self._reading = None  # (identity, path, completion message) of the record being read
        self._metadata_reader = SingleWorkerOwner(_read_rsm_metadata)
        self._metadata_reading = None
        self._metadata_dialog = self._metadata_plot_dialog = None
        # the Source's member groups, found on the shared single worker before Preview and Run (it reads the
        # SPEC files and lists the images): (identity, action, key) while found; (key, groups, skipped) after
        self._resolver = SingleWorkerOwner(_resolve_rsm_groups) if resolver is None else resolver
        self._resolving = None
        self._groups = None
        self._live_config = None
        self._selection_counts = None
        self._fields, self._rows = {}, {}
        self._ub_typed_rows = ("", "", "")
        self._ub_rendered_choice = None
        self._source_paths = ()  # Stitch's selection: the SPEC or NeXus files, or the folder, as chosen
        self._source_shown = ""  # the SPEC files row's text for them ("3 files selected")
        self._paths_by_kind = {}
        self._readiness = ("", False)
        #: Older saved settings whose sources disagree on the Data format: why the user must choose it ("" none)
        self._format_choice = ""
        #: The source kind the Source rows and files last showed (a format edit swaps files only when it changes)
        self._source_kind_shown = None
        self._output_suggested = True  # the Save Path follows the Project until the user chooses a folder (C-6)
        self._run_requested = False
        self._stopping_preflight = False
        # Several RSMs per run (Stitch's Selection: 42,43 two RSMs), queued through the one owner one form at a
        # time as Stitch queues its outputs: the forms still to prepare (Preview) or prepare and grid (Run)
        self._jobs = []
        self._job_action = None
        self._job_form = None  # the queued form being prepared or gridded now
        self._job_total = 0
        self._job_failures = []
        self._job_lines = []  # the Preview's lines, every RSM's
        self._job_skipped = 0  # Append's up-to-date RSMs, skipped
        self._job_refusals = []  # (output name, "CODE: reason") of each RSM refused and skipped
        self._job_transmission = []  # each RSM's members as Preview prepared or Run saved it (NORMALIZATION-TRANSM-1229)
        self._job_ub_refusals = {}  # id(form) of each RSM a queue skips for want of a UB: the warning naming it
        self._search_target = None  # (Project, Save Path folder) as a queued Run's scan search began
        self._job_turn = None  # the refused RSM whose own search runs at its turn
        # RSM-APPEND-FAST-SKIP-1228: an Append Run's listed RSMs (found from their image names): the search's flags and
        # listing until the queue starts; then the Run's listing and selection, the reference settings of the
        # queue's latest full preflight, and for the log how many were checked from the listing and in full, why,
        # and how many RSMs had an output and were found from their names
        self._append_listing = None
        self._job_folders, self._job_selection, self._append_reference, self._append_counts = None, None, None, [0, 0]
        self._append_reasons, self._append_found = Counter(), None
        self._append_shared = ((), ())  # the reference's shared files, and their revisions when it was made
        self._append_request = None  # bind the pathname snapshot to the actual preflight on its first use
        self._unverified_listed_groups = set()
        self._form_revision = 0
        self._grouping_question = None
        self._active_revision = None
        self._prepared_fingerprint = None
        self._results = OrderedDict()  # path → payload, the most recent last
        self._listed = []  # the Results list's paths, in the order they were first listed
        self._requested = None  # the result last asked to be shown: a late read shows only it (Codex F4)
        # each resident result's viewer values and model, built once (Codex's reuse audit rec. 3): showing it
        # again recomputes nothing; dropped with its payload when it leaves the five resident
        self._viewers = {}  # path → (payload, values, model)
        #: the page tools' windows ("3d": the 3D Viewer; "custom": Custom Slice), built on their first press; they
        #: follow the result shown. While open, each holds the shown volume (shared, not copied); the 3D Viewer adds
        #: its RGBA (32 MB at Full 200³) and the index and opacity it was coloured from (16 MB), Custom Slice its
        #: plane (float32, at most 2000 × 2000: 16 MB). Each computes on its own worker (item 6), keeping the image
        #: shown until the new one arrives (one more RGBA or plane meanwhile), and closes with the page.
        self._tool_windows = {}
        #: the typed trend x of the page's fit windows (NEXT-1212-RSM-FITTING item 11, his "typed per result"): one
        #: store, keyed by result path, shared by the lineout and region windows and saved with the settings
        from xdart.gui.analysis.snapshot_fit_host import TypedValuesStore
        self._typed_store = TypedValuesStore(self)
        self._shown_path = None
        self._shown = None  # (values, snapshot) drawn now
        #: Int's plot mode for the six panels, of RSM_PLOT_MODES: Overlay draws every selected result's 1-D curves
        #: over the shown result's, the slices staying the shown result's (RSM-STITCH-OVERLAY-1228)
        self._plot_mode = "Single"
        #: an Overlay's other results' 1-D products, by (path, the display ranges): (their viewer values, products)
        self._overlay_traces = {}
        #: whether the last drawing showed other results' curves or said which were left out (Single's selection
        #: changes redraw only to add or drop them)
        self._overlaid = False
        #: the result shown when a click made another current, while the page shows that one: Qt highlights the
        #: clicked result just after, so a highlight still on this one alone is not drawn over the result clicked
        self._leaving = None
        #: a highlight left undrawn that way, checked at the next poll: a gesture that moves the current result
        #: alone (Cmd and an arrow) leaves it on the result left, and it is then drawn as Overlay draws it
        self._settle_highlight = False
        #: selected results an Overlay does not read again until the selection changes, with why: a read that
        #: failed, or one that did not fit the allowance once read
        self._overlay_skipped = {}
        self._color_map = "Default"  # Int's top bar: viridis
        self._log_scale = False
        self._share_axis = True  # Corresponding slices and projections pan and zoom together by default.
        # Set BG (the maintainer: "Other quick toggles like switching to log scale set bg, etc should also be
        # there"): Int's background owner, its keyed path. The background is a result (its path, its viewer
        # values and its own viewer model), drawn minus at every draw until Clear BG, the result re-admitted,
        # or the page closed
        self._background = PresentationBackgroundOwner(capacity_bytes=536_870_912)
        self._background_revision = 0
        self._closing = False
        # the shared calibration and mask windows (tabs/calibration), opened with RSM's context
        self._authoring_dialogs = []
        self._calibration_dialog = None
        #: A released calibration window still closing (its ring worker returning): at most this one, retired on the
        #: authoring timer once CLEAN (_retire_calibration_dialog).
        self._calibration_retiring = None
        self._calibration_project = None
        # the calibration window's saved inputs (File ▸ Load Settings, the last session, or the window a Project
        # change closed), applied when the window is created
        self._calibration_settings = None
        self._calibration_selection = None
        self._calibration_problem = ""
        self._calibration_mask_default = None
        self._calibration_defaults = {}
        self._setup_deferred = False
        self._setup_edits = set()
        self._setup_observer = LatestRequestOwner(
            _read_calibration_selection, self._calibration_setup_admitted, same=lambda a, b: a == b, parent=self,
        )
        # (action, start directory) -> path for File ▸ Save/Load Settings; tests replace it
        self._settings_path_chooser = self._choose_settings_path
        # File ▸ Save/Load Settings and the last session: the shared owner over RSM's own part (.settings)
        self._saved_settings = PageSettings(self, RSM_SETTINGS, document=page_settings, apply=apply_page_settings,
                                            busy=self.active, close=self.close_page,
                                            snapshot=self._calibration_settings_snapshot,
                                            restore=self._restore_calibration_settings_snapshot)
        self._build_ui()
        self._setup_tips = {key: self._rows[key].editor.toolTip() or self._rows[key].toolTip() for key in _SETUP_ROWS}
        self._show_empty_view()
        self._authoring_timer = QtCore.QTimer(self)
        self._authoring_timer.setInterval(50)
        self._authoring_timer.timeout.connect(self._sync_actions)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._poll)
        self._source_changed()
        self._edited()

    # ── layout ──
    def _build_ui(self):
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(self.splitter)
        self.browser = BrowserView(profile=_BROWSER)  # Int's Data Browser (hard rule 14)
        self.browser.metadata.setToolTip("Inspect and plot experimental metadata, including motor positions, "
            "for the displayed RSM's contributors, or the first selected source scan when no result is shown.")
        self._result_browser = ResultDirectoryBrowser(self.browser, processing_mode="RSM")
        self._result_browser.changed.connect(self._catalog_changed)
        self._result_browser.notice.connect(self._notice)
        self.browser.commandRequested.connect(self._browser_command)
        self.browser.fitAllScopeChanged.connect(self._refresh_fit_words)
        from xdart.gui.tabs.scattering.tools_view import BrowserToolsColumn, ToolsView
        self.tools = ToolsView(page_tools=(
            ("lineout", "Lineout / Peak Fit", "Fit a native-axis lineout, or compare fits across results"),
            ("fit2d", "2-D Peak Fit", "Fit one native plane with a rectangular region"),
            ("fit3d", "3-D Peak Fit", "Fit a native volume box jointly in three dimensions"),
        ), external_viewers=False)
        self.tools.commandRequested.connect(self._view_command)
        self.splitter.addWidget(BrowserToolsColumn(self.browser, self.tools))

        # Int's scientific view, its keyed 2×3 layout (hard rule 14): the slices and mean projections under
        # Int's top bar (colour map, Log); the tools RSM has no operation for are left out
        self.view = ScientificView()
        self.view.setObjectName("rsmPageView")
        self.view.set_hidden_tools("norm", "raw", "raw_pane", "slice", "phases", "share_axis")
        self._mean_maps = True
        self._map_choice = self.view.plot_options_dialog.add_choice(
            "RSM maps", ("Mean over range", "Single plane"), "Mean over range")
        self._map_choice.setToolTip(
            "Mean over range averages finite voxels along the third coordinate. Single plane shows one bin.")
        self._map_choice.parentWidget().setToolTip(self._map_choice.toolTip())
        self.view.plotOptionsAccepted.connect(self._accept_map_choice)
        self.view.coordinateRangesChanged.connect(self._display_ranges_changed)
        # Follow view (RSM-RANGES-FROM-VIEW-1229, his "on by default on rsm page"; not saved): a settled zoom or pan of
        # a map or a curve sets its coordinates' ranges, View all the whole axes
        self.view.offer_follow_view(True)
        self.view.keyedViewSettled.connect(self._view_followed)
        # the maintainer's two extra tools, "as extra tools that pop up separate windows to keep the scientific
        # view clean for now"; their windows come with G9
        self.view.set_page_tools(
            ("3d", "3D Viewer", "The whole RSM volume in 3-D, in its own window"),
            ("custom", "Custom Slice", "A slice along any two directions (for example HH and L), in its own window"))
        from xdart.gui.analysis.workflow_export import WorkflowExportActions
        self._workflow_export = WorkflowExportActions(self, capture=self._capture_run_workflow,
            source_root=lambda: str(self._value("project_root")), status=self._status)
        self._workflow_export.mount_help_menu(self.browser.menus["Help"])
        self.view.commandRequested.connect(self._view_command)
        self.splitter.addWidget(self.view)

        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.controls = ControlsPanel(experiment_title="Configuration", show_section_numbers=False)  # Int's
        self.controls.experiment_card.title.setText("EXPERIMENT")
        self.controls.experiment_card.set_help_topic("calibration.multi-step")
        self.controls.controlActionRequested.connect(self._control_action)
        scroll = _HugWidthScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.controls)
        from xdart.gui.widgets.log_panel import mount_log_panel
        self.log_panel = mount_log_panel(scroll)  # Int's log under the controls, and its Show log row
        right_layout.addWidget(self.log_panel.column, 1)
        self._build_controls()
        self.run_bar = RunControlsBar()
        from xdart.gui.tabs.scattering.run_mode_projection import (
            RUN_MODE_CHOICES, UNOWNED_RUN_MODE_REASONS,
        )
        self.run_bar.apply_profile(modes=RUN_MODE_CHOICES, batch=False, cores=False, per_scan_live=True)
        self._live_watcher = LiveScanWatcher(self._dispatch_live, self._live_status, self._sync_actions, parent=self)
        self._live_preview = self._live_watcher.preview = LivePreviewOwner(
            self, self._live_watcher, foreground=lambda: self._owner.busy or self._resolving is not None
            or self._owner.finalization is not RSMOwnerFinalization.NONE,
            present=self._present_live_preview, fallback=self._restore_live_result,
        )
        self._live_volume = None
        self.run_bar.liveToggled.connect(lambda _checked: self._sync_actions())
        self.run_bar.set_unavailable_modes(UNOWNED_RUN_MODE_REASONS)
        self.run_bar.modeCombo.setCurrentText("RSM")
        self.run_bar.modeChanged.connect(self._mode_chosen)
        # Stitch's Append ⇄ Replace: Append skips an output already gridded with these settings, Replace
        # grids it again (the maintainer, 2026-10-01: "the same replace append option like stitch")
        self.run_bar.writeModeChanged.connect(self._write_mode_changed)
        self._write_mode_changed()
        self.run_bar.actionClicked.connect(self.begin_run)
        self.run_bar.stopClicked.connect(self.stop)
        right_layout.addWidget(self.run_bar)
        self.splitter.addWidget(right)  # the browser keeps Int's own minimum width (255)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.setStretchFactor(2, 1)
        self.splitter.setSizes([289, 868, 323])  # Int's columns, so the pages switch in place

    def _write_mode_changed(self, _mode=None):
        self.run_bar.writeModeButton.setToolTip(
            "Append: skip the output when it was already gridded from the same frames with the same settings"
            if self.run_bar.write_mode() == "Append" else
            "Replace: grid again; the output is replaced once its new result is written")

    @staticmethod
    def _new_field(section, key, label, value, choices=(), browse=False, path=None, choice_labels=None):
        """One of the page's fields; ``path`` Int's for a row Int's composer lays out."""
        kind = (ControlFieldKind.COMBO if choices else ControlFieldKind.BOOL if isinstance(value, bool)
                else ControlFieldKind.INT if key in _INTEGER_FIELDS else ControlFieldKind.LINE)
        if path is None:
            path = ("Project", "project_folder") if key == "project_root" else ("RSM", key)
        minimum, maximum, allow_blank = _INTEGER_FIELDS.get(key, (None, None, False))
        return ControlFormField(section, label, path, value, kind, tuple(choices), browse,
                                minimum=minimum, maximum=maximum, allow_blank=allow_blank,
                                choice_labels=tuple((choice_labels or {}).items()))

    def _bind(self, key, field, row):
        """A row the page reads and edits by ``key``, built here or by Int's composer."""
        row.editor.setProperty("rsmField", key)
        row.valueChanged.connect(lambda _path, _value, name=key: self._committed(name))
        row.browseRequested.connect(lambda _path, name=key: self._browse(name))
        self._fields[key], self._rows[key] = field, row
        return row

    def _row(self, section, key, label, value, choices, browse, *, path=None, choice_labels=None):
        field = self._new_field(section, key, label, value, choices, browse, path=path, choice_labels=choice_labels)
        return self._bind(key, field, FormRow(
            label=label, path=field.path, value=value, kind=field.kind.value, choices=choices, browse=browse,
            minimum=field.minimum, maximum=field.maximum, allow_blank=field.allow_blank, choice_labels=choice_labels))

    def _build_controls(self):
        cards = {SectionId.PROJECT: self.controls.project_card, SectionId.EXPERIMENT: self.controls.experiment_card,
                 SectionId.SOURCE: self.controls.source_card, SectionId.PROCESSING: self.controls.processing_card}
        self._build_experiment()  # Stitch's Experiment rows (the maintainer: its control panel)
        self._build_source()  # and its Source rows
        for section, key, label, value, choices, browse in _FIELDS:
            cards[section].add_row(self._row(section, key, label, value, choices, browse))
        # One Data format for this page (LT-004; maintainer, October 14: RSM and Stitch each remember their own),
        # under the Save Path: the Source rows and files and the calibration window's two sources follow it
        cards[SectionId.PROJECT].add_row(self._row(
            SectionId.PROJECT, "data_format", "Data format", DEFAULT_DATA_FORMAT, DATA_FORMATS, False,
            path=("Project", "data_format"), choice_labels=DATA_FORMAT_LABELS))
        from xdart.gui.widgets.data_format_options import DataFormatOptions
        entry = self._row(SectionId.PROJECT, "nexus_entry", "Entry", "", (), False, path=("Project", "nexus_entry"))
        self.source_options = DataFormatOptions(self, entry)
        self._rows["data_format"].add_trailing_widget(self.source_options.button)
        self._rows["data_format"].editor.activated.connect(self._data_format_chosen)
        self._sync_format_tip()
        fields = tuple(self._new_field(SectionId.PROCESSING, key, axis, "40")
                       for key, axis in zip(_GRID_FIELDS, "HKL", strict=True))
        rows = self.controls.render_count_row(self.controls.processing_card, "Grid", fields)
        for key, field in zip(_GRID_FIELDS, fields, strict=True):
            self._bind(key, field, rows[field.path])
        self._render_grid_labels()
        self._build_grid_ranges()
        self._build_conditioning()
        self._render_ub()  # the Coordinates row is built: what the UB rows read
        buttons = self.controls.render_actions(self.controls.processing_card, tuple(
            ControlActionSpec(action, label, SectionId.PROCESSING) for action, label in (
                (ControlAction.PREVIEW, "Preview"), (ControlAction.RETRY, "Retry"),
                (ControlAction.ADVANCED_PROCESSING, "Advanced"))), expand=True)
        self.preview_button, self.retry_button, self.advanced_button = (
            buttons[action] for action in (ControlAction.PREVIEW, ControlAction.RETRY,
                                           ControlAction.ADVANCED_PROCESSING))
        self.preview_button.setToolTip("Check the inputs and list every exact identity, without gridding.")
        self.retry_button.setToolTip("Retry saving or verifying the last result after that step failed, "
                                    "without gridding again. Enabled when a result needs a retry.")
        self._build_advanced()
        # Preview's lines: the shared read-only text window (Codex's combined stage-2b review F2)
        self.preview_dialog = ReadOnlyTextWindow("RSM preview", (760, 560), self)
        self.preview_text = self.preview_dialog.pane

    def _build_grid_ranges(self):
        """Three of Int's range rows, one per axis, directly under the Grid (relayed, 2026-12-02: "this should go right
        under the Grid in the processing panel"), laid out by Int's processing composer from the page's fields as
        Stitch's Grazing ranges are: Low – High with Int's Auto toggle, Auto by default."""
        for low, high, auto in _GRID_RANGE_KEYS:
            self._fields[auto] = self._new_field(SectionId.PROCESSING, auto, "Auto", True)
            self._fields[low] = self._new_field(SectionId.PROCESSING, low, "Low", None)
            self._fields[high] = self._new_field(SectionId.PROCESSING, high, "High", None)
        self._invalid_grid_bounds = {}
        self._data_ranges = None  # the last Preview's data range per axis: the union over its RSMs
        self._ranges_fresh = True  # the next Preview's range replaces the hint (a queue's later RSMs join it)
        self._ranges_frame = self._value("coordinates")
        rows = self.controls.render_processing_rows(self.controls.processing_card, self._grid_range_fields())
        self.grid_ranges = tuple(rows[("RSM", low)] for low, _high, _auto in _GRID_RANGE_KEYS)
        for row in self.grid_ranges:
            row.valueChanged.connect(self._grid_range_edited)
        self._render_grid_ranges()

    def _grid_range_fields(self):
        """The range rows' fields as Int's composer and rows take them: labels following the Coordinates, the
        bounds greyed under Auto, and the last Preview's data range as their grey hint."""
        labels = _FRAMES[self._value("coordinates")].axis_labels
        fields = []
        for (low, high, auto), label, span in zip(_GRID_RANGE_KEYS, labels, self._data_ranges or (None,) * 3,
                                                  strict=True):
            automatic = bool(self._fields[auto].value)
            reason = "Disable Auto to edit this range." if automatic else ""
            fields.append(replace(self._fields[auto], label=f"{label} Auto"))
            for key, part, hint in ((low, "Low", None if span is None else span[0]),
                                    (high, "High", None if span is None else span[1])):
                field = self._fields[key]
                text = self._invalid_grid_bounds.get(key, field.value)
                fields.append(replace(field, value=text, label=f"{label} {part}", enabled=not automatic,
                                      reason=reason, placeholder="" if hint is None else f"{hint:.6g}"))
        return tuple(fields)

    def _render_grid_ranges(self):
        """Project the range fields onto their rows in place (Int's same-schema update), with each row's label and
        purpose tooltip following the Coordinates."""
        by_path = {field.path: field for field in self._grid_range_fields()}
        for row, (low, _high, _auto) in zip(self.grid_ranges, _GRID_RANGE_KEYS, strict=True):
            row.apply_fields(by_path)
            label = by_path[("RSM", low)].label.removesuffix(" Low")
            row.label.setText(label)
            row.set_purpose_tooltip(
                f"The {label} range the grid spans. Auto: the data's own range, which Preview finds and shows here "
                "in grey (for a queue, the union over its RSMs: the range one setting needs to cover them all). "
                "Turn Auto off to set Low and High; the grid's points span them and pixels outside are left out. "
                "Changing Coordinates returns every range to Auto.")

    def _grid_range_value(self, key, value):
        """Parse a grid-range field as Auto, a finite bound or None for a blank bound."""
        if key.endswith("_auto"):
            return bool(value)
        text = "" if value is None else str(value).strip()
        if not text:
            return None
        try:
            bound = float(text)
        except ValueError:
            raise ValueError(f"{value!r} is not a number") from None
        if not math.isfinite(bound):
            raise ValueError(f"{value!r} is not finite")
        return bound

    def _grid_range_edited(self, path, value):
        key = tuple(path)[-1]
        try:
            accepted = self._grid_range_value(key, value)
        except ValueError:
            # Keep the rejected text visible and block science until corrected. Settings retain the last valid value.
            self._invalid_grid_bounds[key] = str(value)
            self._render_grid_ranges()
            self._edited()
            return
        self._set_grid_range(key, accepted)

    def _set_grid_range(self, key, value):
        changed = self._invalid_grid_bounds.pop(key, None) is not None or value != self._fields[key].value
        self._fields[key] = replace(self._fields[key], value=value)
        if key.endswith("_auto") and not value:  # Auto off with blank bounds: the last Preview's data range
            low, high = key.replace("_auto", "_low"), key.replace("_auto", "_high")
            span = (self._data_ranges or (None,) * 3)["hkl".index(key[0])]
            if span is not None and all(bound not in self._invalid_grid_bounds and self._fields[bound].value is None
                                        for bound in (low, high)):
                for name, bound in ((low, span[0]), (high, span[1])):
                    self._fields[name] = replace(self._fields[name], value=float(bound))
                changed = True
        self._render_grid_ranges()
        if changed:
            self._edited()

    def _grid_range(self, bins):
        """The form's grid range (None: every axis Auto); ValueError naming the axis of a range that cannot grid."""
        from xrd_tools.analysis.rsm_operation import rsm_axis_resolves
        axes = []
        symbols = _FRAMES[self._value("coordinates")].axis_symbols
        for (low, high, auto), symbol, count in zip(_GRID_RANGE_KEYS, symbols, bins, strict=True):
            if self._fields[auto].value:
                axes.append(None)
                continue
            for key, part in ((low, "Low"), (high, "High")):
                if key in self._invalid_grid_bounds:
                    raise ValueError(f"Grid range {symbol} {part}: enter a finite number")
            bounds = self._fields[low].value, self._fields[high].value
            if None in bounds:
                raise ValueError(f"Grid range {symbol}: enter Low and High")
            if not bounds[0] < bounds[1]:
                raise ValueError(f"Grid range {symbol}: Low must be below High")
            if not rsm_axis_resolves(bounds, count):
                raise ValueError(f"Grid range {symbol}: too narrow for {count} points")
            axes.append(bounds)
        return None if all(item is None for item in axes) else tuple(axes)

    def _note_data_range(self, bounds):
        """Preview's data range for the range rows' hint: this RSM's, joined to the earlier ones of its queue (a
        queue's first RSM replaces the last gesture's, even when an RSM before it was refused)."""
        bounds = tuple((float(low), float(high)) for low, high in bounds)
        first, self._ranges_fresh = self._job_form is None or self._ranges_fresh, False
        if not first and self._data_ranges is not None:
            bounds = tuple((min(old[0], new[0]), max(old[1], new[1]))
                           for old, new in zip(self._data_ranges, bounds, strict=True))
        self._data_ranges = bounds
        self._render_grid_ranges()

    def _build_conditioning(self):
        """Int's Conditioning rows, laid out by Int's processing composer: the Threshold (Int's RangeRow, driven by
        Int's transitions; Auto by default, as Stitch's: the calibrated detector's saturation), RSM's Offset, and
        the one Normalization group Stitch has (decision 4's four choices, the rows a choice does not read
        greyed)."""
        self._threshold_state = ThresholdState()  # Auto: the saturation mask, Stitch's default
        for key, path, label, value in _CONDITIONING:
            self._fields[key] = self._new_field(
                SectionId.PROCESSING, key, label, value,
                normalization.NORMALIZATION_CHOICES if key == "normalization"
                else ("None",) if key in ("monitor", "foil_column", "exposure_column") else (), path=path)
        card = SubsectionCard("Conditioning", accent="processing")
        self.controls.processing_card.add_row(card)
        fields = self._conditioning_fields()
        rows = self.controls.render_processing_rows(card, tuple(fields[key] for key, *_rest in _CONDITIONING))
        self.threshold_range = rows[THRESHOLD_MIN]
        self.threshold_range.valueChanged.connect(self._threshold_edited)
        for key, path, _label, _value in _CONDITIONING:
            if path not in (THRESHOLD_ENABLED, THRESHOLD_MIN, THRESHOLD_MAX):
                self._bind(key, fields[key], rows[path])
        self._render_threshold()
        self.threshold_range.setToolTip(
            "Auto masks each frame's saturated pixels. Before Preview, the hint is the calibrated detector's "
            "ceiling; Preview resolves it for the selected data. A Low or High makes it manual, masking what "
            "lies outside; off masks nothing.")
        for key in normalization.NORMALIZATION_KEYS:
            self._tip(key, normalization.TIPS[key])
            self._rows[key].setVisible(fields[key].enabled)

    def _conditioning_fields(self):
        """The Conditioning fields as Int's composer and rows take them: the Threshold from Int's transitions'
        state, and the Normalization group projected (``normalization_fields``) over the first selected scan's
        counters, the value chosen kept whatever that scan records."""
        state = self._threshold_state
        fields = {key: self._fields[key] for key, *_rest in _CONDITIONING}
        fields["threshold_enabled"] = replace(fields["threshold_enabled"],
                                              value=state.apply_threshold or state.mask_saturation)
        fields["threshold_min"] = replace(fields["threshold_min"],
                                          value=0.0 if state.threshold_min is None else state.threshold_min)
        fields["threshold"] = replace(
            fields["threshold"], placeholder=getattr(self, "_auto_hint", _AUTO_HINT),
            value=(state.threshold_max if state.threshold_max is not None or state.apply_threshold else None))
        values = {key: (self._value(key) if key in self._rows else self._fields[key].value)
                  for key in normalization.NORMALIZATION_KEYS}
        columns = self._scan_columns()
        keep = str(values["monitor"] or "").strip() or normalization.NONE
        monitors = normalization.monitor_choices(columns)  # the shared group's, as Stitch's
        base = {**self._fields, "monitor": replace(
            self._fields["monitor"], choices=monitors if keep in monitors else (*monitors, keep))}
        fields.update(normalization.normalization_fields(base, values, columns))
        return fields

    def _show_auto_ceiling(self, ceilings):
        """The shared numeric Auto hint, replaced by source-bound ceilings when Preview completes."""
        self._auto_threshold_max, hint = auto_ceiling_hint(ceilings)
        self._auto_hint = hint if ceilings else _AUTO_HINT
        self._render_threshold()

    def _show_early_ceiling(self):
        """Pixel-free calibrated-detector hint; Preview remains the source-bound authority."""
        from xrd_tools.core.invalid import resolve_detector_saturation

        selection = self._calibration_selection
        detector = None if selection is None or self._calibration_problem else selection.setup.detector
        ceiling = None if detector is None else resolve_detector_saturation(detector=detector.model)
        self._show_auto_ceiling(() if ceiling is None else ((ceiling.value, "saturation"),))

    def _render_threshold(self):
        """The Threshold row from Int's transitions' state (Int's same-schema update)."""
        self.threshold_range.apply_fields({field.path: field for field in self._conditioning_fields().values()})
        self.threshold_range.label.setText("Threshold")

    def _threshold_edited(self, path, value):
        """Int's threshold transitions (``threshold_editing``), as Stitch's: the Low, High or toggle."""
        field = {THRESHOLD_MIN: "min", THRESHOLD_MAX: "max", THRESHOLD_ENABLED: "enabled"}.get(tuple(path))
        if field is None:
            return
        result = threshold_transition(self._threshold_state, field, value, getattr(self, "_auto_threshold_max", None))
        if isinstance(result, ThresholdEditRefusal):
            self._render_threshold()
            self._status(result.reason, ready=False)
            return
        if result is not None:
            self._threshold_state = result
        self._render_threshold()
        if result is not None:
            self._edited()

    def _threshold_policy(self):
        """Int's threshold policy for the run (``RSMFrameCorrections.threshold``): None when off."""
        from xrd_tools.integrate.stitch_conditioning import StitchConditioning
        state = self._threshold_state
        if state.apply_threshold:
            return StitchConditioning("manual", state.threshold_min, state.threshold_max)
        return StitchConditioning("auto") if state.mask_saturation else None

    def _first_spec_scan(self):
        """(the first SPEC file, a relative one inside the Project as the run reads it, the first selected scan's
        N.M key, None: the file's first), or None for another source kind (Stitch's rule)."""
        if self._value("source_kind") != "Spec" or not self._source_paths:
            return None
        path = Path(self._source_paths[0]).expanduser()
        project = str(self._value("project_root")).strip()
        if not path.is_absolute() and project:
            path = Path(project).expanduser() / path
        first = re.search(r"\d+(?:\.\d+)?", str(self._value("scan") or ""))
        return str(path), (None if self._value("scan_mode") == "All Scans" or first is None
                           else first[0] if "." in first[0] else f"{first[0]}.1")

    def _scan_columns(self):
        """The first selected SPEC scan's counters (the shared group's header read, cached by the file's state),
        for the Normalization group's columns; none for a NeXus or Directory source (the value chosen stays its
        one choice)."""
        first = self._first_spec_scan()
        if first is None:
            return ()
        try:
            state = Path(first[0]).stat()
        except OSError:
            return ()
        return normalization.spec_counter_names(first[0], (state.st_mtime_ns, state.st_size), first[1]) or ()

    def _refresh_normalization(self):
        """A committed Source or Normalization edit: the group's columns and what its choice greys."""
        fields = self._conditioning_fields()
        for key in normalization.NORMALIZATION_KEYS:
            self._fields[key] = fields[key]
            self._rows[key].apply_field(fields[key])
            self._rows[key].setVisible(fields[key].enabled)

    def _normalization_policy(self):
        """The Normalization group's choice as RSM's policy (decision 4); the columns' occurrences are Advanced's.
        ValueError names what the choice still needs."""
        value = self._value
        chosen = normalization.normalization_selection(value("normalization"), value("monitor"),
                                                       value("foil_column"), value("exposure_column"),
                                                       value("foil_lengths"))
        mode = _NORMALIZATION_MODES[chosen.choice]
        if mode is RSMNormalizationMode.IDENTITY:
            return RSMNormalizationPolicy.identity()

        def column(name, key):
            return None if name is None else MetadataColumnSelector(name, int(value(key)))
        return RSMNormalizationPolicy(
            mode, column(chosen.foil, "adv_foil_occurrence"), column(chosen.exposure, "adv_exposure_occurrence"),
            chosen.lengths or (0.0, 0.0, 0.0, 0.0),
            monitor_selector=column(chosen.monitor, "adv_monitor_occurrence"),
            transmission_selector=None if chosen.transmission is None else MetadataColumnSelector(chosen.transmission))

    def _correction_values(self):
        """Advanced Corrections' solid angle, polarization factor and flat cutoff (a fraction), read as Stitch's
        rows are (a blank polarization is none, a blank cutoff Int's 10 %); ValueError names a refused one."""
        text = str(self._value("polarization")).strip()
        try:
            factor = None if not text else float(text)
        except ValueError:
            factor = math.nan
        if factor is not None and not (math.isfinite(factor) and -1 <= factor <= 1):
            raise ValueError("Polarization (a number from -1 to 1, or blank for none)")
        text = str(self._value("flat_cutoff")).strip()
        try:
            cutoff = float(text) / 100 if text else 0.1
        except ValueError:
            cutoff = math.nan
        if not (math.isfinite(cutoff) and 0 <= cutoff < 1):
            raise ValueError("Flat cutoff (a percentage from 0 to below 100)")
        return self._value("solid_angle") == "On", factor, cutoff

    def _corrections(self, root):
        """The run's per-frame corrections (C4): the Mask File, Int's threshold, Advanced's dark, flat and
        cutoff, the solid angle and the polarization (decision 5: both on by default)."""
        solid_angle, factor, cutoff = self._correction_values()

        def inside(key, what):
            text = str(self._value(key)).strip()
            return None if not text else str(self._inside(root, text, what))
        if self._gi_corrections_error:
            raise ValueError(f"Complete the GI corrections: {self._gi_corrections_error}")
        return RSMFrameCorrections(mask_path=self._mask_path(root), threshold=self._threshold_policy(),
                                   dark_path=inside("dark_path", "Dark"),
                                   flat_path=inside("flat_path", "Flat field"), flat_min_fraction=cutoff,
                                   solid_angle=solid_angle, polarization_factor=factor,
                                   gi_corrections=self._gi_corrections_spec)

    def _build_experiment(self):
        """Stitch's Experiment rows, from Int's composer (no Grazing: the maintainer): Calibrate · Make Mask on
        top, the Detector subsection (the Calibration and the Mask File), then the calibration's refinement. RSM
        calibrates its own data in the shared calibration window (the maintainer, 2026-10-01: "the idea is to
        reuse what was developed for stitch, not use the calibration that was done in stitch"), and its geometry
        is the Calibration row's (AUD-9 stage 2b C7b)."""
        experiment = self.controls.experiment_card
        detector = {"geometry_path": self._new_field(SectionId.EXPERIMENT, "geometry_path", "Calibration", "",
                                                     browse=True, path=PONI_FILE),
                    "mask_path": self._new_field(SectionId.EXPERIMENT, "mask_path", "Mask File", "", browse=True,
                                                 path=MASK_FILE)}
        built = self.controls.render_experiment_rows(experiment, tuple(detector.values()), (
            ControlActionSpec(ControlAction.CALIBRATE, "Calibrate", SectionId.EXPERIMENT),
            ControlActionSpec(ControlAction.MAKE_MASK, "Make Mask", SectionId.EXPERIMENT)))
        for key, field in detector.items():
            self._bind(key, field, built[field.path])
        self.calibrate_button, self.mask_button = built[ControlAction.CALIBRATE], built[ControlAction.MAKE_MASK]
        self.calibrate_button.setToolTip("Calibrate the detector from a calibrant or direct-beam scan in the "
                                         "shared calibration window; its saved file becomes the Calibration.")
        self.mask_button.setToolTip("Draw a detector mask on one of the scan's frames.")
        self._tip("geometry_path", "Choose a pyFAI calibration with its verified xrayutilities partner, "
                                   "or choose the xrayutilities file directly. Keep these files inside the Project.")
        self._tip("mask_path", "A detector mask, applied to every frame with the detector's own.")
        refinement = self._row(SectionId.EXPERIMENT, "refinement", "Use the calibration's refinement", True,
                               (), False)
        refinement.setToolTip("When the calibration carries a refined fit: its del/nu zero offsets, detector "
                              "mount tilts and energy offset (each scan keeps its own recorded energy plus the "
                              "offset). Never the calibrant's sample offset.")
        experiment.add_row(refinement)

    def _build_source(self):
        """Stitch's Source rows, from Int's composer (design §2; the maintainer, 2026-10-01: "nexus files as
        source as well. And directory mode just like stitch"): the kind with Directory's Subdirs on its row, the
        SPEC or NeXus files or the folder, Directory's Filter, the Images folder, the Image stem, and the Scans
        with their Selection. The Selection's syntax is Stitch's: ``[42-44]`` makes one RSM of three scans.
        Every row is built once; a kind shows its own (``_source_changed``)."""
        # grouped as Stitch's (LT-006, maintainer's layout, October 14): the Files/Folder menu with the files or
        # folder and Subdirs on one row, and the Scans menu with its selection beside it; the Project's Data
        # format and the menu make the source kind
        fields = {
            "input_mode": self._new_field(SectionId.SOURCE, "input_mode", "SPEC File", "files", INPUT_MODES,
                                          path=("Source", "input_mode"), choice_labels=INPUT_MODE_LABELS),
            "spec_path": self._new_field(SectionId.SOURCE, "spec_path", "SPEC File", "", browse=True,
                                         path=SOURCE_DIRECTORY),
            "subdirs": self._new_field(SectionId.SOURCE, "subdirs", "Subdirs", False, path=SOURCE_RECURSIVE),
            "name_filter": self._new_field(SectionId.SOURCE, "name_filter", "Filter", "", path=SOURCE_FILTER),
            "image_dir": self._new_field(SectionId.SOURCE, "image_dir", "Image Path", "", browse=True),
            # on the card, not in Advanced: a stem left from another dataset matches the wrong images
            "image_stem": self._new_field(SectionId.SOURCE, "image_stem", "Image Stem", ""),
            "scan_mode": self._new_field(SectionId.SOURCE, "scan_mode", "Scans", "Select Scans",
                                         ("All Scans", "Select Scans"),
                                         choice_labels={"All Scans": "All", "Select Scans": "Select"}),
            "scan": self._new_field(SectionId.SOURCE, "scan", "Selection", "1"),
        }
        rows = self.controls.render_source_rows(self.controls.source_card, tuple(fields.values()), groups=(
            (fields["input_mode"].path, SOURCE_DIRECTORY, SOURCE_RECURSIVE),
            (fields["scan_mode"].path, fields["scan"].path)))
        for key, field in fields.items():
            self._bind(key, field, rows[field.path])
        self._tip("input_mode", INPUT_MODE_PURPOSE)
        self._tip("subdirs", "Also the SPEC and NeXus files in the folder's subfolders.")
        self._tip("name_filter", "Only the files whose names match: a space is and, | is or, -term is not.")
        self._tip("image_dir", "The folder of the scans' detector images. Blank: the SPEC file's folder.")
        self._tip("image_stem",
                  "The part of the image file names that identifies the scan; any prefix before it is "
                  "fine (b_thampy_R1C2_scan3_0000.raw has R1C2_scan3_). Blank: <SPEC name>_scan<N>_ for "
                  "each scan. {spec} and {scan} fill in the SPEC name and scan number.")
        self._tip("scan_mode", "All: each scan of the files is its own RSM. Select: only the scans typed beside it.")
        self._tip("scan", "Scan numbers, as Stitch's Selection: brackets combine scans into one RSM ([42-44] "
                          "is one RSM of three scans); 42,43 would be two RSMs, and the page grids one RSM per "
                          "run for now.")
        self._build_ub()

    def _build_ub(self):
        """The UB matrix group of shared rows (design: "A source with no UB"): the source's own UB by default,
        or one given for an HKL map (``RSMToolFormV2.ub``), typed as three rows of three numbers in SPEC's
        ``#G3`` convention or taken from a SPEC scan's ``#G3``. Folded until it is needed or opened to override."""
        self.ub_card = SubsectionCard("UB matrix", accent="source")
        self.controls.source_card.add_row(self.ub_card)
        for key, label, value, choices, browse in (
                ("ub_from", "UB", _UB_SOURCE, (_UB_SOURCE, _UB_TYPED, _UB_SPEC), False),
                ("ub_spec_path", "SPEC file", "", (), True), ("ub_scan", "Scan", "", (), False),
                ("ub_row1", "Row 1", "", (), False), ("ub_row2", "Row 2", "", (), False),
                ("ub_row3", "Row 3", "", (), False)):
            self.ub_card.add_row(self._row(SectionId.SOURCE, key, label, value, choices, browse))
        self.ub_card.set_collapsed(True)
        self._tip("ub_from", "The UB an HKL map uses: the source's own (a SPEC scan's #G3, a NeXus entry's "
                             "ub_matrix), nine typed numbers, or another SPEC scan's #G3. Q coordinates use none.")
        for number in (1, 2, 3):
            self._tip(f"ub_row{number}", f"The UB's row {number}: three numbers, in SPEC's #G3 convention (row by "
                                         "row, in Å⁻¹ with 2π included, as SPEC writes the #G3 line).")
        self._tip("ub_spec_path", "The SPEC file whose scan's #G3 is the UB (a relative one is the Project's).")
        self._tip("ub_scan", "That SPEC file's scan (43 is 43.1).")

    def _render_ub(self):
        """The UB rows a choice reads, the others greyed (their values kept); all greyed in Q, which uses none.
        The group's status names the UB in use."""
        hkl = self._value("coordinates") == RSMCoordinateFrame.HKL.display_name
        choice = self._value("ub_from")
        row_keys = ("ub_row1", "ub_row2", "ub_row3")
        if self._ub_rendered_choice == _UB_TYPED:
            self._ub_typed_rows = tuple(self._value(key) for key in row_keys)
        shown = self._ub_typed_rows if choice == _UB_TYPED else ("", "", "")
        note = ""
        if choice != _UB_TYPED and hkl:
            from xrd_tools.analysis.rsm_values import rsm_source_ub
            from xrd_tools.core.scan import SourceSpec, SourceKind
            try:
                source = self._source_spec_for_tools() if choice == _UB_SOURCE else None
                if choice == _UB_SPEC:
                    override = self._ub_override(Path(str(self._value("project_root"))).expanduser())
                    source = SourceSpec(override.spec_path, SourceKind.SPEC, options={"scan": override.scan})
                matrix = rsm_source_ub(source) if source is not None else None
                if matrix is not None:
                    rows = tuple(" ".join(format(value, '.9g') for value in matrix[i:i+3]) for i in (0, 3, 6))
                    parse_rsm_ub_rows(rows)  # no invalid matrix is presented as a usable UB
                    shown = rows
                    note = f"Displayed UB from {Path(source.uri).name} · scan {source.options.get('scan') or 'first'}"
                    if self._groups is not None and self._groups[0] == self._group_key():
                        if choice == _UB_SOURCE and any(ub != matrix for ub in self._groups[3]):
                            note += " · matrices vary across scans; each scan uses its own UB"
            except (OSError, KeyError, TypeError, ValueError):
                note = "Selected source has no valid UB to display; Preview explains the refusal."
        self._ub_rendered_choice = choice
        reads = {"ub_from": True, **{key: choice == _UB_TYPED for key in ("ub_row1", "ub_row2", "ub_row3")},
                 "ub_spec_path": choice == _UB_SPEC, "ub_scan": choice == _UB_SPEC}
        for key in _UB_KEYS:
            used = hkl and reads[key]
            value = shown[row_keys.index(key)] if key in row_keys else self._value(key)
            field = replace(self._fields[key], value=value, enabled=used, reason="" if used else (
                "Q coordinates use no UB" if not hkl else f"{self._fields[key].label} is not read by {choice}"))
            self._fields[key] = field
            self._rows[key].apply_field(field)
            if key in {"ub_spec_path", "ub_scan"}:
                self._rows[key].setVisible(choice == _UB_SPEC)
            if key in row_keys and note:
                self._rows[key].set_purpose_tooltip(note + ". Read-only display; it does not override the source.")
        status = "none in Q" if not hkl else {_UB_SOURCE: "the source's", _UB_TYPED: "typed",
                                              _UB_SPEC: "a SPEC scan's"}[choice]
        self.ub_card.status.setText(status)
        self.ub_card.status.setVisible(True)
        self.ub_card.status.setToolTip(note or "The selected UB source; Q coordinates use no UB.")

    def _ub_override(self, root):
        """The UB given for an HKL map (``RSMUBOverride``), None for the source's own or in Q. ValueError names a
        refused row."""
        if self._value("coordinates") != RSMCoordinateFrame.HKL.display_name:
            return None
        choice = self._value("ub_from")
        if choice == _UB_TYPED:
            return RSMUBOverride(matrix=parse_rsm_ub_rows(self._value(key) for key in ("ub_row1", "ub_row2",
                                                                                           "ub_row3")))
        if choice == _UB_SPEC:
            scan = str(self._value("ub_scan")).strip()
            if not scan:
                raise ValueError("the UB's scan is required")
            return RSMUBOverride(spec_path=str(self._inside(root, self._value("ub_spec_path"), "the UB's SPEC file")),
                                 scan=scan)
        return None

    def _ub_missing(self):
        """The found members, of every queued RSM in order, that record no UB when an HKL map takes the source's own:
        the Source header's warning names them (``no_ub_warning``), and Preview and Run wait for a UB (or Q)."""
        if (self._value("coordinates") != RSMCoordinateFrame.HKL.display_name
                or self._value("ub_from") != _UB_SOURCE):
            return ()
        found = self._groups
        if found is None or found[0] != self._group_key():
            return ()
        members = (member for group in found[1] for member in group)
        return tuple(member for member, ub in zip(members, found[3]) if ub is None)

    def _ub_wanted(self):
        """True when a found member records no UB an HKL map needs (``_ub_missing``)."""
        return bool(self._ub_missing())

    def _ub_missing_by_rsm(self):
        """Each found RSM's members that record no UB an HKL map needs, in queue order (empty tuples when every
        member records one, or the map needs none)."""
        missing = set(map(id, self._ub_missing()))
        found = self._groups[1] if self._groups is not None and missing else ()
        return tuple(tuple(member for member in group if id(member) in missing) for group in found)

    def _ub_blocks(self):
        """True when no found RSM could run for want of a UB: every RSM has a member that records none (one RSM
        included). A queue in which some RSM records its UBs runs and skips the others (the maintainer, 2026-12-01,
        C4: "Skip those RSMs"). A group awaiting its own search can still supply a valid UB."""
        lacking = self._ub_missing_by_rsm()
        return bool(lacking) and all(lacking) and not self._refused_groups()

    def _build_advanced(self):
        """The rarely changed settings: Int's Advanced dialog, its groups the page's shared rows (Codex's reuse
        audits, 2026-10-01). Stitch's Source and geometry rows (design §2): one raw decoder, one Angle mapping
        and one frame range for every scan, as Stitch's."""
        preset = rsm_tool_preset()
        self.advanced = AdvancedDialog(self, title="Advanced — RSM", object_name="rsmAdvancedDialog")
        self.point_images = PointImagesSettings()
        self.advanced.add_section(self.point_images)
        self.point_images.changed.connect(self._edited)
        # Stitch's Corrections rows (``correction_values``), on by default (decision 5), with RSM's own sentences on the
        # hot-pixel rows (All-frame hot before 1.2.29)
        corrections = correction_rows({"hot_pixels": "A constant reflection can also be removed.",
                                       "hot_cutoff": "RSM adds its Offset first.",
                                       "dead_pixels": "A dead pixel reads RSM's Offset."})
        groups = (
            ("Source and geometry", SectionId.SOURCE, (
                ("adv_rows", "Rows", str(preset.detector_shape[0]), ()),
                ("adv_columns", "Columns", str(preset.detector_shape[1]), ()),
                ("adv_dtype", "Data type", preset.raw_dtype, _RAW_DTYPES),
                ("adv_header", "Header bytes", str(preset.raw_header_skip), ()),
                ("adv_angle_mapping", "Angle mapping", format_rsm_angle_mapping(preset.motor_selectors), ()),
                ("frame_first", "First frame", "0", ()),
                ("frame_last", "Last frame", "", ()),
                ("frame_step", "Frame step", "1", ()))),
            ("Normalization column occurrences", SectionId.PROCESSING, (
                ("adv_foil_occurrence", "Foil column occurrence", "0", ()),
                ("adv_exposure_occurrence", "Exposure column occurrence", "0", ()),
                ("adv_monitor_occurrence", "Monitor column occurrence", "0", ()))),
            ("Corrections", SectionId.PROCESSING, tuple(
                (spec.key, spec.label, spec.value, spec.choices) for spec in corrections)),
            ("Image conditioning", SectionId.PROCESSING, (
                ("offset", "Offset", "1e-06", ()),)),
            ("Chunk and memory", SectionId.PROCESSING, (
                ("adv_chunk", "Frames per chunk", str(preset.chunk_size), ()),
                ("adv_max_frame_mib", "Max frame MiB", str(preset.max_frame_bytes // _MIB), ()),
                ("adv_max_chunk_mib", "Max chunk MiB", "", ()))),
        )
        browse = {spec.key for spec in corrections if spec.browse}
        for title, section, rows in groups:
            self.advanced.add_group(title, tuple(
                self._row(section, key, label, value, choices, key in browse)
                for key, label, value, choices in rows))
        for spec in corrections:
            self._tip(spec.key, spec.tip)
        self._tip("adv_rows", "The raw images' rows. Follows the Calibration's detector when one is chosen, and "
                              "an Eiger or NeXus stack's own frames when Preview or Run finds the scans.")
        self._tip("adv_columns", "The raw images' columns. Follows the Calibration's detector when one is chosen, "
                                 "and an Eiger or NeXus stack's own frames when Preview or Run finds the scans.")
        self._tip("adv_dtype", "Pixel number type for RAW frames. < denotes little-endian and > denotes big-endian. "
                               "Eiger and NeXus frames read their type from the file.")
        self._tip("adv_header", "Bytes before the pixels in each raw image file.")
        self._tip("adv_angle_mapping", "Which source column each circle reads, as role=column. Psic uses mu, eta, "
                                       "chi, phi, nu and del. Fourc uses th, chi, phi and tth. Give each role "
                                       "once. A column the scan repeats takes its "
                                       "occurrence after # (nu=Nu#1 is the second Nu; #0, the first, is the "
                                       "default).")
        self._tip("frame_first", "The first frame of every scan (0 is the first).")
        self._tip("frame_last", "The last frame of every scan; blank is each scan's last.")
        self._tip("frame_step", "Every n-th frame from the first.")
        self._tip("adv_max_chunk_mib", "Blank is Auto: 256 MiB, or one frame's need when larger (an Eiger 4M), "
                                       "the chunk then holding as many frames as fit. A number is your cap; one "
                                       "below a frame's need is named.")
        self._tip("offset", "Adds this constant to each detector pixel before normalization. The notebook's "
                  "1e-6 default is a tiny positive pedestal; 0 disables it. It does not change geometry.")
        # GI-CORRECTIONS-1222 M1: Int's grazing-incidence corrections group (the shared owner), with no Grazing toggle
        # (RSM has none, the maintainer's 2026-10-01 rule): each frame's incidence comes from its sample circles. Its
        # rows commit as they are edited, as Stitch's; Int's single-frame specular check is not an RSM option.
        from xdart.gui.tabs.scattering.advanced_editor import GICorrectionsGroup
        from xdart.gui.tools import gi_correction_values as gi_values
        self._gi_corrections = GICorrectionsGroup(
            self.advanced, keys=tuple(key for key in gi_values.GI_KEYS if key != "specular_check"),
            on_change=self._gi_corrections_edited)
        # its readouts: each scan's own energy binds the optics at Preview and Run, so none is shown before
        self._gi_corrections.mode_1d = None
        self._gi_corrections.energy_needed = "each scan's own energy (bound at Preview and Run)"
        self._gi_corrections.context = (None, "each scan", None, 0.0)
        self._gi_corrections.load(gi_values.gi_values_from_spec(self._gi_corrections_spec))
        self._gi_corrections.card.setVisible(True)  # always offered: RSM has no Grazing toggle to show it

    def _gi_corrections_edited(self):
        """The corrections group's rows commit as they are edited: a complete spec joins the run's corrections; an
        incomplete one keeps the spec last applied, and the group's status names the row (Run waits for it)."""
        spec, self._gi_corrections_error = self._gi_corrections.validate(focus=False)
        if self._gi_corrections_error is None:
            self._gi_corrections_spec = spec if spec is not None and spec.active else None
        self._edited()

    def _apply_gi_corrections(self, spec):
        """Settings' GI corrections onto the page and the shared group (None: none, its defaults); Int's specular
        check is not an RSM option, so a spec carrying it keeps the rest."""
        from dataclasses import replace as _replace

        from xdart.gui.tools.gi_correction_values import gi_values_from_spec
        if spec is not None and spec.specular_check:
            spec = _replace(spec, specular_check=False)
        if spec is not None and not spec.active:
            spec = None
        self._gi_corrections_spec, self._gi_corrections_error = spec, None
        self._gi_corrections.load(gi_values_from_spec(spec))

    def _tip(self, key, text):
        row = self._rows[key]
        row.set_purpose_tooltip(text)
        self._fields[key] = replace(self._fields[key], value=row.current_value())
        row.apply_field(self._fields[key])

    def _render_grid_labels(self):
        """Project the coordinate names onto Int's grouped count editors."""
        names = ("H", "K", "L") if self._value("coordinates") == RSMCoordinateFrame.HKL.display_name else (
            "Qx", "Qy", "Qz")
        for key, name in zip(_GRID_FIELDS, names, strict=True):
            self._rows[key].label.setText(name)
            self._tip(key, f"Number of {name} grid points, including both endpoints (at least 2). "
                      "Preview determines the range from the selected frames and calibration, unless its range "
                      "row below is set. "
                      "The three counts together may contain at most 8,000,000 voxels.")

    def _grid_bins(self):
        for key in _GRID_FIELDS:
            refused = self._rows[key].refusal()
            if refused:
                raise ValueError(f"Grid {self._rows[key].label.text()}: {refused}")
        bins = tuple(int(self._value(key)) for key in _GRID_FIELDS)
        if bins[0] * bins[1] * bins[2] > 8_000_000:
            raise ValueError("Grid must contain at most 8,000,000 voxels")
        return bins

    def _advanced_refusal(self, section=None):
        """The first refused Advanced whole-number row, as readiness and ``build_form`` name it ("" if none)."""
        for key in _INTEGER_FIELDS:
            if (key.startswith(("adv_", "frame_")) and (section is None or self._fields[key].section is section)
                    and self._rows[key].refusal()):
                return f"{self._fields[key].label} ({self._rows[key].refusal()})"
        return ""

    # ── values ──
    def _value(self, key):
        if key in _GRID_RANGE_FIELDS:  # Int's range rows hold three fields each: the page's fields are the values
            return self._fields[key].value
        if key == "grid":  # old scripted callers and saved presets
            bins = tuple(int(self._rows[name].current_value()) for name in _GRID_FIELDS)
            return next((name for name, value in _GRIDS.items() if bins == value), "Custom")
        if key == "source_kind":  # Spec, NeXus or Directory, the selection's unchanged tokens
            data_format = (self._rows["data_format"].current_value() if "data_format" in self._rows
                           else DEFAULT_DATA_FORMAT)  # the Source rows are built before the Project's
            return page_source_kind(data_format, self._rows["input_mode"].current_value())
        return self._rows[key].current_value()

    def set_field(self, key, value):
        if getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy:
            return
        if key == "source_kind":  # no row of its own: the Data format and Files/Folder make it
            self._set_source_kind(value)
            return
        if key in _GRID_RANGE_FIELDS:
            self._set_grid_range(key, self._grid_range_value(key, value))
            return
        if key in {"ub_row1", "ub_row2", "ub_row3"} and self._value("ub_from") != _UB_TYPED:
            rows = list(self._ub_typed_rows)
            rows[int(key[-1])-1] = value
            self._ub_typed_rows = tuple(rows)
            self._render_ub()
            self._edited()
            return
        if key == "grid":  # old presets become the same three editable counts
            if value not in _GRIDS:
                raise ValueError(f"Grid: {value!r} is not one of its choices")
            for name, count in zip(_GRID_FIELDS, _GRIDS[value], strict=True):
                self._fields[name] = replace(self._fields[name], value=str(count))
                self._rows[name].apply_field(self._fields[name])
            self._edited()
            return
        self._fields[key] = replace(self._fields[key], value=value)
        self._rows[key].apply_field(self._fields[key])
        self._committed(key)

    def _committed(self, key):
        """A committed edit: a typed source path is the selection, a kind shows its own rows; the output
        follows the Source until a name is chosen."""
        if self._closing:
            return
        if key == "spec_path":
            text = str(self._value("spec_path") or "").strip()
            if text != self._source_shown:  # the row's own display of the selection is not a path (Stitch's)
                self._adopt_sources((text,) if text else ())
                self._source_shown = text
                self._show_source_tip()
        elif key in {"data_format", "nexus_entry", "input_mode", "scan_mode"}:
            self._source_changed(key)
        if key in {"data_format", "nexus_entry"}:
            self._project_data_format()
        if key == "output_path":  # the rule every tool shares (C-6): blank or the Project's default follows it
            self._output_suggested = save_path_follows_project(
                str(self._value("output_path")), str(self._value("project_root")))
        if key in {"geometry_path", "project_root"} and not self._setup_deferred:
            self._load_calibration_selection()
        elif key in _SETUP_ROWS and not self._setup_deferred:
            if self._setup_observer.computing:
                self._setup_edits.add(key)
            self._show_calibration_origins()
        if key in {"project_root", "spec_path", "scan_mode", "scan", "normalization"} and "normalization" in self._rows:
            self._refresh_normalization()  # a kind's own files come through set_sources
        if key in {"coordinates", "ub_from", "ub_spec_path", "ub_scan", "project_root", "spec_path",
                   "scan", "scan_mode", "data_format", "nexus_entry", "input_mode"}:
            self._render_ub()
        if key == "coordinates" or key in _GRID_FIELDS:
            self._render_grid_labels()
        if key == "coordinates" and self._value("coordinates") != self._ranges_frame:
            # his pick, "Back to Auto (Recommended)": a range in other axes means nothing in these
            self._ranges_frame, self._data_ranges = self._value("coordinates"), None
            self._invalid_grid_bounds.clear()
            for low, high, auto in _GRID_RANGE_KEYS:  # the other axes' bounds go too: Auto off fills from Preview
                self._fields[auto] = replace(self._fields[auto], value=True)
                for bound in (low, high):
                    self._fields[bound] = replace(self._fields[bound], value=None)
            self._render_grid_ranges()
        if key == "coordinates" and self._shown is None:
            self._show_empty_view()
        self._edited()

    # ── the Source (Stitch's rows and owner) ──
    def set_sources(self, paths):
        """The SPEC or NeXus files, or the folder (Directory), as Stitch's ``set_sources``: one is shown, more
        as "N files selected"."""
        if self._live_watcher.busy:
            return
        self._adopt_sources(paths)
        self._show_early_ceiling()
        count = len(self._source_paths)
        self._source_shown = ("" if not count else self._source_paths[0] if count == 1
                              else f"{count} files selected")
        self._fields["spec_path"] = replace(self._fields["spec_path"], value=self._source_shown)
        self._rows["spec_path"].apply_field(self._fields["spec_path"])
        self._show_source_tip()
        if "normalization" in self._rows:  # the new first scan's counters (Stitch's _source_committed)
            self._refresh_normalization()
        self._render_ub()
        self._edited()

    def _adopt_sources(self, paths):
        self._source_paths = tuple(str(path) for path in paths if str(path).strip())
        self._paths_by_kind[self._value("source_kind")] = self._source_paths

    def _show_source_tip(self):
        row = self._rows["spec_path"]
        for widget in (row, row.editor, row.label):
            widget.setToolTip("\n".join(self._source_paths))

    def _source_changed(self, key=None):
        """A kind shows its own rows (Stitch's): Images and the stem for SPEC scans (a Directory's too), the
        Scans and Selection for SPEC files, Subdirs and Filter for a folder. A new kind takes back its own
        files."""
        kind = self._value("source_kind")
        for name in ("image_dir", "image_stem"):
            self._rows[name].setVisible(kind != "NeXus")
        self._rows["scan_mode"].setVisible(kind == "Spec")
        self._rows["scan"].setVisible(kind == "Spec" and self._value("scan_mode") == "Select Scans")
        for name in ("subdirs", "name_filter"):
            self._rows[name].setVisible(kind == "Directory")
        label = {"Spec": "SPEC File", "NeXus": "NeXus File", "Directory": "Folder"}[kind]
        self._rows["input_mode"].label.setText(label)  # the row's label; the path box keeps it as its name
        self._rows["spec_path"].label.setText(label)
        self._rows["spec_path"].editor.setAccessibleName(label)
        shown, self._source_kind_shown = self._source_kind_shown, kind
        if key is not None and shown is not None and kind != shown:  # each kind keeps its own files
            self.set_sources(self._paths_by_kind.get(kind, ()))

    def _set_source_kind(self, kind):
        """An older document's or caller's source kind, as the Data format and Files/Folder it means (Stitch's)."""
        if kind not in _SOURCE_KINDS:
            raise ValueError(f"Source: {kind!r} is not one of its choices")
        if kind == "NeXus":
            self.set_field("data_format", "nexus")
        elif kind == "Spec" and self._value("data_format") == "nexus":
            self.set_field("data_format", DEFAULT_DATA_FORMAT)
        self.set_field("input_mode", "directory" if kind == "Directory" else "files")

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

    def _source_files(self, root):
        """The chosen files or folder, a relative one inside the Project (the selection would take it from
        the working directory)."""
        return tuple(str(self._inside(root, path, "source")) for path in self._source_paths)

    def _group_key(self):
        """Everything the Source's member groups are found from, as committed (the cache's key)."""
        return (str(self._value("project_root")).strip(), self._source_paths,
                *(str(self._value(key)) for key in (
                    "data_format", "source_kind", "nexus_entry", "scan_mode", "scan", "image_dir", "image_stem",
                    "subdirs", "name_filter",
                    "frame_first", "frame_last", "frame_step", "adv_rows", "adv_columns", "adv_dtype",
                    "adv_header", "adv_angle_mapping")), self.point_images.choices)

    def _resolution_request(self, *, outputs=True):
        """(Stitch's source selection, the members' options, the outputs' place) for the resolver: the selection
        and options for ``rsm_member_groups`` (the Project's paths absolute, one raw decoder, frame range and Angle
        mapping for every scan) and, with ``outputs``, (Project, the Save Path's folder) as it was when the search
        began, which a queued Run compares when the scans are found (None skips it). ValueError names the row."""
        from xrd_tools.analysis.stitch_sources import StitchSourceSelection
        project = str(self._value("project_root")).strip()
        if not project:
            raise ValueError("Project root is required")
        root = Path(project).expanduser()
        refused = self._advanced_refusal(SectionId.SOURCE)
        if refused:
            raise ValueError(f"Advanced {refused}")
        kind = self._value("source_kind")
        if not self._source_paths:
            raise ValueError({"Spec": "SPEC files", "NeXus": "NeXus files", "Directory": "a source folder"}[kind]
                             + " to read")
        images = str(self._value("image_dir")).strip()
        directory = kind == "Directory"
        selection = StitchSourceSelection(
            kind, self._source_files(root), scans=str(self._value("scan")),
            stitch_all=self._value("scan_mode") == "All Scans",
            image_dir=str(self._inside(root, images, "Images")) if images and kind != "NeXus" else "",
            image_stem=str(self._value("image_stem")).strip() if kind != "NeXus" else "",
            recursive=directory and bool(self._value("subdirs")),
            name_filter=str(self._value("name_filter")).strip() if directory else "",
            point_image_choices=self.point_images.choices,
            nexus_entry=str(self._value("nexus_entry")).strip() if self._value("data_format") != "spec_series" else "")
        options = dict(
            frame_selector=rsm_frame_selector(self._value("frame_first"), self._value("frame_last"),
                                              self._value("frame_step")),
            detector_shape=(int(self._value("adv_rows")), int(self._value("adv_columns"))),
            raw_dtype=str(self._value("adv_dtype")), raw_header_skip=int(self._value("adv_header")),
            motor_selectors=self._parse_angle_mapping())
        return selection, options, self._queue_target(root) if outputs else None

    def _queue_target(self, project):
        """(Project, the Save Path folder): where several RSMs' outputs go, captured as the scans are searched so a
        Save Path moved meanwhile asks for another Run; None while the Save Path is blank (``build_forms`` refuses
        it)."""
        try:
            return project, self._inside(project, str(self._value("output_path")).strip(), "Save Path")
        except (TypeError, ValueError, OSError):
            return None

    def resolve_source(self):
        """The Source's member groups found now, on the calling thread (scripts and rows; Preview and Run find
        them on the shared single worker first): (groups, skipped). ``build_form`` reads them."""
        if self._live_watcher.busy:
            return (), ()
        from xdart.gui.tools.rsm_values import rsm_member_groups
        from xrd_tools.io.spec import spec_capture_scope
        key = self._group_key()
        selection, options, _queue = self._resolution_request(outputs=False)
        with spec_capture_scope():  # the search and its UB lookups read each SPEC file once, as on the worker
            groups, skipped, places, refused = rsm_member_groups(selection, **options, collect_refusals=True)
            ubs = _source_ubs(groups)
        self._found(key, groups, skipped, ubs, places, refused)
        return groups, skipped

    def _found(self, key, groups, skipped, ubs=(), places=(), refused=(), *, listed=()):
        """Member groups found for ``key``: kept for ``build_form`` with the members' own UBs (the Source header's
        warning, and the RSMs a queue skips for want of one), each good group's place among the outputs, and the
        groups the search refused as (place, planned group, reason); the suggested output follows them."""
        key = self._follow_member_shape(key, groups)
        self._groups = (key, tuple(groups), tuple(skipped), tuple(ubs), tuple(places), tuple(refused))
        self._unverified_listed_groups = {_member_fingerprints(group) for group, from_names in zip(groups, listed)
                                          if from_names}
        self._render_ub()
        if self._apply_suggestion():
            self._edited()
        else:  # the found members' UBs: the Source header (no new form: a prepared Preview stays current)
            self._readiness = self._readiness_now()
            self._show_readiness()

    def _follow_member_shape(self, key, groups):
        """The Advanced Rows/Columns follow the found members' detector shape when the images carry their own (an
        Eiger master or NeXus stack; maintainer, 2026-11-20: "the Advanced Rows/columns should update as well when
        the image source changes"). The members' shapes come from their files, so what was found stays found: the
        cache takes the key with the new values. RAW and TIFF members carry Rows/Columns, so nothing changes."""
        shapes = {member.detector_shape for group in groups for member in group}
        try:
            current = (int(self._value("adv_rows")), int(self._value("adv_columns")))
        except (TypeError, ValueError):
            current = None
        if (self._value("data_format") == "spec_series" or len(shapes) != 1
                or key != self._group_key() or shapes == {current}):
            return key
        rows, columns = next(iter(shapes))
        self.set_field("adv_rows", str(rows))
        self.set_field("adv_columns", str(columns))
        return self._group_key()

    @contextmanager
    def _defer_calibration_setup(self):
        previous = self._setup_deferred
        self._setup_deferred = True
        try:
            yield
        finally:
            self._setup_deferred = previous

    def _calibration_request(self):
        project = str(self._value("project_root") or "").strip()
        if not project or not str(self._value("geometry_path") or "").strip():
            return None
        root = Path(project).expanduser()
        return self._calibration_locator(root), root

    def _load_calibration_selection(self, *, restored=None, capture=False):
        """Read one complete binding on the existing latest-request owner when the page is busy."""
        try:
            request = self._calibration_request()
            if restored is None and not capture and request and (
                    self._setup_observer.computing or self._owner.busy or self._resolving is not None
                    or str(request[1]).startswith(("//", "\\\\"))):
                if request != self._setup_observer.wanted:
                    self._setup_edits.clear()
                self._setup_observer.forget()
                self._setup_observer.ask(request)
                return
            self._setup_observer.release()
            self._setup_edits.clear()
            selection = _read_calibration_selection(request) if request is not None else None
        except (OSError, ValueError, TypeError) as error:
            self._setup_observer.release()
            self._setup_edits.clear()
            self._set_calibration_result(None, f"Calibration refused: {error}")
            return
        self._set_calibration_result(selection, restored=restored)

    def _calibration_setup_admitted(self, request, terminal):
        if self._closing or self._live_watcher.busy:
            return False
        try:
            if request != self._calibration_request():
                return False
        except ValueError:
            return False
        from xrd_tools.integrate.calibration_setup import revalidate_calibration_setup

        edits, self._setup_edits = self._setup_edits, set()
        problem = ""
        selection = terminal.payload
        if terminal.status is OperationTerminalStatus.FAILED:
            problem = f"Calibration refused: {terminal.failure_message}"
        else:
            try:
                revalidate_calibration_setup(selection.setup)
            except (OSError, ValueError, TypeError) as error:
                problem = f"Calibration refused: {error}"
        if not self._set_calibration_result(selection if not problem else None, problem, edited=edits):
            self._readiness = self._readiness_now()
            self._show_readiness()
            self._sync_actions()
        return not problem

    def _set_calibration_result(self, selection, problem="", *, restored=None, edited=()):
        previous, previous_problem = self._calibration_selection, self._calibration_problem
        self._calibration_problem = problem
        if not problem:
            self._calibration_selection = selection
        old_setup = None if previous is None else previous.setup
        setup = None if selection is None else selection.setup
        if setup is not None:
            if old_setup is None or old_setup.identity != setup.identity or restored is not None:
                self._apply_calibration_defaults(selection, restored, edited, previous)
            elif previous_problem == problem and setup.mask == old_setup.mask:
                return False
        elif problem:
            if previous_problem == problem:
                return False
        else:
            if self._value("mask_path") == self._calibration_mask_default:
                self._set_setup_row("mask_path", "")
            self._calibration_mask_default = None
            self._calibration_defaults = {}
        self._show_calibration_origins()
        self._show_early_ceiling()
        self._sync_calibration_window()
        self._edited()
        return True

    def _set_setup_row(self, key, value):
        self._fields[key] = replace(self._fields[key], value=value)
        self._rows[key].apply_field(self._fields[key])

    def _apply_calibration_defaults(self, selection, restored, edited, previous):
        setup = selection.setup
        defaults = {}
        if setup.detector is not None and setup.detector.raw_shape is not None:
            defaults["adv_rows"], defaults["adv_columns"] = map(str, setup.detector.raw_shape)
        if setup.raw_layout is not None:
            dtype = np.dtype(setup.raw_layout.dtype)
            defaults["adv_dtype"] = dtype.name if dtype.isnative and dtype.name in _NATIVE_RAW_DTYPES else dtype.str
            defaults["adv_header"] = str(setup.raw_layout.header_bytes)
        aliases = dict(selection.motor_aliases)
        roles = self._calibration_angle_roles(selection)
        selectors = self._calibration_angle_selectors(roles)
        replace_angle_mapping = False
        if not selectors:
            if previous is not None and restored is None:
                replace_angle_mapping = roles != self._calibration_angle_roles(previous)
            else:
                other_roles = _PSIC_ROLES if roles == _FOURC_ROLES else _FOURC_ROLES
                replace_angle_mapping = bool(self._calibration_angle_selectors(other_roles))
            if replace_angle_mapping:
                selectors = tuple((role, MetadataColumnSelector(role)) for role in roles)
        if selectors and (aliases or replace_angle_mapping):
            defaults["adv_angle_mapping"] = format_rsm_angle_mapping(tuple(
                (role, MetadataColumnSelector(aliases[role]))
                if role in aliases and aliases[role] != selector.name else (role, selector)
                for role, selector in selectors
            ))
        self._calibration_defaults = defaults
        previous_mask = (self._calibration_mask_default if restored is None else
                         restored.get("mask_default", self._calibration_mask_default))
        mask = setup.mask
        self._calibration_mask_default = None if mask is None else (
            mask.locator.replace("\\", "/") if mask.base == "project" else str(mask.path or mask.locator)
        )
        if restored is not None and restored.get("identity") == list(setup.identity):
            if replace_angle_mapping:
                self._set_setup_row("adv_angle_mapping", defaults["adv_angle_mapping"])
            return
        for key, value in defaults.items():
            if key not in edited or (key == "adv_angle_mapping" and replace_angle_mapping):
                self._set_setup_row(key, value)
        current_mask = self._value("mask_path")
        if "mask_path" not in edited and (not current_mask or current_mask == previous_mask):
            self._set_setup_row("mask_path", self._calibration_mask_default or "")

    @staticmethod
    def _calibration_angle_roles(selection):
        instrument = None if selection is None else selection.setup.instrument
        return _FOURC_ROLES if instrument is not None and instrument.geometry == "fourc" else _PSIC_ROLES

    def _parse_angle_mapping(self, roles=None):
        if roles is None:
            roles = self._calibration_angle_roles(self._calibration_selection)
        return parse_rsm_angle_mapping(self._value("adv_angle_mapping"), roles=roles)

    def _calibration_angle_selectors(self, roles):
        try:
            return self._parse_angle_mapping(roles)
        except ValueError:
            return ()  # Let the existing row and readiness name the incomplete operator draft.

    def _calibration_feedback(self, *, require_geometry=True):
        if self._setup_observer.computing:
            return "Checking calibration setup…"
        if self._calibration_problem:
            return self._calibration_problem
        selection = self._calibration_selection
        if selection is None or not require_geometry:
            return ""
        if selection.geometry_problem:
            return selection.geometry_problem
        mask = selection.setup.mask
        return (mask.problem if mask is not None and self._value("mask_path") == self._calibration_mask_default
                else "")

    def _show_calibration_origins(self):
        from xrd_tools.core.geometry.camera import mounting_description

        selection = self._calibration_selection if not self._calibration_problem else None
        for key, tip in self._setup_tips.items():
            origin = ""
            if selection is None:
                if key == "geometry_path":
                    origin = self._calibration_feedback()
            elif key == "geometry_path":
                origin = f"From calibration {selection.setup.path.name}."
                if selection.setup.camera is not None:
                    origin += f" Camera: {mounting_description(selection.setup.camera)}."
                if selection.geometry_problem:
                    origin += f" {selection.geometry_problem}"
            elif key == "adv_angle_mapping":
                aliases = dict(selection.motor_aliases)
                roles = self._calibration_angle_roles(selection)
                recorded = tuple(role for role, selector in self._calibration_angle_selectors(roles)
                                 if aliases.get(role) == selector.name)
                if recorded:
                    suffix = "." if recorded == _FOURC_ROLES else "; remaining roles are local."
                    origin = "From calibration: " + ", ".join(recorded) + suffix
                else:
                    origin = "Local motor mapping."
            elif key == "mask_path":
                origin = ("Recorded default from calibration." if self._calibration_mask_default
                          and self._value(key) == self._calibration_mask_default else "Local mask choice.")
            elif key in self._calibration_defaults and self._value(key) == self._calibration_defaults[key]:
                origin = f"From calibration {selection.setup.path.name}."
            else:
                origin = "Local value."
            self._tip(key, " ".join(filter(None, (tip, origin))))

    def _calibration_for_capture(self, *, require_geometry=True):
        if self._closing or self._owner.busy or self._resolving is not None:
            raise ValueError("RSM is busy · try again once it is done")
        if not self._setup_observer.computing:
            self._load_calibration_selection(capture=True)
        problem = self._calibration_feedback(require_geometry=require_geometry)
        if problem:
            self._prepared_fingerprint = None
            raise ValueError(problem)

    def _calibration_expectations(self, mask_path, *, freeze_mask=False):
        selection = self._calibration_selection
        setup = None if selection is None or selection.geometry_problem else selection.setup
        mask = None if setup is None else setup.mask
        expected = (mask.sha256 if mask_path and mask is not None
                    and self._value("mask_path") == self._calibration_mask_default else None)
        if freeze_mask and mask_path:
            from xrd_tools.analysis.stitch_native import capture_mask
            expected = capture_mask(mask_path, expected_sha256=expected).sha256
        return {
            "expected_calibration_assets": () if setup is None else setup.content_identity,
            "expected_mask_sha256": expected,
        }

    def _with_calibration_expectations(self, form):
        mask_path = None if form.corrections is None else form.corrections.mask_path
        return replace(form, **self._calibration_expectations(mask_path))

    def _calibration_document(self):
        selection = self._calibration_selection
        return {
            "identity": (None if selection is None or self._calibration_problem or self._setup_observer.computing
                         else list(selection.setup.identity)),
            "mask_default": self._calibration_mask_default,
        }

    def _calibration_settings_snapshot(self):
        return (self._calibration_selection, self._calibration_problem, self._calibration_mask_default,
                self._calibration_defaults, self._groups, self._form_revision, self._prepared_fingerprint,
                self._setup_observer.wanted, self._setup_edits.copy())

    def _restore_calibration_settings_snapshot(self, snapshot):
        (self._calibration_selection, self._calibration_problem, self._calibration_mask_default,
         self._calibration_defaults, self._groups, self._form_revision, self._prepared_fingerprint,
         pending, self._setup_edits) = snapshot
        self._setup_observer.release()
        self._setup_observer.ask(pending)
        self._show_calibration_origins()
        self._show_early_ceiling()
        self._readiness = self._readiness_now()
        self._show_readiness()
        self._sync_actions()

    def _skipped_scans(self):
        """The scans the last search skipped for the Source as it stands, as (file, scan, why)."""
        found = self._groups
        return () if found is None or found[0] != self._group_key() else tuple(found[2])

    def _groups_members(self):
        """Every RSM's ordered members, from the groups found for the Source as it stands: one RSM a group
        (Stitch's Selection: ``42,43`` two, ``[42-44]`` one), each of at most ``MAX_RSM_MEMBERS`` scans
        (ValueError naming what is missing)."""
        found = self._groups
        if found is None or found[0] != self._group_key():
            raise ValueError("the Source's scans are not found yet (Preview finds them)")
        _key, groups, skipped, _ubs, _places, _refused = found
        if not groups:
            reason = ""
            if skipped:  # the first skip's file, scan and why (Stitch's skips)
                path, scan, why = skipped[0]
                reason = f" ({' '.join(part for part in (Path(path).name, str(scan)) if part)}: {why})"
            raise ValueError("the Source has no scan to grid" + reason)
        for group in groups:
            if len(group) > MAX_RSM_MEMBERS:
                raise ValueError(f"{len(group)} scans in one RSM: at most {MAX_RSM_MEMBERS}")
        return groups

    def _group_members(self):
        """The one RSM's ordered members (``build_form``'s); ValueError when the Source makes several, which
        ``build_forms`` queues."""
        groups = self._groups_members()
        if len(groups) > 1:
            raise ValueError(f"{len(groups)} RSMs in the Source: Preview and Run queue them (build_forms)")
        return groups[0]

    def _follow_save_path(self, *, again=False):
        """C-14/C-15: the Data Browser follows this tool's Save Path folder (``follow_project_save_path``)."""
        browser = getattr(self, "_result_browser", None)
        if browser is not None:
            browser.follow_project_save_path(self._value("output_path"), self._value("project_root"), again=again)

    def _apply_suggestion(self):
        """The Save Path while it follows the Project: the Project's processed-data folder, the rule Int and Stitch
        share (C-6); True when it changed. The result is named inside it from the scans (``build_form``)."""
        project = str(self._value("project_root")).strip()
        if not (self._output_suggested and project):
            return False
        current = str(self._value("output_path")).strip()
        suggestion = processed_data_folder(project)
        # shown in full, as Int and Stitch show it: a relative spelling of the default becomes the Project's folder, so
        # a Project change visibly moves it (maintainer, 2026-11-12: "the save path didn't change to follow")
        if current and Path(current).expanduser().is_absolute() and _same_folder(current, suggestion):
            return False
        self._fields["output_path"] = replace(self._fields["output_path"], value=suggestion)
        self._rows["output_path"].apply_field(self._fields["output_path"])
        return True

    @staticmethod
    def _inside(project, text, name):
        """A path as the classic RSM dialog read one: required; a relative one is inside the Project."""
        spelling = str(text).strip()
        if not spelling:
            raise ValueError(f"{name} is required")
        path = Path(spelling).expanduser()
        return path if path.is_absolute() else project / path

    def _calibration_locator(self, root):
        """The Calibration row's file, Project relative, as RSM's calibration input takes it; ValueError
        naming what is wrong."""
        text = str(self._value("geometry_path")).strip()
        if not text:
            raise ValueError("a Calibration (Calibrate, or choose its file)")
        path = Path(text).expanduser()
        try:
            locator = (path.as_posix() if not path.is_absolute()
                       else path.resolve().relative_to(Path(root).expanduser().resolve()).as_posix())
            rsm_calibration_geometry_input(locator)  # its exact Project-relative spelling (no ".."), no reads
        except (TypeError, ValueError, OSError):
            raise ValueError("a Calibration inside the Project") from None
        return locator

    def _mask_path(self, root):
        """The Mask File as the run reads it (None when blank)."""
        text = str(self._value("mask_path")).strip()
        return None if not text else str(self._inside(root, text, "Mask File"))

    def _max_chunk_bytes(self):
        """Advanced Max chunk MiB in bytes; None (blank) is Auto."""
        text = str(self._value("adv_max_chunk_mib")).strip()
        return None if not text else int(text) * _MIB

    def _chunk_cap_refusal(self):
        """Show the full-frame estimate for a known, common member shape.

        The saved decoder shape may belong to a previous detector. Let the search read the current
        shape before gating Run. Preflight checks the actual frame and crop for each RSM.
        """
        if str(self._value("mask_path")).strip():
            return ""
        from xrd_tools.analysis.rsm_operation import rsm_v2_chunk_bytes
        if any(self._rows[key].refusal() for key in ("adv_max_chunk_mib", "adv_rows", "adv_columns")):
            return ""  # the row's own refusal names it
        cap = self._max_chunk_bytes()
        if cap is None:
            return ""
        found = self._groups
        if found is None or found[0] != self._group_key():
            return ""
        shapes = {member.detector_shape for group in found[1] for member in group}
        if len(shapes) != 1:
            return ""
        shape = next(iter(shapes))
        static_hot = "On" in (self._value("hot_pixels"), self._value("dead_pixels"))  # the mask's evidence
        try:
            solid_angle, factor, _cutoff = self._correction_values()
        except ValueError:
            return ""  # readiness names it
        corrections = RSMFrameCorrections(threshold=self._threshold_policy(), solid_angle=solid_angle,
                                          polarization_factor=factor,  # the run's charge: Int's threshold too
                                          gi_corrections=self._gi_corrections_spec)  # and the GI planes
        need = rsm_v2_chunk_bytes(shape, shape, 1, static_hot=static_hot, corrections=corrections,
                                  dark=bool(str(self._value("dark_path")).strip()),
                                  flat=bool(str(self._value("flat_path")).strip()))
        mib = -(-need // _MIB)
        return "" if cap >= need else f"Max chunk MiB of {mib} or more (one frame needs {mib} MiB), or blank for Auto"

    def build_form(self):
        """The exact RSM v2 form of the page's inputs: the Source's one member group as found for it
        (``rsm_member_groups``: Preview and Run find it on the shared worker first, ``resolve_source`` on the
        calling thread; this never reads), the Calibration row's geometry (AUD-9 stage 2b C7b) and the Mask
        File (C4). A Source of several RSMs is ``build_forms``'s."""
        project = self._form_project()
        members = self._group_members()
        # the Save Path is a folder (C-6): the result is its family's stable slot in it, and records that family
        folder = self._inside(project, str(self._value("output_path")).strip(), "Save Path")
        family = suggested_family(project, members)
        from xrd_tools.io.output_path import resolve_finite_output_target
        output = resolve_finite_output_target(folder, family, operation_token="rsm")
        return self._form_for(project, members, output, family)

    def build_forms(self):
        """One exact RSM v2 form per RSM the Source makes, in order: Preview and Run queue them through the one
        owner, a form at a time, as Stitch queues its outputs. One RSM is ``build_form``'s form. Several each
        take their own family's stable slot in the Save Path's folder (``<folder>/<family>_rsm.nexus``), so each
        records its family and has its own Append check; two RSMs naming one slot are refused (ValueError)."""
        project = self._form_project()
        groups = self._groups_members()
        if len(groups) == 1 and not self._refused_groups():  # one RSM; with a refused one beside it, a queue's slots
            return (self.build_form(),)
        folder = self._inside(project, str(self._value("output_path")).strip(), "Save Path")
        forms, slots = [], {}
        for index, (members, (family, output)) in enumerate(
                zip(groups, queue_output_slots(project, folder, groups), strict=True), 1):
            if output in slots:
                raise ValueError(f"RSMs {slots[output]} and {index} would both write {output.name}: "
                                 "combine their scans in brackets, or select them separately")
            slots[output] = index
            forms.append(self._form_for(project, members, output, family))
        return tuple(forms)

    def _form_project(self):
        """The Project for a form (ValueError naming an Advanced refusal or a missing Project)."""
        refused = self._advanced_refusal()
        if refused:
            raise ValueError(f"Advanced: {refused}")
        project_text = str(self._value("project_root")).strip()
        if not project_text:
            raise ValueError("Project root is required")
        return Path(project_text).expanduser()

    def _form_for(self, project, members, output, family):
        """The exact RSM v2 form of one RSM: these members, written to ``output`` (recording ``family`` when it
        is the family's slot), with every other row of the page."""
        return RSMToolFormV2(members=members, output_path=output, output_family=family,
                             **self._form_values(project))

    def _form_values(self, project):
        try:
            policy = self._normalization_policy()
        except ValueError as error:
            raise ValueError(f"Normalization: {error}") from None

        geometry = rsm_calibration_geometry_input(self._calibration_locator(project),
                                                  refinement=bool(self._value("refinement")))
        try:
            corrections = self._corrections(project)  # the Mask File, Int's threshold, Advanced's corrections
        except ValueError as error:
            raise ValueError(f"Advanced: {error}") from None
        try:
            ub = self._ub_override(project)  # a UB given for an HKL map; None in Q (the form takes none there)
        except ValueError as error:
            raise ValueError(f"UB matrix: {error}") from None
        bins = self._grid_bins()
        return dict(
            project_root=str(self._value("project_root")).strip(), geometry_asset=geometry,
            conditioning=RSMImageConditioning(float(self._value("offset")), None, *bad_pixel_values(
                self._value("hot_pixels"), self._value("hot_cutoff"), self._value("dead_pixels"),
                self._value("unchanged_frames"))),
            normalization=policy, bins=bins, chunk_size=int(self._value("adv_chunk")),
            max_frame_bytes=int(self._value("adv_max_frame_mib")) * _MIB, max_chunk_bytes=self._max_chunk_bytes(),
            overwrite=AnalysisArtifactOverwrite.REPLACE,
            coordinate_frame=_FRAMES[self._value("coordinates")], corrections=corrections, ub=ub,
            grid_range=self._grid_range(bins),
        )

    # ── readiness ──
    def _edited(self, *_args):
        """Any edit: the output suggestion, the section gate and the readiness line (Int's)."""
        self._form_revision += 1
        self._prepared_fingerprint = None
        self._apply_suggestion()
        self._follow_save_path()
        project = str(self._value("project_root")).strip()
        self.controls.apply_card_visibility(project)
        self._source_hints(project)
        named = bool(str(self._value("geometry_path")).strip())
        refinement = self._fields["refinement"]
        if refinement.enabled != named:
            self._fields["refinement"] = replace(refinement, enabled=named,
                                                 reason="" if named else "Choose a Calibration first")
            self._rows["refinement"].apply_field(self._fields["refinement"])
        self._readiness = self._readiness_now()
        self._show_readiness()
        self._sync_actions()
        for name, window in self._tool_windows.items():
            self._configure_batch(name, window, project)

    def _readiness_now(self):
        """("Needs …", False) or ("Ready · RSM · …", True), from committed values; the disk is asked only
        whether the named files and folders exist. Each section's header (Int's ``SectionHeaderProjection``:
        its status, its ✓ when ready, what it still needs as the tip) is left in ``self._headers``."""
        needs = []  # in the readiness line's order
        sections = {key: [] for key in ("project", "experiment", "source", "processing")}

        def need(section, text):
            needs.append(text)
            sections[section].append(text)
        project = str(self._value("project_root")).strip()
        root = Path(project).expanduser() if project else None
        if self._format_choice:  # older settings disagree: one Data format now serves every source (its tooltip)
            need("project", "a Data format choice")
        if not project:
            need("project", "a Project folder")
        elif not root.is_dir():
            need("project", f"an existing Project folder ({root.name} not found)")
        else:
            try:
                locator = self._calibration_locator(root)
            except ValueError as error:
                need("experiment", str(error))
            else:
                if not (root / locator).is_file():
                    need("experiment", f"the Calibration ({Path(locator).name} not found)")
            problem = self._calibration_feedback()
            if problem:
                need("experiment", problem)
            mask = str(self._value("mask_path")).strip()
            if mask and not problem:
                try:
                    exists = self._inside(root, mask, "Mask File").is_file()
                except ValueError as error:
                    need("experiment", str(error))
                else:
                    if not exists:
                        need("experiment", f"the Mask File ({Path(mask).name} not found)")
            for text in self._source_needs(root):
                need("source", text)
            output = str(self._value("output_path")).strip()  # a folder, as every tool's (C-6)
            if not output:
                need("project", "a Save Path folder")
            elif output.lower().endswith(".nexus") and self._inside(root, output, "Save Path").is_file():
                need("project", "a Save Path folder, not a file")
            try:  # a UB given for an HKL map: its rows, or its SPEC file and scan
                given = self._ub_override(root)
            except ValueError as error:
                need("source", f"UB matrix: {error}")
            else:
                if given is not None and given.spec_path is not None and not Path(given.spec_path).is_file():
                    need("source", f"the UB's SPEC file ({Path(given.spec_path).name} not found)")
        missing = self._ub_missing()
        warned = bool(missing)
        if warned and self._ub_blocks():  # an HKL map no found RSM could run without a UB: Run waits
            needs.append("a UB matrix")
        for key, section in (("source", SectionId.SOURCE), ("processing", SectionId.PROCESSING)):
            refused = self._advanced_refusal(section)
            if refused:
                need(key, f"Advanced {refused}")
        cap = self._chunk_cap_refusal()
        if cap:
            need("processing", f"Advanced {cap}")
        if not self._advanced_refusal(SectionId.PROCESSING):
            try:
                self._normalization_policy()
            except ValueError as error:
                need("processing", f"Normalization: {error}")
        try:
            self._correction_values()
        except ValueError as error:
            need("processing", f"Advanced {error}")
        if self._gi_corrections_error:  # an incomplete GI corrections row, named
            need("processing", f"complete GI corrections ({self._gi_corrections_error})")
        elif self._gi_corrections_spec is not None and self._gi_corrections_spec.refraction:
            need("processing", "GI corrections without refraction (RSM applies the intensity corrections; "
                               "refraction would move q in 3-D)")
        if root is not None and root.is_dir():  # Advanced's dark and flat, as the Mask File
            for key, what in (("dark_path", "Dark"), ("flat_path", "Flat field")):
                text = str(self._value(key)).strip()
                if text and not self._inside(root, text, what).is_file():
                    need("processing", f"the {what} ({Path(text).name} not found)")
        try:
            bins = self._grid_bins()
        except ValueError as error:
            need("processing", str(error))
            grid = "invalid"
        else:
            grid = "×".join(str(size) for size in bins)
            try:
                self._grid_range(bins)
            except ValueError as error:
                need("processing", str(error))
        ready_detail = {"project": "Project folder and Output are ready.",
                        "experiment": "The Calibration (and any Mask File) is ready.",
                        "source": "The source, its Selection and the frames are ready; Preview finds the scans.",
                        "processing": "The coordinates, grid and normalization are set."}
        calibration = str(self._value("geometry_path")).strip()
        texts = {"project": "", "experiment": Path(calibration).name if calibration else "",
                 "source": self._source_text(),
                 "processing": f"{self._value('coordinates')} · grid {grid}"}
        details = {key: ready_detail[key] if not sections[key] else "Needs " + ", ".join(sections[key])
                   for key in sections}
        counts_tip = self._frames_tooltip()
        if counts_tip:
            details["source"] += "\n\n" + counts_tip
        skipped = self._skipped_scans()
        if skipped:  # the Source header names the scans a search skipped and why, without a check mark (NEXT-1217)
            imageless = all(str(why).startswith("No detector images") for _path, _scan, why in skipped)
            shown = [str(scan)[:-2] if str(scan).endswith(".1") else str(scan) for _path, scan, _why in skipped]
            label = "no images" if imageless else "skipped"
            texts["source"] = " · ".join(part for part in (
                texts["source"], f"⚠ {label}: scan{'s' * (len(shown) != 1)} {', '.join(shown)}") if part)
            details["source"] = ("Skipped by the search:\n" + "\n".join(
                f"{Path(path).name} · scan {scan}: {why}" for path, scan, why in skipped) + "\n\n" + details["source"])
        refused_groups = self._refused_groups()
        if refused_groups:  # each is refused at its turn unless its scans fill in by then (SKIP-REFUSED-SCANS-1224)
            from xrd_tools.analysis.stitch_sources import planned_group_label
            count = len(refused_groups)
            texts["source"] = " · ".join(part for part in (
                texts["source"], f"⚠ {count} RSM{'s' * (count != 1)} refused") if part)
            details["source"] = ("Refused by the search (each is searched again at its turn):\n" + "\n".join(
                f"{planned_group_label(group)}: {why}" for _place, group, why in refused_groups)
                + "\n\n" + details["source"])
            skipped = skipped or refused_groups  # the header keeps no check mark
        if warned:  # the Source header warns in the brief's words, naming the scans, whatever else it needs
            warning = no_ub_warning(missing)
            details["source"] = f"{warning}\n\n{details['source']}" if skipped else (
                f"{warning} {details['source']}" if sections["source"] else warning)
            texts["source"] = " · ".join(part for part in (texts["source"], "⚠ no UB matrix") if part)
        self._headers = {key: SectionHeaderProjection(
            texts[key], not sections[key] and not ((warned or skipped) and key == "source"), details[key])
            for key in sections}
        if needs:
            return "Needs " + ", ".join(needs), False
        return f"Ready · RSM · {texts['source']} · {self._value('coordinates')} · grid {grid}", True

    def _selected_groups(self):
        """How many RSMs a SPEC Selection makes (Stitch's syntax; groups never span files), None when it is
        known only once the scans are found (All Scans, NeXus, a Directory). ValueError: not a Selection."""
        from xrd_tools.sources.grouping import parse_stitch_scan_groups
        if self._value("source_kind") != "Spec" or self._value("scan_mode") != "Select Scans":
            return None
        return len(parse_stitch_scan_groups(str(self._value("scan")))) * max(len(self._source_paths), 1)

    def _source_text(self):
        """The Source header's status, as Stitch's: the files and what they make."""
        kind, count = self._value("source_kind"), len(self._source_paths)
        if not count:
            return ""
        if kind == "Directory":
            return (Path(self._source_paths[0]).name + (" + subfolders" if self._value("subdirs") else "")
                    + (" · filtered" if str(self._value("name_filter")).strip() else ""))
        if kind == "NeXus":
            return f"{count} NeXus file{'s' * (count != 1)}" + self._frames_text()
        try:
            groups = self._selected_groups()
        except ValueError:
            groups = 0
        return f"{count} SPEC file{'s' * (count != 1)} · " + (
            "all scans" if groups is None else f"{groups} RSM{'s' * (groups != 1)}") + self._frames_text()

    def _selection_frames(self):
        """Stitch's same pixel-free count owner, once per committed source selection."""
        from xrd_tools.analysis.stitch_sources import stitch_selection_frames
        key = self._group_key()
        if self._selection_counts is None or self._selection_counts[0] != key:
            try:
                selection, _options, _queue = self._resolution_request(outputs=False)
                counts = stitch_selection_frames(selection)
            except (TypeError, ValueError, OSError):
                counts = None
            self._selection_counts = key, counts
        return self._selection_counts[1]

    def _frames_confirmed(self):
        return (self._value("source_kind") == "NeXus" or self._groups is not None
                and self._groups[0] == self._group_key() and bool(self._groups[1])
                and not (self._groups[2] or self._groups[5]))

    def _frames_text(self):
        counts = self._selection_frames()
        if counts is None:
            return ""
        noun = "frame" if self._frames_confirmed() else "SPEC point"
        return f" · {counts[0]} {noun}{'s' * (counts[0] != 1)}"

    def _frames_tooltip(self):
        counts = self._selection_frames()
        if counts is None:
            return ""
        lines = counts[1][:40]
        confirmed = self._frames_confirmed()
        if not confirmed:
            lines = tuple(line.replace("frames", "SPEC points").replace("frame", "SPEC point") for line in lines)
        more = len(counts[1]) - len(lines)
        return "\n".join(["Frames per scan:" if confirmed else "SPEC points per scan:", *lines]
                         + [f"… {more} more"] * (more > 0))

    def _source_needs(self, root):
        """What the Source still needs, without reading a file (the disk is asked only whether the chosen
        files and folders exist): its files, the Images folder, an Image stem and Selection that parse (several
        RSMs are queued, G8c), and the Advanced frame range and Angle mapping."""
        kind = self._value("source_kind")
        needs = []
        files = [Path(path) for path in self._source_files(root)]
        if not files:
            needs.append({"Spec": "SPEC files", "NeXus": "NeXus files", "Directory": "a source Folder"}[kind])
        gone = [path.name for path in files if not (path.is_dir() if kind == "Directory" else path.is_file())]
        if gone:
            needs.append(f"the source ({', '.join(gone[:3])}{' …' * (len(gone) > 3)} not found)")
        if kind != "NeXus":
            images = str(self._value("image_dir")).strip()
            if images and not self._inside(root, images, "Images").is_dir():
                needs.append(f"the Images folder ({Path(images).name} not found)")
            stem = str(self._value("image_stem")).strip()
            try:
                stem.format(spec="spec", scan="1", occurrence="1.1")
                if any(mark in stem for mark in ("/", "\\", "\0")):
                    raise ValueError
            except (KeyError, IndexError, ValueError):
                needs.append("an Image stem of a file name, its braces {spec}, {scan} or {occurrence}")
        try:
            self._selected_groups()
        except ValueError as error:
            needs.append(f"a Selection ({error})")
        if not any(self._rows[key].refusal() for key in ("frame_first", "frame_last", "frame_step")):
            try:  # the rows' own refusals are named as Advanced's; here, a Last before the First
                rsm_frame_selector(self._value("frame_first"), self._value("frame_last"), self._value("frame_step"))
            except ValueError as error:
                needs.append(f"Advanced frames ({error})")
        try:
            self._parse_angle_mapping()
        except ValueError as error:
            needs.append(f"Advanced {error}")
        return needs

    def _source_hints(self, project):
        """Stitch's placeholders: the automatic Images folder and Image stem of the first SPEC file and scan."""
        kind = self._value("source_kind")
        spec = None
        if kind == "Spec" and self._source_paths:
            spec = Path(self._source_paths[0]).expanduser()
            spec = spec if spec.is_absolute() or not project else Path(project).expanduser() / spec
        first = re.match(r"\s*\[?\s*(\d+)", str(self._value("scan") or "")) if kind == "Spec" else None
        self._rows["image_dir"].editor.setPlaceholderText(
            f"auto · {spec.parent}" if spec else "auto · the SPEC file's folder")
        self._rows["image_stem"].editor.setPlaceholderText(
            f"auto · {spec.stem if spec else '<SPEC name>'}_scan{first[1] if first else '<N>'}_")

    def _show_readiness(self):
        text, ready = self._readiness
        frames = self._frames_tooltip()
        self.run_bar.set_readiness_summary(text, ready=ready, tooltip=f"{text}\n\n{frames}" if frames else "")
        cards = {"project": self.controls.project_card, "experiment": self.controls.experiment_card,
                 "source": self.controls.source_card, "processing": self.controls.processing_card}
        for key, header in getattr(self, "_headers", {}).items():  # Int's header adapter
            apply_section_header(cards[key], header)
        if self._ub_wanted():  # the UB rows show when one is needed
            self.ub_card.set_collapsed(False)

    def _status(self, text, *, ready=True, tooltip=""):
        self.run_bar.set_readiness_summary(str(text), ready=ready, tooltip=tooltip)

    def _notice(self, text, *, ready=False):
        self._status(text, ready=ready)
        try:
            self._services.status.show(str(text), 8000)
        except Exception:
            _LOG.debug("RSM status presenter failed", exc_info=True)

    def _sync_actions(self):
        busy = bool(self._owner.busy)
        final = self._owner.finalization
        reading = self._reading is not None
        metadata_reading = self._metadata_reading is not None
        authoring = self._authoring_active()
        resolving = self._resolving is not None
        idle = (not busy and not reading and not metadata_reading and not authoring and not resolving and self._job_form is None
                and final is RSMOwnerFinalization.NONE and not self._closing)
        preparing_live = getattr(self, "_live_watcher", None)
        preview = getattr(self, "_live_preview", None)
        live = preparing_live is not None and preparing_live.busy or preview is not None and (preview.working or preview.draining)
        idle = idle and not live
        self.controls.set_editors_enabled(idle)  # the action row stays usable: Retry (Codex F2)
        self._sync_format_tip(idle, authoring)
        self.calibrate_button.setEnabled(idle)
        self.mask_button.setEnabled(idle)
        for dialog in self._authoring_dialogs:
            dialog.setEnabled(not busy and not self._closing and (not authoring or dialog.active()))
        self._retire_calibration_dialog()
        if (not any(dialog.isVisible() or dialog.active() for dialog in self._authoring_dialogs)
                and self._calibration_retiring is None):
            self._authoring_timer.stop()
        self.run_bar.set_mode_row_enabled(idle)
        self.advanced.set_editors_enabled(idle)
        self.run_bar.liveButton.setEnabled(idle)
        self.browser.set_action_enabled("Open…", not live and not busy and not reading and not self._closing)
        self.browser.set_action_enabled("Metadata", idle and self._metadata_reading is None and (
            self._results.get(self._shown_path) is not None or bool(self._source_paths)))
        self.preview_button.setEnabled(idle)
        self.advanced_button.setEnabled(idle)
        if preview is not None:
            self.run_bar.set_live_preview_editable(idle)
        self.retry_button.setEnabled(not busy and final is not RSMOwnerFinalization.NONE and not self._closing)
        # Stitch's: "▶ Run" throughout (RSM has no pause), enabled while idle and ready
        self.run_bar.startButton.setEnabled(idle and (self.run_bar.is_live() or self._readiness[1]))
        identity = self._owner.current_identity if busy else None
        self.run_bar.set_stop_enabled((preparing_live is not None and preparing_live.watching) or (resolving and self._resolving[1] is not None) or (
            identity is not None and identity.request.action in {
                RSMOwnerAction.PREFLIGHT, RSMOwnerAction.RUN}))  # what the owner cancels, or finding the scans

    # ── the owner ──
    def _control_action(self, action):
        if self._live_watcher.busy and action is not ControlAction.RETRY:
            return
        {ControlAction.CALIBRATE: self._calibrate, ControlAction.MAKE_MASK: self._make_mask,
         ControlAction.PREVIEW: self.begin_preview, ControlAction.RETRY: self.retry,
         ControlAction.ADVANCED_PROCESSING: self.advanced.show}.get(action, lambda: None)()

    # ── the shared calibration and mask windows ──
    def _authoring_active(self):
        return any(dialog.active() for dialog in self._authoring_dialogs)

    def _reader_options(self):
        """The raw decoder as the calibration and mask windows read a frame with it (ValueError naming a refused
        Advanced row)."""
        refused = self._advanced_refusal(SectionId.SOURCE)
        if refused:
            raise ValueError(f"Advanced {refused}")
        return dict(detector_shape=(int(self._value("adv_rows")), int(self._value("adv_columns"))),
                    raw_dtype=str(self._value("adv_dtype")), raw_header_skip=int(self._value("adv_header")))

    def _source_spec_for_tools(self):
        """The first selected scan (or NeXus file), for the calibration and mask windows, from the Source rows
        without reading (Stitch's ``_source_spec_for_tools``); None for a folder or without a source."""
        from xrd_tools.core.scan import SourceKind, SourceSpec
        from xrd_tools.sources.grouping import parse_stitch_scan_groups
        project = str(self._value("project_root")).strip()
        kind = self._value("source_kind")
        if not project or not self._source_paths or kind == "Directory":
            return None
        root = Path(project).expanduser()
        path = Path(self._source_files(root)[0])
        entry = str(self._value("nexus_entry")).strip() if self._value("data_format") != "spec_series" else ""
        if kind == "NeXus":
            return SourceSpec(str(path), SourceKind.NEXUS_STACK, entry=entry or "entry",
                              options={"nexus_entry": entry} if entry else {})
        try:  # a Selection or stem readiness refuses opens the window without a scan
            if self._value("scan_mode") == "All Scans":
                from xrd_tools.io.spec import list_spec_scans
                scan = tuple(list_spec_scans(path))[0]
            else:
                scan = parse_stitch_scan_groups(str(self._value("scan") or "1"))[0][0]
            stem = str(self._value("image_stem")).strip().format(spec=path.stem, scan=scan.split(".")[0],
                                                                  occurrence=scan)
        except (KeyError, IndexError, ValueError):
            return None
        images = str(self._value("image_dir")).strip()
        return SourceSpec(str(path), SourceKind.SPEC, options={
            "scan": scan, "image_dir": str(self._inside(root, images, "Images")) if images else str(path.parent),
            "image_stem": stem or None, "read_image_kwargs": self._reader_options(),
            **({"nexus_entry": entry} if entry else {})})

    def _calibrate(self):
        """Calibrate: the shared calibration window with RSM's context ("Save geometry and use in RSM"), so RSM
        calibrates its own data; its saved file becomes the Calibration row's. As Stitch's: a new window opens on
        the saved settings (File ▸ Load Settings, the last session, or the window a Project change closed), and the
        first selected scan fills only one with no calibration source of its own (the calibrant scan is usually
        another scan)."""
        if self._live_watcher.busy:
            return
        from xdart.gui.tabs.calibration.dialog import CalibrationContext, CalibrationDialog
        if self._owner.busy or self._closing or self._authoring_active():
            return
        try:
            project = str(self._value("project_root")).strip()
            if not project:
                raise ValueError("Choose a Project folder first")
            if self._calibration_dialog is not None and self._calibration_project != project:
                self._calibration_settings = self._calibration_dialog.settings()
                self._release_calibration_dialog()
            self._retire_calibration_dialog()
            if self._calibration_dialog is None and self._calibration_retiring is not None:
                raise ValueError("The previous calibration window is still closing; press Calibrate again in a moment")
            unconfigured = False
            if self._calibration_dialog is None:
                from xrd_tools.core.geometry.camera import DetectorCamera
                context = CalibrationContext("RSM", project, detector=_CALIBRATION_DETECTOR,
                                             camera=DetectorCamera(*_CALIBRATION_CAMERA))
                self._calibration_dialog = CalibrationDialog(context, parent=self)
                self._project_data_format()  # bind shared options before source metadata work starts
                saved = self._calibration_settings or {}
                if saved:
                    self._calibration_dialog.apply_settings(saved)
                unconfigured = not (saved.get("fields") or {}).get("source")
                self._calibration_project = project
                self._calibration_dialog.calibrationSaved.connect(self._adopt_calibration)
                # its jobs lock this page's inputs at once (the Data format among them), not at the next poll
                self._calibration_dialog.busyChanged.connect(lambda _busy: self._sync_actions())
                self._authoring_dialogs.append(self._calibration_dialog)
            source = self._source_spec_for_tools() if unconfigured else None
            if source is not None:  # RSM turns no images of its own: the window's camera stays (item 10)
                self._calibration_dialog.set_source_context(source, image_rotation=None)
            self._project_data_format()
            self._sync_calibration_window()
            self._calibration_dialog.show()
            self._calibration_dialog.raise_()
            self._authoring_timer.start()
        except (TypeError, ValueError, OSError) as error:
            self._notice(str(error))

    def _sync_calibration_window(self):
        if self._calibration_dialog is not None:
            self._calibration_dialog.load_calibration(self._value("geometry_path"))

    def _release_calibration_dialog(self):
        """Let the retained calibration window go (a Project change, or a settings document with no window): it is
        hidden and no longer the page's. An idle window is shut down (its session recorded, as at close) and leaves the
        authoring windows, its memory with it, so repeated loads or Project changes do not pile up hidden windows: at
        once, or once its ring worker has returned (_retire_calibration_dialog); one still working stays among them,
        and ``close_page`` shuts it down with the others."""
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

    def _adopt_calibration(self, path, _backend=None):
        """Adopt the file the calibration window published."""
        if self._closing or self._calibration_project != str(self._value("project_root")).strip():
            self._notice(f"Calibration saved: {path} · Project changed; select the calibration to use it")
            return
        self.set_field("geometry_path", str(path))

    def _make_mask(self):
        """Make Mask: the shared mask window on the first selected scan; its saved mask fills Mask File."""
        if self._live_watcher.busy:
            return
        from xdart.gui.tabs.calibration.mask import MaskDialog
        if self._owner.busy or self._closing or self._authoring_active():
            return
        self._commit_typing()
        try:
            self._calibration_for_capture(require_geometry=False)
            dialog = MaskDialog(str(self._value("project_root")), source=self._source_spec_for_tools(), rotation=0,
                                reader_options=dict(self._reader_options(), rotation=0), parent=self)
            self._authoring_dialogs.append(dialog)
            revision = self._form_revision
            dialog.maskSaved.connect(lambda path: self.set_field("mask_path", str(path))
                                     if revision == self._form_revision and not self._closing
                                     else self._notice(f"Mask saved: {path} · Inputs changed; select the mask "
                                                       "to use it"))
            dialog.show()
            self._authoring_timer.start()
        except (TypeError, ValueError, OSError) as error:
            self._notice(str(error))

    def _current_form(self, *, quiet=False):
        try:
            return self._with_calibration_expectations(self.build_form())
        except (TypeError, ValueError, OverflowError) as error:
            if not quiet:
                self._notice(f"Invalid RSM request: {error}")
            return None

    def _commit_typing(self):
        """Commit a field still being typed in before an action reads the inputs (Stitch's live lesson: a
        click on Run leaves the focus in the field on macOS, and disabling the controls for the check then
        committed it mid-check, which discarded the check as "the inputs changed")."""
        focused = QtWidgets.QApplication.focusWidget()
        if isinstance(focused, QtWidgets.QLineEdit) and (self.isAncestorOf(focused)
                                                         or self.advanced.isAncestorOf(focused)):
            focused.clearFocus()  # the row commits on the focus-out, as Return or Tab would

    def begin_preview(self):
        """Preview: find the Source's scans, check the inputs and list every exact identity, without
        gridding."""
        if self._live_watcher.busy:
            return
        self.point_images.finish_run(reset_brake=True)
        self._commit_typing()
        try:
            self._calibration_for_capture()
        except ValueError as error:
            self._notice(str(error))
            return
        self._find_scans("preview")

    def begin_run(self):
        """Run: find the Source's scans again, then grid them, Previewing first unless the prepared Preview is
        still the current form (as Stitch's Run prepares first)."""
        if self._live_watcher.busy:
            return
        self.point_images.finish_run(reset_brake=True)
        self._commit_typing()
        try:
            self._calibration_for_capture()
        except ValueError as error:
            self._notice(str(error))
            return
        self._follow_save_path(again=True)  # C-15: the browser lists this Run's results as they finish
        if self.run_bar.is_live():
            self._begin_live()
            return
        if not self._readiness[1]:
            self._notice(self._readiness[0])
            return
        self._find_scans("run")

    def _live_status(self, text, tooltip):
        self.run_bar.set_readiness_summary(text, ready=True, tooltip=tooltip, live=True)

    def _begin_live(self):
        if self.active() or self._closing or self._grouping_question is not None:
            return
        try:
            selection, options, queue = self._resolution_request()
            project = self._form_project()
            if not project.is_dir() or queue is None:
                raise ValueError("Choose a Project and Save Path")
            values = self._form_values(project)
            if (not (project / self._calibration_locator(project)).is_file()
                    or not str(self._value("output_path")).strip()):
                raise ValueError("Choose a readable Calibration and Save Path")
            read = {key: options[key] for key in ("detector_shape", "raw_dtype", "raw_header_skip")}
            values.update(self._calibration_expectations(values["corrections"].mask_path, freeze_mask=True))
            observer = LiveScanObserver(selection, {**read, "rotation": 0},
                                        select_labels=options["frame_selector"].select,
                                        source_ub=values["coordinate_frame"] is RSMCoordinateFrame.HKL
                                        and values["ub"] is None)
            from xrd_tools.analysis.live_preview_rsm import RSMPreviewOptions
            science = RSMPreviewOptions(**{key: values[key] for key in (
                "project_root", "geometry_asset", "coordinate_frame", "conditioning", "normalization", "bins",
                "max_frame_bytes", "max_chunk_bytes", "corrections", "ub",
                "expected_calibration_assets", "expected_mask_sha256", "grid_range",
            )}, motor_selectors=options["motor_selectors"], detector_shape=options["detector_shape"],
                raw_dtype=options["raw_dtype"])
        except (OSError, ValueError, TypeError) as error:
            self._notice(f"Live refused: {error}")
            return
        self._prepared_fingerprint = None
        self._live_config = (selection, options, queue, values, self.run_bar.write_mode() == "Append")
        self._live_preview.start(observer, science, rsm=True)
        self._live_watcher.start(observer)

    def _dispatch_live(self, handoff):
        if (self._closing or self._owner.busy or self._resolving is not None or self._reading is not None
                or self._metadata_reading is not None or self._authoring_active()
                or self._owner.finalization is not RSMOwnerFinalization.NONE):
            return False
        identity = self._resolver.begin((*self._live_config[:-1], handoff))
        if identity is None:
            return False
        self._resolving = (identity, handoff, None)
        self._timer.start()
        return True

    def _live_resolved(self, handoff, terminal):
        watcher = self._live_watcher
        if not watcher.watching:
            watcher.settle(handoff, consumed=False)
            return
        if terminal.status is not OperationTerminalStatus.RETURNED:
            watcher.refuse(handoff, terminal.failure_message or "Source resolution stopped",
                           code="LIVE_HANDOFF_CHANGED" if terminal.failure_type == "LiveHandoffChanged" else "")
            return
        self._owner.set_form(terminal.payload)
        if self._owner.begin_preflight(live_handoff=handoff) is None:
            watcher.refuse(handoff, "RSM preflight owner is busy", code="BUSY")

    def _accept_live(self, update, handoff):
        watcher = self._live_watcher
        command = update.identity.request
        if command.live_handoff is not handoff and (
                command.execution is None or command.execution.request.live_handoff is not handoff):
            return False
        accepted = bool(command.execution is not None and command.execution.live_accepted)
        if accepted:
            watcher.accept(handoff)
        if update.progress is not None:
            return True
        outcome = update.outcome
        if outcome is None:
            self._owner.retire_live_preflight(handoff)
            watcher.settle(handoff, consumed=accepted,
                           reason=update.failure_message or "RSM stopped")
        elif outcome.kind is RSMOwnerOutcomeKind.PREFLIGHT_READY:
            preflight = outcome.preflight
            if not watcher.watching or update.stale:
                self._owner.retire_live_preflight(handoff)
                watcher.settle(handoff, consumed=False, reason="Live stopped before RSM")
                return True
            collision = watcher.reserve_request(handoff, preflight.request)
            if collision:
                self._owner.retire_live_preflight(handoff)
                watcher.settle(handoff, consumed=False, blocked=True, reason=collision)
            elif self._owner.begin_run(live_append=self._live_config[-1] and preflight.output_current) is None:
                self._owner.retire_live_preflight(handoff)
                watcher.refuse(handoff, "RSM Run owner is busy", code="BUSY")
        elif outcome.kind is RSMOwnerOutcomeKind.PREFLIGHT_REFUSED:
            self._owner.retire_live_preflight(handoff)
            watcher.refuse(handoff, outcome.refusal_message or outcome.refusal_code,
                           code=outcome.refusal_code, target=outcome.live_blocked_target, assets=outcome.live_assets)
        elif outcome.kind is RSMOwnerOutcomeKind.LIVE_APPEND:
            self._owner.retire_live_preflight(handoff)
            watcher.accept(handoff, skipped=True)
            watcher.settle(handoff, consumed=True)
        elif outcome.kind is RSMOwnerOutcomeKind.RESULT:
            self._owner.retire_live_preflight(handoff)
            result = outcome.result
            terminal = result.terminal
            if terminal.disposition is ModuleDisposition.COMMITTED:
                target = str(result.request.module.output.target)
                show = not self._closing and self._live_preview.native_saved(handoff.group, target)
                self._add_result(target, result.payload, show=show)
                watcher.settle(handoff, consumed=True, reason=f"Saved {Path(target).name}",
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
            self._notice(message)
        return True

    def _find_scans(self, action):
        """Find the Source's member groups on the shared single worker (``rsm_member_groups`` reads the SPEC
        files and lists the images, off the GUI thread; S2), then go on to ``action`` (``_continue``)."""
        if self._closing or self._owner.busy or self._resolving is not None or self._grouping_question is not None:
            self._notice("RSM is busy · try again once it is done")
            return
        try:  # a queued Run remembers the Save Path its search began with (a moved one asks for another Run); each
            # RSM's own preflight checks its output at its turn, and no output is read ahead (SKIP-REFUSED-SCANS-1224)
            request = self._resolution_request(outputs=action == "run")
        except (TypeError, ValueError) as error:
            self._notice(f"Invalid RSM request: {error}")
            return
        if action == "run" and self.run_bar.write_mode() == "Append":  # RSM-APPEND-FAST-SKIP-1228
            request = (*request, True)
        self._append_listing = None
        identity = self._resolver.begin(request)
        if identity is None:
            self._notice("RSM is busy · try again once it is done")
            return
        self._search_target = request[2]  # the Save Path as the search began (None for a Preview)
        self._resolving = (identity, action, self._group_key())
        self._status("Finding the source's scans…")
        self._timer.start()
        self._sync_actions()

    def _poll_resolver(self):
        if self._resolving is None:
            return
        identity, action, key = self._resolving
        update = self._resolver.poll(identity)
        if isinstance(action, LiveScanHandoff):
            if update is not None and update.terminal is not None:
                self._resolving = None
                self._live_resolved(action, update.terminal)
            return
        if isinstance(action, _ListedTurn):
            if update is not None and update.terminal is not None:
                self._resolving = None
                self._listed_resolved(action, update.terminal, key)
            return
        if isinstance(action, _QueueTurn):
            if update is not None and update.terminal is not None:
                self._resolving = None
                self._turn_resolved(action, update.terminal, key)
            return
        if update is not None and update.terminal is None and update.progress is not None and action is not None:
            # C-16: the search says how far it has got (a SPEC file of many scans on a slow share takes a while)
            self._status(f"{_SEARCHING}… {update.progress.completed} of {update.progress.total}")
        if update is None or update.terminal is None:
            return
        self._resolving = None
        terminal = update.terminal
        if key != self._group_key():
            self.point_images.finish_run()
            self._notice('The Source changed; Preview again to confirm its scans.')
            return
        if action is None:  # stopped: whatever was found is dropped
            self.point_images.finish_run()
            self._notice("RSM stopped")
        elif terminal.status is OperationTerminalStatus.FAILED:
            self.point_images.finish_run()
            self._notice(f"Source refused: {terminal.failure_message or terminal.failure_type}")
        elif terminal.status is OperationTerminalStatus.RETURNED and terminal.payload is not None:
            if type(terminal.payload) is _PendingGroupings:
                revision = self._form_revision
                self._grouping_question = identity

                def current():
                    return (not self._closing and self._grouping_question is identity
                            and self._form_revision == revision)

                try:
                    confirmed = self.point_images.confirm(terminal.payload, self, current=current)
                    still_current = current()
                finally:
                    self._grouping_question = None
                if not still_current:
                    self.point_images.finish_run()
                    if not self._closing and self._form_revision != revision:
                        self._notice('The Source changed; Preview again to confirm its scans.')
                elif confirmed:
                    self._find_scans(action)
                else:
                    self._notice("Multiple images per point: grouping was not confirmed; scan unprocessed")
                return
            self.point_images.finish_run()
            groups, skipped, ubs, places, refused, *listing = terminal.payload
            if key != self._group_key():
                self._notice("The scans were found, but the Source changed: Preview again")
                return
            self._found(key, groups, skipped, ubs, places, refused, listed=listing[0][0] if listing else ())
            # under the key the groups are kept by (Rows/Columns may have followed the members' shape)
            self._append_listing = (self._groups[0], *listing[0]) if listing else None
            self._continue(action)
        else:
            self.point_images.finish_run()
            self._notice("RSM stopped")

    def _continue(self, action):
        """Preview, or Run, on the member groups just found. Several RSMs are queued (``build_forms``): each is
        prepared, and on Run gridded, at its turn, its output checked by its own preflight; one refused or failed
        is named and skipped, and the next goes on (SKIP-REFUSED-SCANS-1224). An HKL map without a UB waits for one
        only when no RSM could run; otherwise the RSMs whose members record none are skipped and named."""
        listing, self._append_listing = self._append_listing, None  # this search's listed RSMs, once
        missing = self._ub_missing()
        if missing and self._ub_blocks():
            self._notice(no_ub_warning(missing))
            return
        refused = self._refused_groups()
        try:
            problem = self._calibration_feedback()
            if problem:
                raise ValueError(problem)
            forms = tuple(self._with_calibration_expectations(form)
                          for form in (self.build_forms() if not refused or self._groups[1] else ()))
            jobs = self._refused_jobs(refused, forms)
        except (TypeError, ValueError, OverflowError) as error:
            self._notice(f"Invalid RSM request: {error}")
            return
        if len(jobs) > 1:
            if action == "run" and self._search_target is not None and self._search_target != self._queue_target(
                    self._form_project()):  # the Save Path moved while the scans were found: the forms are stale
                self._notice("The output changed while the scans were found: Run again")
                return
            self._clear_jobs()
            jobs = self._listed_jobs(jobs, forms, listing if action == "run" else None)
            if jobs is None:
                self._notice("The Append listing no longer matches the Source. Run again.")
                return
            self._jobs, self._job_action, self._job_total = jobs, action, len(jobs)
            lacking = self._ub_missing_by_rsm()
            self._job_ub_refusals = {id(form): no_ub_warning(members)
                                     for form, members in zip(forms, lacking) if members}
            self._next_job()
            return
        form = forms[0]
        if action == "run" and self._prepared_fingerprint == form.fingerprint and self._owner.prepared is not None:
            self._start_run(form)
        else:
            self._begin_preflight(run=action == "run", form=form)

    def _listed_jobs(self, jobs, forms, listing):
        """RSM-APPEND-FAST-SKIP-1228: the queue with each RSM the Append search found from its image names (its output
        exists) as a ``_ListedRSM``, and the Run's listing and selection kept for their checks; unchanged without
        such a search."""
        if listing is None:
            return jobs
        _key, flags, folders, names, outputs, planned = listing
        if (_key != self._group_key() or len(flags) != len(forms) or len(names) != len(forms)
                or len(planned) != len(forms)):
            return None
        self._append_found = (outputs, sum(flags))
        if not any(flags):
            return jobs
        listed = {id(form): (found, group) for form, flag, found, group in zip(forms, flags, names, planned)
                  if flag}
        try:
            self._job_selection = self._resolution_request(outputs=False)[0]
        except (TypeError, ValueError):
            return None
        self._job_folders = folders
        return [_ListedRSM(job, *listed[id(job)]) if id(job) in listed else job for job in jobs]

    def _check_listed(self, job):
        """A listed RSM at its turn: checked on the shared worker against the Run's listing and the reference
        settings; before any full preflight in the queue (no reference yet) it takes the full path, which sets the
        reference. False when the check cannot start."""
        if self._append_reference is None:
            self._append_reasons["no reference yet"] += 1
            return self._listed_full(job)
        identity = self._resolver.begin(_AppendCheck(job.form, self._job_selection, self._append_reference,
                                                     self._job_folders, job.names, self._append_shared,
                                                     self._append_request))
        if identity is None:
            self._notice("RSM is busy · try again once it is done")
            return False
        self._resolving = (identity, _ListedTurn(job, self._form_revision), self._group_key())
        self._status(f"Checking RSM {self._job_position()}…")
        self._timer.start()
        return True

    def _listed_resolved(self, turn, terminal, key):
        """A listed RSM's check returned: already gridded, it is skipped; otherwise its full path runs."""
        job = turn.job
        if self._job_turn is not job:  # Stop, or the queue retired meanwhile
            return
        if turn.revision != self._form_revision or key != self._group_key():
            self._clear_jobs()
            self._notice("The inputs changed while the queue ran: Run again")
            return
        reason = (terminal.payload[0] if terminal.status is OperationTerminalStatus.RETURNED
                  and type(terminal.payload) is tuple and len(terminal.payload) == 1
                  else terminal.failure_message or "check failed")
        if reason is None:
            self._append_request = None  # the first successful turn qualified the shared preflight receipts
            self._unverified_listed_groups.discard(_member_fingerprints(job.form.members))
            self._append_counts[0] += 1
            self._job_skipped += 1
            self._job_turn = None
            self._next_job()
            return
        _LOG.debug("[RSM-APPEND] %s: %s, checked in full", Path(job.form.output_path).name, reason)
        self._append_reasons[reason if reason in _APPEND_REASONS else "check failed"] += 1
        if not self._listed_full(job):
            self._clear_jobs()

    def _listed_full(self, job):
        """A listed RSM's full path: its group found again by the full search (the one-group branch a refused RSM's
        turn takes), then its own preflight and Append's own check (``rsm_output_current``). A form found from names
        alone is never prepared. False when the search cannot start."""
        self._append_counts[1] += 1
        turn = _RefusedRSM(job.planned, "its scans could not be found again", Path(job.form.output_path))
        self._job_turn, self._job_form = turn, None
        return self._retry_refused(turn)

    def _refused_groups(self):
        """The groups the search for the Source as it stands refused, as (place, planned group, reason)."""
        found = self._groups
        return found[5] if found is not None and found[0] == self._group_key() else ()

    def _refused_jobs(self, refused, forms):
        """Every intended RSM in its place: the forms of the groups found whole, and a ``_RefusedRSM`` for each group
        the search refused, named for the slot it would write (its planned scans name it, as the slot policy does)."""
        if not refused:
            return list(forms)
        from xrd_tools.core.scan import SourceKind
        project = self._form_project()
        folder = self._inside(project, str(self._value("output_path")).strip(), "Save Path")
        places = self._groups[4] or tuple(range(len(forms)))
        jobs = list(zip(places, forms, strict=True))
        taken = {_output_key(form.output_path): place for place, form in jobs}
        for place, planned, reason in refused:
            pairs = tuple((member.path, member.key if member.kind is SourceKind.SPEC else None)
                          for member in planned.members)
            (_family, output), = queue_output_slots(project, folder, (pairs,))
            key = _output_key(output)
            if key in taken:  # two RSMs naming one slot: refused before any Preview, as build_forms refuses them
                first, second = sorted((taken[key], place))
                raise ValueError(f"RSMs {first + 1} and {second + 1} would both write {output.name}: "
                                 "combine their scans in brackets, or select them separately")
            taken[key] = place
            jobs.append((place, _RefusedRSM(planned, reason, output)))
        return [job for _place, job in sorted(jobs, key=lambda item: item[0])]

    def _retry_refused(self, job):
        """The refused RSM at its turn: its planned group searched again on the shared worker, through the one-group
        branch Live uses (a scan may have filled in since); False when that search cannot start."""
        try:
            selection, options, queue = self._resolution_request()
            values = self._form_values(self._form_project())
        except (TypeError, ValueError, OverflowError) as error:
            self._notice(f"Invalid RSM request: {error}")
            return False
        identity = self._resolver.begin((selection, options, queue, values, job.planned))
        if identity is None:
            self._notice("RSM is busy · try again once it is done")
            return False
        self._resolving = (identity, _QueueTurn(job, self._form_revision), self._group_key())
        self._status(f"Finding the scans of RSM {self._job_position()}…")
        self._timer.start()
        return True

    def _turn_resolved(self, turn, terminal, key):
        """A refused RSM's own search at its turn returned: its form is prepared (and gridded) as any other; still
        refused, it is named and skipped and the queue goes on."""
        job = turn.job
        if self._job_turn is not job:  # Stop, or the queue retired meanwhile
            return
        if turn.revision != self._form_revision or key != self._group_key():
            action = "Run" if self._job_action == "run" else "Preview"
            self._clear_jobs()
            self._notice(f"The inputs changed while the queue ran: {action} again")
            return
        reason = terminal.failure_message or job.reason
        if terminal.status is OperationTerminalStatus.RETURNED and terminal.payload is not None:
            form, ubs = terminal.payload
            missing = tuple(member for member, ub in zip(form.members, ubs) if ub is None)
            if _output_key(form.output_path) != _output_key(job.output):
                reason = f"OUTPUT_NAME_CHANGED: its slot is now {Path(form.output_path).name}; run again"
            elif (self._value("coordinates") == RSMCoordinateFrame.HKL.display_name
                  and self._value("ub_from") == _UB_SOURCE and missing):  # C4
                reason = f"RSM_UB_MISSING: {no_ub_warning(missing)}"
            else:
                # bound to the selected calibration's assets as the forms found up front are (1.2.25); a calibration
                # changed meanwhile already refused the turn through the form revision above
                self._job_turn, self._job_form = None, self._with_calibration_expectations(form)
                self._unverified_listed_groups.discard(_member_fingerprints(form.members))
                self._begin_preflight(run=self._job_action == "run", form=self._job_form)
                if not self._owner.busy:
                    self._clear_jobs()
                return
        self._record_job_problem("Refused", reason, name=job.output.name)
        self._job_turn = None
        self._next_job()

    def _next_job(self):
        """The queue's next RSM: prepared (Preview), or prepared and gridded (Run). An RSM whose member records no
        UB an HKL map needs is skipped and named without a preflight; one the search refused gets its own search at
        its turn (``_retry_refused``). At the end, Preview shows every RSM's lines and Run counts the saved RSMs and
        names each one refused or failed (the run bar's tooltip lists them all)."""
        while self._jobs:
            job = self._jobs.pop(0)
            if type(job) is _ListedRSM:
                reason = self._job_ub_refusals.get(id(job.form))
                if reason is not None:  # C4, as for any other form: skipped and named, no check and no preflight
                    self._job_form = job.form
                    self._record_job_problem("Refused", f"RSM_UB_MISSING: {reason}")
                    continue
                self._job_form, self._job_turn = job.form, job
                if not self._check_listed(job):
                    self._clear_jobs()
                return
            if type(job) is _RefusedRSM:
                self._job_form, self._job_turn = None, job
                if not self._retry_refused(job):
                    self._clear_jobs()
                return
            self._job_form = job
            reason = self._job_ub_refusals.get(id(self._job_form))
            if reason is None:
                break
            self._record_job_problem("Refused", f"RSM_UB_MISSING: {reason}")
        else:
            self._finish_jobs()
            return
        self._begin_preflight(run=self._job_action == "run", form=self._job_form)
        if not self._owner.busy:  # it could not start: the queue stops
            self._clear_jobs()

    def _record_job_problem(self, kind, reason, name=None):
        """Name the queue's current RSM as refused or failed (``kind``), with its reason: in the summary, and in a
        Preview under the RSM's own heading."""
        name = name or Path(self._job_form.output_path).name
        (self._job_refusals if kind == "Refused" else self._job_failures).append((name, reason))
        if self._job_action == "preview":
            self._job_lines.extend([f"RSM {self._job_position()} · {name}", f"{kind}: {reason}", ""])

    def _finish_jobs(self):
        """The queue's end: Preview shows every RSM's lines; Run says how many RSMs were saved and names each one
        refused or failed, the whole list in the run bar's tooltip."""
        done = self._job_total > 0
        total, skipped, last_form = self._job_total, self._job_skipped, self._job_form
        action, lines, warned = self._job_action, self._job_lines, len(self._job_warnings)
        failures, refusals = tuple(self._job_failures), tuple(self._job_refusals)
        sources = transmission_phrase(self._job_transmission)  # where each scan's transmission came from
        sources_note = f" · {sources}" if sources else ""
        if self._append_found is not None:  # RSM-APPEND-FAST-SKIP-1228: one beamline Run shows why the fast path missed
            outputs, named = self._append_found
            reasons = ", ".join(f"{reason} {count}" for reason, count in sorted(self._append_reasons.items()))
            _LOG.info("[RSM-APPEND] %d checked from the listing, %d checked in full (%s) · "
                      "%d of %d RSMs had an output, %d found from their image names",
                      *self._append_counts, reasons or "none", outputs, total, named)
        self._clear_jobs()
        if not done:
            return
        problems = [*(f"Refused: {name}: {reason}" for name, reason in refusals),
                    *(f"Failed: {name}: {reason}" for name, reason in failures)]
        if action == "preview":
            self.preview_text.setPlainText("\n".join([f"{total} RSMs", "", *lines, *self._skipped_lines()]))
            # each distinct warning once, as the single Preview counts them (G8c's residual)
            notes = [f"{count} {word}" for count, word in (
                (len(refusals), "refused"), (len(failures), "failed"),
                (warned, "warning" if warned == 1 else "warnings")) if count]
            self._status(f"Preview ready · {total} RSMs" + (
                f" · {', '.join(notes)} (Preview lists them)" if notes else "") + sources_note,
                ready=not problems, tooltip="\n".join([*problems, sources] if problems and sources else problems))
            self.preview_dialog.show()
            return
        gridded = total - skipped - len(failures) - len(refusals)
        message = f"Saved {gridded} of {total} RSMs" + (
            f" · {skipped} already gridded with these settings, skipped" if skipped else "") + sources_note
        if refusals:
            message += " · Refused: " + "; ".join(f"{name}: {reason}" for name, reason in refusals)
        if failures:
            message += " · Failed: " + "; ".join(f"{name}: {reason}" for name, reason in failures)
        if not gridded and not problems:
            self.reopen(last_form.output_path, completion_message=message)
        else:
            self._status(message, ready=not problems, tooltip="\n".join(
                [f"Saved {gridded} of {total} RSMs", *problems, *((sources,) if sources else ())]))

    def _skipped_lines(self):
        """What the Source skipped (Stitch's skips), as the Preview lists it."""
        return [f"Skipped {' '.join(part for part in (Path(path).name, str(scan)) if part)}: {reason}"
                for path, scan, reason in (self._groups[2] if self._groups else ())]

    def _job_position(self):
        """This RSM's place in the queue ("2 of 3"), or "" outside one."""
        if self._job_form is None and self._job_turn is None:
            return ""
        return f"{self._job_total - len(self._jobs)} of {self._job_total}"

    def _clear_jobs(self):
        self._jobs, self._job_action, self._job_form = [], None, None
        self._job_total, self._job_failures, self._job_lines, self._job_skipped, self._job_warnings = 0, [], [], 0, {}
        self._ranges_fresh = True  # a queue starts here: its first Preview's range replaces the grid ranges' hint
        self._job_refusals, self._job_ub_refusals, self._job_turn = [], {}, None
        self._job_transmission = []
        self._job_folders, self._job_selection, self._append_reference, self._append_counts = None, None, None, [0, 0]
        self._append_reasons, self._append_found = Counter(), None
        self._append_shared = ((), ())
        self._append_request = None

    def _begin_preflight(self, *, run, form=None):
        if self._owner.busy:  # a running result keeps its form
            self._notice("RSM is busy · try again once it is done")
            return
        form = self._current_form() if form is None else form
        if form is None:
            return
        self._owner.set_form(form)
        if self._owner.begin_preflight() is None:
            self._notice("RSM is busy · try again once it is done")
            return
        self._run_requested = run
        self._active_revision = self._form_revision
        self._status("Checking the inputs…")
        self._timer.start()
        self._sync_actions()

    def _start_run(self, form):
        prepared = self._owner.prepared
        if (self.run_bar.write_mode() == "Append" and prepared is not None and prepared.is_current(form)
                and prepared.output_current and Path(form.output_path).is_file()):
            # Stitch's Append: the output already holds this RSM; the next Run checks again
            self._prepared_fingerprint = None
            if self._job_form is not None:  # a queue skips it and goes on
                self._job_skipped += 1
                self._next_job()
                return
            self.reopen(form.output_path, completion_message=(
                f"Up to date · {Path(form.output_path).name} already gridded with these settings "
                "(Replace ⇄ grids again)"))
            return
        self._owner.set_form(form)
        if self._owner.begin_run() is None:  # a whole-run cause (the prepared request no longer current, a busy owner)
            self._prepared_fingerprint = None
            position = self._job_position()
            self._clear_jobs()
            self._notice("RSM could not start" + (f" (RSM {position})" if position else "") + ": Preview again")
            return
        self._run_requested = False
        self._active_revision = self._form_revision
        position = self._job_position()
        self._status("Gridding…" + (f" · RSM {position}" if position else ""))
        self._timer.start()
        self._sync_actions()

    def stop(self):
        if self._live_watcher.busy:
            self._live_watcher.stop()
            if self._resolving is not None:
                self._resolver.cancel(self._resolving[0])
            self._owner.cancel()
            self._sync_actions()
            return ActionAccepted("rsm-live-stop")
        self._stopping_preflight |= self._run_requested and self._owner.busy
        self._run_requested = False
        self._clear_jobs()  # Stop stops the queue: the RSM being gridded is cancelled, the rest never start
        if self._grouping_question is not None:
            self._grouping_question = None
            self.point_images.cancel_question()
            self._notice("RSM stopped")
        if self._resolving is not None and self._resolving[1] is not None:
            identity, _action, key = self._resolving
            self._resolver.cancel(identity)
            self._resolving = (identity, None, key)  # discard even a result returned just before Stop
            self._status("Stopping…")
            self._sync_actions()
        elif self._owner.cancel() or self._stopping_preflight:
            self._status("Stopping…")
        return ActionAccepted("rsm-stop")

    def retry(self):
        final = self._owner.finalization
        begin = (self._owner.begin_retry_cleanup if final is RSMOwnerFinalization.CLEANUP_PENDING
                 else self._owner.begin_retry_verification)
        if begin() is None:
            self._notice("No RSM retry is available")
            return
        self._status("Retrying the result's saving…" if final is RSMOwnerFinalization.CLEANUP_PENDING
                     else "Checking the saved result again…")
        self._timer.start()
        self._sync_actions()

    def _poll(self):
        waiting = False
        try:
            update = self._owner.poll()
            if update is not None:
                self._accept(update)
            self._poll_reader()
            self._poll_resolver()
            self._poll_metadata()
            self._live_watcher.pump()
            if self._settle_highlight:  # the gesture that made a result current left the highlight where it was
                self._settle_highlight = False
                if not self._closing and not self._overlaid and self._overlay_paths():
                    self._selection_changed()
            self._read_next_overlay()  # one waiting for a Run, a queue or a Preview to end
            waiting = self._reading is None and self._next_overlay_read() is not None
        except Exception as error:  # a failure here never keeps the timer running
            _LOG.exception("RSM page update failed")
            self._notice(f"RSM_VIEW_PRESENTATION_FAILED: {error}")
        if (not self._owner.busy and self._reading is None and self._resolving is None
                and self._metadata_reading is None and not waiting):
            self._timer.stop()
        self._sync_actions()

    def _accept(self, update):
        if type(update) is not RSMOwnerUpdate:
            raise TypeError("the RSM page requires an exact owner update")
        handoff = self._live_watcher.handoff
        if handoff is not None and self._accept_live(update, handoff):
            return
        if self._stopping_preflight and update.action is RSMOwnerAction.PREFLIGHT:
            if update.progress is None:
                self._stopping_preflight = False
                self._notice("RSM stopped")
            return
        if update.progress is not None:
            progress = update.progress
            self._status(_progress_text(progress.stage, progress.completed, progress.total))
            return
        if update.terminal_status is OperationTerminalStatus.FAILED:
            failure = update.failure_message or update.failure_type
            if (update.action in (RSMOwnerAction.RUN, RSMOwnerAction.PREFLIGHT) and self._job_form is not None
                    and not update.stale and self._active_revision == self._form_revision):
                # the queue's next RSM, on the same inputs (as a committed one continues it); a failed preflight
                # too, such as one scan unreadable on a share ("failed scans should be skipped")
                self._run_requested = False
                self._record_job_problem("Failed", failure)
                self._next_job()
            else:
                self._clear_jobs()
                self._notice(f"RSM {update.action.value} failed: {failure}")
            return
        if update.terminal_status is OperationTerminalStatus.CANCELLED:
            self._clear_jobs()
            self._notice("RSM stopped")
            return
        outcome = update.outcome
        if outcome.kind is RSMOwnerOutcomeKind.PREFLIGHT_READY:
            preflight = outcome.preflight
            current = self._job_form if self._job_form is not None else self._current_form(quiet=True)
            if update.stale or self._active_revision != self._form_revision or current is None \
                    or not preflight.is_current(current):
                self._run_requested = False
                self._clear_jobs()
                self._notice("Preview completed, but the inputs changed: Preview again")
                return
            self._prepared_fingerprint = preflight.form.fingerprint
            summary = preflight.summary
            self._note_data_range(summary.union_q_bounds)
            bound = preflight.request.plan.corrections
            saturation = None if bound is None else bound.saturation
            self._show_auto_ceiling(() if saturation is None else tuple(
                None if value is None else (value, "saturation") for value in saturation))
            lines = rsm_preflight_summary_lines(summary)
            if preflight.output_current:  # as Stitch's Preview says it
                lines.append(f"Output {Path(preflight.form.output_path).name}: already gridded with these "
                             "settings (Append skips it)")
            if self._job_form is not None:  # a queue: this RSM's lines under its own heading
                if self._job_folders is not None:  # RSM-APPEND-FAST-SKIP-1228: the settings listed RSMs compare with
                    from xrd_tools.analysis.rsm_append import (
                        rsm_append_file_revisions, rsm_append_settings, rsm_append_shared_files)
                    try:
                        provenance = preflight.request.provenance
                        shared = rsm_append_shared_files(preflight)
                        # The first fast turn verifies this snapshot against the exact receipts on the worker.
                        revisions = rsm_append_file_revisions(shared)
                        if None in revisions:  # a shared file that cannot be stat'ed: no fast turn (fails closed)
                            raise ValueError("a shared file cannot be read: " + ", ".join(
                                path for path, revision in zip(shared, revisions) if revision is None))
                        self._append_shared = (shared, revisions)
                        self._append_reference = rsm_append_settings(provenance)
                        self._append_request = preflight.request
                    except (ValueError, TypeError, AttributeError) as error:
                        _LOG.debug("[RSM-APPEND] no reference from this preflight: %s", error)
                        self._append_reference, self._append_shared = None, ((), ())
                        self._append_request = None
                self._job_warnings.update(dict.fromkeys(summary.detector_image_warnings))
                if not self._run_requested:  # a Run's RSM counts once saved
                    self._job_transmission.extend(rsm_transmission_members(preflight.request))
                self._job_lines.extend([f"RSM {self._job_position()} · {Path(current.output_path).name}",
                                        *lines, ""])
                if self._run_requested:
                    self._start_run(current)
                else:
                    self._next_job()
                return
            lines.extend(self._skipped_lines())
            self.preview_text.setPlainText("\n".join(lines))  # it names the geometry and its energies
            if self._run_requested:
                self._start_run(current)
            else:
                warned = len(summary.detector_image_warnings)
                self._status(f"Preview ready · {summary.total_selected_frames} frames" + (
                    f" · {warned} {'warning' if warned == 1 else 'warnings'} (Preview lists them)" if warned else "")
                    + (f" · {summary.transmission_sources}" if summary.transmission_sources else ""),
                    ready=True)
                self.preview_dialog.show()
            return
        self._run_requested = False
        if outcome.kind is RSMOwnerOutcomeKind.PREFLIGHT_REFUSED:
            if (self._job_form is not None and not _shared_refusal(outcome.refusal_code, self._job_form)
                    and not update.stale and self._active_revision == self._form_revision):
                # this RSM's own refusal (its output, its members, its UB): named and skipped, and the queue goes on
                self._record_job_problem("Refused", outcome.refusal_message or outcome.refusal_code)
                self._next_job()
                return
            position = self._job_position()
            self._clear_jobs()
            self._notice(f"Preview refused{f' (RSM {position})' if position else ''}: "
                         f"{outcome.refusal_message or outcome.refusal_code}")
            return
        if outcome.kind is RSMOwnerOutcomeKind.CLEANUP_PENDING:
            self._clear_jobs()
            self._notice((outcome.finalization_message or "Saving needs a retry") + " · Retry (no regridding)")
            return
        if outcome.kind is RSMOwnerOutcomeKind.VERIFICATION_PENDING:
            self._clear_jobs()
            self._notice("Saved; its check needs a retry · Retry")
            return
        result = outcome.result
        if outcome.kind is not RSMOwnerOutcomeKind.RESULT or result is None:
            raise RuntimeError("RSM owner returned an invalid outcome")
        terminal = result.terminal
        if terminal.disposition is ModuleDisposition.COMMITTED:
            if type(result) is not RSMOperationResultV2 or result.payload is None:
                raise ValueError("the RSM page shows only a strict committed payload")
            target = str(result.request.module.output.target)
            current = not update.stale and self._active_revision == self._form_revision
            self._add_result(target, result.payload, show=current)
            queued = self._job_form is not None
            position = self._job_position()
            sources = transmission_phrase(rsm_transmission_members(result.request))
            if queued and current:  # the queue's next RSM, on the same inputs
                self._job_transmission.extend(rsm_transmission_members(result.request))
                self._status(f"Saved {Path(target).name} · RSM {position}", ready=True)
                self._edited()  # the next Run checks again: in Append it finds this output up to date
                self._next_job()
                return
            self._clear_jobs()
            self._edited()  # the next Run checks again: in Append it finds this output up to date
            if current:
                self._status(f"Saved {Path(target).name}" + (f" · {sources}" if sources else ""), ready=True)
            else:
                self._notice(f"Saved {Path(target).name}, but the inputs changed: listed, not shown")
            return
        if terminal.disposition is ModuleDisposition.CANCELLED:
            self._clear_jobs()
            self._notice("RSM stopped" + (f" · {terminal.diagnostic}" if terminal.diagnostic else ""))
        elif (self._job_form is not None and not update.stale and self._active_revision == self._form_revision
                and (terminal.disposition is ModuleDisposition.FAILED or (
                    terminal.disposition is ModuleDisposition.REFUSED and not _shared_refusal(terminal.code, self._job_form)))):
            # the queue's next RSM, on the same inputs (as a committed one continues it): a failed RSM, or one its
            # own run refused (its output's Replace, its slot's lease), named and skipped
            self._record_job_problem(
                "Failed" if terminal.disposition is ModuleDisposition.FAILED else "Refused",
                terminal.code + (f": {terminal.diagnostic}" if terminal.diagnostic else ""),
                name=Path(result.request.module.output.target).name)
            self._next_job()
        else:  # "CODE: reason", as Stitch's and both pages' preflight messages (D5)
            self._clear_jobs()
            self._notice(f"RSM {terminal.disposition.value}: {terminal.code}"
                         + (f": {terminal.diagnostic}" if terminal.diagnostic else ""))

    # ── results ──
    @property
    def results(self):
        """The Data Browser's Results list, Int's own widget. The rows read it and choose in it as a user
        does; the page fills it only through ``reconcile_results``."""
        return self.browser.scans

    def _browser_command(self, command):
        if command.kind is ShellCommandKind.LAUNCH_EXTERNAL_VIEWER:  # a double-click, refused in words while busy
            from xdart.gui.tabs.scattering.external_tools import ExternalToolLaunchStatus, open_browsed_nexus
            identity = self._owner.current_identity
            receipt = open_browsed_nexus(self, command, writing=self._live_watcher.busy or (
                identity is not None and identity.request.action in {
                    RSMOwnerAction.RUN, RSMOwnerAction.RETRY_CLEANUP, RSMOwnerAction.RETRY_VERIFICATION}))
            self._notice(receipt.diagnostic, ready=receipt.status is ExternalToolLaunchStatus.ACCEPTED)
            if receipt.status is not ExternalToolLaunchStatus.ACCEPTED:
                self.browser.show_refusal("NeXpy did not open", receipt.diagnostic)
            return
        if self._live_watcher.busy:
            return
        if command.kind is ShellCommandKind.SELECT_SCAN and command.path == ("directory",):
            self._result_browser.set_directory(command.value)
        elif command.kind is ShellCommandKind.REFRESH_BROWSER:
            self._result_browser.refresh()
        elif command.kind is ShellCommandKind.SET_DATE_SORT:
            self._result_browser.set_date_sorted(command.value)
        elif command.kind is ShellCommandKind.MENU and command.value == "File:Open Folder":
            self._result_browser.request()
        elif command.kind is ShellCommandKind.SELECT_RESULT:
            self._overlay_skipped.clear()
            if command.value is not None and command.value == self.browser.current_result():
                self._result_selected(command.value)
        elif command.kind is ShellCommandKind.SELECT_RESULTS:
            self._overlay_skipped.clear()
            self._selection_changed()
        elif command.kind is ShellCommandKind.OPEN_RESULT or (
                command.kind is ShellCommandKind.MENU and command.value == "File:Open result…"):
            self.open_result()
        elif command.kind is ShellCommandKind.MENU and command.value == "File:Integration workspace":
            self.toolRequested.emit(str(SCATTERING_PAGE_KEY))
        elif command.kind is ShellCommandKind.SHOW_METADATA:
            self._show_metadata()

    def _catalog_changed(self):
        prior = self._overlay_paths()
        self._publish_results()
        if (current := self._overlay_paths()) != prior:
            if set(current) != set(prior):
                self._overlay_skipped.clear()
            self._selection_changed()

    def _publish_results(self):
        self.browser.directory_label.set_path(self._result_browser.directory or "")
        self.browser.reconcile_results(self._result_browser.entries(self._listed), self._requested)

    def _show_metadata(self):
        from xdart.gui.tabs.scattering.analysis_mount import MetadataResultDialog, open_metadata_plot
        if self.active() or self._closing:
            return
        payload = self._results.get(self._shown_path)
        try:
            source = payload if payload is not None else self._source_spec_for_tools()
        except (OSError, TypeError, ValueError) as error:
            self._notice(f"Metadata unavailable: {error}")
            return
        if source is None:
            self._notice("Select an RSM result or source scan to inspect its metadata")
            return
        if self._metadata_dialog is not None:
            self._metadata_dialog.close()
        dialog = MetadataResultDialog(self)
        dialog.resize(760, 450)
        dialog.status.setToolTip("Full experimental columns read from the original source. Missing or changed "
                                "originals are reported as unavailable.")
        dialog.plotRequested.connect(lambda item: open_metadata_plot(self, item))
        dialog.finished.connect(lambda _result: self._metadata_closed(dialog))
        self._metadata_dialog = dialog
        dialog.status.setText("Loading experimental metadata…")
        identity = self._metadata_reader.begin((source, self._value("project_root")))
        self._metadata_reading = (identity, self._shown_path, payload, self._form_revision, dialog)
        dialog.show()
        self._timer.start()
        self._sync_actions()

    def _metadata_closed(self, dialog):
        if self._metadata_dialog is dialog:
            self._metadata_dialog = None
            if self._metadata_reading is not None:
                self._metadata_reader.cancel(self._metadata_reading[0])

    def _poll_metadata(self):
        if self._metadata_reading is None:
            return
        identity, path, payload, revision, dialog = self._metadata_reading
        update = self._metadata_reader.poll(identity)
        if update is None or update.terminal is None:
            return
        self._metadata_reading = None
        if self._closing or self._metadata_dialog is not dialog:
            return
        current = (path == self._shown_path and self._results.get(path) is payload) if payload is not None else (
            self._form_revision == revision and self._shown_path is None)
        if not current:
            dialog.status.setText("Selection changed; close and reopen Metadata")
            return
        terminal = update.terminal
        if terminal.status is OperationTerminalStatus.RETURNED:
            from xdart.gui.tabs.scattering.analysis_mount import MetadataSource
            dialog.adopt_sources(tuple(MetadataSource(item.source_label, item.table,
                item.selected_labels, item.row_labels) for item in terminal.payload))
        else:
            dialog.status.setText(terminal.failure_message or "Metadata read stopped")

    def open_result(self):
        if self._live_watcher.busy:
            return
        from xdart.gui.widgets import file_dialogs as dialogs
        picks = dialogs.browse(self, "Open RSM result", file_filter=dialogs.NEXUS_FILTER,
                               current=str(self._value("output_path") or ""),
                               fallback=str(self._value("project_root") or ""))
        if picks:
            self._result_browser.set_directory(str(Path(picks[0]).absolute().parent))
            self.reopen(picks[0])

    def reopen(self, path, *, completion_message=""):
        """Read a saved RSM record on the shared single-worker reader, then show it."""
        if self._live_watcher.busy:
            return False
        identity = self._reader.begin(str(path))
        if identity is None:
            self._notice("A result is still being read")
            return False
        self._reading = (identity, str(path), completion_message)
        self._requested = str(path)
        self._status(f"Reading {Path(path).name}…")
        self._timer.start()
        self._sync_actions()
        return True

    def _poll_reader(self):
        if self._reading is None:
            return
        identity, path, message = self._reading
        update = self._reader.poll(identity)
        if update is None or update.terminal is None:
            return
        self._reading = None
        terminal = update.terminal
        if terminal.status is OperationTerminalStatus.RETURNED and terminal.payload is not None:
            # kept either way; shown only if it is still the result asked for (Codex's stage-1 review F4)
            shown = path == self._requested
            self._add_result(path, terminal.payload, show=shown)
            if shown:
                self._status(message or f"Opened {Path(path).name}", ready=True)
            else:
                self._show_readiness()
                if path in self._overlay_paths():
                    if self._results.get(path) is None:  # read, but past the allowance: not read again
                        self._overlay_skipped[path] = "past the 1 GiB Overlay allowance"
                    if self._live_volume is None:
                        self._redraw()  # an Overlay's result, back from its file, joins
        elif terminal.status is OperationTerminalStatus.FAILED:
            self._overlay_skipped[path] = "could not be read"
            self._notice(f"Could not open {Path(path).name}: {terminal.failure_message or terminal.failure_type}")
        if not (terminal.status is OperationTerminalStatus.RETURNED and terminal.payload is not None):
            self._overlay_skipped.setdefault(path, "not read")
            if path in self._overlay_paths() and self._live_volume is None and not self._closing:
                self._redraw()  # an Overlay's read that did not return: said, not left "being read"
        # The selection moved on while this was read: the result now asked for is read next, after a failed
        # read as well (Codex's stage-2 review S2-F1). Never the same failed record again, never while closing.
        latest = self._requested
        if (latest is not None and latest != path and not self._closing
                and latest not in self._overlay_skipped
                and self._results.get(latest) is None and latest == self.browser.current_result()):
            self.reopen(latest)
        self._read_next_overlay()

    def _add_result(self, path, payload, *, show=True):
        """List a result and keep its payload; the oldest beyond the newest few are read again when shown
        (the one asked to be shown stays: a late read kept beside it does not push it out)."""
        if show:
            self._requested = path
        # the background's own result admitted again (a Replace, or read back once no longer resident) keeps the
        # display background: it holds its own payload, and every result shown is drawn minus it
        # (LIVE-1218-VIEWER2D-BG; his words: "In fact this should work in all modes, int 1d, stitch, RSM")
        self._results[path] = payload
        self._viewers.pop(path, None)  # a result admitted again (Replace, a read back) is drawn from itself
        self._results.move_to_end(path)
        self._trim_results()
        if path not in self._listed:
            self._listed.append(path)
        self._result_browser.follow_result(path)
        self._publish_results()
        if show:
            self._show(path, payload)

    def _trim_results(self):
        resident = [key for key, value in self._results.items() if value is not None]
        if len(resident) <= _RESIDENT_RESULTS:
            return
        overlays = self._overlay_kept()
        kept = {self._requested, self._shown_path, *overlays}
        candidates = [key for key in resident if key not in kept]
        # Overlay pins have their own byte allowance. Keep the ordinary recent results alongside them.
        recent = candidates if overlays else resident
        excess = max(0, len(recent) - _RESIDENT_RESULTS)
        for key in candidates[:excess]:
            self._results[key] = None
            self._viewers.pop(key, None)

    def _result_selected(self, path):
        if self._live_watcher.busy:
            return
        self._requested = path
        payload = self._results.get(path)
        if payload is None:
            if self._reading is None:  # else it is read once the read in flight returns (_poll_reader)
                self.reopen(path)
            return
        left = self._leaving = self._shown_path
        try:
            self._show(path, payload)
        except Exception as error:  # the prior six stay
            _LOG.exception("RSM result presentation failed")
            self._notice(f"RSM_VIEW_PRESENTATION_FAILED: {error}")
        finally:
            self._leaving = None
        if self._plot_mode != "Overlay" and left != path and self.browser.selected_results() == (left,):
            self._settle_highlight = True
            self._timer.start()

    def _selection_changed(self):
        """The Results list's selection changed (Int's native gestures, Select All): the highlighted results are drawn
        over the shown one, in Single as in Overlay (RSM-SELECTION-PARITY-1230, the maintainer's "selecting multiple
        results in single mode using modifier keys should work like overlay"). Single redraws only to add or drop them,
        so a plain click or an arrow draws its result once, as before."""
        if self._live_volume is None:
            self._trim_results()
            if self._plot_mode == "Overlay" or self._overlaid or self._overlay_paths():
                self._redraw()
            self._read_next_overlay()

    def _overlay_paths(self, shown=None):
        """The other selected results drawn over the shown one (``shown``, else the result shown now), in the Results
        list's order: an Overlay's, and Single's highlighted results (RSM-SELECTION-PARITY-1230). Qt moves a plain
        click's or an arrow's current result and highlight one signal apart, so in Single a highlight on one result
        alone that is the current result (an arrow: the highlight first) or the result being left (a click: the
        current result first) is that gesture's, and neither result is read, kept or sliced to be drawn over the
        other."""
        shown = self._shown_path if shown is None else shown
        selected = self.browser.selected_results()
        if (self._plot_mode != "Overlay" and len(selected) == 1
                and selected[0] in {self.browser.current_result(), self._leaving}):
            return ()
        selected = set(selected)
        return tuple(path for path in self.browser.listed_results() if path in selected and path != shown)

    def _result_bytes(self, path):
        """A resident result's viewer-value bytes (its viewer values built, as an Overlay draws them)."""
        payload = self._results.get(path)
        return 0 if payload is None else int(self._viewer(path, payload)[1].intensity.nbytes)

    def _overlay_kept(self, shown=None):
        """The selected results kept in memory to be drawn over the shown one: in the Results list's order, those
        within the Overlay allowance; the first past it ends them."""
        kept, used = [], 0
        for path in self._overlay_paths(shown):
            if self._results.get(path) is None:
                continue
            used += self._result_bytes(path)
            if used > _OVERLAY_BYTES:
                break
            kept.append(path)
        return kept

    def _next_overlay_read(self, shown=None):
        """The selected result an Overlay reads next, or None: the first not in memory in the Results list's order,
        within the Overlay's allowance, and not skipped (its read did not return it, or it did not fit once read)
        until the selection changes. None during Live: its own result, shown when it ends, reads the rest."""
        if self._closing or self._live_volume is not None or self._live_watcher.busy:
            return None
        used = 0
        for path in self._overlay_paths(shown):
            if path in self._overlay_skipped:
                continue
            if self._results.get(path) is None:
                return path if used < _OVERLAY_BYTES else None
            used += self._result_bytes(path)
            if used > _OVERLAY_BYTES:
                return None
        return None

    def _read_next_overlay(self, shown=None):
        """Read the next result an Overlay is waiting for (``_next_overlay_read``), one at a time on the shared
        reader and only while the page is otherwise idle (``active``: never during a Run, a queue between its RSMs,
        Live, a finalization or a tool's computation). While the page is busy the page's timer keeps polling, so
        the read starts once it is idle, with no gesture."""
        missing = None if self._reading is not None else self._next_overlay_read(shown)
        if missing is None:
            return
        if self.active():
            self._timer.start()  # _poll calls this again each tick until the page is idle
            return
        identity = self._reader.begin(str(missing))
        if identity is None:  # the reader refused it: said and not retried; the next tick tries the next one
            self._overlay_skipped.setdefault(str(missing), "not read")
            if shown is None:
                self._redraw()
            self._timer.start()
            return
        self._reading = (identity, str(missing), "")
        self._status(f"Reading {Path(missing).name} for the Overlay…")
        self._timer.start()
        self._sync_actions()

    def _overlay_curves(self, values, bounds, shown):
        """The other highlighted results' 1-D products at the display ranges of ``shown`` (the result drawn, whose
        values are ``values``), and what is left out, in Overlay and in Single alike (``_overlay_paths``)."""
        curves, left, used, keys = [], [], 0, set()
        reading = None if self._reading is None else self._reading[1]
        for path in self._overlay_paths(shown):
            name = Path(path).name
            payload = self._results.get(path)
            if payload is None:
                left.append(f"{name} (being read)" if path == reading else
                            f"{name} ({self._overlay_skipped[path]})" if path in self._overlay_skipped else
                            f"{name} (past the 1 GiB Overlay allowance)" if used >= _OVERLAY_BYTES else
                            f"{name} (waiting to be read)")
                continue
            _payload, other, _model = self._viewer(path, payload)
            # Charge resident selections in the same order as retention and the reader, including other frames.
            used += int(other.intensity.nbytes)
            if other.coordinate_frame is not values.coordinate_frame:
                left.append(f"{name} (in another coordinate frame, {other.coordinate_frame.display_name})")
                continue
            if used > _OVERLAY_BYTES:
                left.append(f"{name} (past the 1 GiB Overlay allowance)")
                continue
            key = (path, bounds)
            keys.add(key)
            cached = self._overlay_traces.get(key)
            products = cached[1] if cached is not None and cached[0] is other else None
            if products is None:
                try:  # its own model, so its view keeps its own ranges; only the three 1-D products are kept
                    products = tuple(product for product in
                                     RSMViewerModel().snapshot(other, coordinate_ranges=bounds).products
                                     if product.panel_key.role is PanelRole.PROJ_1D)
                except RSMViewerRefused as error:
                    left.append(f"{name} (outside the display ranges)" if error.code == "RSM_VIEW_RANGE_EMPTY"
                                else f"{name} ({error.code})")
                    continue
                self._overlay_traces[key] = (other, products)
            curves.append((name, products))
        for key in [key for key in self._overlay_traces if key not in keys]:
            del self._overlay_traces[key]
        self._overlaid = bool(curves or left)
        return tuple(curves), (f"Not overlaid: {'; '.join(left)}" if left else "")

    @property
    def plot_mode(self):
        """Int's plot mode the six panels are drawn in: "Single" or "Overlay"."""
        return self._plot_mode

    @property
    def shown(self):
        """The result drawn now: (its viewer values, the viewer-model snapshot drawn), or None."""
        return self._shown

    def _show_empty_view(self):
        self.view.cancel_follow()
        self.view.reconcile_keyed(replace(rsm_empty_projection(_FRAMES[self._value("coordinates")]),
                                         color_map=self._color_map, log_scale=self._log_scale,
                                         share_axis=self._share_axis, plot_modes=RSM_PLOT_MODES,
                                         plot_mode=self._plot_mode))
        self.view.set_coordinate_ranges((), ())

    def _viewer(self, path, payload):
        """The result's viewer values and model, built once while it stays resident."""
        viewer = self._viewers.get(path)
        if viewer is None or viewer[0] is not payload:  # a new result under the same path is built again
            values = make_rsm_viewer_values(payload)
            model = RSMViewerModel()
            model.snapshot(values, projection=self._mean_maps)
            viewer = self._viewers[path] = (payload, values, model)
        return viewer

    def _show(self, path, payload):
        self._live_volume = None
        self._read_next_overlay(path)
        _payload, values, model = self._viewer(path, payload)
        self._draw(values, model.current_snapshot, path)
        self._shown_path = path
        self._trim_results()
        self._follow_tools()

    def _present_live_preview(self, preview):
        from xrd_tools.session.rsm_viewer_model import make_rsm_preview_viewer_values

        values = make_rsm_preview_viewer_values(preview.product)
        model = RSMViewerModel()
        snapshot = model.snapshot(values, projection=self._mean_maps)
        title = f"Provisional · scan {preview.points[-1][0]}"
        self._live_volume = values, model, title
        self._draw(values, snapshot, title, provisional=True)

    def _restore_live_result(self, path):
        self._live_volume = None
        path = path or self._shown_path
        payload = self._results.get(path)
        if payload is None:
            self._shown = None
            self._show_empty_view()
        else:
            self._requested = path
            self._publish_results()
            self._show(path, payload)

    def _draw(self, values, snapshot, path=None, *, provisional=False):
        path = self._shown_path if path is None else path
        axes = tuple(axis for _, axis in values.axes)
        bounds = tuple((float(axis[pair[0]]), float(axis[pair[1]-1]))
                       for axis, pair in zip(axes, snapshot.state.ranges, strict=True)) if snapshot.state.ranges else None
        # an Overlay: the other selected results' 1-D curves at these display ranges (Live's map shows alone)
        overlays, left = ((), "") if provisional else self._overlay_curves(values, bounds, path)
        state = rsm_keyed_projection(
            values, snapshot, color_map=self._color_map, log_scale=self._log_scale,
            title=Path(path).name if path else "", background_enabled=not provisional, share_axis=self._share_axis,
            plot_modes=RSM_PLOT_MODES, plot_mode=self._plot_mode, overlays=overlays,
            name=Path(path).name if path else "")
        if left:
            state = replace(state, status=f"{state.status} · {left}")
        source = None if provisional else self._background.keyed_source()
        background = name = overlay_background = None
        if source is not None:
            background_path, background_payload, background_values, model = source
            name = f"the background {Path(background_path).name}"
            if background_path == path and background_payload is self._results.get(path):
                name += " (this result: every panel is zero)"
            background = self._background_panels(background_values, model, snapshot)
            if overlays and bounds is not None:
                overlay_background = self._overlay_background(background_values, bounds)
        state = apply_keyed_presentation_background(state, background, name or "", overlay_background=overlay_background)
        self.view.expect_display_background(self._background.active_key)
        if self._shown is None or self._shown[0] is not values:
            self.view.cancel_follow()  # a zoom of the result drawn before never sets this one's ranges (review 1 A)
        self.view.reconcile_keyed(state)
        self.view.set_coordinate_ranges(axes, values.coordinate_frame.axis_symbols, bounds)
        self._shown = (values, snapshot)
        if not provisional:  # a Live preview is no result a region window fits
            for name in ("fit2d", "fit3d"):
                window = self._tool_windows.get(name)
                if window is not None and window.isVisible():
                    self._send_main_view(window, path, values, snapshot)

    def _send_main_view(self, window, path, values, snapshot):
        """A region window's Main view (NEXT-1212-RSM-FITTING item 5): the box this draw shows, as its bin centres
        (the whole axis when uncropped), its three slice indices and its map mode, the drawn state's (Mean over range,
        or a plane, as a slice step draws one; RSM-FIT-WINDOWS-UI-1229 E2), bound to the result drawn."""
        if not path:
            return
        ranges = snapshot.state.ranges or tuple((0, len(axis)) for _name, axis in values.axes)
        box = tuple((name, (float(axis[first]), float(axis[stop - 1])))
                    for (name, axis), (first, stop) in zip(values.axes, ranges, strict=True))
        try:
            window.set_main_view(box, indices=tuple(int(index) for index in snapshot.state.axis_indices), result=path,
                                 mean=bool(snapshot.state.projection))
        except Exception as error:  # the page's own six stay drawn
            _LOG.exception("RSM region window Main view failed")
            self._notice(f"RSM_TOOL_PRESENTATION_FAILED: {error}")

    def _display_ranges_changed(self, bounds):
        viewer = self._viewers.get(self._shown_path)
        if viewer is None:
            return
        _, values, model = viewer
        self.view.cancel_follow()  # a typed range or a slider replaces a pending Follow view zoom (review 1 A)
        try:
            prior = model.current_snapshot.state
            snapshot = model.snapshot(values, projection=self._mean_maps, coordinate_ranges=bounds,
                h_index=prior.h_index, k_index=prior.k_index, l_index=prior.l_index)
            self._draw(values, snapshot)
        except Exception as error:
            self._notice(f"Display range refused: {error}")
            self._draw(values, model.current_snapshot)
            return
        if not self._share_axis:  # linked, the curves already follow the maps' redraw
            self._curves_follow_ranges(values, prior, snapshot.state)

    def _curves_follow_ranges(self, values, prior, state):
        """Share Axis off, a typed range or a slider still brings its coordinate's curve to the bins it sets (review
        1 B): that curve's x follows its data again, a program's view change that Follow view never reads."""
        whole = tuple((0, size) for size in values.shape)
        before, after = prior.ranges or whole, state.ranges or whole
        for key, coordinates in rsm_panel_coordinates(values.coordinate_frame).items():
            if key.role is PanelRole.PROJ_1D and before[coordinates[0]] != after[coordinates[0]]:
                self.view.follow_keyed_trace_data(key)

    def _view_followed(self, key, spans):
        """Follow view (RSM-RANGES-FROM-VIEW-1229): a settled zoom or pan of a map sets its two coordinates' ranges,
        of a curve its one, to the bins whose centres it shows (an axis showing none keeps its range); View all
        (``spans`` None) sets them to the whole axes; the other coordinates keep theirs. It reads the result drawn,
        keeping its Mean over range or Single plane and its indices (review 1 B; the indices clamp into the new
        ranges as a typed range clamps them). Unchanged bins redraw nothing; else one redraw, which also moves the
        visible region windows' Main view. A Live preview or an empty view sets nothing."""
        viewer = self._viewers.get(self._shown_path) if self._shown_path else None
        if self._live_volume is not None or viewer is None or self._shown is None or self._shown[0] is not viewer[1]:
            return
        _payload, values, model = viewer
        state = self._shown[1].state
        coordinates = rsm_panel_coordinates(values.coordinate_frame).get(key)
        if coordinates is None or (spans is not None and len(spans) != len(coordinates)):
            return
        axes = tuple(np.asarray(axis, dtype=float) for _name, axis in values.axes)
        drawn = tuple(state.ranges) if state.ranges else tuple((0, size) for size in values.shape)
        ranges = list(drawn)
        for place, normal in enumerate(coordinates):
            axis = axes[normal]
            if spans is None:
                ranges[normal] = (0, axis.size)
                continue
            low, high = sorted(float(bound) for bound in spans[place])
            first, stop = int(np.searchsorted(axis, low)), int(np.searchsorted(axis, high, side="right"))
            if first < stop:
                ranges[normal] = (first, stop)
        if tuple(ranges) == drawn:
            return
        bounds = tuple((float(axis[first]), float(axis[stop - 1]))
                       for axis, (first, stop) in zip(axes, ranges, strict=True))
        try:
            snapshot = model.snapshot(values, projection=state.projection, coordinate_ranges=bounds,
                h_index=state.h_index, k_index=state.k_index, l_index=state.l_index)
            self._draw(values, snapshot)
        except Exception as error:
            self._notice(f"Display range refused: {error}")
            self._draw(values, model.current_snapshot)

    def _accept_map_choice(self):
        self._mean_maps = self._map_choice.currentText() == "Mean over range"
        bounds = self.view.coordinate_range_bounds
        if bounds:
            self._display_ranges_changed(bounds)

    def _background_panels(self, values, model, snapshot):
        """The background's panels at the indices ``snapshot`` draws, from its own viewer model (the same
        projection authority as the result shown, so a result against itself draws zeros); None when its grid
        cannot take those indices (``apply_keyed_presentation_background`` then says why)."""
        indices = snapshot.state.axis_indices
        if any(index >= size for index, size in zip(indices, values.shape, strict=True)):
            return rsm_keyed_projection(values, model.current_snapshot)  # another grid: refused, not sliced
        ranges = snapshot.state.ranges
        if ranges and any(stop > size for (_first, stop), size in zip(ranges, values.shape, strict=True)):
            return rsm_keyed_projection(values, model.current_snapshot)
        bounds = tuple((float(axis[first]), float(axis[stop-1]))
                       for (_, axis), (first, stop) in zip(values.axes, ranges, strict=True)) if ranges else None
        return rsm_keyed_projection(values, model.snapshot(values, h_index=indices[0], k_index=indices[1],
            l_index=indices[2], projection=snapshot.state.projection, coordinate_ranges=bounds))

    def _overlay_background(self, values, bounds):
        """Project the background at the physical crop used for the other selected results' traces."""
        try:
            snapshot = RSMViewerModel().snapshot(values, coordinate_ranges=bounds)
        except RSMViewerRefused as error:
            if error.code == "RSM_VIEW_RANGE_EMPTY":
                return ()
            raise
        return tuple(panel for panel in rsm_keyed_projection(values, snapshot).panels
                     if panel.key.role is PanelRole.PROJ_1D)

    def _toggle_background(self):
        """Int's Set BG and Clear BG, display only, for the six panels: Set BG takes the result shown as the
        background, and every result shown is then drawn minus it, panel by panel (each slice minus the
        background's at the same index); one on another grid is drawn as it is, and says why. Clear BG drops
        it; so does the page closing. The background's own result admitted again keeps it."""
        if self._background.phase not in {"EMPTY", "RELEASED"}:
            self._release_background()
            self._redraw()
            return
        path = self._shown_path
        viewer = self._viewers.get(path) if path else None
        if viewer is None:
            self._notice("Show a result first: Set BG takes the result shown as the background")
            return
        payload, values, _model = viewer
        model = RSMViewerModel()  # the background's own, so the result's cache can drop it without loss
        model.snapshot(values)
        self._background_revision += 1
        key = ("rsm-background", self._background_revision, "keyed", path, id(payload))
        if not self._background.activate_keyed(
                (path, payload, values, model), stamp=OperationContextStamp(self._form_revision),
                active_key=key, nbytes=int(values.intensity.nbytes)):
            self._notice("The background exceeds its 512 MiB display allowance")
            return
        self._redraw()

    def _release_background(self):
        """Drop the display background: the view lets go of what it drew with it, then its owner."""
        key = self._background.active_key
        receipt = None if key is None else self.view.release_display_background(key)
        self._background.release(receipt)

    def _redraw(self):
        if self._live_volume is not None:
            values, model, title = self._live_volume
            self._draw(values, model.current_snapshot, title, provisional=True)
            return
        shown = self.shown
        if shown is not None:
            self._draw(*shown)

    def _view_command(self, command):
        """Int's view's commands for the RSM drawn: its colour map, Log and Share Axis (as Int's bars set them),
        a slice stepped along its normal, and Int's plot mode and Clear (RSM-STITCH-OVERLAY-1228)."""
        kind = command.kind
        if self._live_volume is not None and kind in {ShellCommandKind.PAGE_TOOL, ShellCommandKind.SET_BACKGROUND}:
            return
        if kind is ShellCommandKind.SET_PLOT_MODE:
            self._set_plot_mode(str(command.value))
        elif kind is ShellCommandKind.CLEAR_1D:
            # Int's Clear (FIT-ALL-SELECTION-1230, the maintainer's "shown stays"): the highlight empties and the other
            # curves go; the shown result stays current and drawn, and a read still in flight is not shown when it
            # lands (Codex's review 1, finding 2)
            self._requested = self._shown_path
            self._overlay_skipped.clear()
            self.browser.clear_result_highlight(self._shown_path)
            self._trim_results()
            self._redraw()
        elif kind is ShellCommandKind.SET_COLOR_MAP:
            self._color_map = str(command.value)
            self._redraw()
        elif kind is ShellCommandKind.SET_LOG_SCALE:
            self._log_scale = bool(command.value)
            self._redraw()
        elif kind is ShellCommandKind.SET_SHARE_AXIS:
            self._share_axis = bool(command.value)
            self._redraw()
        elif kind is ShellCommandKind.SET_PANEL_INDEX:
            self._step_slice(command.path[0] if command.path else "", command.value)
        elif kind is ShellCommandKind.PAGE_TOOL:
            self._page_tool(str(command.value))
        elif kind is ShellCommandKind.SET_BACKGROUND:
            self._toggle_background()

    def _set_plot_mode(self, mode):
        """Int's plot mode, as Stitch sets it: Overlay visits add to the selection; Single keeps only the result
        shown."""
        if mode not in RSM_PLOT_MODES or mode == self._plot_mode:
            return
        self._plot_mode = mode
        self.browser.set_result_plot_mode(mode)
        if mode == "Single":
            self.browser.set_current_result(self._shown_path, keep_selection=False)
            self._trim_results()
        if self.shown is None and self._live_volume is None:
            self._show_empty_view()
        else:
            self._redraw()
        self._read_next_overlay()

    def _capture_run_workflow(self):
        from xrd_tools.analysis.rsm_values import bind_rsm_form_assets
        from xrd_tools.notebooks.workflow import WorkflowRecipe
        from xrd_tools.notebooks.operation_replay import capture_rsm_forms
        self._commit_typing()
        self._calibration_for_capture()
        if refused := self._refused_groups():
            place, _group, reason = refused[0]
            raise ValueError(f"RSM {place + 1} cannot be exported: {reason}. Preview again after fixing the Source.")
        if (self._groups is not None and self._groups[0] == self._group_key() and self._unverified_listed_groups):
            raise ValueError("Preview the Source before exporting: Append did not verify every listed RSM.")
        forms = self.build_forms()
        first = bind_rsm_form_assets(self._with_calibration_expectations(forms[0]))
        bound = (first, *(replace(form, expected_calibration_assets=first.expected_calibration_assets,
                                 expected_mask_sha256=first.expected_mask_sha256) for form in forms[1:]))
        return WorkflowRecipe("rsm", capture_rsm_forms(bound))

    def _page_tool(self, name):
        """Mount a shared non-modal analysis window on the admitted result shown."""
        if name == "export-run":
            self._workflow_export.choose()
            return
        from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
        from xdart.gui.analysis.region_fit_window import RegionFitWindow
        factory = {"3d": RSMVolumeWindow, "custom": RSMCustomSliceWindow,
                   "lineout": RSMLineoutWindow,
                   "fit2d": lambda parent: RegionFitWindow(parent, ndim=2),
                   "fit3d": lambda parent: RegionFitWindow(parent, ndim=3)}.get(name)
        if factory is None:
            _LOG.info("RSM page tool %r pressed; its window is not built yet", name)
            return
        if self._shown_path is None or self._viewers.get(self._shown_path) is None:
            self._notice("Show a result first: analysis uses the recorded result shown")
            return
        window = self._tool_windows.get(name)
        if window is None:
            window = self._tool_windows[name] = factory(self)
            if name in {"lineout", "fit2d", "fit3d"}:
                window.use_typed_store(self._typed_store)
            if name == "fit3d":  # its 3D Viewer shows a fitted result the page holds from that buffer (D)
                window.use_payloads(self._results.get)
        self._configure_batch(name, window, self._value("project_root"))
        window.show()
        window.raise_()
        window.activateWindow()
        self._follow_tools()

    def _follow_tools(self):
        """Keep each open tool window on the result shown."""
        viewer = self._viewers.get(self._shown_path) if self._shown_path else None
        if viewer is None:
            return
        for name, window in self._tool_windows.items():
            if window.isVisible():
                try:
                    self._configure_batch(name, window, self._value("project_root"))
                    if name in {"fit2d", "fit3d"}:
                        # before the result: a window on Main view opens it at the page's box, read once
                        self._send_main_view(window, self._shown_path, viewer[1], viewer[2].current_snapshot)
                    native = name in {"lineout", "fit2d", "fit3d"}
                    window.show_result(self._shown_path if native else Path(self._shown_path).name,
                                       viewer[0] if native else viewer[1])
                except Exception as error:  # the page's own six stay drawn
                    _LOG.exception("RSM tool window presentation failed")
                    self._notice(f"RSM_TOOL_PRESENTATION_FAILED: {error}")

    def _fit_targets(self, selection):
        """Cheap native lineout descriptors; hydration and metadata reads stay on the fit worker."""
        from xrd_tools.analysis.fit_sources import rsm_lineout_snapshot
        selected = dict(selection)
        return self._result_targets(selection, "rsm_lineout", selection[:3], lambda payload, key: rsm_lineout_snapshot(
            payload, key, axis=selected["axis"], centre=selected["centre"], width=selected["width"]))

    def _region_targets(self, selection):
        """Cheap native region descriptors for a region window's Fit all (NEXT-1212-RSM-FITTING item 10): each listed
        result at the window's box, a plane by its normal's coordinate (each grid takes its own nearest plane), a mean
        map over the same normal range by coordinate (RSM-FIT-WINDOWS-UI-1229 E6)."""
        from xrd_tools.analysis.fit_sources import rsm_region_snapshot
        selected = dict(selection)
        return self._result_targets(selection, "rsm_region", selection, lambda payload, key: rsm_region_snapshot(
            payload, key, bounds=selected["bounds"], plane=selected.get("plane"), coordinate=selected.get("coordinate"),
            mean=bool(selected.get("mean"))))

    def _configure_batch(self, name, window, source_root):
        """A lineout or region window's Fit all: its results, its notebooks' Project and its words, which follow the
        highlight and the list (FIT-ALL-SELECTION-1230). Other tool windows have none."""
        if name in {"lineout", "fit2d", "fit3d"}:
            window.configure_batch(self._fit_targets if name == "lineout" else self._region_targets,
                                   source_root=source_root, words=lambda: self._fit_words(name))

    def _fit_words(self, name):
        """Fit all's words in the lineout and region windows: what it will fit, and the window's own sentence."""
        from xdart.gui.analysis.fit_scope import fit_all_words
        from xdart.gui.analysis.region_fit_window import BATCH_DETAIL
        from xdart.gui.tabs.rsm.fit_windows import LINEOUT_BATCH_DETAIL
        results, selected = self.browser.fit_all_scope()
        return fit_all_words(len(results), selected, "RSM", LINEOUT_BATCH_DETAIL if name == "lineout" else BATCH_DETAIL)

    def _refresh_fit_words(self):
        """The highlight or the list changed: each open fit window says what Fit all now fits."""
        for name, window in getattr(self, "_tool_windows", {}).items():
            if name in {"lineout", "fit2d", "fit3d"}:
                window.refresh_batch_words()

    def _result_targets(self, selection, reader, referenced, snapshot):
        """Fit all's results by the browser's rule (two or more highlighted, else every listed one,
        FIT-ALL-SELECTION-1230) as cheap ``FitTarget``s: ``snapshot(payload, key)`` reads one on the fit worker, with
        its trend columns; a resident result's notebook source is its ``reader`` at ``referenced``."""
        from xdart.gui.analysis.snapshot_fit_host import FitTarget
        from xrd_tools.analysis.fit_snapshot import FitInputKey
        from xrd_tools.analysis.trend_values import read_trend_values
        from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, read_analysis_artifact
        from xrd_tools.notebooks.inputs import SourceReference
        paths = self.browser.fit_all_scope().results
        root = self._value("project_root")
        generation = self._form_revision
        targets = []
        for path in paths:
            resident = self._results.get(path)
            def admitted(path=path, resident=resident):
                return resident if resident is not None else read_analysis_artifact(
                    path, expected_kind=AnalysisArtifactKind.RSM)
            def load(path=path, admitted=admitted):
                payload = admitted()
                return snapshot(payload, FitInputKey(path, path, payload.result_fingerprint, generation,
                                                     selection=selection))
            def trend(column, path=path, admitted=admitted):
                return read_trend_values(((path, admitted()),), column, source_root=root)[0][1]
            reference = None if resident is None else SourceReference(
                path, reader, path, resident.result_fingerprint,
                resident.inspection.request_fingerprint, selection=referenced, original_path=path)
            targets.append(FitTarget(path, load, trend=trend, reference=reference))
        return tuple(targets)

    def _step_slice(self, instance, index):
        shown = self._viewers.get(self._shown_path) if self._shown_path else None
        if shown is None or type(index) is not int:
            return
        _payload, values, model = shown
        normal = rsm_slice_normals(values).get(instance)
        if normal is None:
            return
        self.view.cancel_follow()
        indices = list(model.current_snapshot.state.axis_indices)
        indices[normal] = index
        try:
            self._draw(values, model.snapshot(values, h_index=indices[0], k_index=indices[1],
                l_index=indices[2], projection=False,
                coordinate_ranges=self.view.coordinate_range_bounds or None))
        except Exception as error:  # the view keeps the six it drew
            _LOG.exception("RSM slice presentation failed")
            self._notice(f"RSM_VIEW_PRESENTATION_FAILED: {error}")

    # ── paths ──
    def _browse(self, key):
        """Use the shared picker for each input, with RSM's Project-relative SPEC paths."""
        if self._live_watcher.busy:
            return
        from xdart.gui.widgets import file_dialogs as dialogs
        kind = self._value("source_kind")
        current = self._source_paths[0] if key == "spec_path" and self._source_paths else self._value(key)
        current = str(current or "")
        project = str(self._value("project_root") or "")
        spec_picker = key == "ub_spec_path" or (key == "spec_path" and kind == "Spec")
        if spec_picker and project.strip() and dirname(current.strip()):
            try:
                current = str(self._inside(Path(project.strip()), current, "SPEC file").expanduser().absolute())
            except RuntimeError:  # An unresolved home directory leaves the picker free to use Browse history.
                current = ""
        common = dict(current=current, fallback=project)
        if key in {"project_root", "image_dir", "output_path"} or key == "spec_path" and kind == "Directory":
            picks = dialogs.browse(self, {"image_dir": "Choose images folder",
                                          "output_path": "Choose processed-data folder"}.get(key, "Choose folder"),
                                   folder=True, **common)
            if picks and key == "spec_path":
                self.set_sources(picks[:1])
                return
        elif key == "spec_path":
            if kind == "Spec":  # SPEC files have no extension: only they are listed
                picks = dialogs.browse_spec(self, "Choose SPEC files", many=True, **common)
            else:
                picks = dialogs.browse(self, "Choose NeXus files", many=True, file_filter=dialogs.NEXUS_FILTER,
                                       **common)
            if picks:
                self.set_sources(picks)
            return
        elif key in {"geometry_path", "mask_path"}:  # Int's file types for the same inputs
            title, file_filter = (("Choose calibration", dialogs.CALIBRATION_FILTER) if key == "geometry_path"
                                  else ("Choose detector mask", dialogs.MASK_FILTER))
            picks = dialogs.browse(self, title, file_filter=file_filter, **common)
        elif key == "ub_spec_path":  # the shared SPEC pick (it refuses a file that is not one)
            picks = dialogs.browse_spec(self, "Choose the UB's SPEC file", **common)
        elif key in {"dark_path", "flat_path"}:  # Int's file types for the correction images
            picks = dialogs.browse(self, {"dark_path": "Choose dark", "flat_path": "Choose flat field"}[key],
                                   file_filter=dialogs.CORRECTION_FILTER, **common)
        else:
            picks = dialogs.browse(self, "Choose " + self._fields[key].label, **common)
        if picks:
            self.set_field(key, picks[0])

    # ── modes and the host ──
    def _mode_chosen(self, mode):
        """RSM here; another mode leaves for its page (the host refuses while RSM runs)."""
        blocker = QtCore.QSignalBlocker(self.run_bar.modeCombo)
        self.run_bar.modeCombo.setCurrentText("RSM")
        del blocker
        if mode in _RSM_MODES or self._live_watcher.busy:
            return
        if mode in {"Stitch 1D", "Stitch 2D"}:
            self.modeRequested.emit(str(STITCH_TOOL_KEY), str(mode))
        else:
            self.modeRequested.emit(str(SCATTERING_PAGE_KEY), str(mode))

    def active(self):
        return bool(getattr(self, "_live_watcher", None) is not None and self._live_watcher.busy
                    or self._setup_observer.computing
                    or getattr(self, "_live_preview", None) is not None
                    and (self._live_preview.working or self._live_preview.draining)
                    or self._owner.busy or self._reading is not None or self._resolving is not None
                    or self._metadata_reading is not None
                    or self._job_form is not None  # a queue between its RSMs
                    or self._owner.finalization is not RSMOwnerFinalization.NONE or self._authoring_active()
                    or any(window.active() if hasattr(window, "active") else window.computing
                           for window in self._tool_windows.values()))

    # ── saved settings (File ▸ Save/Load Settings and the last session: the shared owner) ──
    def settings(self):
        """Every input, the source files, the threshold policy, the calibration window and Append ⇄ Replace."""
        return self._saved_settings.settings()

    def apply_settings(self, document):
        """Restore a settings document; one that cannot apply leaves the inputs as they were."""
        self._saved_settings.apply(document)

    def _calibration_settings_now(self):
        """The calibration window's settings: its own while it exists, else those it will open with."""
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
        """File ▸ Load Settings (refused while the page works: a run, a read, finding the scans, a queue between
        its RSMs, a result's retry, or a calibration or mask window's job)."""
        return self._saved_settings.load()

    def restore_last_settings(self):
        """Restore the settings the last session left (nothing in a fresh session)."""
        self._saved_settings.restore_last()

    def close_and_remember(self):
        """Close the page and keep its settings for the next session once it is clean."""
        return self._saved_settings.close_and_remember()

    def mount_points(self):
        return AppMenuHosts(self.browser.menus["Config"], self.browser.menus["Help"],
                            tool_requested=self.toolRequested,
                            mode_requested=self.modeRequested)

    def request(self):
        if self._live_watcher.busy:
            return
        return self._result_browser.request()

    def run_pause(self):
        self.begin_run()
        return ActionAccepted("rsm-run")

    def close_page(self):
        """Close the owner, the reader, the finder, the authoring windows and the tool windows' workers; PENDING
        while any still has a worker."""
        self._closing = True
        self._grouping_question = None
        self._timer.stop()
        self._authoring_timer.stop()
        for dialog in (self._metadata_dialog, self._metadata_plot_dialog):
            if dialog is not None:
                dialog.close()
        receipts = (self._live_watcher.shutdown(), self._live_preview.shutdown(), self._owner.close(),
                    self._reader.close(), self._resolver.close(), self._metadata_reader.close(),
                    self._setup_observer.shutdown(),
                    *(dialog.shutdown() for dialog in self._authoring_dialogs),
                    *(window.shutdown() for window in self._tool_windows.values()))
        if not self._result_browser.close():
            self._closing = False
            return CloseReceipt(PageCleanup.PENDING, "RSM browser is closing")
        pending = [receipt for receipt in receipts if receipt.status is not PageCleanup.CLEAN]
        if pending:
            self._closing = False
            return pending[0]
        self._release_background()  # before the panels go (Stitch's 30f74f29: a CLEAN close lets it go)
        for window in self._tool_windows.values():  # their volumes go with the page's
            window.release()
            window.close()
            window.deleteLater()
        self._tool_windows.clear()
        self.view.clear_keyed("No RSM result shown")
        self._viewers.clear()
        self._shown_path = self._shown = None
        self._metadata_reading = None
        return CloseReceipt(PageCleanup.CLEAN)


class _RSMProcessingMode:
    """Another page's request for RSM (Int's or Stitch's run bar)."""

    def __init__(self, page):
        self._page = page

    def select(self, mode):
        from xdart.gui.pages.values import MODE_REFUSED
        if not self._page.active() and str(mode) in _RSM_MODES:
            return ActionCompleted("processing-mode-RSM")
        return ActionRefused(MODE_REFUSED)


def build_rsm_page(services, parent):
    from xdart.gui.pages.project_defaults import ProjectDefaults
    page = RSMPage(services, parent)
    page.restore_last_settings()
    project = ProjectDefaults(page._value, page.set_field)
    root, directory = project.location()
    if root and directory:
        page._result_browser.set_directory(directory, explicit=False)
    return PageHandle(key=RSM_TOOL_KEY, widget=page, close=page.close_and_remember, open_folder=page,
                      browser_directory=page._result_browser,
                      project_location=project,
                      settings_io=page, run_control=page, activity=page, app_menus=page,
                      processing_mode=_RSMProcessingMode(page), write_mode=RunBarWriteMode(page.run_bar))


__all__ = ["RSMPage", "build_rsm_page", "no_ub_warning", "suggested_family"]
